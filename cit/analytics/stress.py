"""Macro-to-credit stress testing.

1. Satellite model: logit(default proxy) regressed on unemployment, GDP growth and the
   Baa spread (quarterly, US banks' business-loan charge-offs as the default proxy).
2. A scenario's macro path -> predicted system default rate -> implied cycle factor Z
   (Vasicek inversion against the long-run average).
3. Z conditions the rating migration matrix -> stressed PD per rating.
4. Portfolio ECL = PD x LGD x EAD, with a simplified IFRS 9 staging:
   Stage 1: 12-month ECL; Stage 2 (significant deterioration): lifetime ECL;
   Stage 3 (defaulted): PD = 1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit, logit

from . import migration as mig

DRIVERS = {"UNRATE": "Unemployment rate (%)", "gdp_yoy": "Real GDP growth, y/y (%)", "BAA10Y": "Baa spread (pp)"}


@dataclass
class Scenario:
    name: str
    unrate: float
    gdp_yoy: float
    baa_spread: float
    lgd_addon: float = 0.0   # downturn LGD add-on, in fractions (0.05 = +5pp)


# Illustrative scenario assumptions (not official supervisory scenarios).
DEFAULT_SCENARIOS = [
    Scenario("Base", unrate=4.2, gdp_yoy=2.0, baa_spread=1.8, lgd_addon=0.0),
    Scenario("Adverse", unrate=6.5, gdp_yoy=-1.0, baa_spread=3.0, lgd_addon=0.05),
    Scenario("Severely adverse", unrate=9.5, gdp_yoy=-3.5, baa_spread=5.0, lgd_addon=0.10),
]


def satellite_frame(quarterly: pd.DataFrame, lgd: float = 0.45) -> pd.DataFrame:
    df = quarterly[["CORBLACBS", *DRIVERS]].dropna().copy()
    df["pd_proxy"] = mig.default_proxy(df["CORBLACBS"], lgd)
    df["logit_pd"] = logit(df["pd_proxy"])
    return df


def fit_satellite(df: pd.DataFrame):
    X = sm.add_constant(df[list(DRIVERS)])
    return sm.OLS(df["logit_pd"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})


def predict_system_pd(model, unrate: float, gdp_yoy: float, baa: float) -> float:
    x = pd.DataFrame({"const": [1.0], "UNRATE": [unrate], "gdp_yoy": [gdp_yoy], "BAA10Y": [baa]})
    return float(expit(model.predict(x)[0]))


def scenario_z(model, sat: pd.DataFrame, sc: Scenario, rho: float) -> tuple[float, float, float]:
    """Returns (scenario system PD, long-run system PD, implied Z)."""
    pd_s = predict_system_pd(model, sc.unrate, sc.gdp_yoy, sc.baa_spread)
    pd_lr = float(sat["pd_proxy"].mean())
    return pd_s, pd_lr, float(mig.implied_z(pd_s, pd_lr, rho))


def assign_stage(portfolio: pd.DataFrame, notch_trigger: int = 2) -> pd.Series:
    cur = portfolio["rating"].map(mig.RATINGS.index)
    orig = portfolio["origination_rating"].map(mig.RATINGS.index)
    stage = pd.Series(1, index=portfolio.index)
    stage[(cur - orig >= notch_trigger) | (portfolio["rating"] == "CCC/C")] = 2
    stage[portfolio["rating"] == "D"] = 3
    return stage


def lifetime_pd(m_stressed: pd.DataFrame, m_ttc: pd.DataFrame, rating: str, years: int) -> float:
    """Year 1 under the stressed matrix, later years revert to TTC."""
    years = max(1, int(np.ceil(years)))
    path = m_stressed.to_numpy() @ np.linalg.matrix_power(m_ttc.to_numpy(), years - 1)
    return float(path[mig.RATINGS.index(rating), -1])


def portfolio_ecl(portfolio: pd.DataFrame, ttc: pd.DataFrame, z: float, rho: float,
                  lgd_addon: float = 0.0, notch_trigger: int = 2) -> pd.DataFrame:
    m = mig.conditional_matrix(ttc, z, rho)
    p = portfolio.copy()
    p["stage"] = assign_stage(p, notch_trigger)
    p["pd_12m"] = p["rating"].map(m["D"])
    p["pd_lifetime"] = [lifetime_pd(m, ttc, r, y) for r, y in zip(p["rating"], p["maturity_years"])]
    p["pd_used"] = np.where(p["stage"] == 1, p["pd_12m"], p["pd_lifetime"])
    p.loc[p["stage"] == 3, "pd_used"] = 1.0
    p["lgd_used"] = (p["lgd"] + lgd_addon).clip(upper=1.0)
    p["ecl"] = p["pd_used"] * p["lgd_used"] * p["ead"]
    p["p_to_stage2_12m"] = [prob_sicr(m, r, o, notch_trigger) if s == 1 else 0.0
                            for r, o, s in zip(p["rating"], p["origination_rating"], p["stage"])]
    return p


def prob_sicr(m: pd.DataFrame, rating: str, orig: str, notch_trigger: int) -> float:
    """Probability a Stage 1 exposure migrates into Stage 2 (or defaults) within 12 months."""
    o = mig.RATINGS.index(orig)
    cut = min(o + notch_trigger, mig.RATINGS.index("CCC/C"))
    return float(m.loc[rating, mig.RATINGS[cut:]].sum())


def run_scenarios(portfolio: pd.DataFrame, ttc: pd.DataFrame, model, sat: pd.DataFrame,
                  scenarios: list[Scenario], rho: float, notch_trigger: int = 2) -> pd.DataFrame:
    rows = []
    for sc in scenarios:
        pd_s, pd_lr, z = scenario_z(model, sat, sc, rho)
        res = portfolio_ecl(portfolio, ttc, z, rho, sc.lgd_addon, notch_trigger)
        ead = res["ead"].sum()
        rows.append({
            "scenario": sc.name, "system PD": pd_s, "long-run PD": pd_lr, "Z": z,
            "ECL": res["ecl"].sum(), "ECL / EAD": res["ecl"].sum() / ead,
            "EAD in Stage 2 today": res.loc[res["stage"] == 2, "ead"].sum() / ead,
            "EAD expected to move to Stage 2/3 in 12m": (res["p_to_stage2_12m"] * res["ead"]).sum() / ead,
        })
    return pd.DataFrame(rows).set_index("scenario")
