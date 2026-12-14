"""Credit migration under the cycle: one-factor (Vasicek / Belkin-Suchower-Forest) model.

Idea
----
A through-the-cycle (TTC) transition matrix is an average over good and bad years.
In the one-factor model each obligor's credit change is X = sqrt(rho)*Z + sqrt(1-rho)*e,
where Z is a systematic "state of the credit cycle" factor (Z > 0 benign, Z < 0 stressed).
The TTC row gives rating thresholds on X; conditioning on Z shifts every row at once,
so one number links the macro picture to the whole matrix.

We back out Z each quarter from a public default proxy (US bank business-loan
charge-off rate / LGD) and so get a cycle-conditional ("point-in-time") matrix for any date.

Data caveat
-----------
``ILLUSTRATIVE_TTC`` was built for this project to have realistic magnitudes; it is
NOT a rating agency's published matrix. Issuer-level migration data is proprietary.
Drop a published table (e.g. from an agency's annual default study) into
``load_matrix_csv`` to use real long-run averages.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

RATINGS = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC/C", "D"]
INVESTMENT_GRADE = RATINGS[:4]

# Off-diagonal one-year transition probabilities; the diagonal is filled so rows sum to 1.
_OFFDIAG = {
    "AAA":   {"AA": .0850, "A": .0060, "BBB": .0008, "BB": .0004, "B": .0002, "CCC/C": .0001, "D": .0000},
    "AA":    {"AAA": .0060, "A": .0800, "BBB": .0060, "BB": .0007, "B": .0004, "CCC/C": .0002, "D": .0002},
    "A":     {"AAA": .0005, "AA": .0180, "BBB": .0580, "BB": .0040, "B": .0015, "CCC/C": .0003, "D": .0006},
    "BBB":   {"AAA": .0002, "AA": .0015, "A": .0350, "BB": .0400, "B": .0070, "CCC/C": .0015, "D": .0018},
    "BB":    {"AAA": .0001, "AA": .0005, "A": .0020, "BBB": .0550, "B": .0750, "CCC/C": .0080, "D": .0070},
    "B":     {"AA": .0004, "A": .0015, "BBB": .0025, "BB": .0500, "CCC/C": .0450, "D": .0330},
    "CCC/C": {"A": .0015, "BBB": .0020, "BB": .0070, "B": .1400, "D": .2600},
    "D":     {},
}


def _build_ttc() -> pd.DataFrame:
    m = pd.DataFrame(0.0, index=RATINGS, columns=RATINGS)
    for r, row in _OFFDIAG.items():
        for c, p in row.items():
            m.loc[r, c] = p
        m.loc[r, r] = 1.0 - sum(row.values())
    return m


ILLUSTRATIVE_TTC = _build_ttc()


def load_matrix_csv(path) -> pd.DataFrame:
    """Load a published matrix (rows=from, cols=to, in RATINGS order; % or fractions).
    A 'NR' (withdrawn) column, if present, is removed and rows re-normalised."""
    m = pd.read_csv(path, index_col=0)
    m = m.drop(columns=[c for c in m.columns if c.upper() == "NR"], errors="ignore")
    if m.values.max() > 1.5:
        m = m / 100.0
    m = m.div(m.sum(axis=1), axis=0)
    if "D" not in m.index:
        m.loc["D"] = 0.0
        m.loc["D", "D"] = 1.0
    return m.loc[RATINGS, RATINGS]


def validate_matrix(m: pd.DataFrame, tol: float = 1e-9) -> None:
    if (m.values < -tol).any():
        raise ValueError("Negative transition probability")
    if not np.allclose(m.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Rows must sum to 1")


def conditional_matrix(ttc: pd.DataFrame, z: float, rho: float) -> pd.DataFrame:
    """Shift a TTC matrix to the cycle state ``z`` (z<0 = stress) with asset correlation ``rho``."""
    order = ttc.columns[::-1]                       # worst (D) -> best (AAA)
    P = ttc[order].to_numpy()
    cum = np.clip(np.cumsum(P, axis=1), 0.0, 1.0)   # P(X <= threshold_k)
    thresholds = norm.ppf(cum)                      # -inf / +inf are fine
    cond_cum = norm.cdf((thresholds - np.sqrt(rho) * z) / np.sqrt(1.0 - rho))
    cond_cum[:, -1] = 1.0
    cond = np.diff(np.concatenate([np.zeros((len(P), 1)), cond_cum], axis=1), axis=1)
    out = pd.DataFrame(np.clip(cond, 0, 1), index=ttc.index, columns=order)[ttc.columns]
    out.loc["D"] = ttc.loc["D"]                      # default is absorbing
    return out.div(out.sum(axis=1), axis=0)


def vasicek_pd(pd_ttc, z: float, rho: float):
    return norm.cdf((norm.ppf(pd_ttc) - np.sqrt(rho) * z) / np.sqrt(1 - rho))


def implied_z(pd_t, pd_long_run: float, rho: float):
    """Invert the Vasicek formula: what cycle state Z explains default rate ``pd_t``?"""
    pd_t = np.clip(np.asarray(pd_t, dtype=float), 1e-6, 1 - 1e-6)
    return (norm.ppf(pd_long_run) - np.sqrt(1 - rho) * norm.ppf(pd_t)) / np.sqrt(rho)


def default_proxy(chargeoff_pct: pd.Series, lgd: float = 0.45) -> pd.Series:
    """Annual default-rate proxy from the (annualised) bank charge-off rate: PD ~ loss / LGD."""
    return (chargeoff_pct.dropna() / 100.0 / lgd).clip(1e-5, 0.5).rename("pd_proxy")


def z_history(chargeoff_pct: pd.Series, rho: float, lgd: float = 0.45) -> pd.DataFrame:
    pdp = default_proxy(chargeoff_pct, lgd)
    lr = float(pdp.mean())
    return pd.DataFrame({"pd_proxy": pdp, "z": implied_z(pdp, lr, rho)}, index=pdp.index)


def multi_year(m: pd.DataFrame, years: int) -> pd.DataFrame:
    return pd.DataFrame(np.linalg.matrix_power(m.to_numpy(), years), index=m.index, columns=m.columns)


def cumulative_default(m: pd.DataFrame, max_years: int = 10) -> pd.DataFrame:
    rows = {y: multi_year(m, y)["D"] for y in range(1, max_years + 1)}
    return pd.DataFrame(rows).drop(index="D").rename_axis("rating").T.rename_axis("year")


def summary(m: pd.DataFrame) -> pd.DataFrame:
    """Per-rating stability, upgrade, downgrade and default probabilities."""
    rows = []
    for i, r in enumerate(RATINGS[:-1]):
        row = m.loc[r]
        rows.append({
            "rating": r,
            "stay": row[r],
            "upgrade": row.iloc[:i].sum(),
            "downgrade (excl. D)": row.iloc[i + 1:-1].sum(),
            "default": row["D"],
        })
    return pd.DataFrame(rows).set_index("rating")


def ig_to_hy_rate(m: pd.DataFrame) -> float:
    """Average probability an investment-grade name falls to high yield or default (equal weights)."""
    return float(m.loc[INVESTMENT_GRADE, [r for r in RATINGS if r not in INVESTMENT_GRADE]].sum(axis=1).mean())
