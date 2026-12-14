"""Asia sovereign risk analytics: annual country panel, transparent scorecard, debt dynamics.

Scorecard method
----------------
1. Each scored indicator is mapped linearly from its low-risk anchor (0) to its
   high-risk anchor (100) and clipped (anchors live in ``sovereign_config``).
2. Pillar score = mean of the available indicator scores in that pillar.
3. Composite = weighted mean of available pillars (weights re-normalised if a pillar is missing).
4. If an indicator has no value for the chosen year, the latest value from the previous
   ``max_staleness`` years is used and flagged as stale.
The composite maps to a *model-implied risk band*. It is not a credit rating.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..sovereign_config import (COUNTRIES, DEFAULT_WEIGHTS, INDICATOR_BY_KEY, INDICATORS, PILLARS,
                                RISK_BANDS)

SCORED = [i for i in INDICATORS if i.pillar in PILLARS]
INFLATION_TARGET = 2.5


# --------------------------------------------------------------------------------------
# Panel construction
# --------------------------------------------------------------------------------------

def annual_fx(fred: dict[str, pd.Series], obs: pd.DataFrame) -> pd.DataFrame:
    """Annual-average local currency per USD; FRED where available, else World Bank official rate."""
    wb = obs[obs["indicator"] == "fx_official"].assign(year=lambda d: d["date"].dt.year)
    rows = []
    for c in COUNTRIES:
        if c.iso3 == "USA":
            continue
        s = fred.get(c.fx_fred) if c.fx_fred else None
        if s is not None and len(s.dropna()):
            s = s.dropna()
            s = 1.0 / s if c.fx_invert else s
            a = s.groupby(s.index.year).mean()
            src = "FRED"
        else:
            w = wb[wb["country"] == c.iso3].set_index("year")["value"]
            a, src = w, "World Bank"
        for y, v in a.items():
            rows.append((c.iso3, int(y), float(v), src))
    return pd.DataFrame(rows, columns=["country", "year", "fx", "fx_source"])


def annual_panel(obs: pd.DataFrame, fred: dict[str, pd.Series]) -> pd.DataFrame:
    """Country x year panel of every indicator (raw and derived)."""
    o = obs.assign(year=obs["date"].dt.year)
    panel = o.groupby(["country", "year", "indicator"])["value"].mean().unstack("indicator")

    if "inflation" in panel:
        panel["inflation_gap"] = (panel["inflation"] - INFLATION_TARGET).abs()
    if "dsr" in panel:
        # deviation from the country's own average *to date* (expanding, no look-ahead)
        own_avg = panel["dsr"].groupby(level="country").transform(lambda s: s.expanding(5).mean().shift(1))
        panel["dsr_gap"] = panel["dsr"] - own_avg

    fx = annual_fx(fred, obs).set_index(["country", "year"]).sort_index()
    fx["fx_depreciation"] = fx.groupby(level="country")["fx"].pct_change(fill_method=None) * 100
    panel = panel.join(fx[["fx_depreciation"]], how="outer")
    usa = panel.index.get_level_values("country") == "USA"
    panel.loc[usa, "fx_depreciation"] = 0.0
    return panel.sort_index()


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------

def indicator_score(value, low: float, high: float):
    """Linear 0 (at low-risk anchor) -> 100 (at high-risk anchor), clipped; works either direction."""
    v = np.asarray(value, dtype=float)
    return np.clip((v - low) / (high - low) * 100.0, 0.0, 100.0)


def value_asof(panel: pd.DataFrame, key: str, year: int, max_staleness: int = 3) -> pd.DataFrame:
    """Per country: the value for ``year`` or the latest within ``max_staleness`` prior years."""
    if key not in panel:
        return pd.DataFrame(columns=["value", "year_used"])
    s = panel[key].dropna()
    s = s[(s.index.get_level_values("year") <= year) &
          (s.index.get_level_values("year") >= year - max_staleness)]
    if s.empty:
        return pd.DataFrame(columns=["value", "year_used"])
    last = s.groupby(level="country").tail(1)
    return pd.DataFrame({"value": last.values, "year_used": last.index.get_level_values("year")},
                        index=last.index.get_level_values("country"))


def band(score: float) -> str:
    if pd.isna(score):
        return "n/a"
    return next(label for cut, label in RISK_BANDS if score < cut)


def scorecard(panel: pd.DataFrame, year: int, weights: dict[str, float] | None = None,
              max_staleness: int = 3, missing: str = "median") -> dict[str, pd.DataFrame]:
    """Returns dict with 'values', 'scores', 'year_used', 'pillars' and 'summary' frames.

    ``missing``: "median" fills a pillar with no data with the peer median for that pillar
    (a neutral assumption, flagged in 'imputed pillars'); "ignore" drops it and re-weights,
    which flatters countries with poor data coverage.
    """
    weights = weights or DEFAULT_WEIGHTS
    iso = [c.iso3 for c in COUNTRIES]
    values = pd.DataFrame(index=iso, dtype=float)
    used = pd.DataFrame(index=iso, dtype=float)
    for ind in SCORED:
        v = value_asof(panel, ind.key, year, max_staleness)
        values[ind.key] = v["value"].reindex(iso)
        used[ind.key] = v["year_used"].reindex(iso)
    scores = pd.DataFrame({i.key: indicator_score(values[i.key], i.low_risk, i.high_risk) for i in SCORED},
                          index=iso).where(values.notna())
    pillars = pd.DataFrame({p: scores[[i.key for i in SCORED if i.pillar == p]].mean(axis=1) for p in PILLARS})
    imputed = pillars.isna().apply(lambda r: ", ".join(r.index[r]), axis=1)
    if missing == "median":
        pillars = pillars.fillna(pillars.median())
    w = pd.Series(weights)[PILLARS]
    wmat = pillars.notna().mul(w, axis=1)
    composite = (pillars.fillna(0) * wmat).sum(axis=1) / wmat.sum(axis=1).replace(0, np.nan)
    coverage = values.notna().mean(axis=1)
    stale = (used < year).sum(axis=1)
    summary = pd.DataFrame({
        "composite": composite, "band": composite.map(band),
        "coverage": coverage, "stale indicators": stale, "imputed pillars": imputed,
    })
    summary["rank"] = summary["composite"].rank(ascending=True, method="min")
    return {"values": values, "scores": scores, "year_used": used, "pillars": pillars,
            "summary": summary.sort_values("composite")}


def score_history(panel: pd.DataFrame, years: list[int], weights: dict[str, float] | None = None,
                  max_staleness: int = 2, missing: str = "median") -> pd.DataFrame:
    """Composite score per country (columns) by year (rows)."""
    return pd.DataFrame({y: scorecard(panel, y, weights, max_staleness, missing)["summary"]["composite"]
                         for y in years}).T.sort_index()


def primary_balance_estimate(panel: pd.DataFrame, country: str, year: int) -> tuple[float, str]:
    """Primary balance ~ overall balance + interest/GDP, where interest/GDP =
    (interest % revenue) x (central-government revenue % GDP). Mixes general- and central-government
    concepts, so treat as an approximation. Returns (value, explanation)."""
    fb = value_asof(panel, "fiscal_balance", year).get("value", pd.Series(dtype=float)).get(country, np.nan)
    ir = value_asof(panel, "interest_revenue", year, 5).get("value", pd.Series(dtype=float)).get(country, np.nan)
    rv = value_asof(panel, "revenue_gdp", year, 5).get("value", pd.Series(dtype=float)).get(country, np.nan)
    if pd.isna(fb):
        return np.nan, "no fiscal balance data"
    if pd.isna(ir) or pd.isna(rv):
        return float(fb), "overall balance (interest data unavailable)"
    interest = ir / 100 * rv
    return float(fb + interest), f"overall balance {fb:+.1f} + interest ~{interest:.1f}% of GDP"


def contributions(card: dict[str, pd.DataFrame], weights: dict[str, float] | None = None) -> pd.DataFrame:
    """How many composite points each pillar contributes (sums to the composite)."""
    weights = weights or DEFAULT_WEIGHTS
    p = card["pillars"]
    w = p.notna().mul(pd.Series(weights)[PILLARS], axis=1)
    w = w.div(w.sum(axis=1), axis=0)
    return (p.fillna(0) * w)


# --------------------------------------------------------------------------------------
# Debt dynamics
# --------------------------------------------------------------------------------------

def debt_path(d0: float, r: float, g: float, primary_balance: float, years: int = 10) -> pd.Series:
    """Debt/GDP path: d_{t+1} = d_t (1+r)/(1+g) - pb. All inputs in % (r, g nominal)."""
    d, out = d0, [d0]
    for _ in range(years):
        d = d * (1 + r / 100) / (1 + g / 100) - primary_balance
        out.append(d)
    return pd.Series(out, index=range(0, years + 1), name="debt")


def stabilising_primary_balance(d: float, r: float, g: float) -> float:
    """Primary balance (% GDP) that holds debt/GDP constant: pb* = d (r - g) / (1 + g)."""
    return d * ((r - g) / 100) / (1 + g / 100)


# --------------------------------------------------------------------------------------
# Markets
# --------------------------------------------------------------------------------------

def fx_daily(fred: dict[str, pd.Series]) -> pd.DataFrame:
    """Local currency per USD, monthly average (so daily and monthly sources align)."""
    out = {}
    for c in COUNTRIES:
        if c.fx_fred and c.fx_fred in fred:
            s = fred[c.fx_fred].dropna()
            s = 1.0 / s if c.fx_invert else s
            out[c.iso3] = s.resample("MS").mean()
    return pd.DataFrame(out)


def fx_index(fx: pd.DataFrame, start: str) -> pd.DataFrame:
    """Value of each currency vs USD, indexed to 100 at ``start`` (above 100 = appreciated)."""
    f = fx.loc[start:]
    base = f.bfill().iloc[0]
    return (base / f) * 100


def fx_change_table(fred: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for c in COUNTRIES:
        if not (c.fx_fred and c.fx_fred in fred):
            continue
        s = fred[c.fx_fred].dropna()
        s = 1.0 / s if c.fx_invert else s
        last_d, last = s.index[-1], s.iloc[-1]

        def chg(months):
            prior = s[s.index <= last_d - pd.DateOffset(months=months)]
            return np.nan if prior.empty else (prior.iloc[-1] / last - 1) * 100  # + = local currency appreciated

        daily = not c.fx_monthly
        vol = (np.log(s).diff().loc[last_d - pd.DateOffset(years=1):].std() * np.sqrt(252 if daily else 12) * 100)
        rows.append({"country": c.iso3, "as of": last_d.date(), "LCU per USD": last,
                     "3m change vs USD (%)": chg(3), "12m change vs USD (%)": chg(12),
                     "1y annualised volatility (%)": vol})
    return pd.DataFrame(rows).set_index("country")


# --------------------------------------------------------------------------------------
# Data quality
# --------------------------------------------------------------------------------------

def sovereign_dq(obs: pd.DataFrame, current_year: int, stale_years: int = 3) -> pd.DataFrame:
    """One row per stored indicator: country coverage and staleness of the latest observation."""
    from datetime import datetime, timezone
    run_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    for ind in INDICATORS:
        if ind.source == "derived":
            continue
        d = obs[obs["indicator"] == ind.key]
        sid = f"SOV:{ind.key}"
        if d.empty:
            rows.append((run_at, sid, "coverage", "FAIL", "No observations stored"))
            continue
        last = d.groupby("country")["date"].max().dt.year
        n = last.size
        rows.append((run_at, sid, "coverage", "PASS", f"{n} of {len(COUNTRIES)} countries "
                                                       f"({', '.join(sorted(set(c.iso3 for c in COUNTRIES) - set(last.index))) or 'all'} missing)"
                     if n < len(COUNTRIES) else f"All {n} countries"))
        stale = last[last < current_year - stale_years]
        # IMF series run into projections, so judge staleness on the latest *actual* year for the rest
        rows.append((run_at, sid, "staleness", "WARN" if len(stale) else "PASS",
                     f"Latest data older than {current_year - stale_years} for: " + ", ".join(f"{c} ({y})" for c, y in stale.items())
                     if len(stale) else f"Latest year {last.min()}–{last.max()}"))
    return pd.DataFrame(rows, columns=["run_at", "series_id", "check_name", "status", "detail"])


def is_projection(year: int, current_year: int) -> bool:
    """IMF WEO values for the current and future years are estimates/projections."""
    return year >= current_year


def indicator_meta() -> pd.DataFrame:
    return pd.DataFrame([{"key": i.key, "indicator": i.name, "units": i.units, "pillar": i.pillar,
                          "source": i.source, "low-risk anchor (score 0)": i.low_risk,
                          "high-risk anchor (score 100)": i.high_risk} for i in SCORED]).set_index("key")
