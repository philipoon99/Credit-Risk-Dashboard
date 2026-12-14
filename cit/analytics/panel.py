"""Align mixed-frequency series into one monthly panel.

``as_known=True`` shifts each series by its typical publication lag, so a row dated
month t only holds what an analyst could have seen at the end of month t. Use it for
anything predictive; it removes most of the look-ahead bias from release timing.
Data *revisions* are a separate issue (current FRED values are the latest vintage;
ALFRED vintages would be needed for a strict real-time backtest).
"""
from __future__ import annotations

import pandas as pd

from ..config import SERIES_BY_ID

# Months after the observation's period END before the value is public.
PUB_LAG = {"D": 0, "W": 0, "M": 1, "Q": 2}


def _to_monthly(sid: str, s: pd.Series, as_known: bool) -> pd.Series:
    freq = SERIES_BY_ID[sid].freq if sid in SERIES_BY_ID else "M"
    s = s.dropna()
    if freq in ("D", "W"):
        m = s.resample("MS").mean()
    elif freq == "M":
        m = s.copy()
        m.index = m.index.to_period("M").to_timestamp()
    else:  # quarterly: FRED stamps the first day of the quarter
        q = s.copy()
        q.index = q.index.to_period("M").to_timestamp()
        if as_known:
            # quarter end is +2 months from stamp, then publication lag
            q.index = q.index + pd.DateOffset(months=2 + PUB_LAG["Q"])
            m = q.resample("MS").last().ffill(limit=2)
        else:
            m = q.resample("MS").last().ffill(limit=2)
        return m.rename(sid)
    if as_known and PUB_LAG[freq]:
        m.index = m.index + pd.DateOffset(months=PUB_LAG[freq])
    return m.rename(sid)


def build_monthly_panel(series: dict[str, pd.Series], as_known: bool = False) -> pd.DataFrame:
    # only the configured macro/credit series; sovereign FX and yields have their own module
    cols = [_to_monthly(sid, s, as_known) for sid, s in series.items()
            if sid in SERIES_BY_ID and len(s.dropna())]
    panel = pd.concat(cols, axis=1).sort_index()
    return add_derived(panel, series, as_known)


def add_derived(panel: pd.DataFrame, series: dict[str, pd.Series], as_known: bool) -> pd.DataFrame:
    p = panel.copy()
    if "GDPC1" in series:
        g = series["GDPC1"].dropna()
        gyoy = (g.pct_change(4) * 100).rename("gdp_yoy")
        p["gdp_yoy"] = _to_monthly_q(gyoy, as_known)
    if "CPIAUCSL" in p:
        p["cpi_yoy"] = p["CPIAUCSL"].pct_change(12, fill_method=None) * 100
    if "UNRATE" in p:
        p["unrate_chg12"] = p["UNRATE"].diff(12)
    if "FEDFUNDS" in p:
        p["ff_chg12"] = p["FEDFUNDS"].diff(12)
    if "TOTCI" in p:
        p["ci_loans_yoy"] = p["TOTCI"].pct_change(12, fill_method=None) * 100
    if "DRBLACBS" in p:
        p["delinq_chg12"] = p["DRBLACBS"].diff(12)
    return p


def _to_monthly_q(q: pd.Series, as_known: bool) -> pd.Series:
    q = q.dropna().copy()
    q.index = q.index.to_period("M").to_timestamp()
    if as_known:
        q.index = q.index + pd.DateOffset(months=2 + PUB_LAG["Q"])
    return q.resample("MS").last().ffill(limit=2)


def to_quarterly(panel: pd.DataFrame) -> pd.DataFrame:
    """Quarter averages of a (not as-known) monthly panel, stamped at quarter start."""
    q = panel.resample("QS").mean()
    return q
