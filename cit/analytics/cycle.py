"""Composite Credit Stress Index and credit-cycle regime.

Each component is converted to an *expanding-window* z-score (uses only history up to
each date), signed so that higher = more stress, then averaged. The regime comes from
the index level (above/below its own history) and its 6-month direction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COMPONENTS = {
    # column: (label, sign)  sign=+1 means higher value = more stress
    "BAA10Y": ("Baa corporate spread", +1),
    "DRBLACBS": ("Business loan delinquency", +1),
    "CORBLACBS": ("Business loan charge-offs", +1),
    "DRTSCILM": ("Banks tightening C&I standards", +1),
    "unrate_chg12": ("Unemployment, 12m change", +1),
    "ci_loans_yoy": ("C&I loan growth", -1),
}
MIN_HISTORY = 60  # months before a component's z-score is trusted
REGIMES = ["Expansion", "Late cycle", "Downturn", "Repair"]


def expanding_z(s: pd.Series, min_periods: int = MIN_HISTORY) -> pd.Series:
    mean = s.expanding(min_periods).mean()
    std = s.expanding(min_periods).std()
    return (s - mean) / std.replace(0, np.nan)


def component_scores(panel: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for col, (label, sign) in COMPONENTS.items():
        if col in panel:
            # carry the latest print forward: quarterly credit data is published ~2 months after quarter end
            s = panel[col].ffill(limit=6)
            out[label] = sign * expanding_z(s)
    return pd.DataFrame(out)


def stress_index(panel: pd.DataFrame, min_components: int = 3) -> pd.DataFrame:
    comps = component_scores(panel)
    n = comps.notna().sum(axis=1)
    idx = comps.mean(axis=1).where(n >= min_components)
    df = pd.DataFrame({"stress_index": idx, "n_components": n})
    df["chg_6m"] = df["stress_index"].diff(6)
    df["regime"] = classify_regime(df["stress_index"], df["chg_6m"])
    return df.dropna(subset=["stress_index"])


def classify_regime(level: pd.Series, chg: pd.Series) -> pd.Series:
    """Low & improving = Expansion, low & worsening = Late cycle,
    high & worsening = Downturn, high & improving = Repair."""
    r = pd.Series(index=level.index, dtype=object)
    high = level > 0
    worsening = chg > 0
    r[~high & ~worsening] = "Expansion"
    r[~high & worsening] = "Late cycle"
    r[high & worsening] = "Downturn"
    r[high & ~worsening] = "Repair"
    r[chg.isna()] = np.nan
    return r
