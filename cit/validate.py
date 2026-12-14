"""Rule-based data-quality checks run on every refresh.

Each check returns PASS / WARN / FAIL with a human-readable detail, so a bad feed is
caught before it reaches the analytics (the same discipline as a credit-risk reporting
control, applied to public data).
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import SERIES, SERIES_BY_ID

# Largest acceptable gap between consecutive observations, by frequency (days).
MAX_GAP = {"D": 10, "W": 15, "M": 45, "Q": 100}
# Plausible value range by units.
BOUNDS = {"%": (-5.0, 60.0), "pp": (-10.0, 30.0), "0/1": (0.0, 1.0), "net %": (-100.0, 100.0)}
ROBUST_Z = 8.0          # threshold on robust z-score of period-on-period changes
RECENT_OBS = 10         # jumps in the last N observations are raised as WARN


def robust_z(x: pd.Series) -> pd.Series:
    med = x.median()
    mad = (x - med).abs().median() * 1.4826
    if not np.isfinite(mad) or mad == 0:
        # >50% identical changes (e.g. a series stepping by a constant): fall back to mean abs deviation
        mad = (x - med).abs().mean() * 1.2533
    if not np.isfinite(mad) or mad == 0:
        return pd.Series(0.0, index=x.index)
    return (x - med) / mad


def check_series(sid: str, s: pd.Series, today: pd.Timestamp) -> list[dict]:
    meta = SERIES_BY_ID[sid]
    out: list[dict] = []

    def add(check, status, detail):
        out.append({"series_id": sid, "check_name": check, "status": status, "detail": detail})

    s = s.dropna()
    if s.empty:
        add("coverage", "FAIL", "No observations stored")
        return out
    add("coverage", "PASS", f"{s.size} obs, {s.index.min():%Y-%m-%d} to {s.index.max():%Y-%m-%d}")

    age = (today - s.index.max()).days
    add("staleness", "WARN" if age > meta.stale_after_days else "PASS",
        f"Last observation {age} days old (limit {meta.stale_after_days})")

    gaps = s.index.to_series().diff().dt.days.dropna()
    big = gaps[gaps > MAX_GAP[meta.freq]]
    if big.empty:
        add("gaps", "PASS", f"No gap > {MAX_GAP[meta.freq]} days")
    else:
        worst = big.idxmax()
        add("gaps", "WARN", f"{big.size} gap(s) > {MAX_GAP[meta.freq]} days; largest {int(big.max())} days ending {worst:%Y-%m-%d}")

    lo, hi = BOUNDS.get(meta.units, (-np.inf, np.inf))
    bad = s[(s < lo) | (s > hi)]
    add("range", "FAIL" if len(bad) else "PASS",
        f"{len(bad)} value(s) outside [{lo}, {hi}]" if len(bad) else f"All values within plausible range")

    # Jumps: level-type series use differences, index/level-in-$ series use % change.
    chg = s.pct_change() if meta.units in ("index", "$bn") else s.diff()
    z = robust_z(chg.dropna())
    flagged = z[z.abs() > ROBUST_Z]
    recent = flagged[flagged.index.isin(s.index[-RECENT_OBS:])]
    if not recent.empty:
        d = recent.index[-1]
        add("jump", "WARN", f"Unusual move on {d:%Y-%m-%d}: robust z = {recent.iloc[-1]:.1f} "
                            f"(value {s.loc[d]:.2f}, prior {s.shift(1).loc[d]:.2f})")
    else:
        add("jump", "PASS", f"No unusual move in last {RECENT_OBS} obs "
                            f"({len(flagged)} historical moves above |z| > {ROBUST_Z:.0f})")
    return out


def run_checks(series: dict[str, pd.Series], today: pd.Timestamp | None = None) -> pd.DataFrame:
    today = today or pd.Timestamp(datetime.now(timezone.utc).date())
    run_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    rows: list[dict] = []
    for meta in SERIES:
        s = series.get(meta.id)
        if s is None:
            rows.append({"series_id": meta.id, "check_name": "coverage", "status": "FAIL",
                         "detail": "Series missing from database (download failed?)"})
            continue
        rows.extend(check_series(meta.id, s, today))
    df = pd.DataFrame(rows)
    df.insert(0, "run_at", run_at)
    return df
