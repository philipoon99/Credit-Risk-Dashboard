"""Generate the SYNTHETIC corporate loan portfolio used by the stress-test module.

Every obligor is fictitious. Re-run to regenerate (fixed seed -> same file).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cit.analytics.migration import RATINGS  # noqa: E402
from cit.config import PORTFOLIO_PATH  # noqa: E402

SECTORS = ["Industrials", "Consumer", "Energy", "Real estate", "Technology",
           "Healthcare", "Utilities", "Transport", "Materials", "Telecoms"]
SENIORITY_LGD = {"Secured": 0.30, "Senior unsecured": 0.45, "Subordinated": 0.65}


def make(n: int = 250, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cur_p = [0.02, 0.06, 0.18, 0.30, 0.22, 0.16, 0.05, 0.01]  # AAA..D
    cur = rng.choice(len(RATINGS), size=n, p=cur_p)
    # origination rating: mostly same, some names have drifted since origination
    drift = rng.choice([-1, 0, 0, 0, 1, 1, 2, 3], size=n)
    orig = np.clip(cur - drift, 0, 6)
    sen = rng.choice(list(SENIORITY_LGD), size=n, p=[0.35, 0.5, 0.15])
    ead = np.round(rng.lognormal(mean=np.log(15), sigma=0.9, size=n), 2)  # $m
    return pd.DataFrame({
        "obligor_id": [f"OBL-{i:04d}" for i in range(1, n + 1)],
        "sector": rng.choice(SECTORS, size=n),
        "rating": [RATINGS[i] for i in cur],
        "origination_rating": [RATINGS[i] for i in orig],
        "seniority": sen,
        "lgd": [SENIORITY_LGD[s] for s in sen],
        "ead": ead,
        "maturity_years": rng.integers(1, 8, size=n),
    })


if __name__ == "__main__":
    df = make()
    PORTFOLIO_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PORTFOLIO_PATH, index=False)
    print(f"Wrote {len(df)} synthetic obligors (${df['ead'].sum():,.0f}m EAD) to {PORTFOLIO_PATH}")
