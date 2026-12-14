"""Fetch public series from FRED and store them locally."""
from __future__ import annotations

import io
import time

import pandas as pd
import requests

from . import db
from .config import DB_PATH, FRED_CSV_URL, SERIES
from .validate import run_checks

_HEADERS = {"User-Agent": "credit-intelligence-terminal/0.1 (research side project)"}


def parse_fred_csv(text: str, series_id: str) -> pd.Series:
    """Parse FRED's graph CSV ("observation_date,<ID>"; missing values are '.')."""
    df = pd.read_csv(io.StringIO(text))
    if df.shape[1] < 2:
        raise ValueError(f"Unexpected CSV layout for {series_id}: {list(df.columns)}")
    date_col, value_col = df.columns[0], df.columns[1]
    s = pd.to_numeric(df[value_col], errors="coerce")
    s.index = pd.to_datetime(df[date_col])
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.rename(series_id)


def fetch_series(series_id: str, retries: int = 3, timeout: int = 60) -> pd.Series:
    url = FRED_CSV_URL.format(series_id=series_id)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=_HEADERS, timeout=timeout)
            r.raise_for_status()
            return parse_fred_csv(r.text, series_id)
        except Exception as e:  # network or parse error: back off and retry
            last_err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to fetch {series_id}: {last_err}")


def refresh_all(path=DB_PATH, verbose: bool = True) -> pd.DataFrame:
    """Download every configured series, store it, then run data-quality checks."""
    with db.connect(path) as con:
        for s in SERIES:
            try:
                data = fetch_series(s.id)
                db.upsert_series(con, s.id, data)
                if verbose:
                    print(f"  ok      {s.id:<14} {data.dropna().size:>6} obs  "
                          f"{data.dropna().index.min():%Y-%m-%d} -> {data.dropna().index.max():%Y-%m-%d}")
            except Exception as e:
                db.mark_failed(con, s.id, str(e))
                if verbose:
                    print(f"  FAILED  {s.id:<14} {e}")
            con.commit()
    series = db.load_series(path=path)
    dq = run_checks(series)
    with db.connect(path) as con:
        db.write_dq(con, dq)
    return dq
