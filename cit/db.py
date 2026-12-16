"""SQLite storage for time series, run metadata and data-quality results."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
    series_id TEXT NOT NULL,
    date      TEXT NOT NULL,
    value     REAL,
    PRIMARY KEY (series_id, date)
);
CREATE TABLE IF NOT EXISTS series_meta (
    series_id      TEXT PRIMARY KEY,
    last_refreshed TEXT,
    n_obs          INTEGER,
    first_date     TEXT,
    last_date      TEXT,
    status         TEXT,
    message        TEXT
);
CREATE TABLE IF NOT EXISTS sovereign_obs (
    indicator TEXT NOT NULL,
    country   TEXT NOT NULL,
    date      TEXT NOT NULL,
    value     REAL,
    PRIMARY KEY (indicator, country, date)
);
CREATE TABLE IF NOT EXISTS sovereign_meta (
    indicator      TEXT PRIMARY KEY,
    source         TEXT,
    last_refreshed TEXT,
    n_obs          INTEGER,
    status         TEXT,
    message        TEXT
);
CREATE TABLE IF NOT EXISTS dq_results (
    run_at    TEXT,
    series_id TEXT,
    check_name TEXT,
    status    TEXT,
    detail    TEXT
);
CREATE TABLE IF NOT EXISTS news_items (
    url       TEXT PRIMARY KEY,
    feed      TEXT NOT NULL,
    title     TEXT NOT NULL,
    summary   TEXT,
    published TEXT NOT NULL,
    date_only INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS news_feeds (
    feed         TEXT PRIMARY KEY,
    last_attempt TEXT,
    status       TEXT,
    n_items      INTEGER,
    message      TEXT
);
"""


@contextmanager
def connect(path: Path | str = DB_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    try:
        con.executescript(SCHEMA)
        yield con
        con.commit()
    finally:
        con.close()


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def upsert_series(con: sqlite3.Connection, series_id: str, s: pd.Series) -> None:
    """Replace the stored history of one series with ``s`` (date-indexed)."""
    con.execute("DELETE FROM observations WHERE series_id = ?", (series_id,))
    rows = [(series_id, d.strftime("%Y-%m-%d"), None if pd.isna(v) else float(v)) for d, v in s.items()]
    con.executemany("INSERT INTO observations VALUES (?, ?, ?)", rows)
    valid = s.dropna()
    con.execute(
        "INSERT OR REPLACE INTO series_meta VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            series_id,
            utcnow(),
            int(valid.size),
            valid.index.min().strftime("%Y-%m-%d") if valid.size else None,
            valid.index.max().strftime("%Y-%m-%d") if valid.size else None,
            "ok",
            "",
        ),
    )


def mark_failed(con: sqlite3.Connection, series_id: str, message: str) -> None:
    con.execute(
        "INSERT INTO series_meta (series_id, last_refreshed, status, message) VALUES (?, ?, 'failed', ?) "
        "ON CONFLICT(series_id) DO UPDATE SET status='failed', message=excluded.message, "
        "last_refreshed=excluded.last_refreshed",
        (series_id, utcnow(), message[:500]),
    )


def load_series(ids: list[str] | None = None, path: Path | str = DB_PATH) -> dict[str, pd.Series]:
    """Load stored series as a dict of date-indexed float Series (NaNs dropped)."""
    with connect(path) as con:
        q = "SELECT series_id, date, value FROM observations WHERE value IS NOT NULL"
        params: tuple = ()
        if ids:
            q += f" AND series_id IN ({','.join('?' * len(ids))})"
            params = tuple(ids)
        df = pd.read_sql_query(q, con, params=params, parse_dates=["date"])
    out: dict[str, pd.Series] = {}
    for sid, g in df.groupby("series_id"):
        out[sid] = g.set_index("date")["value"].sort_index().rename(sid)
    return out


def read_table(name: str, path: Path | str = DB_PATH) -> pd.DataFrame:
    with connect(path) as con:
        return pd.read_sql_query(f"SELECT * FROM {name}", con)


def write_dq(con: sqlite3.Connection, results: pd.DataFrame) -> None:
    con.execute("DELETE FROM dq_results WHERE series_id NOT LIKE 'SOV:%'")
    results.to_sql("dq_results", con, if_exists="append", index=False)
