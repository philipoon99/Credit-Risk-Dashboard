"""Download sovereign indicators for Asian economies from IMF, World Bank, BIS and FRED.

Sources (all public, no keys):
  * IMF World Economic Outlook via the DataMapper API (annual, includes IMF projections)
  * World Bank World Development Indicators API (annual)
  * BIS SDMX API: credit-to-GDP gaps, debt service ratios, policy rates
  * FRED: exchange rates vs USD and 10-year government bond yields where published
"""
from __future__ import annotations

import io
import time
from datetime import datetime, timezone

import pandas as pd
import requests

from . import db
from .config import DB_PATH
from .ingest import fetch_series
from .sovereign_config import COUNTRIES, INDICATORS, ISO2_TO_ISO3

TIMEOUT = 90
_UA = {"User-Agent": "credit-intelligence-terminal/0.1 (research side project)"}
ISO3 = [c.iso3 for c in COUNTRIES]
ISO2 = [c.iso2 for c in COUNTRIES]

BIS_FLOWS = {
    # indicator key: (flow/version, key template, country column)
    "credit_gap": ("WS_CREDIT_GAP/1.0", "Q.{c}.P.A.C", "BORROWERS_CTY"),
    "dsr": ("WS_DSR/1.0", "Q.{c}.P", "BORROWERS_CTY"),
    "policy_rate": ("WS_CBPOL/1.0", "M.{c}", "REF_AREA"),
}


def _get(url: str, headers: dict | None = None, retries: int = 3) -> requests.Response:
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=headers, timeout=TIMEOUT)
            r.raise_for_status()
            return r
        except Exception as e:
            last = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"GET failed: {url}: {last}")


def fetch_imf(code: str) -> pd.DataFrame:
    # The IMF CDN rejects some custom User-Agent strings; the requests default is accepted.
    data = _get(f"https://www.imf.org/external/datamapper/api/v1/{code}").json()["values"][code]
    rows = [(iso3, pd.Timestamp(f"{y}-01-01"), float(v))
            for iso3, ser in data.items() if iso3 in ISO3
            for y, v in ser.items() if v is not None]
    return pd.DataFrame(rows, columns=["country", "date", "value"])


def fetch_worldbank(code: str) -> pd.DataFrame:
    rows, page, pages = [], 1, 1
    while page <= pages:
        url = (f"https://api.worldbank.org/v2/country/{';'.join(ISO3)}/indicator/{code}"
               f"?format=json&date=1980:2035&per_page=2000&page={page}")
        meta, items = _get(url, _UA).json()
        pages = int(meta.get("pages", 1))
        for it in items or []:
            if it["value"] is not None and it["countryiso3code"] in ISO3:
                rows.append((it["countryiso3code"], pd.Timestamp(f"{it['date']}-01-01"), float(it["value"])))
        page += 1
    return pd.DataFrame(rows, columns=["country", "date", "value"])


def _bis_period(p: str) -> pd.Timestamp:
    return pd.Period(p.replace("-Q", "Q"), freq="Q" if "Q" in p else "M").start_time


def fetch_bis(key: str) -> pd.DataFrame:
    flow, tmpl, ccol = BIS_FLOWS[key]
    url = f"https://stats.bis.org/api/v2/data/dataflow/BIS/{flow}/{tmpl.format(c='+'.join(ISO2))}?format=csv"
    d = pd.read_csv(io.StringIO(_get(url, _UA).text))
    out = pd.DataFrame({
        "country": d[ccol].map(ISO2_TO_ISO3),
        "date": d["TIME_PERIOD"].astype(str).map(_bis_period),
        "value": pd.to_numeric(d["OBS_VALUE"], errors="coerce"),
    }).dropna()
    return out


def store(con, key: str, source: str, df: pd.DataFrame) -> None:
    con.execute("DELETE FROM sovereign_obs WHERE indicator = ?", (key,))
    df = df.drop_duplicates(["country", "date"], keep="last")
    con.executemany("INSERT INTO sovereign_obs VALUES (?, ?, ?, ?)",
                    [(key, c, d.strftime("%Y-%m-%d"), float(v)) for c, d, v in df.itertuples(index=False)])
    con.execute("INSERT OR REPLACE INTO sovereign_meta VALUES (?, ?, ?, ?, ?, ?)",
                (key, source, db.utcnow(), len(df), "ok", f"{df['country'].nunique()} countries"))


def refresh_sovereign(path=DB_PATH, verbose: bool = True) -> pd.DataFrame:
    with db.connect(path) as con:
        for ind in INDICATORS:
            if ind.source == "derived":
                continue
            try:
                if ind.source == "imf":
                    df = fetch_imf(ind.code)
                elif ind.source == "wb":
                    df = fetch_worldbank(ind.code)
                else:
                    df = fetch_bis(ind.key)
                store(con, ind.key, ind.source, df)
                if verbose:
                    print(f"  ok      {ind.key:<18} {ind.source:<4} {len(df):>6} obs, {df['country'].nunique():>2} countries")
            except Exception as e:
                con.execute("INSERT OR REPLACE INTO sovereign_meta VALUES (?, ?, ?, NULL, 'failed', ?)",
                            (ind.key, ind.source, db.utcnow(), str(e)[:500]))
                if verbose:
                    print(f"  FAILED  {ind.key:<18} {e}")
            con.commit()

        fred_ids = {c.fx_fred for c in COUNTRIES if c.fx_fred} | {c.yield_10y_fred for c in COUNTRIES if c.yield_10y_fred}
        for sid in sorted(fred_ids):
            try:
                db.upsert_series(con, sid, fetch_series(sid))
                if verbose:
                    print(f"  ok      {sid:<18} fred")
            except Exception as e:
                db.mark_failed(con, sid, str(e))
                if verbose:
                    print(f"  FAILED  {sid:<18} {e}")
            con.commit()

    from .analytics.sovereign import sovereign_dq  # local import avoids a cycle
    dq = sovereign_dq(load_sovereign(path), datetime.now(timezone.utc).year)
    with db.connect(path) as con:
        con.execute("DELETE FROM dq_results WHERE series_id LIKE 'SOV:%'")
        dq.to_sql("dq_results", con, if_exists="append", index=False)
    return dq


def load_sovereign(path=DB_PATH) -> pd.DataFrame:
    with db.connect(path) as con:
        return pd.read_sql_query("SELECT * FROM sovereign_obs", con, parse_dates=["date"])
