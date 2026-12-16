"""Download headlines from the feeds in ``news_config`` into a small archive of their own.

The archive is a separate SQLite file because the app's model caches are keyed on the main
database's modification time: an hourly news refresh must not force every model to refit.
Feeds only carry recent items, so history builds up from repeated refreshes.
"""
from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime

import pandas as pd
import requests

from . import db
from .config import DATA_DIR
from .news_config import FEED_BY_KEY, FEEDS, Feed

NEWS_DB_PATH = DATA_DIR / "news.sqlite"
TIMEOUT = 25
MAX_SUMMARY = 400
_UA = {"User-Agent": "credit-intelligence-terminal/0.1 (research side project)"}
_DATE_TAGS = ("pubDate", "date", "published", "updated")     # in order of preference


def clean_text(s: str | None) -> str:
    """Strip markup from a feed field (some feeds escape their HTML twice)."""
    s = html.unescape(s or "")
    s = html.unescape(re.sub(r"<[^>]+>", " ", s))
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"^\d{4}-\d{2}-\d{2} - ", "", s)    # the SNB prefixes titles with the date


def parse_date(text: str, tz: str) -> tuple[pd.Timestamp, bool]:
    """Returns (UTC timestamp, date_only). A bare date or exact midnight is a calendar date,
    not an instant, so it must never be shifted between timezones."""
    text = text.strip()
    try:
        ts = pd.Timestamp(parsedate_to_datetime(text))
    except (TypeError, ValueError, IndexError):
        ts = pd.Timestamp(text)
    if pd.isna(ts):
        raise ValueError(f"Unparseable date: {text!r}")
    if ts == ts.normalize():
        return ts.tz_localize(None).tz_localize("UTC"), True
    ts = ts.tz_localize(tz) if ts.tzinfo is None else ts
    return ts.tz_convert("UTC"), False


def _local(tag) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def parse_xml(content: bytes, feed: Feed) -> list[tuple]:
    """Parse RSS 2.0, RSS 1.0 (RDF) or Atom. Items without a title, web link or date are skipped."""
    if b"<!ENTITY" in content:      # no legitimate feed declares entities; blocks expansion attacks
        raise ValueError("Feed declares XML entities")
    rows = []
    for item in ET.fromstring(content.strip()).iter():
        if _local(item.tag) not in ("item", "entry"):
            continue
        fields: dict[str, str] = {}
        for child in item:
            name = _local(child.tag)
            value = "".join(child.itertext()).strip()
            if name == "link" and not value and child.get("rel", "alternate") == "alternate":
                value = child.get("href", "")
            if value:
                fields.setdefault(name, value)
        raw_body = fields.get("description") or fields.get("summary") or ""
        date = next((fields[t] for t in _DATE_TAGS if t in fields), None)
        if date is None:            # ESMA puts the date inside the description markup
            m = re.search(r'datetime="([^"]+)"', raw_body)
            date = m.group(1) if m else None
        title, url = clean_text(fields.get("title")), fields.get("link", "").strip()
        if not (title and date and re.match(r"https?://", url)):
            continue
        try:
            ts, date_only = parse_date(date, feed.tz)
        except ValueError:
            continue
        summary = clean_text(raw_body)
        rows.append((url, feed.key, title, "" if summary == title else summary[:MAX_SUMMARY], ts, date_only))
    return rows


def parse_hkma(data: dict, feed: Feed) -> list[tuple]:
    return [(r["link"], feed.key, clean_text(r["title"]), "", *parse_date(r["date"], feed.tz))
            for r in data["result"]["records"] if re.match(r"https?://", r["link"])]


def fetch_feed(feed: Feed) -> list[tuple]:
    r = requests.get(feed.url, headers=_UA if feed.custom_ua else None, timeout=TIMEOUT)
    r.raise_for_status()
    rows = parse_hkma(r.json(), feed) if feed.fmt == "hkma" else parse_xml(r.content, feed)
    if not rows:
        raise ValueError("Feed returned no usable items")
    return rows


def refresh_news(path=None, verbose: bool = False) -> pd.DataFrame:
    """Fetch every feed in parallel, archive new items and record each feed's status."""
    def attempt(feed: Feed):
        try:
            return feed, fetch_feed(feed), ""
        except Exception as e:      # one broken feed must not stop the others
            return feed, [], f"{type(e).__name__}: {e}"[:300]

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(attempt, FEEDS))
    now = db.utcnow()
    with db.connect(path or NEWS_DB_PATH) as con:
        for feed, rows, error in results:
            con.executemany("INSERT OR REPLACE INTO news_items VALUES (?, ?, ?, ?, ?, ?)",
                            [(u, k, t, s, ts.strftime("%Y-%m-%d %H:%M:%S"), int(d)) for u, k, t, s, ts, d in rows])
            con.execute("INSERT OR REPLACE INTO news_feeds VALUES (?, ?, ?, ?, ?)",
                        (feed.key, now, "failed" if error else "ok", len(rows), error))
            if verbose:
                print(f"  {'FAILED' if error else 'ok':<7} {feed.key:<12} {error or f'{len(rows)} items'}")
    return feed_status(path)


def feed_status(path=None) -> pd.DataFrame:
    """Result of the last refresh, limited to feeds still in the catalogue."""
    d = db.read_table("news_feeds", path or NEWS_DB_PATH)
    return d[d["feed"].isin(FEED_BY_KEY)].reset_index(drop=True)


def minutes_since_refresh(path=None) -> float:
    """Minutes since the last *attempt*, so an offline machine does not retry on every rerun."""
    d = feed_status(path)
    if d.empty:
        return float("inf")
    last = pd.Timestamp(d["last_attempt"].max(), tz="UTC")
    return (pd.Timestamp.now(tz="UTC") - last).total_seconds() / 60


def load_news(path=None) -> pd.DataFrame:
    d = db.read_table("news_items", path or NEWS_DB_PATH)
    d = d[d["feed"].isin(FEED_BY_KEY)].reset_index(drop=True)
    d["published"] = pd.to_datetime(d["published"], utc=True)
    d["date_only"] = d["date_only"].astype(bool)
    d["outlet"] = d["feed"].map(lambda k: FEED_BY_KEY[k].outlet)
    d["category"] = d["feed"].map(lambda k: FEED_BY_KEY[k].category)
    return d
