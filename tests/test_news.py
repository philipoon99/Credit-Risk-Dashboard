from datetime import date

import pandas as pd
import pytest

from cit import news_ingest as ni
from cit.analytics import news
from cit.news_config import FEED_BY_KEY, Feed

FEED = Feed("fed", "Federal Reserve", "Central bank", "https://example.org", "Asia/Kolkata")


def _rss(item: str) -> bytes:
    return f"<rss><channel><item>{item}</item></channel></rss>".encode()


def _items(rows):
    d = pd.DataFrame(rows, columns=["feed", "title", "published", "date_only"])
    d["published"] = pd.to_datetime(d["published"], utc=True)
    return d.assign(url=[f"https://x.org/{i}" for i in range(len(d))], summary="",
                    outlet=d["feed"].map(lambda k: FEED_BY_KEY[k].outlet),
                    category=d["feed"].map(lambda k: FEED_BY_KEY[k].category))


def test_parse_rss_and_atom():
    rows = ni.parse_xml(_rss("<title>A &amp;amp; B</title><link>https://x.org/1</link><description>&lt;p&gt;Hi&lt;/p&gt;</description>"
                             "<pubDate>Tue, 15 Dec 2026 20:00:00 -0500</pubDate>"), FEED)
    assert rows == [("https://x.org/1", "fed", "A & B", "Hi", pd.Timestamp("2026-12-16 01:00", tz="UTC"), False)]
    atom = (b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>T</title><link href="https://x.org/2"/>'
            b"<updated>2026-12-15T17:00:00Z</updated></entry></feed>")
    assert ni.parse_xml(atom, FEED)[0][0] == "https://x.org/2"


def test_unsafe_links_and_entities_rejected():
    assert ni.parse_xml(_rss("<title>T</title><link>javascript:alert(1)</link><pubDate>2026-12-15</pubDate>"), FEED) == []
    with pytest.raises(ValueError):
        ni.parse_xml(b'<!DOCTYPE x [<!ENTITY a "b">]><rss/>', FEED)


def test_dates_naive_use_feed_timezone_and_date_only_never_shifts():
    ts, date_only = ni.parse_date("Wed, 16 Dec 2026 09:00:00", "Asia/Kolkata")
    assert ts == pd.Timestamp("2026-12-16 03:30", tz="UTC") and not date_only
    ts, date_only = ni.parse_date("2026-12-15T00:00:00Z", "UTC")
    assert date_only
    day = news.local_day(pd.Series([ts]), pd.Series([date_only]), "America/New_York")
    assert day.iloc[0] == date(2026, 12, 15)


def test_decision_outranks_commentary_and_noise_is_dropped():
    decision, _ = news.base_score("Bank of Canada raises the policy rate by 25 basis points", "", "Central bank")
    comment, _ = news.base_score("What interest rates mean for savers", "", "Newsroom")
    assert news.impact(decision) == "High" and decision > comment > 0
    assert news.base_score("ECB selects design for new euro banknotes", "interest rates", "Central bank")[0] == 0
    assert news.base_score("Masa Son's AI stress test", "", "Newsroom")[0] == 0


def test_rank_filters_to_day_and_merges_outlets():
    d = _items([
        ("cnbc_econ", "Fed raises interest rates by 25 basis points", "2026-12-15 19:00", False),
        ("bbc", "Fed raises interest rates by 25 basis points again", "2026-12-15 19:05", False),
        ("cnbc_fin", "Fed raises interest rates 25 basis points", "2026-12-15 19:10", False),
        ("bbc", "Retailer files for bankruptcy", "2026-12-14 10:00", False),
    ])
    r = news.rank_news(d, date(2026, 12, 15))
    assert len(r) == 1 and len(r["also"].iloc[0]) == 1      # two CNBC feeds count as one outlet
    assert len(news.rank_news(d, date(2026, 12, 15), days=3)) == 2
    assert news.rank_news(d, date(2026, 12, 1)).empty


def test_one_broken_feed_does_not_stop_the_rest(tmp_path, monkeypatch):
    ok = [("https://x.org/1", "fed", "T", "", pd.Timestamp("2026-12-15 10:00", tz="UTC"), False)]

    def fake(feed):
        if feed.key == "fed":
            return ok
        raise RuntimeError("down")

    monkeypatch.setattr(ni, "fetch_feed", fake)
    db = tmp_path / "n.sqlite"
    assert ni.minutes_since_refresh(db) == float("inf")
    status = ni.refresh_news(db)
    assert (status["status"] == "ok").sum() == 1
    assert len(ni.load_news(db)) == 1 and ni.minutes_since_refresh(db) < 5
