"""Render every page of the Streamlit app headlessly (needs the downloaded database)."""
import os

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from cit import config, news_ingest
from cit.analytics import panel
from cit.config import DB_PATH

PAGES = ["Overview", "Daily credit news", "Rates & yield curve", "Credit spreads", "Macro & credit conditions",
         "Credit cycle", "Early warning", "Credit migration", "Stress testing", "Sovereign risk (Asia)",
         "Data quality"]


@pytest.fixture(autouse=True)
def offline_news(tmp_path, monkeypatch):
    """Give the news page one stored story and no network access."""
    monkeypatch.setattr(news_ingest, "NEWS_DB_PATH", tmp_path / "news.sqlite")
    story = ("https://example.org/1", "fed", "Fed raises interest rates by 25 basis points [$5bn]", "",
             pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1), True)

    def fake_fetch(feed):
        if feed.key != "fed":
            raise RuntimeError("offline")
        return [story]

    monkeypatch.setattr(news_ingest, "fetch_feed", fake_fetch)


@pytest.mark.skipif(not DB_PATH.exists(), reason="run scripts/refresh_data.py first")
@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file("app/streamlit_app.py", default_timeout=300)
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception


@pytest.mark.skipif(not DB_PATH.exists(), reason="run scripts/refresh_data.py first")
@pytest.mark.parametrize("page, slug", [("Credit spreads", "spreads"), ("Credit cycle", "cycle"),
                                        ("Credit migration", "migration"), ("Stress testing", "stress")])
def test_page_survives_rerun_and_deep_link(page, slug):
    at = AppTest.from_file("app/streamlit_app.py", default_timeout=300)
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    at.run()  # any widget interaction reruns the script; the page must not change
    assert at.sidebar.radio[0].value == page

    linked = AppTest.from_file("app/streamlit_app.py", default_timeout=300)
    linked.query_params["page"] = slug
    linked.run()
    assert not linked.exception, linked.exception
    assert linked.sidebar.radio[0].value == page


@pytest.mark.skipif(not DB_PATH.exists(), reason="run scripts/refresh_data.py first")
def test_consecutive_page_switches_are_not_dropped():
    at = AppTest.from_file("app/streamlit_app.py", default_timeout=300)
    at.run()
    for page, title in [("Credit spreads", "Corporate credit spreads"), ("Credit cycle", "Credit cycle indicator"),
                        ("Data quality", "Data quality & pipeline status")]:
        at.sidebar.radio[0].set_value(page).run()   # no extra run in between: that would hide a dropped click
        assert at.title[0].value == title


@pytest.mark.skipif(not DB_PATH.exists(), reason="run scripts/refresh_data.py first")
def test_database_refresh_invalidates_cached_data(tmp_path, monkeypatch):
    stamp = tmp_path / "db"     # stands in for the database file's mtime; data still comes from the real one
    stamp.touch()
    monkeypatch.setattr(config, "DB_PATH", stamp)
    calls, build = [], panel.build_monthly_panel
    monkeypatch.setattr(panel, "build_monthly_panel", lambda *a, **k: calls.append(1) or build(*a, **k))
    at = AppTest.from_file("app/streamlit_app.py", default_timeout=300)
    at.run()
    n = len(calls)
    at.run()
    assert len(calls) == n      # unchanged file: served from cache
    os.utime(stamp, (1, 1))
    at.run()
    assert not at.exception, at.exception
    assert len(calls) > n
