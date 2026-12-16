"""Daily credit news page: yesterday's decisions and events most relevant to credit risk."""
from __future__ import annotations

import html
import re
from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

from cit import news_ingest
from cit.analytics import news
from cit.news_config import CATEGORIES, FEED_BY_KEY, FEEDS, IMPACT_BANDS, TOPIC_BY_NAME, TOPICS

REFRESH_AFTER_MIN = 60
TOP_N = 10
IMPACT_ICON = {"High": "🔴", "Medium": "🟠", "Low": "⚪"}


def _md(text: str) -> str:
    """Show feed text literally: headlines contain $, [ ] and * that Markdown would interpret."""
    return re.sub(r"([\\`*_{}\[\]()#+!|$~:<>])", r"\\\1", text)


def _link(text: str, url: str) -> str:
    return f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{_md(text)}</a>'


def _when(row, tz) -> str:
    return f"{row.day:%d %b}" if row.date_only else f"{row.published.tz_convert(tz):%d %b %H:%M}"


def _card(row, tz) -> None:
    with st.container(border=True):
        st.markdown(f"**{_link(row.title, row.url)}**", unsafe_allow_html=True)
        st.caption(f"{IMPACT_ICON[row.impact]} {row.impact} relevance ({row.score:.1f}) · {row.outlet} "
                   f"({row.category}) · {_when(row, tz)} · {', '.join(row.topics)}")
        if row.summary:
            st.markdown(_md(row.summary))
        st.markdown(f"**Why it matters for credit:** {TOPIC_BY_NAME[row.topics[0]].why}")
        if row.also:
            st.markdown("Also reported by " + ", ".join(_link(o, u) for o, u in row.also), unsafe_allow_html=True)


def render() -> None:
    tz = datetime.now().astimezone().tzinfo
    st.title("Daily credit news")
    st.markdown("Decisions and events most likely to bear on credit risk, from central banks, regulators, "
                "governments and established newsrooms.")

    forced = st.button("Refresh news now")
    if forced or news_ingest.minutes_since_refresh() > REFRESH_AFTER_MIN:
        with st.spinner("Reading news feeds ..."):
            news_ingest.refresh_news()

    items, status = news_ingest.load_news(), news_ingest.feed_status()
    failed = status[status["status"] == "failed"]
    if items.empty:
        st.warning("No news could be downloaded. Check the internet connection, then press 'Refresh news now'.")
        return
    if len(failed):
        st.warning("These feeds failed at the last refresh, so their news may be missing: "
                   + ", ".join(sorted({FEED_BY_KEY[k].outlet for k in failed["feed"]})) + ".")

    today = datetime.now(tz).date()
    yesterday = today - timedelta(days=1)
    c = st.columns([1, 1, 2, 2])
    day = c[0].date_input("Day", yesterday, max_value=today)
    days = c[1].selectbox("Include", [1, 3, 7], format_func=lambda n: "That day only" if n == 1 else f"{n} days to date")
    cats = c[2].multiselect("Source type", CATEGORIES, placeholder="All")
    topics = c[3].multiselect("Topic", [t.name for t in TOPICS], placeholder="All")

    d = news.rank_news(items, day, days, tz)
    if cats:
        d = d[d["category"].isin(cats)]
    if topics:
        d = d[d["topics"].map(lambda ts: bool(set(ts) & set(topics)))]

    k = st.columns(3)
    k[0].metric("High relevance", int((d["impact"] == "High").sum()))
    k[1].metric("Medium relevance", int((d["impact"] == "Medium").sum()))
    k[2].metric("From official sources", int(d["category"].isin(news.OFFICIAL).sum()))

    main = d[d["impact"] != "Low"]
    if main.empty:
        st.info("No high- or medium-relevance stories match. Weekends and holidays are often quiet: "
                "try including 3 or 7 days. Feeds only carry recent items, so older days may be incomplete.")
    for row in main.head(TOP_N).itertuples():
        _card(row, tz)

    rest = pd.concat([main.iloc[TOP_N:], d[d["impact"] == "Low"]])
    if len(rest):
        with st.expander(f"Other matching stories ({len(rest)})"):
            table = rest.assign(when=[_when(r, tz) for r in rest.itertuples()], topics=rest["topics"].map(", ".join))
            st.dataframe(table[["impact", "score", "title", "outlet", "when", "topics", "url"]], hide_index=True,
                         use_container_width=True, column_config={"url": st.column_config.LinkColumn("link", display_text="Open")})

    with st.expander("How stories are ranked"):
        st.markdown(
            "Rule-based keyword scoring, **not a prediction** of market or default outcomes, and it can misread a headline. "
            "Score = weight of the strongest topic (half if only the summary matches) + up to 1 for further topics "
            "+ 1 for an official source + 1 if the headline reports a decision or event + up to 2 for coverage by other outlets. "
            + ", ".join(f"{label} ≥ {cut:g}" for cut, label in IMPACT_BANDS[:-1]) + ".")
        st.dataframe(pd.DataFrame([{"topic": t.name, "weight": t.weight, "credit channel": t.why} for t in TOPICS]),
                     hide_index=True, use_container_width=True)
    with st.expander(f"Sources ({len(status) - len(failed)} of {len(FEEDS)} feeds working)"):
        st.dataframe(status.assign(outlet=status["feed"].map(lambda f: FEED_BY_KEY[f].outlet),
                                   category=status["feed"].map(lambda f: FEED_BY_KEY[f].category))
                     [["outlet", "category", "status", "n_items", "last_attempt", "message"]],
                     hide_index=True, use_container_width=True)
        st.caption("Not covered directly, because they offer no working public feed: MAS, US Treasury, IMF and UK FCA. "
                   "Their news appears only when a newsroom above reports it.")
    st.caption(f"Days and times are in this computer's timezone ({datetime.now(tz):UTC%z}). Headlines and summaries belong to "
               "their publishers; some links need a subscription.")
