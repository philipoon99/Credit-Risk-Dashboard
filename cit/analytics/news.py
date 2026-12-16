"""Rank headlines by how directly they bear on credit risk.

Deliberately rule-based and auditable, not a forecast:
  score = weight of the strongest matching topic (halved if matched only in the summary)
        + 0.5 per further topic (max 1) + 1 if an official source
        + 1 if the title reports a decision or event + 1 per extra outlet on the same story (max 2)
Topics, weights and patterns live in ``news_config``.
"""
from __future__ import annotations

import re
from datetime import date, timedelta, tzinfo

import pandas as pd

from ..news_config import ACTION, CORROBORATION_CAP, IMPACT_BANDS, NOISE, OFFICIAL, TOPICS

_TOPIC_RE = [(t, re.compile(t.pattern, re.I)) for t in TOPICS]
_ACTION_RE = re.compile(ACTION, re.I)
_NOISE_RE = re.compile(NOISE, re.I)
_STOP = set("a an and are as at by for from has have in into is it its new of on or over says say that the this to up "
            "was will with after amid than more us uk".split())
SAME_STORY = 0.5        # Jaccard similarity of title words


def match_topics(title: str, summary: str = "") -> list[tuple[str, float]]:
    """(topic, weight) pairs, strongest first. A summary-only match counts half."""
    out = []
    for t, rx in _TOPIC_RE:
        if rx.search(title):
            out.append((t.name, t.weight))
        elif rx.search(summary):
            out.append((t.name, t.weight / 2))
    return sorted(out, key=lambda x: -x[1])


def base_score(title: str, summary: str, category: str) -> tuple[float, list[str]]:
    topics = match_topics(title, summary)
    if not topics or _NOISE_RE.search(title):
        return 0.0, []
    score = (topics[0][1] + min(0.5 * (len(topics) - 1), 1.0)
             + (category in OFFICIAL) + bool(_ACTION_RE.search(title)))
    return float(score), [n for n, _ in topics]


def impact(score: float) -> str:
    return next(label for cut, label in IMPACT_BANDS if score >= cut)


def local_day(published: pd.Series, date_only: pd.Series, tz: tzinfo | str) -> pd.Series:
    """Calendar day of each item for a reader in ``tz``; date-only items keep their own date."""
    return published.dt.tz_convert(tz).dt.date.where(~date_only, published.dt.date)


def _tokens(title: str) -> frozenset:
    return frozenset(w for w in re.findall(r"[a-z0-9]+", title.lower()) if w not in _STOP)


def group_stories(d: pd.DataFrame) -> pd.Series:
    """Story id per row: each title joins the first story whose lead title is similar enough."""
    leads: list[frozenset] = []
    ids = []
    for title in d["title"]:
        tok = _tokens(title)
        hit = next((i for i, l in enumerate(leads) if tok and len(tok & l) / len(tok | l) >= SAME_STORY), None)
        if hit is None:
            leads.append(tok)
            hit = len(leads) - 1
        ids.append(hit)
    return pd.Series(ids, index=d.index, dtype=int)


def rank_news(items: pd.DataFrame, last_day: date, days: int = 1, tz: tzinfo | str = "UTC") -> pd.DataFrame:
    """Relevant stories from the ``days`` calendar days ending ``last_day``, most important first."""
    cols = ["title", "url", "summary", "outlet", "category", "published", "date_only", "day",
            "topics", "score", "impact", "also"]
    if items.empty:
        return pd.DataFrame(columns=cols)
    d = items.assign(day=local_day(items["published"], items["date_only"], tz))
    d = d[(d["day"] <= last_day) & (d["day"] > last_day - timedelta(days=days))].copy()
    scored = [base_score(*r) for r in zip(d["title"], d["summary"], d["category"])]
    d["score"], d["topics"] = [s for s, _ in scored], [t for _, t in scored]
    d = d[d["score"] > 0].sort_values(["score", "published"], ascending=False)
    if d.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for _, g in d.groupby(group_stories(d), sort=False):
        lead = g.iloc[0].copy()     # strongest version; official sources win through their bonus
        others = g.iloc[1:].drop_duplicates("outlet")
        others = others[others["outlet"] != lead["outlet"]]
        lead["also"] = list(zip(others["outlet"], others["url"]))
        lead["score"] += min(float(len(others)), CORROBORATION_CAP)
        lead["impact"] = impact(lead["score"])
        rows.append(lead)
    return pd.DataFrame(rows)[cols].sort_values(["score", "published"], ascending=False).reset_index(drop=True)
