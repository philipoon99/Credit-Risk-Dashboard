import numpy as np
import pandas as pd
import pytest

from cit.analytics import sovereign as sv
from cit.sovereign_config import COUNTRIES, PILLARS


def test_indicator_score_both_directions_and_clipping():
    # higher = worse (debt): 30 -> 0, 120 -> 100
    assert sv.indicator_score(30, 30, 120) == 0
    assert sv.indicator_score(75, 30, 120) == pytest.approx(50)
    assert sv.indicator_score(500, 30, 120) == 100
    # lower = worse (reserves): 12 -> 0, 3 -> 100
    assert sv.indicator_score(12, 12, 3) == 0
    assert sv.indicator_score(3, 12, 3) == 100
    assert sv.indicator_score(30, 12, 3) == 0


def test_stabilising_primary_balance_holds_debt_constant():
    d, r, g = 90.0, 5.0, 3.0
    pb = sv.stabilising_primary_balance(d, r, g)
    path = sv.debt_path(d, r, g, pb, 20)
    assert np.allclose(path.values, d)
    assert sv.debt_path(d, r, g, pb + 1, 5).iloc[-1] < d   # tighter than needed -> debt falls


def _panel(with_financial_for_x: bool):
    """Two-country toy panel: X has great fiscal numbers, Y average; Y alone has financial data."""
    rows = []
    for iso, debt, fin in [("SGP", 30, None), ("MYS", 75, 10)]:
        rows.append({"country": iso, "year": 2024, "gov_debt": debt, "fiscal_balance": 0.0,
                     "current_account": 0.0, "reserves_months": 6.0, "gdp_growth": 3.0,
                     "inflation_gap": 1.0, "credit_gap": fin})
    if with_financial_for_x:
        rows[0]["credit_gap"] = 10
    return pd.DataFrame(rows).set_index(["country", "year"]).astype(float)


def test_missing_pillar_median_vs_ignore():
    p = _panel(False)
    med = sv.scorecard(p, 2024, missing="median")
    ign = sv.scorecard(p, 2024, missing="ignore")
    assert "Financial" in med["summary"].loc["SGP", "imputed pillars"]
    # ignoring the missing pillar flatters SGP relative to filling it with the peer median
    assert ign["summary"].loc["SGP", "composite"] < med["summary"].loc["SGP", "composite"]


def test_contributions_sum_to_composite():
    card = sv.scorecard(_panel(True), 2024)
    contrib = sv.contributions(card)
    comp = card["summary"]["composite"].dropna()
    assert np.allclose(contrib.loc[comp.index].sum(axis=1), comp)


def test_staleness_fallback_uses_latest_prior_year():
    p = pd.DataFrame({"country": ["SGP", "SGP"], "year": [2021, 2022], "gov_debt": [100.0, 110.0]}
                     ).set_index(["country", "year"])
    v = sv.value_asof(p, "gov_debt", 2024, max_staleness=3)
    assert v.loc["SGP", "value"] == 110.0 and v.loc["SGP", "year_used"] == 2022
    assert sv.value_asof(p, "gov_debt", 2026, max_staleness=3).empty


def test_fx_index_direction():
    idx = pd.date_range("2024-01-01", periods=3, freq="MS")
    fx = pd.DataFrame({"SGP": [1.30, 1.20, 1.40]}, index=idx)   # SGD per USD
    out = sv.fx_index(fx, "2024-01-01")
    assert out["SGP"].iloc[0] == pytest.approx(100)
    assert out["SGP"].iloc[1] > 100 > out["SGP"].iloc[2]         # fewer SGD per USD = stronger SGD


def test_band_labels():
    assert sv.band(10) == "Very low" and sv.band(40) == "Moderate" and sv.band(90) == "High"
    assert sv.band(np.nan) == "n/a"
