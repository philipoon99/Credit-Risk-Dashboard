import numpy as np
import pandas as pd
import pytest

from cit.analytics import cycle, migration as mig, stress
from cit.ingest import parse_fred_csv
from cit.validate import check_series


def test_ttc_matrix_is_valid():
    mig.validate_matrix(mig.ILLUSTRATIVE_TTC)
    # default probability increases monotonically down the rating scale
    d = mig.ILLUSTRATIVE_TTC["D"].iloc[:-1]
    assert d.is_monotonic_increasing


@pytest.mark.parametrize("z", [-3.0, -1.0, 0.0, 1.5])
def test_conditional_matrix_rows_sum_to_one(z):
    m = mig.conditional_matrix(mig.ILLUSTRATIVE_TTC, z, 0.1)
    mig.validate_matrix(m)
    assert m.loc["D", "D"] == 1.0


def test_stress_raises_default_and_downgrades():
    ttc = mig.ILLUSTRATIVE_TTC
    bad, good = mig.conditional_matrix(ttc, -2, 0.1), mig.conditional_matrix(ttc, 2, 0.1)
    assert (bad["D"].iloc[:-1] >= ttc["D"].iloc[:-1]).all()
    assert (good["D"].iloc[:-1] <= ttc["D"].iloc[:-1]).all()
    assert mig.ig_to_hy_rate(bad) > mig.ig_to_hy_rate(ttc) > mig.ig_to_hy_rate(good)


def test_z_zero_roughly_recovers_ttc():
    # E[conditional | Z] over Z equals TTC; at Z=0 the matrix should be close to TTC on the diagonal
    m = mig.conditional_matrix(mig.ILLUSTRATIVE_TTC, 0.0, 0.1)
    assert np.allclose(np.diag(m), np.diag(mig.ILLUSTRATIVE_TTC), atol=0.03)


def test_vasicek_inversion_round_trip():
    for pd_lr in [0.005, 0.02]:
        for z in [-2.0, 0.0, 1.0]:
            pd_t = mig.vasicek_pd(pd_lr, z, 0.12)
            assert mig.implied_z(pd_t, pd_lr, 0.12) == pytest.approx(z, abs=1e-6)


def test_cumulative_default_non_decreasing():
    cum = mig.cumulative_default(mig.ILLUSTRATIVE_TTC, 10)
    assert (cum.diff().dropna() >= -1e-12).all().all()


def test_regime_quadrants():
    lvl = pd.Series([-1.0, -1.0, 1.0, 1.0])
    chg = pd.Series([-0.1, 0.1, 0.1, -0.1])
    assert list(cycle.classify_regime(lvl, chg)) == ["Expansion", "Late cycle", "Downturn", "Repair"]


def test_expanding_z_has_no_look_ahead():
    s = pd.Series(np.arange(100, dtype=float))
    z1 = cycle.expanding_z(s, 10)
    s2 = s.copy()
    s2.iloc[80:] = 1e6  # changing the future must not change the past
    z2 = cycle.expanding_z(s2, 10)
    pd.testing.assert_series_equal(z1.iloc[:80], z2.iloc[:80])


def _portfolio():
    return pd.DataFrame({
        "obligor_id": ["a", "b", "c", "d"], "sector": ["X"] * 4,
        "rating": ["BBB", "BB", "CCC/C", "D"], "origination_rating": ["BBB", "BBB", "B", "B"],
        "seniority": ["Secured"] * 4, "lgd": [0.4] * 4, "ead": [100.0] * 4, "maturity_years": [3, 3, 3, 3],
    })


def test_staging_and_ecl():
    p = stress.portfolio_ecl(_portfolio(), mig.ILLUSTRATIVE_TTC, z=0.0, rho=0.1)
    assert list(p["stage"]) == [1, 1, 2, 3]
    assert p.loc[3, "ecl"] == pytest.approx(40.0)
    assert (p["pd_lifetime"] >= p["pd_12m"] - 1e-12).all()
    worse = stress.portfolio_ecl(_portfolio(), mig.ILLUSTRATIVE_TTC, z=-2.0, rho=0.1, lgd_addon=0.1)
    assert worse["ecl"].sum() > p["ecl"].sum()


def test_parse_fred_csv_handles_missing_dot():
    s = parse_fred_csv("observation_date,DGS10\n2024-01-01,.\n2024-01-02,4.01\n", "DGS10")
    assert np.isnan(s.iloc[0]) and s.iloc[1] == 4.01


def test_dq_flags_stale_gap_and_jump():
    idx = pd.date_range("2020-01-01", periods=60, freq="MS")
    s = pd.Series(np.linspace(4, 5, 60), index=idx)
    s.iloc[-1] = 25.0                      # sudden jump
    s = s.drop(idx[30])                    # gap
    res = {r["check_name"]: r["status"] for r in check_series("UNRATE", s, pd.Timestamp("2026-12-01"))}
    assert res["staleness"] == "WARN" and res["gaps"] == "WARN" and res["jump"] == "WARN"
    assert res["range"] == "PASS"
