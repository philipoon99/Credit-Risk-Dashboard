"""Sovereign risk (Singapore & Asia) page for the Streamlit app."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cit import db, viz
from cit.analytics import sovereign as sv
from cit.sovereign_config import (ANALYST_NOTES, COUNTRIES, COUNTRY_BY_ISO3, DEFAULT_WEIGHTS, INDICATOR_BY_KEY,
                                  NAME, PILLARS)
from cit.sovereign_ingest import load_sovereign

CURRENT_YEAR = date.today().year
ISO = [c.iso3 for c in COUNTRIES]


@st.cache_data(show_spinner="Building sovereign panel ...")
def load_panel(_v: float):
    obs = load_sovereign()
    fred = db.load_series()
    return obs, fred, sv.annual_panel(obs, fred)


@st.cache_data(show_spinner="Scoring history ...")
def history(_v: float, weights: tuple, missing: str, first: int, last: int):
    _, _, panel = load_panel(_v)
    return sv.score_history(panel, list(range(first, last + 1)), dict(weights), missing=missing)


def _label(iso3: str) -> str:
    return f"{NAME[iso3]} ({iso3})"


def render(V: float, show_data) -> None:
    st.title("Sovereign risk: Singapore & Asia")
    obs, fred, panel = load_panel(V)
    if obs.empty:
        st.warning("No sovereign data yet. Run `python scripts/refresh_data.py`.")
        return

    st.markdown(
        "A transparent sovereign **scorecard** across four pillars (fiscal, external, macro, private-sector "
        "leverage) for 12 Asia-Pacific economies, with the US as a benchmark. Data: IMF World Economic "
        "Outlook, World Bank, BIS and FRED. Scores run from 0 (low risk) to 100 (high risk).")

    with st.expander("Scorecard settings", expanded=False):
        c = st.columns(5)
        weights = {p: c[i].slider(f"{p} weight", 0, 100, int(DEFAULT_WEIGHTS[p] * 100), 5, key=f"w_{p}") for i, p in enumerate(PILLARS)}
        missing = c[4].radio("Pillar with no data", ["median", "ignore"],
                             format_func=lambda m: "Use peer median" if m == "median" else "Ignore and re-weight",
                             help="Ignoring flatters countries with poor coverage (e.g. no BIS data for Vietnam).")
        total = sum(weights.values()) or 1
        weights = {k: v / total for k, v in weights.items()}

    year = st.slider("Scorecard year", 2000, CURRENT_YEAR, CURRENT_YEAR - 1,
                     help="IMF values for the current year and beyond are estimates/projections.")
    if sv.is_projection(year, CURRENT_YEAR):
        st.info(f"{year} uses IMF **estimates/projections** for fiscal, current-account, growth and inflation data.")

    card = sv.scorecard(panel, year, weights, missing=missing)
    summ = card["summary"]

    tabs = st.tabs(["Scorecard", "Country profile", "Fiscal & debt dynamics", "External & FX", "Credit & leverage"])

    # ---------------------------------------------------------------- Scorecard
    with tabs[0]:
        contrib = sv.contributions(card, weights).loc[summ.index[::-1]]
        contrib.index = [_label(i) for i in contrib.index]
        fig = viz.stacked_bars(contrib, f"Composite sovereign risk score, {year} (stacked by pillar contribution)",
                               "score (0 = low risk, 100 = high risk)", height=520)
        st.plotly_chart(fig, use_container_width=True, theme=None)

        tab = summ.copy()
        tab.index = [_label(i) for i in tab.index]
        tab = tab.join(card["pillars"].rename(index=_label))
        st.dataframe(tab.style.format({"composite": "{:.1f}", "coverage": "{:.0%}", "rank": "{:.0f}",
                                       **{p: "{:.0f}" for p in PILLARS}}),
                     use_container_width=True)
        st.caption("**Band** is a model-implied risk band from the composite score, **not a credit rating**. "
                   "Rank 1 = lowest risk. *Imputed pillars* had no data and were set to the peer median.")

        scores = card["scores"].rename(index=_label)
        scores.columns = [INDICATOR_BY_KEY[k].name for k in scores.columns]
        fig = viz.matrix_heatmap(scores.loc[[_label(i) for i in summ.index]], "Indicator scores (0–100)",
                                 height=560, fmt=".0f", zmax=100)
        fig.update_traces(hovertemplate="%{y}<br>%{x}: %{z:.0f}<extra></extra>")
        fig.update_xaxes(tickangle=-35, side="bottom")
        st.plotly_chart(fig, use_container_width=True, theme=None)

        vals = card["values"].copy()
        used = card["year_used"]
        disp = vals.round(1).astype(object)
        for col in vals.columns:
            for iso in vals.index:
                if pd.isna(vals.loc[iso, col]):
                    disp.loc[iso, col] = "–"
                elif used.loc[iso, col] < year:
                    disp.loc[iso, col] = f"{vals.loc[iso, col]:.1f} ({int(used.loc[iso, col])})"
        disp.index = [_label(i) for i in disp.index]
        disp.columns = [f"{INDICATOR_BY_KEY[k].name} ({INDICATOR_BY_KEY[k].units})" for k in disp.columns]
        with st.expander("Indicator values (stale values show the year used)"):
            st.dataframe(disp, use_container_width=True)
        with st.expander("Scoring anchors and method"):
            st.dataframe(sv.indicator_meta(), use_container_width=True)
            st.markdown(
                "Each indicator maps linearly from its low-risk anchor (0) to its high-risk anchor (100), "
                "clipped. Pillar = mean of available indicators; composite = weighted mean of pillars. Missing "
                "values fall back to the latest of the previous 3 years. Anchors are judgement calls, informed "
                "by rules of thumb such as Basel's 10pp credit-gap threshold and the ~3 months-of-imports reserve floor.")

        hist = history(V, tuple(weights.items()), missing, 1996, min(CURRENT_YEAR - 1, 2030))
        h = hist.T.loc[summ.index]
        h.index = [_label(i) for i in h.index]
        fig = viz.matrix_heatmap(h, "Composite score history (1996 onward)", height=520, fmt=".0f", zmax=80)
        fig.update_traces(texttemplate=None, hovertemplate="%{y}, %{x}: %{z:.0f}<extra></extra>")
        st.plotly_chart(fig, use_container_width=True, theme=None)
        crisis = hist.loc[1998, ["IDN", "THA", "MYS", "KOR"]] if 1998 in hist.index else None
        if crisis is not None:
            st.caption("Sanity check against history: in 1998, at the height of the Asian financial crisis, "
                       "the scorecard reads "
                       + ", ".join(f"{NAME[k]} {v:.0f}" for k, v in crisis.items())
                       + ". The crisis economies score high without the method being tuned to that episode.")
        show_data(hist.round(1), "Score history data")

    # ---------------------------------------------------------------- Country profile
    with tabs[1]:
        iso = st.selectbox("Country", ISO, index=0, format_func=_label)
        r = summ.loc[iso]
        c = st.columns(4)
        c[0].metric(f"Composite score ({year})", f"{r['composite']:.1f}")
        c[1].metric("Model-implied band", r["band"])
        c[2].metric("Rank (1 = lowest risk)", f"{int(r['rank'])} of {len(summ)}")
        c[3].metric("Data coverage", f"{r['coverage']:.0%}")
        if iso in ANALYST_NOTES:
            st.info(ANALYST_NOTES[iso])

        p = card["pillars"].loc[iso]
        med = card["pillars"].median()
        comp = pd.DataFrame({_label(iso): p, "Peer median": med})
        fig = go.Figure()
        fig.add_trace(go.Bar(y=comp.index, x=comp["Peer median"], name="Peer median", orientation="h",
                             marker=dict(color="#c2c2c2", line=dict(width=0)), hovertemplate="%{x:.0f}"))
        fig.add_trace(go.Bar(y=comp.index, x=comp[_label(iso)], name=_label(iso), orientation="h",
                             marker=dict(color=viz.SERIES[0], line=dict(width=0)), hovertemplate="%{x:.0f}"))
        viz.base_layout(fig, "Pillar scores vs peer median", None, 280)
        fig.update_layout(barmode="group", bargap=0.3, hovermode="y unified")
        fig.update_xaxes(range=[0, 100], showgrid=True, gridcolor=viz.GRID)
        st.plotly_chart(fig, use_container_width=True, theme=None)

        def series(key):
            if key not in panel:
                return pd.Series(dtype=float)
            s = panel[key].xs(iso, level="country") if iso in panel.index.get_level_values("country") else pd.Series(dtype=float)
            return s.loc[1990:]

        keys = ["gov_debt", "fiscal_balance", "current_account", "gdp_growth", "inflation",
                "reserves_months", "credit_gap", "fx_depreciation"]
        short = {"gov_debt": "Gov. gross debt (% GDP)", "fiscal_balance": "Fiscal balance (% GDP)",
                 "current_account": "Current account (% GDP)", "gdp_growth": "Real GDP growth (%)",
                 "inflation": "CPI inflation (%)", "reserves_months": "Reserves (months of imports)",
                 "credit_gap": "BIS credit-to-GDP gap (pp)", "fx_depreciation": "FX depreciation vs USD (%, y/y)"}
        panels = {short[k]: series(k) for k in keys}
        fig = viz.small_multiples(panels, cols=4, shared_y=False, projection_from=CURRENT_YEAR,
                                  ref_lines=[(0, "")], row_height=210)
        st.plotly_chart(fig, use_container_width=True, theme=None)
        st.caption("Dashed = IMF estimates/projections. Annual data; credit gap is the BIS annual average.")

        sh = history(V, tuple(weights.items()), missing, 1996, min(CURRENT_YEAR - 1, 2030))
        line = pd.DataFrame({_label(iso): sh[iso], "Peer median": sh.median(axis=1)})
        fig = viz.line_chart(line, "Composite score over time", "score",
                             colors={_label(iso): viz.SERIES[0], "Peer median": "#9c9c9c"}, hover_fmt=".0f")
        st.plotly_chart(fig, use_container_width=True, theme=None)
        show_data(panel.xs(iso, level="country").loc[1990:].round(2), "All indicators for this country")

    # ---------------------------------------------------------------- Fiscal & debt dynamics
    with tabs[2]:
        debt = {_label(i): panel["gov_debt"].xs(i, level="country").loc[2000:]
                for i in ISO if i in panel["gov_debt"].dropna().index.get_level_values("country")}
        fig = viz.small_multiples(debt, cols=5, shared_y=True, projection_from=CURRENT_YEAR,
                                  title="General government gross debt, % of GDP (dashed = IMF projection)",
                                  row_height=190, hover_fmt=".0f")
        st.plotly_chart(fig, use_container_width=True, theme=None)
        st.caption("Shared y-axis so levels compare honestly; Japan and Singapore dominate on gross debt, but see "
                   "the country notes: gross debt alone misstates both.")

        st.markdown("#### Debt dynamics: the r − g simulator")
        st.markdown("Debt/GDP evolves as **d(t+1) = d(t) × (1 + r) / (1 + g) − primary balance**, with r the "
                    "average nominal interest rate on government debt and g nominal GDP growth. When r > g, "
                    "a country needs a primary surplus just to stop debt rising.")
        iso = st.selectbox("Start from", ISO, index=ISO.index("MYS"), format_func=_label, key="sim_country")
        if iso == "SGP":
            st.warning("Singapore's gross debt is not driven by deficits (SGS are issued for market development "
                       "and to invest CPF savings, and their interest is not paid from the budget), so this "
                       "deficit-financing arithmetic does not describe Singapore. Shown for illustration only.")
        d0 = sv.value_asof(panel, "gov_debt", year)["value"].get(iso, 60.0)
        gr = sv.value_asof(panel, "gdp_growth", year)["value"].get(iso, 3.0)
        inf = sv.value_asof(panel, "inflation", year)["value"].get(iso, 2.0)
        pb0, pb_note = sv.primary_balance_estimate(panel, iso, year)
        ir = sv.value_asof(panel, "interest_revenue", year, 5)["value"].get(iso, np.nan)
        rv = sv.value_asof(panel, "revenue_gdp", year, 5)["value"].get(iso, np.nan)
        r_eff = (ir / 100 * rv) / d0 * 100 if (pd.notna(ir) and pd.notna(rv) and d0) else 4.0
        c = st.columns(5)
        d_start = c[0].number_input("Debt/GDP today (%)", 0.0, 400.0, float(round(d0, 1)), 1.0)
        r_in = c[1].number_input("Effective interest rate r (%)", -2.0, 20.0, float(round(r_eff, 2)), 0.25,
                                 help="Default = interest paid / debt stock, from World Bank data where available.")
        g_in = c[2].number_input("Nominal GDP growth g (%)", -10.0, 25.0, float(round(gr + inf, 2)), 0.25,
                                 help="Default = IMF real growth + inflation.")
        pb_in = c[3].number_input("Primary balance (% GDP, + = surplus)", -15.0, 15.0,
                                  float(round(pb0 if pd.notna(pb0) else 0.0, 2)), 0.25, help=pb_note)
        yrs = c[4].slider("Years", 5, 30, 10)
        shock = st.slider("Interest-rate shock (pp added to r)", 0.0, 5.0, 2.0, 0.5)
        base_p = sv.debt_path(d_start, r_in, g_in, pb_in, yrs)
        shock_p = sv.debt_path(d_start, r_in + shock, g_in, pb_in, yrs)
        flat = sv.debt_path(d_start, r_in, g_in - 2, pb_in - 1, yrs)
        sim = pd.DataFrame({"Baseline": base_p, f"r +{shock:g}pp": shock_p, "g −2pp, primary balance −1pp": flat})
        fig = viz.line_chart(sim, f"{_label(iso)}: simulated debt/GDP", "% of GDP", hover_fmt=".1f")
        fig.update_xaxes(title=dict(text="years ahead"), dtick=1 if yrs <= 15 else 5)
        st.plotly_chart(fig, use_container_width=True, theme=None)
        pb_star = sv.stabilising_primary_balance(d_start, r_in, g_in)
        st.markdown(f"Debt-stabilising primary balance: **{pb_star:+.2f}% of GDP** (r − g = {r_in - g_in:+.2f}pp). "
                    f"The assumed primary balance is {pb_in:+.2f}%, so debt/GDP "
                    f"{'falls' if pb_in > pb_star else 'rises'} under the baseline.")
        if r_eff < 1.0:
            st.caption(f"⚠️ The implied effective rate ({r_eff:.2f}%) looks implausibly low: budget interest "
                       "accounting may not cover all debt service. Consider entering a market yield instead.")
        st.caption(f"Primary balance default: {pb_note}. Assumptions are constant over the horizon, an "
                   "illustrative sensitivity tool, not a debt sustainability analysis.")

    # ---------------------------------------------------------------- External & FX
    with tabs[3]:
        fx = sv.fx_daily(fred)
        start = st.select_slider("Index FX to 100 at", options=[f"{y}-01-01" for y in range(2000, CURRENT_YEAR + 1)],
                                 value=f"{CURRENT_YEAR - 3}-01-01", format_func=lambda s: s[:4])
        idx = sv.fx_index(fx, start)
        fig = viz.small_multiples({_label(c): idx[c] for c in idx.columns}, cols=5, shared_y=True,
                                  ref_lines=[(100, "")], row_height=190, hover_fmt=".1f",
                                  title=f"Currency value vs USD, monthly average, {start[:4]} = 100 (above 100 = stronger)")
        st.plotly_chart(fig, use_container_width=True, theme=None)
        st.caption("Philippine peso and Vietnamese dong are not on FRED; their annual moves come from World Bank "
                   "official rates and feed the scorecard's FX indicator.")
        tbl = sv.fx_change_table(fred).rename(index=_label)
        st.dataframe(tbl.style.format({"LCU per USD": "{:,.2f}", "3m change vs USD (%)": "{:+.1f}",
                                       "12m change vs USD (%)": "{:+.1f}", "1y annualised volatility (%)": "{:.1f}"}),
                     use_container_width=True)
        st.caption("Positive change = local currency appreciated against the US dollar.")

        v = card["values"][["current_account", "reserves_months"]].dropna()
        fig = go.Figure(go.Scatter(
            x=v["current_account"], y=v["reserves_months"], mode="markers+text", text=v.index,
            textposition="top center", textfont=dict(color=viz.INK, size=11),
            marker=dict(size=11, color=viz.SERIES[0], line=dict(color="#ffffff", width=2)),
            customdata=[NAME[i] for i in v.index],
            hovertemplate="%{customdata}<br>Current account %{x:.1f}% of GDP<br>Reserves %{y:.1f} months<extra></extra>"))
        fig.add_hline(y=3, line=dict(color=viz.AXIS, width=1))
        fig.add_vline(x=0, line=dict(color=viz.AXIS, width=1))
        viz.base_layout(fig, f"External buffers, {year}: current account vs reserves", "reserves (months of imports)", 420, legend=False)
        fig.update_layout(hovermode="closest")
        fig.update_xaxes(title=dict(text="current account (% of GDP)"), showgrid=True, gridcolor=viz.GRID)
        st.plotly_chart(fig, use_container_width=True, theme=None)
        st.caption("Bottom-left (deficit and under 3 months of import cover) is the vulnerable corner. "
                   "Trade hubs (Singapore, Hong Kong) understate their buffers on this measure.")

        y10 = pd.DataFrame({_label(c.iso3): fred[c.yield_10y_fred].resample("MS").mean()
                            for c in COUNTRIES if c.yield_10y_fred and c.yield_10y_fred in fred}).loc["2000":]
        st.plotly_chart(viz.line_chart(y10, "10-year government bond yields (where FRED publishes them)", "%"),
                        use_container_width=True, theme=None)
        st.caption("Public, free long-run yield series for Singapore, Malaysia, Indonesia and other ASEAN markets "
                   "are not available through these APIs (MAS and AsianBondsOnline publish them for download).")

    # ---------------------------------------------------------------- Credit & leverage
    with tabs[4]:
        cg = obs[obs["indicator"] == "credit_gap"]
        gaps = {_label(i): cg[cg["country"] == i].set_index("date")["value"].sort_index().loc["1995":]
                for i in ISO if (cg["country"] == i).any()}
        fig = viz.small_multiples(gaps, cols=4, shared_y=True, ref_lines=[(0, ""), (10, ""), (2, "")],
                                  row_height=200, hover_fmt=".1f",
                                  title="BIS credit-to-GDP gap, private non-financial sector (pp); lines at 0, 2 and 10")
        fig.update_xaxes(tickformat="%Y")
        st.plotly_chart(fig, use_container_width=True, theme=None)
        st.caption("Basel III guidance: a gap above 2pp starts building the countercyclical capital buffer; "
                   "10pp or more implies the maximum buffer. Large negative gaps (e.g. Hong Kong) follow "
                   "credit booms that the HP-filter trend has caught up with; read them with care.")

        latest = {}
        for key in ["credit_gap", "dsr", "dsr_gap", "policy_rate"]:
            if key in panel:
                latest[f"{INDICATOR_BY_KEY[key].name} ({INDICATOR_BY_KEY[key].units})"] = \
                    sv.value_asof(panel, key, year, 1)["value"].reindex(ISO)
        lt = pd.DataFrame(latest).astype(float).round(1).replace(-0.0, 0.0).rename(index=_label)
        st.dataframe(lt.style.format("{:.1f}", na_rep="–"), use_container_width=True)
        st.caption(f"Annual averages for {year}. BIS does not publish a credit gap or debt service ratio for "
                   "the Philippines or Vietnam, nor a policy rate for Singapore (exchange-rate-based policy).")
