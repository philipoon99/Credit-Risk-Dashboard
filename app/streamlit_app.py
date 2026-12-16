"""Credit Intelligence Terminal - Streamlit front end.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cit import db, viz  # noqa: E402
from cit.analytics import cycle, early_warning as ew, migration as mig, panel as P, stress  # noqa: E402
from cit.config import DB_PATH, PORTFOLIO_PATH, SERIES, SERIES_BY_ID  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import news_page  # noqa: E402
import sovereign_page  # noqa: E402

st.set_page_config(page_title="Credit Intelligence Terminal", layout="wide")

# --------------------------------------------------------------------------------------
# Data loading (cached on the database file's modification time)
# --------------------------------------------------------------------------------------


def db_version() -> float:
    return DB_PATH.stat().st_mtime if DB_PATH.exists() else 0.0


@st.cache_data(show_spinner="Loading series ...")
def load(_v: float):
    series = db.load_series()
    actual = P.build_monthly_panel(series)
    known = P.build_monthly_panel(series, as_known=True)
    return series, actual, known


@st.cache_data(show_spinner="Fitting early-warning models ...")
def early_warning(_v: float, target: str):
    _, actual, known = load(_v)
    df = ew.model_frame(known, actual, target)
    model = ew.fit_logit(df, target)
    return df, ew.coef_table(model), ew.in_sample_probability(model, df), ew.latest_probability(model, df)


@st.cache_data(show_spinner="Running the out-of-sample backtest ...")
def early_warning_backtest(_v: float, target: str):
    # separate from early_warning(): it is slow and the Overview page does not need it
    return ew.backtest(early_warning(_v, target)[0], target)


@st.cache_data
def satellite(_v: float, lgd: float):
    _, actual, _ = load(_v)
    sat = stress.satellite_frame(P.to_quarterly(actual), lgd)
    return sat


def show_data(df: pd.DataFrame | pd.Series, label: str = "View data", fmt: str | None = None):
    with st.expander(label):
        d = df.to_frame() if isinstance(df, pd.Series) else df
        st.dataframe(d.style.format(fmt) if fmt else d, use_container_width=True)


def last_valid(s: pd.Series):
    s = s.dropna()
    return (s.index[-1], s.iloc[-1]) if len(s) else (None, np.nan)


def delta_vs(s: pd.Series, months: int):
    s = s.dropna()
    if len(s) < 2:
        return None
    prior = s[s.index <= s.index[-1] - pd.DateOffset(months=months)]
    return None if prior.empty else s.iloc[-1] - prior.iloc[-1]


def percentile_rank(s: pd.Series) -> float:
    s = s.dropna()
    return float((s <= s.iloc[-1]).mean() * 100)


if not DB_PATH.exists() or not db.load_series(["T10Y3M"]):
    st.title("Credit Intelligence Terminal")
    st.warning("No data yet. Download the public series first (about a minute).")
    if st.button("Download data from FRED", type="primary"):
        from cit.ingest import refresh_all
        with st.spinner("Downloading ..."):
            refresh_all(verbose=False)
        st.rerun()
    st.stop()

V = db_version()
series, actual, known = load(V)
usrec = series.get("USREC")

# Page name -> unique ?page= value.
PAGE_SLUGS = {"Overview": "overview", "Daily credit news": "news", "Rates & yield curve": "rates", "Credit spreads": "spreads",
              "Macro & credit conditions": "macro", "Credit cycle": "cycle", "Early warning": "early",
              "Credit migration": "migration", "Stress testing": "stress", "Sovereign risk (Asia)": "sovereign",
              "Data quality": "data"}
PAGES = list(PAGE_SLUGS)
with st.sidebar:
    st.markdown("### Credit Intelligence Terminal")
    # The URL only sets the page a session opens on. Passing it as the radio's index on every run would
    # change the widget's identity after each switch, and Streamlit would then drop the next click.
    if "page" not in st.session_state:
        qp = st.query_params.get("page", "").lower()
        st.session_state["page"] = next((name for name, slug in PAGE_SLUGS.items() if slug == qp), PAGES[0])
    page = st.radio("Module", PAGES, key="page", label_visibility="collapsed")
    st.query_params["page"] = PAGE_SLUGS[page]
    st.divider()
    meta = db.read_table("series_meta")
    st.caption(f"Data: FRED, IMF, World Bank, BIS. Last refresh "
               f"{meta['last_refreshed'].max()} UTC.")
    st.caption("Research and education project. Not investment advice.")

# --------------------------------------------------------------------------------------
# Overview
# --------------------------------------------------------------------------------------
if page == "Overview":
    st.title("Credit conditions overview")
    si = cycle.stress_index(actual)
    d_si, v_si = last_valid(si["stress_index"])
    regime = si["regime"].dropna().iloc[-1]
    df_rec, _, _, (d_p, p_rec) = early_warning(V, "recession_12m")

    c = st.columns(3)
    c[0].metric(f"Credit Stress Index ({d_si:%b %Y})", f"{v_si:+.2f} σ",
                delta=f"{si['chg_6m'].iloc[-1]:+.2f} σ over 6m", delta_color="inverse",
                help="Average expanding-window z-score of six stress indicators; 0 = historical norm.")
    c[1].metric("Credit cycle regime", regime,
                help="Level above/below norm × direction over 6 months. See 'Credit cycle'.")
    c[2].metric("Recession within 12m (model)", f"{p_rec:.0%}",
                help=f"Logistic early-warning model, features as known in {d_p:%b %Y}.")

    c = st.columns(4)
    for col, sid, label, unit in [
        (c[0], "T10Y3M", "Curve 10Y−3M", "pp"), (c[1], "BAA10Y", "Baa spread", "pp"),
        (c[2], "BAMLH0A0HYM2", "High-yield OAS", "pp"), (c[3], "DRBLACBS", "Business loan delinquency", "%"),
    ]:
        s = series.get(sid)
        if s is None:
            continue
        d, v = last_valid(s)
        dlt = delta_vs(s, 12)
        col.metric(f"{label} ({d:%d %b %Y})", f"{v:.2f}{'%' if unit == '%' else ' pp'}",
                   delta=None if dlt is None else f"{dlt:+.2f} vs 1y ago",
                   delta_color="off" if sid == "T10Y3M" else "inverse")

    fig = viz.line_chart(si[["stress_index"]].rename(columns={"stress_index": "Credit Stress Index"}),
                         "Credit Stress Index, with NBER recessions shaded", "z-score", recessions=usrec)
    st.plotly_chart(fig, use_container_width=True, theme=None)
    show_data(si, fmt=None)

    dq = db.read_table("dq_results")
    n = dq["status"].value_counts()
    st.caption(f"Data quality: {viz.STATUS_ICON['PASS']} {n.get('PASS', 0)} passed · "
               f"{viz.STATUS_ICON['WARN']} {n.get('WARN', 0)} warnings · "
               f"{viz.STATUS_ICON['FAIL']} {n.get('FAIL', 0)} failures (see 'Data quality').")

# --------------------------------------------------------------------------------------
# Daily credit news
# --------------------------------------------------------------------------------------
elif page == "Daily credit news":
    news_page.render()

# --------------------------------------------------------------------------------------
# Rates & yield curve
# --------------------------------------------------------------------------------------
elif page == "Rates & yield curve":
    st.title("Rates & yield curve")
    tenors = {"3M": "DGS3MO", "2Y": "DGS2", "5Y": "DGS5", "10Y": "DGS10", "30Y": "DGS30"}
    daily = pd.concat({k: series[v] for k, v in tenors.items()}, axis=1).dropna()
    latest = daily.index[-1]

    def nearest(offset_months):
        target = latest - pd.DateOffset(months=offset_months)
        return daily[daily.index <= target].iloc[-1]

    snap = pd.DataFrame({
        f"{latest:%d %b %Y}": daily.iloc[-1],
        f"1 year earlier": nearest(12),
        f"2 years earlier": nearest(24),
    })
    fig = go.Figure()
    for i, col in enumerate(snap.columns):
        fig.add_trace(go.Scatter(x=snap.index, y=snap[col], name=col, mode="lines+markers",
                                 line=dict(width=2, color=viz.SERIES[i]), marker=dict(size=8),
                                 hovertemplate="%{y:.2f}%"))
    viz.base_layout(fig, "US Treasury yield curve", "yield (%)")
    st.plotly_chart(fig, use_container_width=True, theme=None)
    show_data(snap, fmt="{:.2f}")

    spreads = actual[["T10Y2Y", "T10Y3M"]].rename(columns={"T10Y2Y": "10Y − 2Y", "T10Y3M": "10Y − 3M"})
    st.plotly_chart(viz.line_chart(spreads.loc["1977":], "Curve slope (monthly average); below zero = inverted",
                                   "pp", recessions=usrec), use_container_width=True, theme=None)
    inv = actual["T10Y3M"].dropna()
    runs = (inv < 0).astype(int)
    st.markdown(
        f"The 10Y−3M curve is **{inv.iloc[-1]:+.2f} pp** ({inv.index[-1]:%b %Y}); it has been inverted in "
        f"**{runs.iloc[-36:].sum()}** of the last 36 months. Every US recession since 1982 was preceded by "
        "an inversion, but the lead time has varied widely and the 2022–24 inversion has not (yet) been followed "
        "by one, which is why the early-warning module combines it with credit and lending signals.")
    show_data(spreads.dropna(), fmt="{:.2f}")

# --------------------------------------------------------------------------------------
# Credit spreads
# --------------------------------------------------------------------------------------
elif page == "Credit spreads":
    st.title("Corporate credit spreads")
    long = actual[["AAA10Y", "BAA10Y"]].rename(columns={"AAA10Y": "Aaa − 10Y", "BAA10Y": "Baa − 10Y"})
    st.plotly_chart(viz.line_chart(long.loc["1986":], "Moody's seasoned corporate yields minus 10Y Treasury",
                                   "pp", recessions=usrec), use_container_width=True, theme=None)

    rows = []
    for sid in ["AAA10Y", "BAA10Y", "BAMLC0A0CM", "BAMLC0A4CBBB", "BAMLH0A0HYM2"]:
        s = series.get(sid)
        if s is None:
            continue
        d, v = last_valid(s)
        rows.append({"series": SERIES_BY_ID[sid].name, "as of": f"{d:%Y-%m-%d}", "spread (pp)": v,
                     "1y change (pp)": delta_vs(s, 12), "percentile of own history": percentile_rank(s),
                     "history from": f"{s.index.min():%Y}"})
    tab = pd.DataFrame(rows).set_index("series")
    st.markdown("#### Where spreads sit today")
    st.dataframe(tab.style.format({"spread (pp)": "{:.2f}", "1y change (pp)": "{:+.2f}",
                                   "percentile of own history": "{:.0f}"}), use_container_width=True)
    st.caption("ICE BofA option-adjusted spreads are only distributed on FRED for the latest ~3 years, so their "
               "percentiles describe a short window. Moody's Baa/Aaa spreads give the long history.")

    oas = pd.concat({"Investment grade": series.get("BAMLC0A0CM"), "BBB": series.get("BAMLC0A4CBBB"),
                     "High yield": series.get("BAMLH0A0HYM2")}, axis=1).dropna(how="all")
    st.plotly_chart(viz.line_chart(oas, "ICE BofA option-adjusted spreads (daily)", "pp"),
                    use_container_width=True, theme=None)
    show_data(oas, fmt="{:.2f}")

    st.markdown("#### Spread-shock price impact")
    c = st.columns(3)
    sd = c[0].number_input("Spread duration (years)", 0.5, 20.0, 6.5, 0.5)
    shock = c[1].number_input("Spread change (bp)", -500, 1000, 150, 25)
    conv = c[2].number_input("Spread convexity", 0.0, 300.0, 50.0, 5.0)
    ds = shock / 10_000
    impact = -sd * ds + 0.5 * conv * ds ** 2
    st.markdown(f"Approximate price change: **{impact:+.2%}** "
                f"(duration term {-sd * ds:+.2%}, convexity term {0.5 * conv * ds ** 2:+.2%}).")
    hy = series.get("BAA10Y").dropna()
    hist = (hy.resample("MS").last().diff(12) * 100).dropna()
    worst = hist.max()
    st.caption(f"For scale: the largest 12-month widening in the Baa spread since 1986 was "
               f"{worst:.0f} bp (to {hist.idxmax():%b %Y}).")

# --------------------------------------------------------------------------------------
# Macro & credit conditions
# --------------------------------------------------------------------------------------
elif page == "Macro & credit conditions":
    st.title("Macro & credit conditions")
    start = st.slider("Start year", 1970, 2020, 1990)
    a = actual.loc[str(start):]
    panels = [
        ("Real GDP growth, y/y", "%", "gdp_yoy"), ("Unemployment rate", "%", "UNRATE"),
        ("CPI inflation, y/y", "%", "cpi_yoy"), ("Effective Fed Funds rate", "%", "FEDFUNDS"),
        ("Business loan delinquency rate", "%", "DRBLACBS"), ("Business loan charge-off rate", "%", "CORBLACBS"),
        ("Banks tightening C&I standards (net %)", "net %", "DRTSCILM"), ("C&I loan growth, y/y", "%", "ci_loans_yoy"),
    ]
    st.markdown("##### Economy")
    cols = st.columns(2)
    for i, (title, unit, col) in enumerate(panels):
        if i == 4:
            st.markdown("##### Credit")
            cols = st.columns(2)
        fig = viz.line_chart(a[[col]].rename(columns={col: title}), title, unit, recessions=usrec, height=260)
        cols[i % 2].plotly_chart(fig, use_container_width=True, theme=None)
    show_data(a[[p[2] for p in panels]].dropna(how="all"), fmt="{:.2f}")
    st.caption("Small multiples, one measure per chart: different units are never forced onto a shared or dual axis.")

# --------------------------------------------------------------------------------------
# Credit cycle
# --------------------------------------------------------------------------------------
elif page == "Credit cycle":
    st.title("Credit cycle indicator")
    st.markdown(
        "Six indicators are converted to **expanding-window z-scores** (each date uses only the history "
        "available then) and signed so that higher means more stress. The index is their average. "
        "**Regime** = level above or below norm × direction over the past 6 months.")
    si = cycle.stress_index(actual)
    comps = cycle.component_scores(actual).loc[si.index]

    fig = viz.line_chart(si[["stress_index"]].rename(columns={"stress_index": "Credit Stress Index"}),
                         "Credit Stress Index", "z-score", recessions=usrec)
    regime_colors = {"Expansion": viz.SERIES[2], "Late cycle": viz.SERIES[3],
                     "Downturn": viz.SERIES[7], "Repair": viz.SERIES[0]}
    reg = si["regime"].dropna()
    for name, color in regime_colors.items():
        pts = si.loc[reg[reg == name].index, "stress_index"]
        fig.add_trace(go.Scatter(x=pts.index, y=pts.values, mode="markers", name=name,
                                 marker=dict(size=5, color=color), hoverinfo="skip"))
    fig.update_layout(showlegend=True)
    st.plotly_chart(fig, use_container_width=True, theme=None)

    yearly = comps.resample("YS").mean()
    yearly.index = yearly.index.year
    fig = viz.matrix_heatmap(yearly.T.round(2), "Component z-scores by year (red = stress, blue = benign)",
                             height=320, fmt=".1f", zmax=2.5, diverging=True)
    fig.update_traces(texttemplate=None, hovertemplate="%{y}, %{x}: %{z:.2f} σ<extra></extra>")
    st.plotly_chart(fig, use_container_width=True, theme=None)

    latest = comps.iloc[-1].sort_values(ascending=False)
    st.markdown(f"**Latest ({comps.index[-1]:%b %Y}) component readings**")
    st.dataframe(latest.rename("z-score").to_frame().style.format("{:+.2f}"), use_container_width=True)

    counts = reg.groupby((reg != reg.shift()).cumsum()).agg(["first", "size"])
    episodes = pd.DataFrame({"regime": counts["first"].values, "months": counts["size"].values,
                             "start": reg.index[np.r_[0, np.cumsum(counts["size"].values)[:-1]]]})
    show_data(episodes.tail(15).set_index("start"), "Recent regime episodes")
    show_data(pd.concat([si, comps], axis=1), "All index data")

# --------------------------------------------------------------------------------------
# Early warning
# --------------------------------------------------------------------------------------
elif page == "Early warning":
    st.title("Early-warning models")
    target_label = st.radio("What are we trying to anticipate (12 months ahead)?",
                            ["US recession starts", "Business-loan delinquency rises ≥ 0.5pp"], horizontal=True)
    target = "recession_12m" if target_label.startswith("US") else "delinquency_up"
    df, coefs, prob, (d_p, p_now) = early_warning(V, target)

    c = st.columns([1, 2])
    c[0].metric(f"Probability, features as of {d_p:%b %Y}", f"{p_now:.0%}")
    c[0].caption("Logistic regression on: " + ", ".join(ew.FEATURES.values()) +
                 ". Inputs are lagged by their publication delay (as-known panel).")
    c[1].dataframe(coefs.style.format({"coef": "{:+.3f}", "std_err": "{:.3f}", "p_value": "{:.3f}"}),
                   use_container_width=True)
    st.caption("Standard errors are optimistic: overlapping 12-month targets make the observations serially "
               "dependent. Read the signs and rough sizes, not the p-values.")

    prob = prob.reindex(pd.date_range(prob.index.min(), prob.index.max(), freq="MS"))  # gaps = months excluded
    fig = viz.line_chart(prob.to_frame("Fitted probability (in-sample)"), "Model probability over time",
                         "probability", recessions=usrec, hover_fmt=".0%")
    if target == "delinquency_up":
        hit = df[target].dropna()
        fig.add_trace(go.Scatter(x=hit[hit == 1].index, y=[1.02] * int(hit.sum()), mode="markers",
                                 name="Delinquency did rise", marker=dict(size=8, color=viz.SERIES[1], symbol="line-ns-open")))
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
    st.plotly_chart(fig, use_container_width=True, theme=None)

    st.markdown("#### Out-of-sample backtest (expanding window, refit yearly, since 2000)")
    bt = early_warning_backtest(V, target)
    scores = ew.score_backtest(bt)
    st.dataframe(scores.style.format({"AUC": "{:.2f}", "Brier score": "{:.3f}", "Base-rate Brier": "{:.3f}"}),
                 use_container_width=True)
    st.caption("AUC 0.5 = no skill. A Brier score below the base-rate Brier means the model beats always "
               "predicting the historical frequency.")
    fig = viz.line_chart(bt[list(ew.MODELS)], "Backtest probabilities", "probability", hover_fmt=".0%",
                         recessions=usrec)
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True, theme=None)
    if target == "delinquency_up":
        st.info("Finding: from 2022 to 2024 every model raised its probability (inverted curve, rapid Fed "
                "hikes, tighter lending standards), but business-loan delinquency did not rise by 0.5pp. "
                "The models also missed the 2015–16 energy-led rise. Classic macro signals have been "
                "weak guides to bank business-loan credit since the pandemic.")

    st.markdown("#### How far ahead does each signal carry information?")
    ll = ew.lead_lag(known, actual)
    ll.index = [f"{h}m" for h in ll.index]
    fig = viz.matrix_heatmap(ll.T, "Correlation of indicator today with change in delinquency over the next 3–24 months",
                             height=300, fmt=".2f", zmax=0.8, diverging=True)
    st.plotly_chart(fig, use_container_width=True, theme=None)
    st.caption("Blue = indicator high → delinquency subsequently falls; red = indicator high → delinquency rises.")
    show_data(bt, "Backtest data")

# --------------------------------------------------------------------------------------
# Credit migration
# --------------------------------------------------------------------------------------
elif page == "Credit migration":
    st.title("Credit migration through the cycle")
    st.markdown(
        "A one-factor (Vasicek / Belkin) model shifts a through-the-cycle matrix to any state of the "
        "credit cycle **Z** (Z < 0 = stress). Z is backed out each quarter from US banks' business-loan "
        "charge-off rate, used as a public default-rate proxy (PD ≈ charge-off rate / LGD).")
    st.warning("The base matrix is **illustrative**: built for this project with realistic magnitudes, not a "
               "rating agency's published data (issuer-level migration data is proprietary). Load a "
               "published table with `migration.load_matrix_csv()` to use real long-run averages.", icon="⚠️")
    c = st.columns(3)
    rho = c[0].slider("Asset correlation ρ", 0.02, 0.30, 0.10, 0.01)
    lgd = c[1].slider("LGD used for the default proxy", 0.25, 0.75, 0.45, 0.05)
    zh = mig.z_history(series["CORBLACBS"], rho, lgd)
    dates = list(zh.index)
    pick = c[2].select_slider("Quarter", options=dates, value=dates[-1], format_func=lambda d: f"{d:%Y} Q{d.quarter}")
    z = float(zh.loc[pick, "z"])

    fig = viz.line_chart(zh[["z"]].rename(columns={"z": "Implied cycle factor Z"}),
                         "Implied credit-cycle factor Z (below 0 = worse than average)", "Z", recessions=usrec)
    fig.add_trace(go.Scatter(x=[pick], y=[z], mode="markers", name="Selected quarter",
                             marker=dict(size=10, color=viz.SERIES[1], line=dict(color="#ffffff", width=2))))
    st.plotly_chart(fig, use_container_width=True, theme=None)

    ttc = mig.ILLUSTRATIVE_TTC
    cond = mig.conditional_matrix(ttc, z, rho)
    c = st.columns(2)
    c[0].plotly_chart(viz.matrix_heatmap(ttc, "Through-the-cycle (illustrative)", zmax=0.3),
                      use_container_width=True, theme=None)
    c[1].plotly_chart(viz.matrix_heatmap(cond, f"Conditional on Z = {z:+.2f} ({pick:%Y} Q{pick.quarter})", zmax=0.3),
                      use_container_width=True, theme=None)
    st.caption("Colour scale is capped at 30% so off-diagonal moves stay visible; cell labels give exact values.")

    st.plotly_chart(viz.matrix_heatmap((cond - ttc).drop(index="D"), "Change vs through-the-cycle (pp)",
                                       height=340, fmt=".2%", zmax=0.05, diverging=True),
                    use_container_width=True, theme=None)
    st.caption("Red = more likely than through-the-cycle, blue = less likely. In a benign state the diagonal "
               "(rating unchanged) turns red and downgrade/default cells turn blue; in stress the reverse.")

    s_ttc, s_cond = mig.summary(ttc), mig.summary(cond)
    comp = pd.DataFrame({"TTC default": s_ttc["default"], "Conditional default": s_cond["default"],
                         "TTC downgrade": s_ttc["downgrade (excl. D)"], "Conditional downgrade": s_cond["downgrade (excl. D)"],
                         "TTC upgrade": s_ttc["upgrade"], "Conditional upgrade": s_cond["upgrade"]})
    st.dataframe(comp.style.format("{:.2%}"), use_container_width=True)
    st.markdown(f"Probability an investment-grade name becomes high yield or defaults within a year: "
                f"**{mig.ig_to_hy_rate(ttc):.2%}** through the cycle vs **{mig.ig_to_hy_rate(cond):.2%}** "
                f"in the selected quarter.")

    cum = mig.cumulative_default(cond, 10)
    fig = viz.line_chart(cum, "Cumulative default probability by rating (conditional matrix compounded)",
                         "probability", hover_fmt=".2%")
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(title=dict(text="years"), dtick=1)
    st.plotly_chart(fig, use_container_width=True, theme=None)
    st.caption("Compounding the same one-year matrix assumes the cycle state persists (Markov, time-homogeneous); "
               "real stress fades, so treat long horizons as a stress bound.")
    show_data(cond, "Conditional matrix", fmt="{:.4f}")
    show_data(zh, "Z history", fmt="{:.4f}")

# --------------------------------------------------------------------------------------
# Stress testing
# --------------------------------------------------------------------------------------
elif page == "Stress testing":
    st.title("Macro-to-credit stress test")
    st.markdown(
        "**Chain:** macro scenario → satellite model (system default rate) → implied cycle factor Z → "
        "cycle-conditional migration matrix → PD per rating → ECL = PD × LGD × EAD with simplified "
        "IFRS 9 staging on a **synthetic** 250-obligor corporate portfolio.")
    if not PORTFOLIO_PATH.exists():
        st.error("Sample portfolio missing. Run `python scripts/make_sample_portfolio.py`.")
        st.stop()
    port = pd.read_csv(PORTFOLIO_PATH)

    c = st.columns(3)
    rho = c[0].slider("Asset correlation ρ", 0.02, 0.30, 0.10, 0.01)
    notch = c[1].slider("Stage 2 trigger (rating grades worse than origination)", 1, 4, 2)
    lgd_proxy = c[2].slider("LGD for default proxy", 0.25, 0.75, 0.45, 0.05)

    sat = satellite(V, lgd_proxy)
    model = stress.fit_satellite(sat)

    st.markdown("#### Scenarios (illustrative assumptions; edit freely)")
    scen_df = pd.DataFrame([vars(s) for s in stress.DEFAULT_SCENARIOS]).set_index("name")
    scen_df.columns = ["Unemployment (%)", "Real GDP y/y (%)", "Baa spread (pp)", "LGD add-on"]
    edited = st.data_editor(scen_df, use_container_width=True, num_rows="dynamic")
    scenarios = [stress.Scenario(str(n), float(r.iloc[0]), float(r.iloc[1]), float(r.iloc[2]), float(r.iloc[3]))
                 for n, r in edited.dropna().iterrows()]
    cur = {"Unemployment (%)": actual["UNRATE"].dropna().iloc[-1], "Real GDP y/y (%)": actual["gdp_yoy"].dropna().iloc[-1],
           "Baa spread (pp)": actual["BAA10Y"].dropna().iloc[-1]}
    st.caption("Latest actuals for reference: " + " · ".join(f"{k} {v:.2f}" for k, v in cur.items()))

    res = stress.run_scenarios(port, mig.ILLUSTRATIVE_TTC, model, sat, scenarios, rho, notch)
    st.dataframe(res.style.format({"system PD": "{:.2%}", "long-run PD": "{:.2%}", "Z": "{:+.2f}", "ECL": "${:,.1f}m",
                                   "ECL / EAD": "{:.2%}", "EAD in Stage 2 today": "{:.1%}",
                                   "EAD expected to move to Stage 2/3 in 12m": "{:.1%}"}),
                 use_container_width=True)

    c = st.columns(2)
    c[0].plotly_chart(viz.bar_chart(res["ECL"], "Portfolio ECL by scenario", "$m"), use_container_width=True, theme=None)
    by_rating = {}
    for sc in scenarios:
        _, _, z = stress.scenario_z(model, sat, sc, rho)
        r = stress.portfolio_ecl(port, mig.ILLUSTRATIVE_TTC, z, rho, sc.lgd_addon, notch)
        by_rating[sc.name] = r.groupby("sector")["ecl"].sum()
    br = pd.DataFrame(by_rating).sort_values(by=list(by_rating)[-1], ascending=True)
    fig = go.Figure()
    for i, sc in enumerate(br.columns[:8]):
        fig.add_trace(go.Bar(y=br.index, x=br[sc], name=sc, orientation="h",
                             marker=dict(color=viz.SERIES[i], line=dict(color="#ffffff", width=2)),
                             hovertemplate="$%{x:,.1f}m"))
    viz.base_layout(fig, "ECL by sector", None, 420)
    fig.update_layout(barmode="group", bargap=0.25, hovermode="y unified")
    c[1].plotly_chart(fig, use_container_width=True, theme=None)
    show_data(br, "ECL by sector ($m)", fmt="{:,.2f}")

    st.markdown("#### Satellite model: logit(default proxy) on macro drivers")
    c = st.columns([1, 2])
    coef = pd.DataFrame({"coef": model.params, "HAC std err": model.bse, "p-value": model.pvalues})
    c[0].dataframe(coef.style.format("{:.3f}"), use_container_width=True)
    c[0].caption(f"Quarterly, {sat.index.min():%Y}–{sat.index.max():%Y}, R² = {model.rsquared:.2f}. "
                 "A deliberately simple, transparent model: charge-offs also reflect bank-specific and "
                 "structural factors (1980s–90s commercial real estate losses) that three macro drivers miss.")
    fit = pd.DataFrame({"Default proxy (actual)": sat["pd_proxy"],
                        "Fitted": stress.expit(model.fittedvalues)})
    fig = viz.line_chart(fit, "Default-rate proxy: actual vs fitted", "annual rate", recessions=usrec, hover_fmt=".2%")
    fig.update_yaxes(tickformat=".1%")
    c[1].plotly_chart(fig, use_container_width=True, theme=None)

    pick = st.selectbox("Inspect obligor-level results for scenario", [s.name for s in scenarios])
    sc = next(s for s in scenarios if s.name == pick)
    _, _, z = stress.scenario_z(model, sat, sc, rho)
    detail = stress.portfolio_ecl(port, mig.ILLUSTRATIVE_TTC, z, rho, sc.lgd_addon, notch)
    st.dataframe(detail.sort_values("ecl", ascending=False).style.format(
        {"ead": "{:,.2f}", "pd_12m": "{:.2%}", "pd_lifetime": "{:.2%}", "pd_used": "{:.2%}",
         "lgd_used": "{:.0%}", "lgd": "{:.0%}", "ecl": "{:,.3f}", "p_to_stage2_12m": "{:.1%}"}),
        use_container_width=True, height=360)
    st.caption("Simplifications: undiscounted ECL, constant EAD, one scenario at a time (IFRS 9 would "
               "probability-weight several), stressed matrix for year 1 then through-the-cycle.")

# --------------------------------------------------------------------------------------
# Sovereign risk
# --------------------------------------------------------------------------------------
elif page == "Sovereign risk (Asia)":
    sovereign_page.render(V, show_data)

# --------------------------------------------------------------------------------------
# Data quality
# --------------------------------------------------------------------------------------
elif page == "Data quality":
    st.title("Data quality & pipeline status")
    dq = db.read_table("dq_results")
    meta = db.read_table("series_meta")
    n = dq["status"].value_counts()
    c = st.columns(3)
    c[0].metric(f"{viz.STATUS_ICON['PASS']} Passed", int(n.get("PASS", 0)))
    c[1].metric(f"{viz.STATUS_ICON['WARN']} Warnings", int(n.get("WARN", 0)))
    c[2].metric(f"{viz.STATUS_ICON['FAIL']} Failures", int(n.get("FAIL", 0)))

    issues = dq[dq["status"] != "PASS"].copy()
    if issues.empty:
        st.success("All checks passed.")
    else:
        issues["status"] = issues["status"].map(lambda s: f"{viz.STATUS_ICON[s]} {s}")
        st.markdown("#### Exceptions requiring attention")
        st.dataframe(issues[["series_id", "check_name", "status", "detail"]], use_container_width=True, hide_index=True)

    st.markdown("#### Checks by series")
    pivot = dq.pivot_table(index="series_id", columns="check_name", values="status", aggfunc="first")
    pivot = pivot.map(lambda s: f"{viz.STATUS_ICON.get(s, '')} {s}")
    pivot.insert(0, "name", [SERIES_BY_ID[i].name if i in SERIES_BY_ID else i for i in pivot.index])
    st.dataframe(pivot.loc[[s.id for s in SERIES if s.id in pivot.index]], use_container_width=True)
    sov = dq[dq["series_id"].str.startswith("SOV:")]
    if not sov.empty:
        st.markdown("#### Sovereign indicators (IMF, World Bank, BIS)")
        sov = sov.assign(status=sov["status"].map(lambda s: f"{viz.STATUS_ICON.get(s, '')} {s}"))
        st.dataframe(sov[["series_id", "check_name", "status", "detail"]], use_container_width=True, hide_index=True)

    st.markdown("#### Series metadata")
    st.dataframe(meta, use_container_width=True, hide_index=True)
    st.caption("Checks: coverage, staleness vs expected release cadence, gaps between observations, "
               "plausible value range, and unusual moves (robust z-score of changes > 8) in recent observations.")
    if st.button("Refresh all data from FRED", type="primary"):
        from cit.ingest import refresh_all
        from cit.sovereign_ingest import refresh_sovereign
        with st.spinner("Downloading and validating ..."):
            refresh_all(verbose=False)
            refresh_sovereign(verbose=False)
        st.cache_data.clear()
        st.rerun()
