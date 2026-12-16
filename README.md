# Credit Intelligence Terminal

A credit-risk research terminal built entirely on **public data** (FRED). It links the
yield curve, corporate bond spreads, macro data and bank credit-quality statistics into
one question: *is credit risk building, and what would a downturn do to a loan book?*

What makes it more than a dashboard: the macro picture drives a **cycle-conditional
rating migration matrix**, which in turn drives **stressed PDs and IFRS 9-style ECL**.

```
FRED (22 series) ─► ingest + data-quality checks ─► SQLite
                                                  │
     ┌────────────────────────────────────────────┼─────────────────────────────┐
     ▼                    ▼                        ▼                             ▼
 Credit Stress Index   Early-warning models   Implied cycle factor Z        Satellite model
 + cycle regime        (logit / RF / GBM,     (Vasicek inversion of the      logit(PD) ~ macro
                        honest backtest)       charge-off default proxy)           │
                                                   │                               ▼
                                                   └──► conditional migration ◄── scenario Z
                                                        matrix ─► PD by rating ─► ECL (Stage 1/2/3)
```

## Quick start

```bash
pip install -r requirements.txt
python scripts/make_sample_portfolio.py   # synthetic 250-obligor loan book (already in data/)
python scripts/refresh_data.py            # download FRED, IMF, World Bank, BIS data + data-quality checks (~2 min)
streamlit run app/streamlit_app.py
python -m pytest                          # unit tests + renders every app page headlessly
```

No API keys are needed. Open a module directly with
`?page=stress`, `?page=migration`, etc.

## Modules

| Module | What it shows |
|---|---|
| Overview | Stress index, cycle regime, recession probability, key spreads, DQ status |
| Daily credit news | Previous day's decisions and events ranked by relevance to credit risk, from 32 feeds of central banks, regulators, governments and established newsrooms |
| Rates & yield curve | Curve snapshot vs 1y/2y ago; 10Y−2Y and 10Y−3M history with recessions |
| Credit spreads | Moody's Baa/Aaa spreads since 1986, ICE BofA IG/BBB/HY OAS, percentiles, spread-shock price impact |
| Macro & credit conditions | GDP, unemployment, CPI, Fed funds, delinquency, charge-offs, SLOOS tightening, C&I loan growth |
| Credit cycle | Composite Credit Stress Index (expanding z-scores, no look-ahead) and Expansion / Late cycle / Downturn / Repair regime |
| Early warning | 12-month-ahead recession-onset and delinquency-rise models; out-of-sample backtest; lead/lag analysis |
| Credit migration | Vasicek / Belkin one-factor model: TTC matrix shifted to any quarter's implied Z |
| Stress testing | Editable macro scenarios → Z → stressed PDs → portfolio ECL with staging, by sector and obligor |
| Sovereign risk (Asia) | Singapore + 11 Asia-Pacific sovereigns (US benchmark): four-pillar scorecard, country profiles, IMF debt projections, r − g debt simulator, FX, external buffers, BIS credit gaps |
| Data quality | Coverage, staleness, gaps, range and jump checks on every series, with exceptions surfaced |

## Methodology notes

* **As-known panel.** Predictive models use each series lagged by its publication delay
  (monthly +1m, quarterly +2m after quarter end). Revisions are *not* handled: current
  FRED values are the latest vintage. ALFRED vintages would make the backtest strictly real-time.
* **Credit Stress Index.** Six indicators, each an expanding-window z-score signed so that
  higher = more stress, averaged. Regime = level vs 0 × 6-month direction.
* **Implied cycle factor.** PD proxy = bank business-loan charge-off rate / LGD (45%).
  Z_t = [Φ⁻¹(PD_LR) − √(1−ρ)·Φ⁻¹(PD_t)] / √ρ. Bottoms at about −2 in 2009.
* **Conditional migration.** Each TTC row defines thresholds on a standard-normal credit
  index; conditioning on Z shifts them: P(X ≤ c | Z) = Φ((c − √ρ·Z)/√(1−ρ)).
* **ECL.** Stage 1 = 12m PD × LGD × EAD; Stage 2 (≥2 grades below origination, or CCC) =
  lifetime PD (stressed year 1, TTC thereafter); Stage 3 = defaulted. Undiscounted, constant EAD.

## Sovereign risk module (Singapore & Asia)

Countries: Singapore, Malaysia, Indonesia, Thailand, Philippines, Vietnam, China, India, Japan,
South Korea, Hong Kong SAR, Australia, plus the US as benchmark.

| Source | Data |
|---|---|
| IMF World Economic Outlook (DataMapper API) | Government debt, fiscal balance, current account, real GDP growth, inflation (with projections to 2031) |
| World Bank WDI API | Reserves (months of imports), external debt (% GNI, EMs only), interest (% revenue), revenue (% GDP), official FX rates |
| BIS SDMX API | Credit-to-GDP gap, private debt service ratio, central bank policy rates |
| FRED | Daily/monthly FX vs USD; 10-year yields for Japan, Korea, Australia, US |

**Scorecard.** Four pillars (Fiscal 35%, External 30%, Macro 15%, Financial 20%; adjustable in the app).
Each indicator maps linearly from a low-risk anchor (0) to a high-risk anchor (100); every anchor is
listed in `cit/sovereign_config.py`. A pillar with no data is filled with the peer median by default
(ignoring it would flatter countries with thin data). The composite maps to a **model-implied risk
band, not a credit rating**: no free API publishes sovereign ratings.

**Built-in sanity check.** Without being tuned to it, the score history puts Indonesia (77), Thailand (65)
and Malaysia (57) among the highest readings in 1998, the Asian financial crisis.

**Known blind spots, shown in the app.** Singapore's gross debt (~166% of GDP) funds investment, not
deficits, and its reserves look thin relative to its very large re-export imports; Japan's debt is
domestically held; China's headline debt excludes LGFV borrowing; free long-run yield series for
Singapore and ASEAN markets are not available through these APIs.

## Daily credit news

Opens on the previous calendar day (this computer's timezone) and refreshes itself when the last attempt is over an hour old.
Sources are listed in `cit/news_config.py`. Ranking is a transparent keyword score (topic weight, official source,
decision wording, coverage by several outlets), **not a prediction**. Feeds carry only recent items, so history builds up in
`data/news.sqlite` as the app is used. MAS, US Treasury, IMF and UK FCA offer no working public feed and are covered only
through newsrooms.

## Findings so far (data to Dec 2026)

* The **yield curve** has the longest lead: its correlation with the future change in
  business-loan delinquency strengthens out to 24 months (−0.63), while **bank lending
  standards** and the **Baa spread** are short-horizon signals that fade after ~12 months.
* The **recession-onset model** has modest out-of-sample skill (AUC ≈ 0.68–0.70 since 2000),
  with only four recessions to learn from.
* The **delinquency-rise model fails out of sample** (AUC < 0.5): 2022–24 looked like the
  classic pre-downturn setup (inverted curve, rapid hikes, tighter standards), yet business-loan
  delinquency did not rise. A useful reminder that the post-pandemic cycle broke old relationships.
* The DQ engine flagged a real feed issue: the **missing October 2025 unemployment and CPI
  releases** (2025 US government shutdown).

## Limitations (deliberate, documented)

* `ILLUSTRATIVE_TTC` is **not** agency data; it was built for this project with realistic
  magnitudes. Load a published table with `migration.load_matrix_csv()`.
* The loan portfolio is **synthetic**.
* ICE BofA OAS history on FRED is limited to ~3 years; long-history spread work uses Moody's Baa/Aaa.
* The satellite model (R² ≈ 0.27) is intentionally simple; it misses structural
  shifts such as the early-1990s commercial real-estate losses.
* Research and education only; not investment advice.

## Roadmap

1. **Sovereign module extensions.** MAS/AsianBondsOnline yield downloads for Singapore and ASEAN
   sovereign spreads; S$NEER; user-supplied agency ratings to compare against model-implied bands.
2. **ALFRED vintages** for a strictly real-time early-warning backtest.
3. **Published migration matrices** and a test of how they vary with the stress index.
4. **PostgreSQL** in place of SQLite, scheduled refresh, Power BI / Excel export.
5. **LLM commentary.** Draft a monthly "what moved and why" note from the computed
   signals, always citing the numbers it is based on.

## Layout

```
cit/                 package
  config.py          series catalogue
  ingest.py, db.py   FRED download, SQLite storage
  sovereign_config.py, sovereign_ingest.py   Asia sovereign catalogue, anchors and IMF/WB/BIS download
  validate.py        data-quality rules
  viz.py             shared Plotly styling (one validated palette, no dual axes)
  analytics/         panel, cycle, early_warning, migration, stress, sovereign
app/streamlit_app.py front end (app/sovereign_page.py: sovereign module)
scripts/             refresh_data.py, make_sample_portfolio.py
tests/               unit tests + headless page-render tests
data/                SQLite DB (git-ignored) + synthetic portfolio CSV
```
