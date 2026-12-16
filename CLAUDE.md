# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Credit Intelligence Terminal: a Streamlit credit-risk research app built only on free public data (FRED, IMF, World Bank, BIS; no API keys). `README.md` holds the methodology, findings and deliberate limitations; read it before changing a model.

## Commands

```bash
pip install -r requirements.txt
python scripts/refresh_data.py            # download everything + DQ checks into data/credit_terminal.sqlite (~2 min, network)
python scripts/make_sample_portfolio.py   # regenerate data/sample_portfolio.csv (already committed)
streamlit run app/streamlit_app.py

python -m pytest                                              # all tests (~1 min)
python -m pytest --ignore=tests/test_app.py                   # unit tests only (~7 s), no database or network needed
python -m pytest tests/test_analytics.py::test_staging_and_ecl     # single test
python -m pytest tests/test_app.py -k "Stress"                # render one app page headlessly
```

`tests/test_app.py` is silently **skipped** when the SQLite file is missing (it is git-ignored), so on a fresh clone run `refresh_data.py` before trusting a green run. No linter is configured.

## Architecture

Data flows one way: ingest → SQLite → `dict[series_id, pd.Series]` → monthly panel → analytics → Streamlit pages. `cit/analytics/` is pure pandas/numpy with no Streamlit, database or network access; `app/` does the loading, caching and rendering.

**Two catalogues drive everything.** `cit/config.py` (`SERIES`) covers US macro/credit; `cit/sovereign_config.py` (`COUNTRIES`, `INDICATORS`, scoring anchors, weights, bands) covers the Asia module. `Series.freq` selects publication lag and resampling in `panel.py` and the gap limit in `validate.py`; `Series.units` selects the plausibility bounds and whether jump checks use % change or differences. A unit missing from `validate.BOUNDS` gets no range limits and still reports PASS, so add bounds when introducing one.

**Shared tables.** Sovereign FX and 10Y yields from FRED are stored in the same `observations` table as `SERIES`, so `db.load_series()` returns both; `build_monthly_panel` filters to `SERIES_BY_ID`. `dq_results` is also shared: sovereign rows are prefixed `SOV:`, and each refresh deletes only its own rows by that prefix. IMF/WB/BIS data lives in `sovereign_obs`. `db.connect` runs the whole `SCHEMA` on both SQLite files, using `CREATE TABLE IF NOT EXISTS` with no migrations. Inserts are mostly positional, so changing a table's columns means migrating or rebuilding existing files. `news.sqlite` cannot be fully re-downloaded, because feeds carry only recent items.

**Failed downloads are quiet.** A failed series keeps its old rows and is marked `failed` in `series_meta`/`sovereign_meta`; `refresh_data.py` still exits 0, and the DQ checks pass until the old data goes stale. Check the `FAILED` lines in its output, not just the DQ summary. FX and foreign 10Y yields from FRED get no DQ checks at all: `run_checks` covers only `SERIES`, and `sovereign_dq` only `sovereign_obs`.

**Two monthly panels, and the difference matters.** `build_monthly_panel(series)` ("actual") dates values by the period they describe; `as_known=True` ("known") shifts them by publication lag. Predictive features must come from `known`, targets from `actual` (see `early_warning.model_frame`). The no-look-ahead rule also holds elsewhere: expanding z-scores in `cycle.py`, the backtest training only on rows whose 12-month target has resolved, and the expanding DSR average in `sovereign.annual_panel`. The app builds the Credit Stress Index from `actual`, and `z_history`/`scenario_z` use a full-sample long-run mean. They are descriptive: do not reuse them as predictive features or in a backtest.

**Macro → migration → ECL chain** (`stress.py` on top of `migration.py`): the satellite regression predicts logit of a default proxy (charge-off rate / LGD) from unemployment, GDP growth and Baa spread → `implied_z` inverts Vasicek against the long-run mean → `conditional_matrix` shifts the TTC matrix → `portfolio_ecl` applies staging. Conventions:
- Z < 0 is stress, Z > 0 is benign.
- Use the same ρ and proxy LGD throughout one calculation; Z is only meaningful relative to them.
- `RATINGS` order (AAA … D) is relied on for notch arithmetic and matrix indexing.
- Macro inputs are in percent/pp; PDs, LGDs and `lgd_addon` are fractions.

**Sovereign scorecard**: each indicator maps linearly from `low_risk` (0) to `high_risk` (100) and anchors may run in either direction (low > high means higher values are safer). `source="derived"` indicators are not downloaded; they are computed in `annual_panel`. FX is normalised to local currency per USD (`fx_invert` handles AUD), so a rise is depreciation.

**Daily news** (`news_config.py` → `news_ingest.py` → `analytics/news.py` → `app/news_page.py`): RSS/Atom feeds ranked by keyword rules. It uses its own `data/news.sqlite` so that refreshing news does not change the main database's mtime and force every cached model to refit. The page fetches on open when the last attempt is over an hour old, so tests must stub `news_ingest.fetch_feed` (see `offline_news` in `tests/test_app.py`). Items with a bare date or exact midnight are `date_only` and must not be shifted between timezones. Feed text is untrusted: escape it with `_md`/`_link` before rendering.

**App**: `app/streamlit_app.py` is one script with an `if/elif page == ...` block per module; the sovereign and news pages are in `app/sovereign_page.py` and `app/news_page.py`. Adding or renaming a page means updating `PAGE_SLUGS` there and the `PAGES` list in `tests/test_app.py`. Cached loaders take the database file's mtime (`V`) so that a refresh invalidates them, but the existing ones name the parameter `_v`, and Streamlit leaves underscore-prefixed parameters out of the cache key. Invalidation therefore does not work: after running `refresh_data.py`, restart the app (the in-app refresh button calls `st.cache_data.clear()`). In any new cached loader, name the parameter without a leading underscore. The first-run download button fetches only `SERIES`; the sovereign page stays empty until `refresh_data.py` runs.

`?page=` deep links use the unique slugs in `PAGE_SLUGS`. The URL only seeds `st.session_state["page"]` when a session starts; after that the keyed sidebar radio owns the page. Do not pass the URL back as the radio's `index`: that changes the widget's identity on each switch and Streamlit drops every second click.

## Project conventions

- Charts go through `cit/viz.py`: one validated palette in fixed slot order, never dual y-axes, small multiples rather than many hues for countries, dashed lines for IMF projections.
- Keep output labelled honestly: `ILLUSTRATIVE_TTC` is not agency data, the loan portfolio is synthetic, and sovereign bands are "model-implied risk bands", never credit ratings.
- Some sites reject custom User-Agents: `fetch_imf` and news feeds with `custom_ua=False` (RBA) deliberately send the `requests` default. Everything else sends one.
- FRED serves only about 3 years of ICE BofA OAS (`BAML*`) history; use Moody's `BAA10Y`/`AAA10Y` for long-history work.
