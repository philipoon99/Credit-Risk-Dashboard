"""Series catalogue and project paths.

Every series is pulled from FRED's public CSV endpoint (no API key needed).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "credit_terminal.sqlite"
PORTFOLIO_PATH = DATA_DIR / "sample_portfolio.csv"

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"


@dataclass(frozen=True)
class Series:
    id: str
    name: str
    group: str
    freq: str          # D, W, M, Q
    units: str
    # Max days between the last observation and today before data quality flags it stale.
    stale_after_days: int


SERIES: list[Series] = [
    # --- Rates & yield curve -------------------------------------------------
    Series("DGS3MO", "3-Month Treasury yield", "rates", "D", "%", 10),
    Series("DGS2", "2-Year Treasury yield", "rates", "D", "%", 10),
    Series("DGS5", "5-Year Treasury yield", "rates", "D", "%", 10),
    Series("DGS10", "10-Year Treasury yield", "rates", "D", "%", 10),
    Series("DGS30", "30-Year Treasury yield", "rates", "D", "%", 10),
    Series("T10Y2Y", "10Y minus 2Y Treasury spread", "rates", "D", "pp", 10),
    Series("T10Y3M", "10Y minus 3M Treasury spread", "rates", "D", "pp", 10),
    Series("FEDFUNDS", "Effective Fed Funds rate", "rates", "M", "%", 70),
    # --- Corporate credit spreads -------------------------------------------
    Series("BAA10Y", "Moody's Baa yield minus 10Y Treasury", "spreads", "D", "pp", 10),
    Series("AAA10Y", "Moody's Aaa yield minus 10Y Treasury", "spreads", "D", "pp", 10),
    # ICE BofA OAS: FRED only distributes the most recent ~3 years.
    Series("BAMLC0A0CM", "ICE BofA US IG corporate OAS", "spreads", "D", "pp", 10),
    Series("BAMLC0A4CBBB", "ICE BofA US BBB corporate OAS", "spreads", "D", "pp", 10),
    Series("BAMLH0A0HYM2", "ICE BofA US High Yield OAS", "spreads", "D", "pp", 10),
    # --- Macro ----------------------------------------------------------------
    Series("GDPC1", "Real GDP (chained 2017 $bn, SAAR)", "macro", "Q", "$bn", 200),
    Series("UNRATE", "Unemployment rate", "macro", "M", "%", 70),
    Series("CPIAUCSL", "CPI, all urban consumers", "macro", "M", "index", 70),
    Series("USREC", "NBER recession indicator", "macro", "M", "0/1", 70),
    # --- Credit conditions ----------------------------------------------------
    Series("DRBLACBS", "Delinquency rate, business loans", "credit", "Q", "%", 200),
    Series("CORBLACBS", "Charge-off rate, business loans", "credit", "Q", "%", 200),
    Series("DRCCLACBS", "Delinquency rate, credit card loans", "credit", "Q", "%", 200),
    Series("DRTSCILM", "SLOOS: net % banks tightening C&I standards (large/mid firms)", "credit", "Q", "net %", 200),
    Series("TOTCI", "Commercial & industrial loans, all banks", "credit", "W", "$bn", 21),
]

SERIES_BY_ID = {s.id: s for s in SERIES}
