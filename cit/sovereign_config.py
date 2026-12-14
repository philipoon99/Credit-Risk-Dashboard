"""Countries, indicators and scoring anchors for the Asia sovereign risk module.

Scoring is deliberately simple and auditable: every indicator maps linearly from a
"low-risk" anchor (score 0) to a "high-risk" anchor (score 100), clipped. Anchors are
judgement calls informed by common rules of thumb (e.g. Basel's 10pp credit-gap
threshold, the IMF's ~3 months-of-imports reserve floor); change them here.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Country:
    iso3: str
    iso2: str
    name: str
    fx_fred: str | None = None      # FRED series for local currency per USD
    fx_invert: bool = False         # True if the FRED series is USD per local currency
    fx_monthly: bool = False
    yield_10y_fred: str | None = None


COUNTRIES: list[Country] = [
    Country("SGP", "SG", "Singapore", "DEXSIUS"),
    Country("MYS", "MY", "Malaysia", "DEXMAUS"),
    Country("IDN", "ID", "Indonesia", "CCUSMA02IDM618N", fx_monthly=True),
    Country("THA", "TH", "Thailand", "DEXTHUS"),
    Country("PHL", "PH", "Philippines"),                    # FX from World Bank (annual)
    Country("VNM", "VN", "Vietnam"),                        # FX from World Bank (annual)
    Country("CHN", "CN", "China", "DEXCHUS"),
    Country("IND", "IN", "India", "DEXINUS"),
    Country("JPN", "JP", "Japan", "DEXJPUS", yield_10y_fred="IRLTLT01JPM156N"),
    Country("KOR", "KR", "South Korea", "DEXKOUS", yield_10y_fred="IRLTLT01KRM156N"),
    Country("HKG", "HK", "Hong Kong SAR", "DEXHKUS"),
    Country("AUS", "AU", "Australia", "DEXUSAL", fx_invert=True, yield_10y_fred="IRLTLT01AUM156N"),
    Country("USA", "US", "United States (benchmark)", yield_10y_fred="DGS10"),
]
COUNTRY_BY_ISO3 = {c.iso3: c for c in COUNTRIES}
ISO2_TO_ISO3 = {c.iso2: c.iso3 for c in COUNTRIES}
NAME = {c.iso3: c.name for c in COUNTRIES}


@dataclass(frozen=True)
class Indicator:
    key: str
    name: str
    source: str          # imf | wb | bis | derived
    code: str
    units: str
    pillar: str          # Fiscal | External | Macro | Financial | None (context only)
    low_risk: float | None = None
    high_risk: float | None = None


INDICATORS: list[Indicator] = [
    # Fiscal
    Indicator("gov_debt", "General government gross debt", "imf", "GGXWDG_NGDP", "% of GDP", "Fiscal", 30, 120),
    Indicator("fiscal_balance", "General government net lending/borrowing", "imf", "GGXCNL_NGDP", "% of GDP", "Fiscal", 2, -8),
    Indicator("interest_revenue", "Interest payments", "wb", "GC.XPN.INTP.RV.ZS", "% of revenue", "Fiscal", 3, 25),
    # External
    Indicator("current_account", "Current account balance", "imf", "BCA_NGDPD", "% of GDP", "External", 5, -6),
    Indicator("reserves_months", "Total reserves", "wb", "FI.RES.TOTL.MO", "months of imports", "External", 12, 3),
    Indicator("external_debt", "External debt stocks", "wb", "DT.DOD.DECT.GN.ZS", "% of GNI", "External", 20, 80),
    Indicator("fx_depreciation", "Currency depreciation vs USD (annual average, y/y)", "derived", "", "%", "External", -5, 15),
    # Macro
    Indicator("gdp_growth", "Real GDP growth", "imf", "NGDP_RPCH", "%", "Macro", 4, -2),
    Indicator("inflation_gap", "Inflation distance from 2.5%", "derived", "", "pp", "Macro", 0, 8),
    # Financial (private-sector leverage)
    Indicator("credit_gap", "Credit-to-GDP gap (BIS)", "bis", "WS_CREDIT_GAP", "pp", "Financial", -5, 10),
    Indicator("dsr_gap", "Private debt service ratio vs own average (BIS)", "derived", "", "pp", "Financial", 0, 4),
    # Context only (not scored directly)
    Indicator("inflation", "Consumer price inflation", "imf", "PCPIPCH", "%", "None"),
    Indicator("dsr", "Private non-financial debt service ratio (BIS)", "bis", "WS_DSR", "% of income", "None"),
    Indicator("policy_rate", "Central bank policy rate (BIS)", "bis", "WS_CBPOL", "%", "None"),
    Indicator("fx_official", "Official exchange rate (World Bank)", "wb", "PA.NUS.FCRF", "LCU per USD", "None"),
    Indicator("revenue_gdp", "Central government revenue (excl. grants)", "wb", "GC.REV.XGRT.GD.ZS", "% of GDP", "None"),
]
INDICATOR_BY_KEY = {i.key: i for i in INDICATORS}
PILLARS = ["Fiscal", "External", "Macro", "Financial"]
DEFAULT_WEIGHTS = {"Fiscal": 0.35, "External": 0.30, "Macro": 0.15, "Financial": 0.20}

# Bands for the composite score. This is a model-implied risk band, NOT a credit rating.
RISK_BANDS = [(20, "Very low"), (35, "Low"), (50, "Moderate"), (65, "Elevated"), (101, "High")]

# Context a scorecard cannot see. Shown beside the numbers so headline ratios are not misread.
ANALYST_NOTES = {
    "SGP": "Singapore's gross debt is not used to fund deficits: Singapore Government Securities are issued "
           "to develop the bond market and to invest CPF savings, and the government holds large net assets "
           "and runs fiscal surpluses. Gross debt/GDP therefore overstates risk; the fiscal-balance and "
           "interest indicators are more informative. As a trade and re-export hub with very large gross imports, "
           "Singapore also looks weaker than it is on reserves in months of imports. MAS sets policy through the exchange rate (S$NEER), "
           "so there is no policy interest rate.",
    "JPN": "Very high gross debt is largely held domestically and in yen, and Japan is a large net external "
           "creditor. Sensitivity to rising yields (interest/revenue) is the key watchpoint.",
    "HKG": "As a trade hub, reserves in months of imports understate Hong Kong's buffers. "
           "The Hong Kong dollar is pegged to the US dollar (Linked Exchange Rate System), so FX moves and "
           "interest rates follow the US. Government debt is low and fiscal reserves are large.",
    "CHN": "Headline government debt excludes much local-government financing-vehicle (LGFV) borrowing; "
           "broader IMF 'augmented' debt measures are considerably higher.",
    "USA": "Included as a benchmark; it issues the global reserve currency, so its FX and external "
           "indicators are not comparable with the others.",
}
