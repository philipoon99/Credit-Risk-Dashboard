"""Feeds and ranking rules for the daily credit-news page.

Only primary sources (central banks, regulators, governments) and established newsrooms
are listed. Add a feed by appending to ``FEEDS``; tune relevance in ``TOPICS``.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Feed:
    key: str
    outlet: str             # shown to the user; feeds of one outlet count as one source
    category: str           # one of CATEGORIES
    url: str
    tz: str = "UTC"         # used only when the feed's timestamps carry no timezone
    fmt: str = "xml"        # xml (RSS / RDF / Atom) | hkma (JSON API)
    custom_ua: bool = True  # False: the site rejects custom User-Agent strings


CATEGORIES = ["Central bank", "Regulator", "Government", "Newsroom", "Crypto newsroom"]
OFFICIAL = set(CATEGORIES[:3])

FEEDS: list[Feed] = [
    # --- Central banks --------------------------------------------------------
    Feed("fed", "Federal Reserve", "Central bank", "https://www.federalreserve.gov/feeds/press_all.xml"),
    Feed("ecb", "European Central Bank", "Central bank", "https://www.ecb.europa.eu/rss/press.html"),
    Feed("boe", "Bank of England", "Central bank", "https://www.bankofengland.co.uk/rss/news"),
    Feed("boj", "Bank of Japan", "Central bank", "https://www.boj.or.jp/en/rss/whatsnew.xml", "Asia/Tokyo"),
    Feed("snb", "Swiss National Bank", "Central bank", "https://www.snb.ch/public/en/rss/pressrel", "Europe/Zurich"),
    Feed("boc", "Bank of Canada", "Central bank", "https://www.bankofcanada.ca/content_type/press-releases/feed/"),
    Feed("rba", "Reserve Bank of Australia", "Central bank",
         "https://www.rba.gov.au/rss/rss-cb-media-releases.xml", "Australia/Sydney", custom_ua=False),
    Feed("hkma", "Hong Kong Monetary Authority", "Central bank",
         "https://api.hkma.gov.hk/public/press-releases?lang=en", "Asia/Hong_Kong", fmt="hkma"),
    Feed("rbi", "Reserve Bank of India", "Central bank", "https://www.rbi.org.in/pressreleases_rss.xml", "Asia/Kolkata"),
    Feed("bok", "Bank of Korea", "Central bank",
         "https://www.bok.or.kr/eng/bbs/E0000634/news.rss?menuNo=400069", "Asia/Seoul"),
    # --- Regulators and standard setters --------------------------------------
    Feed("bis", "BIS / Basel Committee", "Regulator", "https://www.bis.org/doclist/all_pressrels.rss"),
    Feed("fsb", "Financial Stability Board", "Regulator", "https://www.fsb.org/feed/"),
    Feed("sec", "US SEC", "Regulator", "https://www.sec.gov/news/pressreleases.rss"),
    Feed("cftc", "US CFTC", "Regulator", "https://www.cftc.gov/RSS/RSSGP/rssgp.xml"),
    Feed("fdic", "US FDIC", "Regulator", "https://public.govdelivery.com/topics/USFDIC_26/feed.rss"),
    Feed("occ", "US OCC", "Regulator", "https://www.occ.gov/rss/occ_news.xml"),
    Feed("pra", "UK PRA", "Regulator", "https://www.bankofengland.co.uk/rss/prudential-regulation-publications"),
    Feed("esma", "ESMA", "Regulator", "https://www.esma.europa.eu/rss.xml"),
    # --- Governments ----------------------------------------------------------
    Feed("whitehouse", "White House", "Government", "https://www.whitehouse.gov/news/feed/"),
    Feed("bea", "US Bureau of Economic Analysis", "Government", "https://apps.bea.gov/rss/rss.xml", "America/New_York"),
    Feed("ec", "European Commission", "Government", "https://ec.europa.eu/commission/presscorner/api/rss?language=en"),
    Feed("hmt", "HM Treasury", "Government", "https://www.gov.uk/government/organisations/hm-treasury.atom"),
    # --- Newsrooms ------------------------------------------------------------
    Feed("cnbc_econ", "CNBC", "Newsroom", "https://www.cnbc.com/id/20910258/device/rss/rss.html"),
    Feed("cnbc_fin", "CNBC", "Newsroom", "https://www.cnbc.com/id/10000664/device/rss/rss.html"),
    Feed("ft_global", "Financial Times", "Newsroom", "https://www.ft.com/global-economy?format=rss"),
    Feed("ft_markets", "Financial Times", "Newsroom", "https://www.ft.com/markets?format=rss"),
    Feed("wsj", "Wall Street Journal", "Newsroom", "https://feeds.content.dowjones.io/public/rss/RSSMarketsMain"),
    Feed("bbc", "BBC", "Newsroom", "https://feeds.bbci.co.uk/news/business/rss.xml"),
    Feed("st", "The Straits Times", "Newsroom", "https://www.straitstimes.com/news/business/rss.xml", "Asia/Singapore"),
    Feed("bt_fin", "The Business Times", "Newsroom", "https://www.businesstimes.com.sg/rss/banking-finance", "Asia/Singapore"),
    Feed("bt_sg", "The Business Times", "Newsroom", "https://www.businesstimes.com.sg/rss/singapore", "Asia/Singapore"),
    Feed("coindesk", "CoinDesk", "Crypto newsroom", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
]
FEED_BY_KEY = {f.key: f for f in FEEDS}


@dataclass(frozen=True)
class Topic:
    name: str
    weight: float       # 1-5: how directly this kind of event feeds into credit risk
    pattern: str        # case-insensitive regex
    why: str            # transmission channel shown beside the story


TOPICS: list[Topic] = [
    Topic("Policy rates", 5,
          r"\b(policy|interest|base|cash|repo|overnight|key|lending|fed(eral)? funds|discount) rates?\b|\bbasis points\b|\bbps\b"
          r"|\brate[- ](hike|cut|rise|increase|decision)s?\b|\b(raise|hike|cut|hold|lower)s? rates\b|\bfomc\b"
          r"|\bmonetary policy (decision|statement|meeting|report|summary)",
          "Changes borrowers' debt-service cost and refinancing terms, and the discount rate on credit assets."),
    Topic("Bank stress", 5,
          r"\bbank (failure|run|collapse|rescue|bailout)s?\b|\bbail-?(out|in)s?\b|\bdeposit (flight|outflow|run)s?\b"
          r"|\b(regulators?|fdic) (closes|seizes)\b|\breceivership\b|\bemergency (lending|liquidity)\b"
          r"|\b(bank(ing)?|fed|ecb|eba|supervisory)\W+(\w+\W+)?stress tests?\b|\bstress test results?\b"
          r"|\bbank(ing)? (shares?|stocks?|sector)? ?(sell-?off|rout|slump|plunge)\b|\bproblem banks?\b",
          "Weak banks tighten lending and can transmit losses to counterparties and funding markets."),
    Topic("Defaults & downgrades", 5,
          r"\bdefault(s|ed|ing)?\b|\bbankrupt(cy|cies)?\b|\binsolven(t|cy|cies)\b|\bchapter 11\b|\bdowngrad(e|es|ed|ing)\b"
          r"|\bdistressed (debt|exchange)|\brestructur(e|es|ing) (its )?debt|\bdebt restructuring\b|\b(bad|risky|troubled) loans?\b"
          r"|\b(bond|note)holders?\b|\bcreditors?\b"
          r"|\bnon-?performing\b|\bdelinquenc(y|ies)\b|\bcharge-?offs?\b|\bwrite-?(off|down)s?\b|\bloan loss(es)?\b",
          "Direct evidence of credit deterioration: feeds PDs, rating migration and recovery assumptions."),
    Topic("Credit markets & liquidity", 4,
          r"\b(credit|corporate bond|bond|yield) spreads?\b|\bprivate credit\b|\bhigh[- ]yield\b|\bjunk bonds?\b"
          r"|\bleveraged (loan|finance|buyout)s?\b|\bcorporate (bond|debt)s?\b|\bbond (sell-?off|rout|yields?)\b"
          r"|\btreasury yields?\b|\bquantitative (easing|tightening)\b|\bbalance sheet (runoff|reduction)\b|\bliquidity (crunch|squeeze|facility)\b|\bsystemic risk\b|\bfinancial stability\b"
          r"|\bnon-?bank financial\b|\bborrowing costs?\b",
          "Moves credit spreads and market access, which sets refinancing risk for leveraged borrowers."),
    Topic("Prudential regulation", 4,
          r"\bbasel\b|\bcapital (requirement|framework|rule|buffer|standard|ratio)s?\b|\bregulatory capital\b|\bleverage ratio\b"
          r"|\bcountercyclical\b|\brisk[- ]weight(s|ed)?\b|\bliquidity (coverage|requirement|rule)s?\b|\bprudential\b"
          r"|\bloan-to-value\b|\blending (standard|rule|curb|limit)s?\b|\bdeposit (insurance|protection)\b",
          "Changes how much capital banks hold against loans, and so credit supply and pricing."),
    Topic("Macro data", 3,
          r"\binflation\b|\bcpi\b|\b(consumer|wholesale|producer) prices?\b|\bunemployment\b|\bjobless\b|\bpayrolls?\b|\bwage growth\b"
          r"|\bgdp\b|\bgross domestic product\b|\brecession\b|\beconom(y|ic) (growth|slowdown|contraction|shows|shrinks|contracts|weak\w*)\b"
          r"|\bretail sales\b|\bindustrial (output|production)\b|\bexports? (growth|fall|rise|drop)\w*\b|\btankan\b|\bbusiness sentiment\b|\bdeflation\b|\bgrowth forecasts?\b",
          "Growth, jobs and inflation drive default rates (they are inputs to the stress-testing model)."),
    Topic("Sovereign & fiscal", 3,
          r"\bsovereign (debt|rating|default|bond)s?\b|\bgovernment (debt|borrowing|shutdown|bonds?)\b|\bdebt ceiling\b|\b(budget|fiscal) (deficit|deal|rule|plan|bill|crisis)s?\b"
          r"|\bgilts?\b|\beu-bonds?\b|\bstimulus\b|\b(tax|spending) (cut|hike|rise|bill|package)s?\b|\bimf (programme|program|loan|bailout)\b|\bcapital controls\b",
          "Affects sovereign risk and the rate floor for every domestic borrower."),
    Topic("Trade, sanctions & geopolitics", 3,
          r"\btariffs?\b|\bsanction(s|ed)\b|\btrade (war|deal|agreement|tension|restriction)s?\b|\bexport (control|ban|curb)s?\b|\bembargo\b|\binvasion\b|\bblockade\b|\bceasefire\b|\bmilitary strikes?\b",
          "Hits revenues, supply chains and cross-border payment capacity of exposed borrowers."),
    Topic("Market stress", 3,
          r"\bsell-?off\b|\bmarket (rout|turmoil|crash)\b|\b(stocks?|shares|indexe?s|markets?) (sinks?|slumps?|plunges?|tumbles?|crash\w*)\b|\bcontagion\b|\brisk-off\b|\bmargin calls?\b",
          "Falling equity values and risk aversion raise market-implied default risk and close funding windows."),
    Topic("Property & households", 3,
          r"\b(commercial real estate|property (market|developer|crisis|price|loan)s?|developers?' debt|house prices?|housing market|mortgages?|office (loan|vacanc)\w*)\b"
          r"|\bconsumer (credit|debt)\b|\bhousehold debt\b|\bcar[- ](finance|loans?)\b|\bcredit card (debt|delinquenc)\w*\b",
          "Property values and household budgets drive collateral recovery and retail loan losses."),
    Topic("Crypto & digital assets", 3,
          r"\bcrypto\w*\b|\bstablecoins?\b|\bbitcoin\b|\bether(eum)?\b|\bdigital assets?\b|\btokeni[sz]\w+\b|\bdefi\b",
          "Matters to credit through leverage, stablecoin reserves held in Treasuries and deposits, and bank exposures."),
    Topic("Energy & commodities", 2,
          r"\b(oil|crude|brent|gas|energy|commodity) (prices?|shock|crisis|supply|slump|surge)\b|\bopec\+?(?!\w)",
          "Input-cost and revenue shock for energy, transport and manufacturing borrowers."),
]
TOPIC_BY_NAME = {t.name: t for t in TOPICS}

# A concrete decision or event outranks commentary on the same subject.
ACTION = (r"\b(raises?|hikes?|cuts?|lowers?|holds?|keeps?|maintains?|leaves?|increases?|reduces?|adjust(s|ment)?|approves?|adopts?|finali[sz]es?"
          r"|final rules?|issues? (final|fomc|new)|proposes?|bans?|imposes?|lifts?|launches emergency|files? for|collapses?|defaults?|downgrades?"
          r"|fines?|seizes?|suspends?|halts?|plunges?|slumps?|tumbles?|falls?|fell|surges?|soars?|misses|ditches|scraps|scrapped|sinks?|signs|sues?|shrinks|contracts)\b")

# Routine or off-topic items, matched on the title.
NOISE = (r"\btransparency data\b|\bspecial advisers\b|\bgifts\b|\bbanknotes?\b|\bcommemorative\b|\bvacanc(y|ies)\b|\bappoint(s|ed|ment|ments)\b|\bcall for papers\b|\bdeposit insurance applications?\b"
         r"|\bgovernor.s challenge\b|\bworkshop\b|\bpresidential message\b|\bproclamation\b|\btender results?\b|\bauction results?\b"
         r"|\bmoney market operations\b|\b(former|ex-) ?employees?\b|\bpodcast\b|\bquiz\b|\bhow to\b|\bbest (credit cards|savings|mortgage)\b"
         r"|\bfraudulent (website|bank)|\bscams?\b|\bphishing\b|\bwe wish you\b|\bdaily debrief\b|\bdaily news\b|\bmedia advisory\b")

CORROBORATION_CAP = 2.0
IMPACT_BANDS = [(6.0, "High"), (4.0, "Medium"), (0.0, "Low")]   # minimum score -> label
