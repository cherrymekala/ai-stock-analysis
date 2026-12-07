"""SEBI mutual fund categories, versioned by date.

AMFI's NAVAll.txt publishes a category header such as
"Open Ended Schemes(Equity Scheme - Flexi Cap Fund)". SEBI replaced the 2017
categorisation with a new framework by circular dated 26 Feb 2026; several
categories were renamed or split and re-filed headers began appearing from
mid-July 2026. Peer groups must therefore be built from the internal enum,
never from the raw string, and comparisons across the boundary go through
ALIASES.

Keep this table in code (not in a prompt) and extend it when AMFI publishes a
header the parser has not seen: unknown headers map to 'unclassified' and are
reported by the daily health check.
"""
from __future__ import annotations

import re
from datetime import date

FRAMEWORK_2026_EFFECTIVE = date(2026, 7, 17)

# raw sub-category (text after "Scheme - ") -> internal enum
CATEGORY_MAP: dict[str, str] = {
    # equity
    "large cap fund": "equity.large_cap",
    "large & mid cap fund": "equity.large_mid_cap",
    "mid cap fund": "equity.mid_cap",
    "small cap fund": "equity.small_cap",
    "multi cap fund": "equity.multi_cap",
    "flexi cap fund": "equity.flexi_cap",
    "focused fund": "equity.focused",
    "value fund": "equity.value",
    "contra fund": "equity.contra",
    "dividend yield fund": "equity.dividend_yield",
    "elss": "equity.elss",
    "elss- tax saver fund": "equity.elss",               # 2026 wording
    "elss - tax saver fund": "equity.elss",
    "sectoral/ thematic": "equity.sectoral_thematic",   # pre-2026: one category
    "sectoral fund": "equity.sectoral",                 # 2026 framework
    "thematic fund": "equity.thematic",
    # debt
    "overnight fund": "debt.overnight",
    "liquid fund": "debt.liquid",
    "ultra short duration fund": "debt.ultra_short",
    "low duration fund": "debt.low_duration",
    "money market fund": "debt.money_market",
    "short duration fund": "debt.short_term",           # renamed in 2026
    "short term fund": "debt.short_term",
    "medium duration fund": "debt.medium_duration",
    "medium to long duration fund": "debt.medium_long_duration",
    "long duration fund": "debt.long_duration",
    "dynamic bond": "debt.dynamic",                     # renamed in 2026
    "dynamic term fund": "debt.dynamic",
    "corporate bond fund": "debt.corporate_bond",
    "credit risk fund": "debt.credit_risk",
    "banking and psu fund": "debt.banking_psu",
    "gilt fund": "debt.gilt",
    "gilt fund with 10 year constant duration": "debt.gilt_10y",
    "floater fund": "debt.floater",
    # 2026 wording under "Income/Debt Oriented Schemes - ..."
    "10-year constant maturity gilt fund": "debt.gilt_10y",
    "banking and psu debt fund": "debt.banking_psu",
    "floating interest rates fund": "debt.floater",
    "long term fund": "debt.long_duration",
    "medium term fund": "debt.medium_duration",
    "medium to long term fund": "debt.medium_long_duration",
    "ultra short term fund": "debt.ultra_short",
    "ultra short to short term fund": "debt.low_duration",
    "fixed term plan": "debt.fixed_term",
    "other debt scheme": "debt.other",
    # hybrid
    "conservative hybrid fund": "hybrid.conservative",
    "balanced hybrid fund": "hybrid.balanced",
    "aggressive hybrid fund": "hybrid.aggressive",
    "dynamic asset allocation or balanced advantage": "hybrid.baf",
    "balanced advantage fund": "hybrid.baf",
    "multi asset allocation": "hybrid.multi_asset",
    "arbitrage fund": "hybrid.arbitrage",
    "equity savings": "hybrid.equity_savings",
    "balanced advantage fund/ dynamic asset allocation": "hybrid.baf",   # 2026 wording
    "equity savings fund": "hybrid.equity_savings",
    "multi asset allocation fund": "hybrid.multi_asset",
    # solution oriented (discontinued in 2026, kept for history)
    "retirement fund": "solution.retirement",
    "children's fund": "solution.children",
    "childrens' fund": "solution.children",
    "childrens fund": "solution.children",
    # other
    "index funds": "other.index",
    "index fund": "other.index",
    "other  etfs": "other.etf",
    "other etfs": "other.etf",
    "gold etf": "other.gold_etf",
    "fof domestic": "other.fof_domestic",
    "fof overseas": "other.fof_overseas",
    # 2026 wording: index funds and ETFs now name their asset class
    "equity funds": "equity.index",                   # "Index Funds - Equity Funds"
    "debt funds": "debt.index",
    "hybrid fund": "hybrid.index",
    "equity etf": "equity.etf",
    "debt etf": "debt.etf",
    "hybrid etf": "hybrid.etf",
    "etfs investing overseas": "other.etf_overseas",
    "other etf": "other.etf",
    "silver etf": "other.silver_etf",
    "fund of funds scheme (domestic)": "other.fof_domestic",
    "fund of funds investing overseas": "other.fof_overseas",
}

# Headers with no " - " sub-category: pre-2018 open-ended labels and closed-ended /
# interval schemes. Keyed on (scheme type, group); closed-ended and interval funds
# get their own categories because they cannot take new money like open-ended peers.
GROUP_ONLY: dict[tuple[str, str], str] = {
    ("open", "gilt"): "debt.gilt",
    ("open", "income"): "debt.legacy",
    ("open", "growth"): "equity.legacy",
    ("close", "elss"): "equity.elss_closed",
    ("close", "growth"): "equity.closed_end",
    ("close", "income"): "debt.closed_end",
    ("interval", "income"): "debt.interval",
}

LIFE_CYCLE = re.compile(r"life\s*cycle", re.I)

# Peer groups that are the same thing under both frameworks.
ALIASES = {"equity.sectoral_thematic": {"equity.sectoral", "equity.thematic"}}

ASSET_CLASS = {"equity": "equity", "debt": "debt", "hybrid": "hybrid",
               "solution": "hybrid", "other": "other", "lifecycle": "hybrid"}


def split_header(header: str) -> tuple[str, str]:
    """'Open Ended Schemes(Equity Scheme - Flexi Cap Fund)' -> ('Equity Scheme', 'Flexi Cap Fund')."""
    m = re.search(r"\((.*)\)\s*$", header.strip())
    inner = m.group(1) if m else header
    if " - " in inner:
        group, sub = inner.split(" - ", 1)
        return group.strip(), sub.strip()
    return inner.strip(), ""


def _norm(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'")   # curly apostrophes
    return re.sub(r"\s+", " ", text.lower()).strip()


def _scheme_type(header: str) -> str:
    h = header.lower()
    if h.startswith("close"):
        return "close"
    if h.startswith("interval"):
        return "interval"
    return "open"


def classify(header: str) -> str:
    """Map an AMFI category header to the internal enum."""
    group, sub = split_header(header)
    if LIFE_CYCLE.search(sub) or LIFE_CYCLE.search(group):
        return "lifecycle.target_date"
    stype = _scheme_type(header)
    key = _norm(sub)
    if key in CATEGORY_MAP:
        cat = CATEGORY_MAP[key]
        if stype == "close" and key == "fixed term plan":
            return cat
        if stype in ("close", "interval") and not cat.endswith(("closed_end", "interval")):
            # A closed-ended "Other Debt Scheme" or similar: keep the asset class,
            # mark it closed so it never lands in an open-ended peer group.
            return cat.split(".", 1)[0] + (".interval" if stype == "interval" else ".closed_end")
        return cat
    if not key:
        return GROUP_ONLY.get((stype, _norm(group)), "unclassified")
    return "unclassified"


def asset_class(category: str) -> str:
    return ASSET_CLASS.get(category.split(".", 1)[0], "other")


def same_peer_group(a: str, b: str) -> bool:
    if a == b:
        return True
    for old, new in ALIASES.items():
        if (a == old and b in new) or (b == old and a in new):
            return True
    return False
