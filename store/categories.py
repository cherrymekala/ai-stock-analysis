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
    # hybrid
    "conservative hybrid fund": "hybrid.conservative",
    "balanced hybrid fund": "hybrid.balanced",
    "aggressive hybrid fund": "hybrid.aggressive",
    "dynamic asset allocation or balanced advantage": "hybrid.baf",
    "balanced advantage fund": "hybrid.baf",
    "multi asset allocation": "hybrid.multi_asset",
    "arbitrage fund": "hybrid.arbitrage",
    "equity savings": "hybrid.equity_savings",
    # solution oriented (discontinued in 2026, kept for history)
    "retirement fund": "solution.retirement",
    "children's fund": "solution.children",
    "childrens fund": "solution.children",
    # other
    "index funds": "other.index",
    "index fund": "other.index",
    "other  etfs": "other.etf",
    "other etfs": "other.etf",
    "gold etf": "other.gold_etf",
    "fof domestic": "other.fof_domestic",
    "fof overseas": "other.fof_overseas",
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


def classify(header: str) -> str:
    """Map an AMFI category header to the internal enum."""
    group, sub = split_header(header)
    if LIFE_CYCLE.search(sub) or LIFE_CYCLE.search(group):
        return "lifecycle.target_date"
    key = re.sub(r"\s+", " ", sub.lower()).strip()
    if key in CATEGORY_MAP:
        return CATEGORY_MAP[key]
    if key.replace("  ", " ") in CATEGORY_MAP:
        return CATEGORY_MAP[key.replace("  ", " ")]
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
