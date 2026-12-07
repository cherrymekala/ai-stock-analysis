"""Deterministic eligibility rules and goal buckets. Every exclusion and every
gap in the data carries a reason code; nothing is silently dropped."""
from __future__ import annotations

from datetime import date

DEFAULT_RULES = {"aum_floor_cr": 500, "min_manager_years": 3, "satellite_cap": 0.30,
                 "band_abs_pp": 5, "band_rel": 0.25}

# Which categories feed which goal bucket, and which ones we suggest new money into.
CORE = {"equity.index", "equity.etf", "equity.flexi_cap", "equity.large_cap", "equity.large_mid_cap",
        "equity.multi_cap", "equity.elss", "hybrid.aggressive", "hybrid.baf", "hybrid.multi_asset",
        "hybrid.equity_savings"}
DEBT_LIQUID_PREFIX = ("debt.",)
DEBT_LIQUID_EXTRA = {"hybrid.arbitrage", "hybrid.conservative"}
CANDIDATE_CATEGORIES = {
    "core": ["equity.flexi_cap", "equity.large_cap", "equity.large_mid_cap"],
    "satellite": ["equity.mid_cap", "equity.small_cap"],
    "debt_liquid": ["debt.liquid", "debt.money_market"],
}


# Riskometer ceiling per goal bucket (1 low .. 6 very high). Every equity fund
# is rated 6, so a single profile-wide cap would ban equity outright; the
# profile controls risk through the bucket weights instead, and the ceiling
# guards the buckets that must stay safe.
BUCKET_RISKOMETER_CAP = {"core": 6, "satellite": 6, "debt_liquid": 3}


def rules_with_defaults(rules: dict | None) -> dict:
    return {**DEFAULT_RULES, **(rules or {})}


def bucket_of(kind: str, category: str | None) -> str:
    if kind == "equity":
        return "satellite"
    c = category or ""
    if c in CORE:
        return "core"
    if c.startswith(DEBT_LIQUID_PREFIX) or c in DEBT_LIQUID_EXTRA:
        return "debt_liquid"
    if c.startswith("equity."):
        return "satellite"
    return "other"


def check_fund(meta: dict | None, profile, as_of: date, rules: dict,
               bucket: str | None = None) -> tuple[bool, list[str]]:
    """Return (eligible, reason codes). Missing data never excludes; it is flagged.
    The riskometer ceiling is the bucket's (BUCKET_RISKOMETER_CAP), falling back to
    the profile's for funds outside a known bucket."""
    meta = meta or {}
    reasons: list[str] = []
    ok = True
    aum = meta.get("aum_cr")
    if aum is None:
        reasons.append("DATA_MISSING_AUM")
    elif aum < rules["aum_floor_cr"]:
        ok = False
        reasons.append("EXCLUDED_AUM_BELOW_FLOOR")
    since = meta.get("manager_since")
    if since is None:
        reasons.append("DATA_MISSING_MANAGER")
    elif (as_of - since).days / 365.25 < rules["min_manager_years"]:
        ok = False
        reasons.append("EXCLUDED_MANAGER_TENURE")
    rm = meta.get("riskometer")
    if rm is None:
        reasons.append("DATA_MISSING_RISKOMETER")
    elif rm > BUCKET_RISKOMETER_CAP.get(bucket, profile.riskometer_cap):
        ok = False
        reasons.append("EXCLUDED_RISKOMETER_ABOVE_BUCKET" if bucket in BUCKET_RISKOMETER_CAP
                       else "EXCLUDED_RISKOMETER_ABOVE_PROFILE")
    return ok, reasons
