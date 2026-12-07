"""Asset allocation by tax/asset class and by category."""
from __future__ import annotations

from collections import defaultdict


def asset_bucket(kind: str, category: str | None) -> str:
    if kind == "equity":
        return "equity"
    c = category or "unclassified"
    head = c.split(".")[0]
    if c in ("other.gold_etf", "other.silver_etf"):
        return "commodities"
    if c in ("other.fof_overseas", "other.etf_overseas"):
        return "international"
    if head in ("equity", "debt", "hybrid"):
        return head
    return "other"


def allocation(positions: list[dict]) -> dict:
    """positions: [{kind, category, value}] -> {'by_asset': {..}, 'by_category': {..}} as fractions."""
    total = sum(p.get("value") or 0 for p in positions) or 1.0
    a, c = defaultdict(float), defaultdict(float)
    for p in positions:
        v = p.get("value") or 0.0
        a[asset_bucket(p["kind"], p.get("category"))] += v
        c[p.get("category") or ("stock" if p["kind"] == "equity" else "unclassified")] += v
    frac = lambda d: {k: round(v / total, 4) for k, v in sorted(d.items(), key=lambda x: -x[1])}  # noqa: E731
    return {"total_value": round(total, 2), "by_asset": frac(a), "by_category": frac(c)}
