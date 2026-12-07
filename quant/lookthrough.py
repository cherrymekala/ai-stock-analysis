"""Look-through exposure: what you actually own once funds are opened up."""
from __future__ import annotations

from collections import defaultdict


def lookthrough(positions: list[dict], fund_holdings: dict[int, list[dict]]) -> dict:
    """positions: [{kind, isin, scheme_code, name, value}].
    fund_holdings: scheme_code -> [{isin, name, sector, asset_class, weight}].
    Direct equities count fully; funds are spread by disclosed weights, and the
    undisclosed remainder stays as 'unknown:<scheme_code>'."""
    by_security: dict[str, float] = defaultdict(float)
    names: dict[str, str] = {}
    by_sector: dict[str, float] = defaultdict(float)
    missing = []
    for p in positions:
        v = p.get("value") or 0.0
        if p["kind"] == "equity":
            by_security[p["isin"]] += v
            names[p["isin"]] = p.get("name") or p["isin"]
            by_sector[p.get("sector") or "unknown"] += v
            continue
        rows = fund_holdings.get(p.get("scheme_code") or -1)
        if not rows:
            missing.append(p.get("name") or p["isin"])
            by_security[f"unknown:{p.get('scheme_code')}"] += v
            by_sector["unknown"] += v
            continue
        covered = 0.0
        for h in rows:
            by_security[h["isin"]] += v * h["weight"]
            names[h["isin"]] = h.get("name") or h["isin"]
            by_sector[h.get("sector") or "unknown"] += v * h["weight"]
            covered += h["weight"]
        if covered < 0.999:
            by_security[f"unknown:{p.get('scheme_code')}"] += v * (1 - covered)
            by_sector["unknown"] += v * (1 - covered)
    total = sum(by_security.values()) or 1.0
    top = sorted(by_security.items(), key=lambda x: -x[1])
    return {"securities": [(names.get(i, i), round(v, 2), round(v / total, 4)) for i, v in top],
            "sectors": {s: round(v / total, 4) for s, v in sorted(by_sector.items(), key=lambda x: -x[1])},
            "funds_without_disclosure": missing}
