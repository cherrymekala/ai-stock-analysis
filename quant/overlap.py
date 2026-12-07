"""Portfolio overlap between two funds' disclosed holdings."""
from __future__ import annotations


def overlap(a: dict[str, float], b: dict[str, float]) -> dict:
    """a, b: {isin: weight (fraction)}. Overlap = sum of min weights over
    common holdings (the standard 'common portion' measure, 0..1)."""
    common = set(a) & set(b)
    shared = sorted(((i, min(a[i], b[i])) for i in common), key=lambda x: -x[1])
    return {"overlap": round(sum(w for _, w in shared), 6), "common_count": len(common),
            "top_common": shared[:10]}
