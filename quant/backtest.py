"""Walk-forward backtest of the scorecard.

At each rebalance date t the scorecard sees only NAVs on or before t. We
then measure the next `horizon_months` return of: the top-quintile funds, the
category median fund, and the index fund. Repeating over many t shows
whether a high score predicted anything, net of the funds' own costs (NAVs
are after TER).

Survivorship caveat: only schemes whose NAV history is in the store are
scored; funds that closed or merged are missing unless their history was
backfilled, which flatters every group equally but the median most.
"""
from __future__ import annotations

import statistics
from datetime import date

from quant.returns import value_on
from quant.scorecard import score_category


def _add_months(d: date, n: int) -> date:
    y, m = divmod(d.month - 1 + n, 12)
    return date(d.year + y, m + 1, min(d.day, 28))


def forward_return(series, start: date, months: int) -> float | None:
    v0 = value_on(series, start)
    end = _add_months(start, months)
    if v0 is None or not series or series[-1][0] < end:
        return None
    v1 = value_on(series, end)
    return v1 / v0 - 1 if v1 else None


def walk_forward(navs: dict[int, list], names: dict[int, str], category: str, start: date, end: date,
                 bench=None, step_months: int = 12, horizon_months: int = 12) -> dict:
    periods = []
    t = start
    while _add_months(t, horizon_months) <= end:
        ranked = [f for f in score_category(navs, names, category, t, bench) if f.score is not None]
        fwd = {f.scheme_code: forward_return(navs[f.scheme_code], t, horizon_months) for f in ranked}
        ranked = [f for f in ranked if fwd[f.scheme_code] is not None]
        if len(ranked) >= 5:
            q = max(1, len(ranked) // 5)
            top = [fwd[f.scheme_code] for f in ranked[:q]]
            all_r = [fwd[f.scheme_code] for f in ranked]
            periods.append({
                "as_of": str(t), "funds": len(ranked),
                "top_quintile": statistics.mean(top),
                "median": statistics.median(all_r),
                "bottom_quintile": statistics.mean([fwd[f.scheme_code] for f in ranked[-q:]]),
                "index": forward_return(bench, t, horizon_months) if bench else None,
            })
        t = _add_months(t, step_months)
    if not periods:
        return {"category": category, "periods": [], "note": "not enough history for any period"}
    mean = lambda k: statistics.mean(p[k] for p in periods if p[k] is not None) \
        if any(p[k] is not None for p in periods) else None  # noqa: E731
    return {
        "category": category, "periods": periods,
        "mean_top_quintile": mean("top_quintile"), "mean_median": mean("median"),
        "mean_bottom_quintile": mean("bottom_quintile"), "mean_index": mean("index"),
        "top_beats_median_pct": sum(p["top_quintile"] > p["median"] for p in periods) / len(periods),
        "top_beats_index_pct": (sum(p["top_quintile"] > p["index"] for p in periods if p["index"] is not None)
                                / max(1, sum(p["index"] is not None for p in periods))) if bench else None,
    }
