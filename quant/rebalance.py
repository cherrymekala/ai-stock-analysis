"""Goal-bucket drift and a cash-flow-first rebalance plan.

New money goes to underweight buckets first; a sale is proposed only when a
band is still breached after this month's money, and (with
sell_only_at_profit) only out of holdings that are in profit.
"""
from __future__ import annotations

from collections import defaultdict


def targets(goal, satellite_cap: float) -> dict[str, float]:
    t = {b: goal.target(b) for b in goal.allocation}
    if t.get("satellite", 0) > satellite_cap:
        excess = t["satellite"] - satellite_cap
        t["satellite"] = satellite_cap
        t["core"] = t.get("core", 0) + excess
    s = sum(t.values()) or 1.0
    return {b: v / s for b, v in t.items()}


def breached(cur: float, target: float, abs_pp: float, rel: float) -> bool:
    d = abs(cur - target)
    eps = 1e-9                                      # 75% vs 70% is exactly 5 pp: not a breach
    return d * 100 > abs_pp + eps or (target > 0 and d / target > rel + eps)


def plan_goal(goal, holdings: list[dict], new_money: float, rules: dict, sell_only_at_profit: bool) -> dict:
    """holdings: [{name, isin, bucket, value, unrealised_gain}] for this goal."""
    tgt = targets(goal, rules["satellite_cap"])
    by = defaultdict(float)
    for h in holdings:
        by[h["bucket"]] += h["value"] or 0.0
    total = sum(by.values())
    buckets = sorted(set(tgt) | set(by))
    cur = {b: (by[b] / total if total else 0.0) for b in buckets}

    after = total + new_money
    short = {b: max(tgt.get(b, 0) * after - by[b], 0.0) for b in buckets}
    need = sum(short.values())
    invest = {b: round(new_money * short[b] / need, 2) if need else 0.0 for b in buckets}
    if not need and new_money:                      # all at/over target: split by target
        invest = {b: round(new_money * tgt.get(b, 0), 2) for b in buckets}
    post = {b: by[b] + invest[b] for b in buckets}

    sells, notes = [], []
    for b in buckets:
        frac = post[b] / after if after else 0.0
        if breached(frac, tgt.get(b, 0), rules["band_abs_pp"], rules["band_rel"]) and frac > tgt.get(b, 0):
            excess = post[b] - tgt.get(b, 0) * after
            pool = [h for h in holdings if h["bucket"] == b]
            if sell_only_at_profit:
                blocked = [h["name"] for h in pool if (h.get("unrealised_gain") or 0) <= 0]
                pool = [h for h in pool if (h.get("unrealised_gain") or 0) > 0]
                if blocked:
                    notes.append(f"SELL_BLOCKED_AT_LOSS:{b}")
            left = excess
            for h in sorted(pool, key=lambda h: -(h.get("unrealised_gain") or 0) / (h["value"] or 1)):
                if left <= 0:
                    break
                amt = min(left, h["value"] or 0)
                gain_part = amt * (h.get("unrealised_gain") or 0) / (h["value"] or 1)
                sells.append({"name": h["name"], "isin": h["isin"], "bucket": b, "amount": round(amt, 2),
                              "est_gain_realised": round(gain_part, 2)})
                left -= amt
    return {
        "goal": goal.name, "total_value": round(total, 2), "new_money": new_money,
        "buckets": [{"bucket": b, "current": round(cur[b], 4), "target": round(tgt.get(b, 0), 4),
                     "band": list(goal.allocation.get(b, (0, 0))),
                     "breach": bool(total) and breached(cur[b], tgt.get(b, 0), rules["band_abs_pp"], rules["band_rel"]),
                     "invest_this_month": invest[b]} for b in buckets],
        "sells": sells, "notes": notes,
    }
