"""Build the decision packet: the only thing the LLM is allowed to explain.

The packet holds every number, name and reason code a suggestion can use.
The quant + policy layers decide; the explainer only narrates, and the critic
rejects any narration that adds a number or a sale that is not in here.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date

from policy.rules import CANDIDATE_CATEGORIES, bucket_of, check_fund, rules_with_defaults
from quant.portfolio import summary
from quant.rebalance import plan_goal
from quant.scorecard import latest_meta, scorecard_for_category

TOP_N = 3


def candidates(con, bucket: str, profile, as_of: date, rules: dict, held: set[int]) -> list[dict]:
    out = []
    for cat in CANDIDATE_CATEGORIES.get(bucket, []):
        scores = [s for s in scorecard_for_category(con, cat, as_of, profile.benchmark_code)
                  if s.score is not None]
        meta = latest_meta(con, [s.scheme_code for s in scores], as_of)
        for s in scores:
            ok, rule_codes = check_fund(meta.get(s.scheme_code), profile, as_of, rules, bucket)
            if not ok:
                continue
            out.append({"scheme_code": s.scheme_code, "name": s.name, "category": cat,
                        "score": round(s.score, 4), "rank": s.rank, "peers": s.peers,
                        "already_held": s.scheme_code in held,
                        "reasons": s.reasons + rule_codes,
                        "metrics": s.to_dict()["metrics"]})
    out.sort(key=lambda c: -c["score"])
    return out[:TOP_N]


def build_packet(con, profile, as_of: date | None = None) -> dict:
    as_of = as_of or date.today()
    rules = rules_with_defaults(profile.rules)
    s = summary(con, today=as_of)
    by_goal: dict[str, list[dict]] = {g.name: [] for g in profile.goals}
    held = set()
    codes = {r[0]: r[1] for r in con.execute(
        "SELECT isin, max(scheme_code) FROM my_holdings GROUP BY isin").fetchall()}
    for h in s["holdings"]:
        g = profile.goal_for(h["isin"])
        by_goal[g.name].append({"name": h["name"], "isin": h["isin"], "value": h["value"],
                                "unrealised_gain": h.get("unrealised_gain"),
                                "bucket": bucket_of(h["kind"], h["category"])})
        if codes.get(h["isin"]):
            held.add(codes[h["isin"]])
    default = next((g for g in profile.goals if g.default), profile.goals[-1])
    plans, suggestions = [], []
    for g in profile.goals:
        money = profile.monthly_investment if g is default else 0.0
        plan = plan_goal(g, by_goal[g.name], money, rules, profile.sell_only_at_profit)
        plans.append(plan)
        for b in plan["buckets"]:
            if b["invest_this_month"] > 0:
                c = candidates(con, b["bucket"], profile, as_of, rules, held)
                suggestions.append({"goal": g.name, "bucket": b["bucket"], "amount": b["invest_this_month"],
                                    "candidates": c,
                                    "reasons": [] if c else ["NO_ELIGIBLE_CANDIDATE_WITH_HISTORY"]})
    from quant.stocks import screen_holdings
    review = [{"name": r["name"] or r["symbol"] or r["isin"], "isin": r["isin"],
               "reasons": r.get("reasons", []),
               **{k: r[k] for k in ("rel_12_1", "ret_12_1", "dd_52w", "vol_ann") if r.get(k) is not None}}
              for r in screen_holdings(con, as_of, profile.benchmark_code)]
    packet = {"as_of": str(as_of), "risk_profile": profile.risk_profile,
              "satellite_review": review,
              "sell_only_at_profit": profile.sell_only_at_profit,
              "portfolio_value": s["total_value"], "flags": s["flags"],
              "plans": plans, "suggestions": suggestions,
              "disclaimer": "Generated from rules and past data for personal use; not investment advice."}
    packet["id"] = hashlib.sha256(json.dumps(packet, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return packet
