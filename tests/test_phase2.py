"""Phase 2: profile, risk metrics, scorecard, rules, rebalance, packet, critic, backtest.
Synthetic NAV series only."""
import math
from datetime import date

import pytest

from critic.checks import check
from policy.explain import explain, mask, template, unmask
from policy.profile import Goal, combine, from_dict, run_quiz
from policy.rules import bucket_of, check_fund, rules_with_defaults
from policy.suggest import build_packet
from quant import risk
from quant.backtest import walk_forward
from quant.rebalance import plan_goal, targets
from quant.scorecard import percentiles, score_category
from store import db

PROFILE = {
    "risk_tolerance": "aggressive", "risk_capacity": "moderate", "monthly_investment": 10000,
    "sell_only_at_profit": True,
    "goals": [{"name": "short", "allocation": {"debt_liquid": [0.9, 1.0], "core": [0.0, 0.1]},
               "holdings": ["INFDEBT00001"]},
              {"name": "long", "allocation": {"core": [0.6, 0.8], "satellite": [0.2, 0.4]}, "default": True}],
}


def monthly_series(start: date, months: int, monthly_ret, nav0=10.0):
    """Month-end NAVs; monthly_ret(i) gives the return for month i."""
    out, v = [], nav0
    for i in range(months + 1):
        y, m = divmod(start.month - 1 + i, 12)
        out.append((date(start.year + y, m + 1, 28), v))
        v *= 1 + monthly_ret(i)
    return out


# --- profile -------------------------------------------------------------------

def test_profile_is_min_of_capacity_and_tolerance():
    assert combine("moderate", "aggressive") == "moderate"
    assert combine("aggressive", "conservative") == "conservative"
    p = from_dict(PROFILE)
    assert p.risk_profile == "moderate" and p.riskometer_cap == 5
    assert p.goal_for("INFDEBT00001").name == "short" and p.goal_for("ANYTHING").name == "long"
    assert run_quiz([2, 2, 2], [0, 0, 0])["risk_profile"] == "conservative"


def test_profile_rejects_bad_band():
    bad = {**PROFILE, "goals": [{"name": "g", "allocation": {"core": [0.8, 0.6]}}]}
    with pytest.raises(ValueError, match="bad band"):
        from_dict(bad)


# --- metrics -------------------------------------------------------------------

def test_monthly_returns_cut_at_as_of_and_reject_gaps():
    s = monthly_series(date(2020, 1, 1), 40, lambda i: 0.01)
    r = risk.monthly_returns(s, date(2022, 1, 31), 12)
    assert len(r) == 12 and r[-1][0] <= date(2022, 1, 31)
    assert all(x == pytest.approx(0.01) for _, x in r)
    gappy = s[:10] + s[11:]
    assert risk.monthly_returns(gappy, date(2023, 1, 31), 36) is None


def test_sharpe_sortino_capture_alpha():
    r = [0.02, -0.01, 0.03, -0.02, 0.01, 0.02]
    assert risk.sharpe(r) > 0 and risk.sortino(r) > risk.sharpe(r)
    b = [0.01, -0.02, 0.02, -0.03, 0.01, 0.01]
    up, down = risk.capture(r, b)
    assert up > 1 and down < 1                     # more of the ups, less of the downs
    alpha, beta = risk.alpha_beta([2 * x for x in b], b, rf=0.0)
    assert beta == pytest.approx(2) and alpha == pytest.approx(0, abs=1e-12)
    assert risk.rolling_beat_pct([0.02] * 24, [0.01] * 24) == 1.0


def test_percentiles_ties_and_direction():
    assert percentiles({1: 3.0, 2: 1.0, 3: 2.0}) == {2: 0.0, 3: 0.5, 1: 1.0}
    assert percentiles({1: 0.5, 2: 0.9}, higher_is_better=False) == {1: 1.0, 2: 0.0}
    assert percentiles({1: 1.0, 2: 1.0, 3: 0.0}) == {3: 0.0, 1: 0.75, 2: 0.75}


# --- scorecard -----------------------------------------------------------------

def _universe(n=6, start=date(2015, 1, 1), months=120):
    """Fund k earns a steady 0.4% + 0.1%*k a month with the same noise."""
    noise = lambda i: 0.03 * math.sin(i * 1.7)  # noqa: E731
    navs = {k: monthly_series(start, months, lambda i, k=k: 0.004 + 0.001 * k + noise(i)) for k in range(1, n + 1)}
    bench = monthly_series(start, months, lambda i: 0.006 + noise(i))
    return navs, {k: f"Fund {k}" for k in navs}, bench


def test_scorecard_ranks_better_funds_higher_and_explains():
    navs, names, bench = _universe()
    ranked = score_category(navs, names, "equity.flexi_cap", date(2024, 12, 31), bench,
                            ters={1: 0.004, 6: 0.02})
    assert [f.scheme_code for f in ranked][:2] == [6, 5]
    assert ranked[0].rank == 1 and ranked[0].peers == 6
    assert "TOP_QUINTILE" in ranked[0].reasons and "HIGH_TER" in ranked[0].reasons
    assert "BEATS_BENCHMARK_ROLLING" in ranked[0].reasons
    assert "BOTTOM_QUINTILE" in ranked[-1].reasons


def test_scorecard_never_reads_after_as_of():
    navs, names, bench = _universe()
    early = score_category(navs, names, "x", date(2020, 6, 30), bench)
    # wreck every fund after the cut-off: scores at the cut-off must not move
    wrecked = {k: [(d, v if d <= date(2020, 6, 30) else v * (0.1 if k == 6 else 1)) for d, v in s]
               for k, s in navs.items()}
    again = score_category(wrecked, names, "x", date(2020, 6, 30), bench)
    assert [(f.scheme_code, round(f.score, 9)) for f in early] == [(f.scheme_code, round(f.score, 9)) for f in again]


def test_short_and_insufficient_history():
    navs, names, bench = _universe()
    navs[7] = monthly_series(date(2021, 1, 1), 46, lambda i: 0.01 + 0.02 * math.sin(i))   # ~3.8 years
    navs[8] = monthly_series(date(2023, 1, 1), 22, lambda i: 0.01)   # under 3 years
    names.update({7: "New", 8: "Newer"})
    by = {f.scheme_code: f for f in score_category(navs, names, "x", date(2024, 12, 31), bench)}
    assert "SHORT_HISTORY" in by[7].reasons and by[7].score is not None
    assert by[8].score is None and by[8].reasons == ["INSUFFICIENT_HISTORY"]


# --- rules + rebalance ---------------------------------------------------------

def test_rules_exclude_with_reason_and_flag_missing_data():
    p = from_dict(PROFILE)
    r = rules_with_defaults({})
    ok, why = check_fund({"aum_cr": 100, "manager_since": date(2024, 1, 1), "riskometer": 6}, p, date(2026, 1, 1), r)
    assert not ok and set(why) == {"EXCLUDED_AUM_BELOW_FLOOR", "EXCLUDED_MANAGER_TENURE",
                                   "EXCLUDED_RISKOMETER_ABOVE_PROFILE"}
    # equity funds are all riskometer 6: allowed in equity buckets, never in debt_liquid
    very_high = {"aum_cr": 5000, "manager_since": date(2015, 1, 1), "riskometer": 6}
    assert check_fund(very_high, p, date(2026, 1, 1), r, "core") == (True, [])
    ok, why = check_fund(very_high, p, date(2026, 1, 1), r, "debt_liquid")
    assert not ok and why == ["EXCLUDED_RISKOMETER_ABOVE_BUCKET"]
    ok, why = check_fund(None, p, date(2026, 1, 1), r)
    assert ok and "DATA_MISSING_AUM" in why
    assert bucket_of("equity", None) == "satellite" and bucket_of("mf", "equity.index") == "core"
    assert bucket_of("mf", "debt.liquid") == "debt_liquid" and bucket_of("mf", "equity.small_cap") == "satellite"


def test_band_edge_is_not_a_breach():
    from quant.rebalance import breached
    assert not breached(0.75, 0.70, 5, 0.25) and breached(0.7501, 0.70, 5, 0.25)


def test_satellite_cap_moves_excess_to_core():
    g = Goal("long", {"core": (0.5, 0.5), "satellite": (0.5, 0.5)})
    assert targets(g, 0.3) == pytest.approx({"core": 0.7, "satellite": 0.3})


def test_cash_flow_first_then_sell_only_at_profit():
    g = Goal("long", {"core": (0.6, 0.8), "satellite": (0.2, 0.4)})   # target 70/30
    h = [{"name": "Core fund", "isin": "C", "bucket": "core", "value": 40000, "unrealised_gain": 5000},
         {"name": "Stock A", "isin": "A", "bucket": "satellite", "value": 40000, "unrealised_gain": 8000},
         {"name": "Stock B", "isin": "B", "bucket": "satellite", "value": 20000, "unrealised_gain": -3000}]
    plan = plan_goal(g, h, 10000, rules_with_defaults({}), sell_only_at_profit=True)
    b = {x["bucket"]: x for x in plan["buckets"]}
    assert b["satellite"]["breach"] and b["core"]["invest_this_month"] == 10000   # all new money to core
    assert [s["name"] for s in plan["sells"]] == ["Stock A"]                       # never the loss-maker
    assert plan["sells"][0]["amount"] == pytest.approx(60000 - 0.3 * 110000)
    assert "SELL_BLOCKED_AT_LOSS:satellite" in plan["notes"]


# --- packet, critic, explain ---------------------------------------------------

@pytest.fixture
def con():
    c = db.connect(":memory:")
    navs, names, bench = _universe(n=6, months=140)
    for k in navs:
        c.execute("INSERT INTO schemes VALUES (?, ?, 'AMC', '', 'equity.flexi_cap', 'direct', 'growth', ?, NULL, '2015-01-01', '2026-12-01')",
                  [100000 + k, names[k], f"INF00000000{k}"])
        c.executemany("INSERT INTO nav VALUES (?, ?, ?, 'test', now())", [(100000 + k, d, v) for d, v in navs[k]])
    c.execute("INSERT INTO scheme_meta (scheme_code, as_of, aum_cr, ter, manager_since, riskometer, exit_load, ingested_at) VALUES (100006, '2026-06-01', 50, 0.01, '2015-01-01', 5, NULL, now())")
    # disclosed after the packet date: must be ignored (point in time)
    c.execute("INSERT INTO scheme_meta (scheme_code, as_of, aum_cr, ter, manager_since, riskometer, exit_load, ingested_at) VALUES (100005, '2026-11-30', 50, 0.01, '2015-01-01', 5, NULL, now())")
    c.execute("""INSERT INTO my_holdings VALUES ('2026-11-30', 'cas_cdsl', 'equity', 'INE0000STK01', 'x', NULL,
                 'Stock A', 100, 600, 60000, 30000, now())""")
    c.execute("""INSERT INTO my_holdings VALUES ('2026-11-30', 'cas_cams', 'mf', 'INF000000001', '1', 100001,
                 'Fund 1', 1000, 140, 140000, 120000, now())""")   # 70/30 core/satellite: on target
    return c


def test_packet_routes_money_and_applies_rules(con):
    packet = build_packet(con, from_dict(PROFILE), as_of=date(2026, 6, 30))
    core = next(s for s in packet["suggestions"] if s["bucket"] == "core")
    assert core["amount"] == 7000 and not any(p["sells"] for p in packet["plans"])
    names = [c["name"] for c in core["candidates"]]
    assert "Fund 6" not in names                     # excluded: AUM below floor
    assert names[0] == "Fund 5" and core["candidates"][0]["rank"] == 2   # rank 1 (Fund 6) was excluded
    assert core["candidates"][1]["already_held"] is False and "DATA_MISSING_AUM" in core["candidates"][0]["reasons"]
    assert len(packet["id"]) == 12


def test_critic_catches_invented_numbers_and_sales(con):
    packet = build_packet(con, from_dict(PROFILE), as_of=date(2026, 6, 30))
    good = template(packet)
    assert check(good, packet)["ok"], check(good, packet)
    bad = check("Put Rs 25,000 into Fund 5, and sell Stock A.", packet)
    assert not bad["ok"]
    assert any("25,000" in p for p in bad["problems"]) and any("selling" in p for p in bad["problems"])
    assert check("Do not sell anything this month.", packet)["ok"]


def test_explain_masks_amounts_and_falls_back(con):
    packet = build_packet(con, from_dict(PROFILE), as_of=date(2026, 6, 30))
    masked, tokens = mask(packet)
    assert "140000" not in str(masked) and "[AMT1]" in str(masked)
    assert unmask("value [AMT1]", tokens) == f"value {tokens['[AMT1]']}"
    seen = {}

    def honest(system, user):
        seen["user"] = user
        core = next(s for s in __import__("json").loads(user)["suggestions"] if s["bucket"] == "core")
        return f"Put {core['amount']} into {core['candidates'][0]['name']} this month."
    out = explain(packet, honest)
    assert out["source"] == "llm" and "Rs 7,000" in out["text"] and "140000" not in seen["user"]
    out = explain(packet, lambda s, u: "Buy Fund 5 for 37% upside.")
    assert out["source"] == "template" and not out["critic"]["ok"]


# --- backtest ------------------------------------------------------------------

def test_walk_forward_rewards_persistent_skill():
    navs, names, bench = _universe(n=10, months=140)
    r = walk_forward(navs, names, "x", date(2020, 1, 1), date(2026, 6, 30), bench)
    assert len(r["periods"]) >= 5
    assert r["top_beats_median_pct"] == 1.0
    assert r["mean_top_quintile"] > r["mean_median"] > r["mean_bottom_quintile"]
