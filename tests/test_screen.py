"""Satellite price screen: split-safe adjustment, metrics, reason codes, wiring."""
from datetime import date, timedelta

import pytest

from quant.stocks import adjusted_series, metrics, profile, reasons, resolve_stock, screen_holdings
from store import db


def sessions(n, start=date(2025, 1, 1)):
    d, out = start, []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def test_split_does_not_look_like_a_crash():
    d = sessions(4)
    # 1:2 split on day 3: close halves, NSE restates prev_close to 51 (102 / 2)
    rows = [(d[0], 100.0, 99.0), (d[1], 102.0, 100.0), (d[2], 52.0, 51.0), (d[3], 53.0, 52.0)]
    adj = adjusted_series(rows)
    assert adj[-1][1] == 53.0
    assert [round(v, 4) for _, v in adj] == [50.0, 51.0, 52.0, 53.0]


def test_missing_prev_close_falls_back_to_previous_close():
    d = sessions(3)
    adj = adjusted_series([(d[0], 10.0, None), (d[1], 11.0, None), (d[2], 12.1, 11.0)])
    assert [round(v, 4) for _, v in adj] == [10.0, 11.0, 12.1]


def series(n, f):
    return [(d, f(i)) for i, d in enumerate(sessions(n))]


def test_metrics_momentum_drawdown_and_flags():
    up = series(300, lambda i: 100 * 1.002 ** i)
    m = metrics(up, [5.0] * 300, up[-1][0])
    assert m["ret_12_1"] == pytest.approx(1.002 ** 229 - 1, rel=1e-3)
    assert m["dd_52w"] == 0 and m["pos_52w"] == 1.0 and m["above_200d"] is True
    assert "MOMENTUM_STRONG" in m["reasons"] and "ILLIQUID" not in m["reasons"]

    crash = series(300, lambda i: 100 if i < 260 else 60)
    m = metrics(crash, [0.5] * 300, crash[-1][0])
    assert m["dd_52w"] == pytest.approx(0.4)
    assert {"DEEP_DRAWDOWN", "BELOW_200D_AVERAGE", "ILLIQUID"} <= set(m["reasons"])


def test_relative_momentum_uses_benchmark_and_no_lookahead():
    s = series(300, lambda i: 100 * 1.001 ** i)
    bench = series(300, lambda i: 10 * 1.002 ** i)
    m = metrics(s, [5.0] * 300, s[-1][0], bench)
    assert m["rel_12_1"] < 0 and "MOMENTUM_WEAK" in m["reasons"]
    early = metrics(s, [5.0] * 300, s[100][0])
    assert early["sessions"] == 101 and early["ret_12_1"] is None and "SHORT_PRICE_HISTORY" in early["reasons"]
    assert metrics(s[:30], [1.0] * 30, s[29][0])["reasons"] == ["INSUFFICIENT_PRICE_HISTORY"]


def test_reason_thresholds():
    assert reasons({"ret_12_1": 0.0, "dd_52w": 0.1, "vol_ann": 0.5}) == ["MOMENTUM_NEUTRAL", "HIGH_VOLATILITY"]


@pytest.fixture
def con():
    c = db.connect(":memory:")
    c.execute("INSERT INTO stocks VALUES ('INE000000001', 'TESTCO', NULL, 'Test Company Ltd', 'EQ', '2025-01-01', '2026-12-01')")
    rows = [("INE000000001", d, None, None, None, 100 * 1.002 ** i, 100 * 1.002 ** (i - 1), 200000, "t")
            for i, d in enumerate(sessions(300))]
    c.executemany("INSERT INTO prices VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, now())", rows)
    c.execute("""INSERT INTO my_holdings VALUES ('2026-01-01', 'cas_cdsl', 'equity', 'INE000000001', 'd', NULL,
                 'Test Company Ltd', 10, 100, 1000, 900, now())""")
    return c


def test_profile_resolution_and_holdings_screen(con):
    assert resolve_stock(con, "testco") == "INE000000001"
    assert resolve_stock(con, "Test Company") == "INE000000001"
    assert resolve_stock(con, "NOPE") is None
    last = sessions(300)[-1]
    p = profile(con, "INE000000001", last)
    assert p["symbol"] == "TESTCO" and p["value_cr_median"] > 1 and "MOMENTUM_STRONG" in p["reasons"]
    held = screen_holdings(con, last)
    assert [h["isin"] for h in held] == ["INE000000001"]


def test_packet_carries_satellite_review(con):
    from policy.explain import template
    from policy.profile import from_dict
    from policy.suggest import build_packet
    con.execute("UPDATE prices SET close = close * 0.5 WHERE as_of > '2026-02-01'")   # deep fall
    con.execute("UPDATE prices SET prev_close = NULL WHERE as_of > '2026-02-01'")
    prof = from_dict({"goals": [{"name": "g", "default": True, "allocation": {"satellite": [1, 1]}}]})
    packet = build_packet(con, prof, date(2026, 12, 31))
    review = packet["satellite_review"][0]
    assert review["name"] == "Test Company Ltd" and "DEEP_DRAWDOWN" in review["reasons"]
    assert "Watch Test Company Ltd: far below its 52-week high" in template(packet)
