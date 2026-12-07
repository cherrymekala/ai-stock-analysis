"""Phase 3: alert rules, dedupe, delivery and feed health without false alarms."""
from datetime import date, datetime, timedelta

import pytest

from alerts import engine
from alerts import rules as R
from alerts.bot import handle, is_owner_dm
from ingest.nse_announcements import parse
from policy.profile import from_dict
from store import db


@pytest.fixture
def con():
    c = db.connect(":memory:")
    c.execute("""INSERT INTO schemes VALUES (100001, 'Test Flexi', 'AMC', '', 'equity.flexi_cap', 'direct',
                 'growth', 'INF000000001', NULL, '2020-01-01', '2026-12-01')""")
    c.execute("INSERT INTO stocks VALUES ('INE000000001', 'TESTCO', NULL, 'Test Co', 'EQ', '2020-01-01', '2026-12-01')")
    c.execute("""INSERT INTO my_holdings VALUES ('2026-11-30', 'cas_cams', 'mf', 'INF000000001', '1', 100001,
                 'Test Flexi', 100, 10, 1000, 800, now())""")
    c.execute("""INSERT INTO my_holdings VALUES ('2026-11-30', 'cas_cdsl', 'equity', 'INE000000001', 'd', NULL,
                 'Test Co', 10, 100, 1000, 900, now())""")
    return c


def nav_days(con, code, start, values):
    d, rows = start, []
    for v in values:
        while d.weekday() >= 5:
            d += timedelta(days=1)
        rows.append((code, d, v))
        d += timedelta(days=1)
    con.executemany("INSERT INTO nav VALUES (?, ?, ?, 'test', now())", rows)
    return rows[-1][1]


def wiggle(n, base=100.0, amp=0.005):
    out, v = [], base
    for i in range(n):
        v *= 1 + (amp if i % 2 else -amp)
        out.append(v)
    return out


# --- price rules -----------------------------------------------------------------

def test_big_move_fires_on_a_3_sigma_day_only(con):
    vals = wiggle(200)
    last = nav_days(con, 100001, date(2026, 2, 2), vals + [vals[-1] * 0.96])
    alerts = R.big_moves(con, last)
    assert [a.rule for a in alerts] == ["BIG_MOVE"] and "-4.0%" in alerts[0].title
    assert "mfapi.in/mf/100001" in alerts[0].source
    assert R.big_moves(con, last + timedelta(days=5)) == []        # stale data: no alert


def test_drawdown_fires_once_when_crossing(con):
    vals = [100.0] * 30 + [95.0, 89.0, 88.0, 87.0]
    start = date(2026, 6, 1)
    last = nav_days(con, 100001, start, vals)
    days = sorted(d for (d,) in con.execute("SELECT as_of FROM nav ORDER BY as_of").fetchall())
    fired = {d: [a.rule for a in R.drawdowns(con, d)] for d in days[-4:]}
    assert fired[days[-3]] == ["DRAWDOWN_10"]                        # 95 -> 89 crosses 10%
    assert fired[days[-2]] == [] and fired[last] == []


# --- announcements ------------------------------------------------------------

def test_announcement_parse_and_rule(con):
    rows = parse([
        {"symbol": "TESTCO", "desc": "Board Meeting Intimation", "attchmntText": "Results on 10 Dec",
         "an_dt": "05-Dec-2026 18:30:00", "attchmntFile": "https://nsearchives.nseindia.com/x.pdf",
         "sm_isin": "INE000000001"},
        {"symbol": "OTHER", "desc": "Not held", "an_dt": "05-Dec-2026 10:00:00", "sm_isin": "INE999999999"},
        {"symbol": "BAD", "desc": "", "an_dt": "05-Dec-2026 10:00:00", "sm_isin": "INE1"},
    ])
    assert len(rows) == 2 and rows[0]["title"] == "Board Meeting Intimation: Results on 10 Dec"
    db.upsert(con, "announcements", rows)
    a = R.announcements(con, date(2026, 12, 6))
    assert len(a) == 1 and a[0].subject == "INE000000001" and a[0].source.endswith("x.pdf")
    assert R.announcements(con, date(2026, 12, 9)) == []           # old news stays quiet


# --- fund changes ---------------------------------------------------------------

def test_fund_change_needs_a_recorded_previous_value(con):
    assert R.fund_changes(con, date(2026, 12, 1)) == []             # first sighting: record only
    con.execute("UPDATE schemes SET category = 'equity.large_cap' WHERE scheme_code = 100001")
    a = R.fund_changes(con, date(2026, 12, 2))
    assert [x.rule for x in a] == ["CATEGORY_CHANGE"] and "equity.flexi_cap -> equity.large_cap" in a[0].body
    assert R.fund_changes(con, date(2026, 12, 3)) == []             # reported once
    con.execute("INSERT INTO scheme_meta (scheme_code, as_of, aum_cr, ter, manager_since, riskometer, exit_load, ingested_at) VALUES (100001, '2026-12-01', 900, 0.01, '2020-01-01', 5, NULL, now())")
    R.fund_changes(con, date(2026, 12, 3))
    con.execute("INSERT INTO scheme_meta (scheme_code, as_of, aum_cr, ter, manager_since, riskometer, exit_load, ingested_at) VALUES (100001, '2026-12-04', 900, 0.01, '2026-11-20', 6, NULL, now())")
    assert {x.rule for x in R.fund_changes(con, date(2026, 12, 4))} == {"RISKOMETER_CHANGE", "MANAGER_CHANGE"}


# --- portfolio rules ------------------------------------------------------------

def test_band_breach_and_overlap(con):
    prof = from_dict({"goals": [{"name": "long", "default": True,
                                 "allocation": {"core": [0.8, 0.9], "satellite": [0.1, 0.2]}}]})
    a = R.band_breaches(con, date(2026, 12, 1), prof)               # 50/50 vs 85/15
    assert {x.subject for x in a} == {"long:core", "long:satellite"}
    assert R.band_breaches(con, date(2026, 12, 1), None) == []
    c2 = 100002
    con.execute(f"""INSERT INTO my_holdings VALUES ('2026-11-30', 'cas_cams', 'mf', 'INF000000002', '1', {c2},
                    'Other Flexi', 100, 10, 1000, 800, now())""")
    for code, rows in ((100001, [("A", 0.4), ("B", 0.3)]), (c2, [("A", 0.35), ("B", 0.25), ("C", 0.4)])):
        for isin, w in rows:
            con.execute("INSERT INTO fund_holdings VALUES (?, '2026-11-30', ?, NULL, NULL, 'equity', ?, now())",
                        [code, isin, w])
    o = R.overlaps(con, date(2026, 12, 1))
    assert len(o) == 1 and "60%" in o[0].title


def test_ltcg_harvest_window_only_in_feb_march(con):
    con.execute("""INSERT INTO my_transactions VALUES ('cas_cams', '1', 'INF000000001', 0, 100001, 'Test Flexi',
                   '2024-01-10', 'PURCHASE', 100, 500, 5, now())""")
    con.execute("INSERT INTO nav VALUES (100001, '2027-02-10', 1000.0, 'test', now())")  # 100 units * 1000
    a = R.ltcg_harvest(con, date(2027, 2, 15))
    assert len(a) == 1 and "99,500" in a[0].title and "125,000" in a[0].body and a[0].subject == "FY2026-27"
    assert R.ltcg_harvest(con, date(2027, 4, 2)) == []


# --- feed health: no false alarms -------------------------------------------

def test_business_days():
    assert R.business_days_between(date(2026, 12, 4), date(2026, 12, 7)) == 1    # Fri -> Mon
    assert R.business_days_between(date(2026, 12, 7), date(2026, 12, 7)) == 0


def test_feed_health_is_quiet_over_weekends_and_holidays(con):
    db.log_run(con, "amfi_nav", True, date(2026, 12, 4), 14000)          # Friday
    db.log_run(con, "nse_bhavcopy", True, date(2026, 12, 3), 2000)       # Thu; Fri was a holiday
    assert R.feed_health(con, date(2026, 12, 7)) == []                   # Monday
    db.log_run(con, "nse_bhavcopy", True, date(2026, 12, 7), 2000)       # Monday arrived
    db.log_run(con, "amfi_nav", False, date(2026, 12, 8), 0, "HTTP 503")
    a = R.feed_health(con, date(2026, 12, 8))
    assert [x.subject for x in a] == ["amfi_nav"] and "HTTP 503" in a[0].body


def test_feed_never_configured_is_not_an_alert():
    assert R.feed_health(db.connect(":memory:"), date(2026, 12, 8)) == []


# --- engine ---------------------------------------------------------------------

def test_engine_dedupes_within_a_day_and_records_only_on_success(con):
    db.log_run(con, "amfi_nav", True, date(2026, 12, 1), 14000)
    sent = []
    r = engine.run(con, date(2026, 12, 8), send=sent.append)
    assert r["delivered"] == 1 and "FEED_STALE" in sent[0]
    assert engine.run(con, date(2026, 12, 8), send=sent.append)["delivered"] == 0   # same day: nothing
    assert engine.run(con, date(2026, 12, 9), send=sent.append)["delivered"] == 1   # next day: again
    assert len(sent) == 2

    def down(msg):
        raise ConnectionError("discord down")
    with pytest.raises(ConnectionError):
        engine.run(con, date(2026, 12, 10), send=down)
    assert engine.run(con, date(2026, 12, 10), send=sent.append)["delivered"] == 1  # retried, not lost


def test_dry_run_sends_and_records_nothing(con):
    db.log_run(con, "amfi_nav", True, date(2026, 12, 1), 14000)
    r = engine.run(con, date(2026, 12, 8), dry_run=True)
    assert len(r["alerts"]) == 1 and r["delivered"] == 0
    assert con.execute("SELECT count(*) FROM alerts_sent").fetchone()[0] == 0


def test_crashing_rule_is_logged_not_alerted(con, monkeypatch):
    monkeypatch.setattr(R, "overlaps", lambda con, today: 1 / 0)
    assert engine.collect(con, date(2026, 12, 8)) == []
    msg = con.execute("SELECT message FROM feed_runs WHERE feed = 'alert_rule:overlaps'").fetchone()[0]
    assert "ZeroDivisionError" in msg


def test_chunks_fit_discord_and_put_warnings_first():
    many = [R.Alert("X", str(i), "t" * 50, "b" * 300) for i in range(12)] + [R.Alert("W", "w", "warn", "x", severity="warn")]
    msgs = engine.chunks(many)
    assert all(len(m) <= 1900 for m in msgs) and msgs[0].startswith("**[W]")
    assert sum(m.count("**[") for m in msgs) == 13


# --- bot ------------------------------------------------------------------------

class _Msg:
    def __init__(self, guild, uid):
        self.guild = guild
        self.author = type("A", (), {"id": uid})()


def test_bot_answers_only_owner_dms(con):
    assert is_owner_dm(_Msg(None, 42), 42)
    assert not is_owner_dm(_Msg("server", 42), 42) and not is_owner_dm(_Msg(None, 7), 42)
    assert handle("!portfolio", con).startswith("Rs 2,000")
    assert handle("!help", con).startswith("Commands")
