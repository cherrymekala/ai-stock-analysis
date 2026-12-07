"""Offline tests for the India data spine. Fixtures mirror the published
formats (AMFI NAVAll.txt, mfapi JSON, NSE UDiFF bhavcopy); values are
synthetic."""
from datetime import date

import pytest

from ingest import amfi_nav, health, mf_history, nse_bhavcopy
from store import db
from store.categories import asset_class, classify, same_peer_group

NAVALL = """Scheme Code;ISIN Div Payout/ ISIN Growth;ISIN Div Reinvestment;Scheme Name;Net Asset Value;Date

Open Ended Schemes(Equity Scheme - Flexi Cap Fund)

PPFAS Mutual Fund

122639;INF879O01027;-;Parag Parikh Flexi Cap Fund - Direct Plan - Growth;92.1234;05-Dec-2026
122640;INF879O01019;-;Parag Parikh Flexi Cap Fund - Regular Plan - Growth;84.5000;05-Dec-2026

Open Ended Schemes(Debt Scheme - Short Term Fund)

Example Mutual Fund

200001;INF000A01011;INF000A01029;Example Short Term Fund - Direct - IDCW;12.3456;05-Dec-2026
200002;INF000A01037;-;Example Short Term Fund - Direct - Growth;N.A.;05-Dec-2026

Open Ended Schemes(Other Scheme - Index Funds)

Example Mutual Fund

200003;INF000A01045;-;Example Nifty 50 Index Fund - Direct Plan - Growth;25.10;05-Dec-2026
"""

BHAV = """TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,FininstrmActlXpryDt,StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4
2026-12-04,2026-12-04,CM,NSE,STK,3499,INE081A01020,TATASTEEL,EQ,,,,,TATA STEEL LIMITED,150.00,153.10,149.20,152.35,152.40,150.10,,152.35,,,12345678,1880000000,90000,F1,1,,,,,
2026-12-04,2026-12-04,CM,NSE,STK,1,INE000Z01011,SOMEGSEC,GS,,,,,SOME GSEC,100,100,100,100,100,100,,100,,,10,1000,1,F1,1,,,,,
"""


@pytest.fixture
def con():
    return db.connect(":memory:")


def test_classify_headers_across_frameworks():
    assert classify("Open Ended Schemes(Equity Scheme - Flexi Cap Fund)") == "equity.flexi_cap"
    assert classify("Open Ended Schemes(Debt Scheme - Short Duration Fund)") == "debt.short_term"
    assert classify("Open Ended Schemes(Debt Scheme - Short Term Fund)") == "debt.short_term"
    assert classify("Open Ended Schemes(Equity Scheme - ELSS)") == "equity.elss"
    assert classify("Open Ended Schemes(Life Cycle Fund - Life Cycle Fund 2041)") == "lifecycle.target_date"
    assert classify("Open Ended Schemes(Something New - Moonshot Fund)") == "unclassified"
    assert asset_class("debt.liquid") == "debt"
    assert same_peer_group("equity.sectoral_thematic", "equity.thematic")
    assert not same_peer_group("equity.sectoral", "equity.thematic")


def test_parse_navall_sections_plans_and_na():
    rows, warnings = amfi_nav.parse_navall(NAVALL)
    assert [r.scheme_code for r in rows] == [122639, 122640, 200001, 200003]  # N.A. skipped
    ppfas = rows[0]
    assert ppfas.amc == "PPFAS Mutual Fund"
    assert ppfas.category_raw.endswith("Flexi Cap Fund)")
    assert (ppfas.plan, ppfas.option, ppfas.isin_growth) == ("direct", "growth", "INF879O01027")
    assert ppfas.isin_reinvest is None
    assert rows[1].plan == "regular"
    assert rows[2].option == "idcw"
    assert ppfas.as_of == date(2026, 12, 5) and ppfas.nav == 92.1234
    assert warnings == []


def test_ingest_navall_is_idempotent_and_tracks_first_seen(con):
    r1 = amfi_nav.ingest_text(con, NAVALL)
    r2 = amfi_nav.ingest_text(con, NAVALL.replace("05-Dec-2026", "08-Dec-2026"))
    assert r1["rows"] == r2["rows"] == 4
    assert con.execute("SELECT count(*) FROM nav").fetchone()[0] == 8
    first, last = con.execute(
        "SELECT first_seen, last_seen FROM schemes WHERE scheme_code = 122639").fetchone()
    assert (first, last) == (date(2026, 12, 5), date(2026, 12, 8))
    amfi_nav.ingest_text(con, NAVALL)                     # re-run same day: no duplicates
    assert con.execute("SELECT count(*) FROM nav").fetchone()[0] == 8


def test_mfapi_never_overwrites_amfi_and_mirror_check(con):
    amfi_nav.ingest_text(con, NAVALL)
    payload = {"meta": {"scheme_code": 122639}, "status": "SUCCESS", "data": [
        {"date": "05-12-2026", "nav": "92.12340"},
        {"date": "04-12-2026", "nav": "91.80000"},
        {"date": "03-12-2026", "nav": "N.A."}]}
    assert mf_history.ingest_mfapi_payload(con, payload) == 1    # only 4 Dec is new
    src = con.execute("SELECT source FROM nav WHERE scheme_code=122639 AND as_of='2026-12-05'").fetchone()[0]
    assert src == "amfi_daily"
    assert mf_history.mirror_mismatches(con, payload) == []
    bad = {**payload, "data": [{"date": "05-12-2026", "nav": "99.0"}]}
    assert len(mf_history.mirror_mismatches(con, bad)) == 1


def test_amfi_history_chunks_stay_under_90_days():
    cs = list(mf_history.chunks(date(2026, 1, 1), date(2026, 12, 31)))
    assert cs[0][0] == date(2026, 1, 1) and cs[-1][1] == date(2026, 12, 31)
    assert all((b - a).days < 90 for a, b in cs)


def test_peer_codes(con):
    amfi_nav.ingest_text(con, NAVALL)
    assert mf_history.peer_codes(con, [122640]) == [122639]      # direct-growth peer only


def test_bhavcopy_filters_equity_and_keys_on_isin(con):
    rows = nse_bhavcopy.parse_bhavcopy_csv(BHAV)
    assert len(rows) == 1 and rows[0]["symbol"] == "TATASTEEL"
    assert rows[0]["close"] == 152.35 and rows[0]["volume"] == 12345678
    assert nse_bhavcopy.ingest_rows(con, rows) == 1
    assert con.execute("SELECT symbol FROM stocks WHERE isin='INE081A01020'").fetchone()[0] == "TATASTEEL"


def test_adjusted_close_applies_split(con):
    now = db.now_utc()
    db.upsert(con, "prices", [
        dict(isin="X", as_of=date(2026, 1, 1), open=None, high=None, low=None, close=200.0,
             prev_close=None, volume=0, source="t", ingested_at=now),
        dict(isin="X", as_of=date(2026, 1, 3), open=None, high=None, low=None, close=101.0,
             prev_close=None, volume=0, source="t", ingested_at=now)])
    db.upsert(con, "corporate_actions", [dict(isin="X", ex_date=date(2026, 1, 2), kind="split",
                                             ratio=0.5, amount=None, ingested_at=now)])
    assert nse_bhavcopy.adjusted_close(con, "X") == [(date(2026, 1, 1), 100.0), (date(2026, 1, 3), 101.0)]


def test_health_flags_stale_and_missing_feeds(con):
    assert set(health.check(con, date(2026, 12, 7))) == {
        "amfi_nav: never succeeded", "nse_bhavcopy: never succeeded"}
    db.log_run(con, "amfi_nav", True, date(2026, 12, 6), 14000)
    db.log_run(con, "nse_bhavcopy", True, date(2026, 12, 1), 2000)
    probs = health.check(con, date(2026, 12, 7))
    assert probs == ["nse_bhavcopy: last data 2026-12-01, 4 business days old"]


# AMFI's 2026 layout adds Plan and Option columns (8 columns). Lines copied from
# the live NAVAll.txt; the last row has blank Plan/Option, as ~2,500 live rows do.
NAVALL_8COL = """Scheme Code;ISIN Div Payout/ ISIN Growth;ISIN Div Reinvestment;Scheme Name;Plan;Option;Net Asset Value;Date

Open Ended Schemes(Children’s Fund - Childrens' Fund)

Axis Mutual Fund

135762;INF846K01WO1;-;Axis Children's Fund;Direct Plan;Growth Option;31.6725;04-Dec-2026
135763;INF846K01WS2;INF846K01WQ6;Axis Children's Fund;Direct Plan;IDCW Option;29.2312;04-Dec-2026
135759;INF846K01WJ1;-;Axis Children's Fund;Regular Plan;Growth Option;27.5279;04-Dec-2026
135999;INF846K01ZZ9;-;Axis Children's Fund - Direct Plan - IDCW; ; ;30.0000;04-Dec-2026
"""


def test_parse_navall_8_column_format_uses_amfi_plan_and_option():
    rows, warnings = amfi_nav.parse_navall(NAVALL_8COL)
    assert warnings == []
    assert [r.scheme_code for r in rows] == [135762, 135763, 135759, 135999]
    assert rows[0].nav == 31.6725 and rows[0].as_of == date(2026, 12, 4)
    assert [(r.plan, r.option) for r in rows] == [
        ("direct", "growth"), ("direct", "idcw"), ("regular", "growth"),
        ("direct", "idcw"),                     # blank columns: falls back to the name
    ]
    assert rows[1].isin_reinvest == "INF846K01WQ6"
    assert rows[0].amc == "Axis Mutual Fund"


def test_zero_parsed_rows_fails_the_run_instead_of_logging_success(con, monkeypatch):
    # A format the parser cannot read must raise and log a failed run, so the
    # health check alerts. Before, it logged success with 0 rows.
    broken = NAVALL_8COL.replace("Net Asset Value", "Price").replace("Date", "When")

    class Resp:
        content = (broken.replace(";31.6725", ";x").replace(";29.2312", ";x")
                   .replace(";27.5279", ";x").replace(";30.0000", ";x").encode("utf-8"))

    import ingest.http
    monkeypatch.setattr(ingest.http, "get", lambda url, **kw: Resp())
    with pytest.raises(RuntimeError, match="parsed 0 NAV rows from 4 scheme lines"):
        amfi_nav.fetch_and_ingest(con)
    ok = con.execute("SELECT ok FROM feed_runs WHERE feed = 'amfi_nav' ORDER BY run_at DESC LIMIT 1").fetchone()
    assert ok == (False,)


def test_plan_and_option_are_unknown_when_amfi_and_the_name_are_silent():
    text = NAVALL_8COL.replace(
        "135999;INF846K01ZZ9;-;Axis Children's Fund - Direct Plan - IDCW; ; ;30.0000",
        "135999;INF846K01ZZ9;-;ICICI Prudential Corporate Bond Fund; ; ;30.0000")
    row = amfi_nav.parse_navall(text)[0][-1]
    assert (row.plan, row.option) == ("unknown", "unknown")   # not a guessed regular/growth


def test_fetch_decodes_utf8_without_a_charset_header(con, monkeypatch):
    class Resp:
        content = NAVALL_8COL.encode("utf-8")   # requests would decode this as Latin-1

    import ingest.http
    monkeypatch.setattr(ingest.http, "get", lambda url, **kw: Resp())
    monkeypatch.setattr(amfi_nav, "archive", lambda text, as_of: None)
    amfi_nav.fetch_and_ingest(con)
    raw = con.execute("SELECT DISTINCT category_raw FROM schemes").fetchone()[0]
    assert "Children\u2019s" in raw and "\u00e2" not in raw


@pytest.mark.parametrize("header, expected", [
    ("Open Ended Schemes(Equity Schemes - ELSS- Tax Saver Fund)", "equity.elss"),
    ("Open Ended Schemes(Index Funds - Equity Funds)", "equity.index"),
    ("Open Ended Schemes(Exchange Traded Funds (ETFs) - Debt ETF)", "debt.etf"),
    ("Open Ended Schemes(Hybrid Schemes - Balanced Advantage Fund/ Dynamic Asset Allocation)", "hybrid.baf"),
    ("Open Ended Schemes(Income/Debt Oriented Schemes - Ultra Short to Short Term Fund)", "debt.low_duration"),
    ("Open Ended Schemes(Children\u2019s Fund - Childrens' Fund)", "solution.children"),
    ("Open Ended Schemes(Solution Oriented Scheme - Children\u2019s Fund)", "solution.children"),
    ("Open Ended Schemes(Gilt)", "debt.gilt"),
    ("Close Ended Schemes(ELSS)", "equity.elss_closed"),
    ("Close Ended Schemes(Income/Debt Oriented Schemes - Fixed Term Plan)", "debt.fixed_term"),
    ("Close Ended Schemes(Income/Debt Oriented Schemes - Other Debt Scheme)", "debt.closed_end"),
    ("Interval Fund Schemes(Income)", "debt.interval"),
    ("Open Ended Schemes(Equity Scheme - Flexi Cap Fund)", "equity.flexi_cap"),   # unchanged
])
def test_classify_2026_amfi_wording(header, expected):
    assert classify(header) == expected
