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
    assert probs == ["nse_bhavcopy: last data 2026-12-01, 6 days old"]
