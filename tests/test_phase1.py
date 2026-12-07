"""Phase 1: CAS/Groww import, returns, FIFO tax, overlap, look-through, summary.
All synthetic; no personal data and no casparser needed."""
from datetime import date

import pytest

from finkit.portfolio_tools import register_portfolio_tools
from finkit.tools import ToolRegistry
from ingest.cas_import import CASImportError, import_cas, rows_from_cas
from ingest.groww_export import parse_groww_csv
from quant.allocation import allocation
from quant.lookthrough import lookthrough
from quant.overlap import overlap
from quant.portfolio import opportunity_cost, summary
from quant.returns import cagr, rolling_cagr, xirr
from quant.tax import fifo, gains_report, is_long_term, tax_class
from store import db


def cas_fixture(warnings=()):
    tx = lambda d, typ, units, amt, nav: {"date": d, "description": typ, "type": typ,  # noqa: E731
                                           "units": units, "amount": amt, "nav": nav, "balance": None}
    return {
        "statement_period": {"from": "01-Jan-2020", "to": "2026-12-01"},
        "parse_warnings": list(warnings),
        "folios": [{"folio": "123/45", "amc": "Test AMC", "schemes": [
            {"scheme": "Test Flexi Cap Direct Growth", "isin": "INF000TEST01", "amfi": "100001",
             "rta": "CAMS", "rta_code": "X", "open": 0, "close": 150, "close_calculated": 150,
             "valuation": {"date": "2026-12-01", "nav": 30, "value": 4500, "cost": 2000},
             "transactions": [tx("2023-01-02", "PURCHASE_SIP", 100, 1000, 10),
                              tx("2024-01-02", "PURCHASE_SIP", 100, 2000, 20),
                              tx("2025-06-02", "REDEMPTION", -50, -1250, 25)]},
            {"scheme": "Test Small Cap Direct Growth", "isin": "INF000TEST02", "amfi": "100002",
             "rta": "CAMS", "rta_code": "Y", "open": 0, "close": 100, "close_calculated": 100,
             "valuation": {"date": "2026-12-01", "nav": 8, "value": 800, "cost": 1000},
             "transactions": [tx("2024-03-01", "PURCHASE", 100, 1000, 10)]},
        ]}],
        "accounts": [{"name": "CDSL", "type": "CDSL", "dp_id": "12", "client_id": "34", "folios": 0,
                      "balance": 0, "owners": [], "bonds": [], "mutual_funds": [],
                      "equities": [{"name": "TEST LTD", "isin": "INE000TEST01", "num_shares": 10,
                                    "price": 500, "value": 5000}]}],
    }


@pytest.fixture
def con():
    c = db.connect(":memory:")
    c.execute("""INSERT INTO schemes VALUES
        (100001, 'Test Flexi Cap', 'Test AMC', '', 'equity.flexi_cap', 'direct', 'growth', 'INF000TEST01', NULL, '2020-01-01', '2026-12-01'),
        (100002, 'Test Small Cap', 'Test AMC', '', 'equity.small_cap', 'direct', 'growth', 'INF000TEST02', NULL, '2020-01-01', '2026-12-01')""")
    return c


# --- import ------------------------------------------------------------------

def test_cas_rows_cover_mf_and_demat():
    h, t, as_of = rows_from_cas(cas_fixture())
    assert as_of == date(2026, 12, 1)
    assert {(r["source"], r["kind"], r["isin"]) for r in h} == {
        ("cas_cams", "mf", "INF000TEST01"), ("cas_cams", "mf", "INF000TEST02"),
        ("cas_cdsl", "equity", "INE000TEST01")}
    assert len(t) == 4 and t[0]["date"] == date(2023, 1, 2) and t[2]["units"] == -50


def test_cas_with_parse_warnings_is_refused():
    with pytest.raises(CASImportError, match="parse warnings"):
        rows_from_cas(cas_fixture(warnings=["balance mismatch in folio 123/45"]))


def test_cas_import_is_idempotent(con):
    import_cas(con, cas_fixture())
    import_cas(con, cas_fixture())
    assert con.execute("SELECT count(*) FROM my_holdings").fetchone()[0] == 3
    assert con.execute("SELECT count(*) FROM my_transactions").fetchone()[0] == 4


def test_groww_csv_finds_header_and_skips_rows_without_isin():
    text = ("Holdings statement\nClient: XXXX\n"
            "Stock Name,ISIN,Quantity,Average buy price,Closing price\n"
            "TEST LTD,INE000TEST01,10,\"1,200.50\",1300\n"
            "NO ISIN CO,,5,100,90\n")
    rows, skipped = parse_groww_csv(text, date(2026, 12, 5))
    assert len(rows) == 1 and rows[0]["cost"] == pytest.approx(12005.0)
    assert rows[0]["value"] == 13000 and skipped == ["NO ISIN CO"]


# --- returns -----------------------------------------------------------------

def test_xirr_simple_and_known_case():
    assert xirr([(date(2025, 1, 1), -1000), (date(2026, 1, 1), 1100)]) == pytest.approx(0.10, abs=1e-6)
    # irregular flows: the rate must zero the NPV (Excel XIRR convention, 365-day years)
    flows = [(date(2024, 1, 1), -10000), (date(2024, 7, 1), -5000), (date(2025, 1, 1), 16500)]
    r = xirr(flows)
    assert sum(a / (1 + r) ** ((d - flows[0][0]).days / 365) for d, a in flows) == pytest.approx(0, abs=1e-6)
    assert r == pytest.approx(0.1202, abs=1e-4)
    assert xirr([(date(2025, 1, 1), -1000)]) is None


def test_cagr_and_rolling():
    assert cagr(100, 121, 2) == pytest.approx(0.10)
    series = [(date(2020 + y, 1, 1), 100 * 1.1 ** y) for y in range(6)]
    roll = rolling_cagr(series, years=3, step_days=1)
    assert [d.year for d, _ in roll] == [2023, 2024, 2025]
    assert all(c == pytest.approx(0.10, abs=1e-3) for _, c in roll)


# --- tax ---------------------------------------------------------------------

def test_fifo_sells_oldest_lot_first():
    lots, realised = fifo([
        {"date": date(2023, 1, 2), "units": 100, "amount": 1000},
        {"date": date(2024, 1, 2), "units": 100, "amount": 2000},
        {"date": date(2025, 6, 2), "units": -150, "amount": -3750},
    ])
    assert [(r.buy_date.year, r.units, r.cost, r.proceeds) for r in realised] == [
        (2023, 100, 1000, 2500), (2024, 50, 1000, 1250)]
    assert len(lots) == 1 and lots[0].units == 50 and lots[0].cost == pytest.approx(1000)


def test_fifo_rejects_overselling():
    with pytest.raises(ValueError, match="more units than held"):
        fifo([{"date": date(2024, 1, 1), "units": 10, "amount": 100},
              {"date": date(2024, 2, 1), "units": -11, "amount": -120}])


def test_holding_periods_and_classes():
    assert tax_class("mf", "equity.flexi_cap") == "equity"
    assert tax_class("mf", "hybrid.arbitrage") == "equity"
    assert tax_class("mf", "debt.liquid") == "debt"
    assert tax_class("mf", "other.gold_etf") == "other"
    assert is_long_term("equity", date(2024, 1, 2), date(2025, 1, 2)) is False   # exactly 12 m
    assert is_long_term("equity", date(2024, 1, 2), date(2025, 1, 3)) is True
    assert is_long_term("debt", date(2023, 4, 1), date(2030, 1, 1)) is None      # specified MF: slab
    assert is_long_term("debt", date(2022, 1, 1), date(2024, 8, 1)) is True      # >24 m after Jul 2024


def test_gains_report_applies_exemption_and_rates():
    from quant.tax import Realised
    rep = gains_report([
        ("equity", Realised(date(2023, 1, 1), date(2025, 6, 1), 1, 100_000, 300_000)),   # LT 2L
        ("equity", Realised(date(2025, 1, 1), date(2025, 6, 1), 1, 100_000, 150_000)),   # ST 50k
    ])
    fy = rep["FY2025-26"]
    assert fy["equity_ltcg"] == 200_000 and fy["equity_stcg"] == 50_000
    assert fy["equity_tax_estimate"] == pytest.approx(75_000 * 0.125 + 50_000 * 0.20)


# --- overlap / look-through / allocation ------------------------------------

def test_overlap_hand_computed_pair():
    a = {"RELIANCE": 0.10, "HDFCBANK": 0.08, "INFY": 0.05, "TCS": 0.02}
    b = {"RELIANCE": 0.06, "HDFCBANK": 0.09, "ITC": 0.07}
    r = overlap(a, b)
    assert r["overlap"] == pytest.approx(0.06 + 0.08) and r["common_count"] == 2
    assert r["top_common"][0] == ("HDFCBANK", 0.08)


def test_lookthrough_spreads_funds_and_keeps_undisclosed_rest():
    pos = [{"kind": "mf", "isin": "F1", "scheme_code": 1, "value": 1000},
           {"kind": "equity", "isin": "S1", "name": "Stock One", "value": 500, "sector": "IT"}]
    fh = {1: [{"isin": "S1", "name": "Stock One", "sector": "IT", "weight": 0.5},
              {"isin": "S2", "name": "Stock Two", "sector": "Banks", "weight": 0.4}]}
    r = lookthrough(pos, fh)
    got = {name: v for name, v, _ in r["securities"]}
    assert got == {"Stock One": 1000, "Stock Two": 400, "unknown:1": 100}
    assert r["sectors"]["IT"] == pytest.approx(1000 / 1500, abs=1e-4)


def test_allocation_buckets():
    r = allocation([{"kind": "equity", "category": None, "value": 50},
                    {"kind": "mf", "category": "debt.liquid", "value": 30},
                    {"kind": "mf", "category": "other.gold_etf", "value": 20}])
    assert r["by_asset"] == {"equity": 0.5, "debt": 0.3, "commodities": 0.2}


# --- summary -----------------------------------------------------------------

def test_summary_end_to_end(con):
    import_cas(con, cas_fixture())
    s = summary(con, today=date(2026, 12, 1))
    assert s["total_value"] == 4500 + 800 + 5000
    by = {h["isin"]: h for h in s["holdings"]}
    flexi = by["INF000TEST01"]
    # FIFO: the 50 sold came from the 2023 lot (cost 10/unit) -> 50*10 + 2000 left
    assert flexi["cost"] == pytest.approx(2500)
    assert flexi["xirr"] is not None and flexi["xirr"] > 0
    # small cap: bought Mar 2024 at 1000, now 800 -> below cost for > 12 months
    assert any(f["name"].startswith("Test Small") and f["flag"] == "below_cost_over_12m" for f in s["flags"])
    assert s["realised_gains"]["FY2025-26"]["equity_ltcg"] == pytest.approx(1250 - 500)


def test_summary_uses_newer_nav_than_statement(con):
    import_cas(con, cas_fixture())
    con.execute("INSERT INTO nav VALUES (100002, '2026-12-05', 12.0, 'amfi_daily', now())")
    s = summary(con)
    small = next(h for h in s["holdings"] if h["isin"] == "INF000TEST02")
    assert small["value"] == 1200 and small["value_date"] == "2026-12-05"


def test_opportunity_cost_replays_flows():
    bench = [(date(2024, 1, 1), 10.0), (date(2025, 1, 1), 20.0)]
    txns = [{"date": date(2024, 1, 1), "type": "PURCHASE", "units": 10, "amount": 100}]
    r = opportunity_cost(txns, current_value=150, bench=bench, on=date(2025, 1, 1))
    assert r == {"benchmark_value": 200.0, "gap": 50.0}


def test_portfolio_tools(tmp_path):
    path = str(tmp_path / "t.duckdb")
    reg = register_portfolio_tools(ToolRegistry(), db_path=path)
    assert "error" in reg.get("get_portfolio_summary").fn()
    c = db.connect(path)
    for code, rows in ((1, [("A", 0.1), ("B", 0.2)]), (2, [("B", 0.15), ("C", 0.3)])):
        for isin, w in rows:
            c.execute("INSERT INTO fund_holdings VALUES (?, '2026-11-30', ?, NULL, NULL, 'equity', ?, now())",
                      [code, isin, w])
    c.close()
    assert reg.get("get_overlap").fn(1, 2)["overlap"] == pytest.approx(0.15)
    assert "error" in reg.get("get_overlap").fn(1, 3)
