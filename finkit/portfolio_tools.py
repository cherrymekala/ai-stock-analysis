"""Agent tools over the personal portfolio store (Phase 1).

Kept apart from the filings tools: these read private data from the local
DuckDB file, so an agent only gets them when the caller registers them.
"""
from __future__ import annotations

from finkit.tools import ToolRegistry


def register_portfolio_tools(reg: ToolRegistry, db_path: str | None = None) -> ToolRegistry:
    def _con():
        from store import db
        return db.connect(db_path)

    @reg.register(description=(
        "Summary of the user's own Indian portfolio from their imported CAS: total value, "
        "XIRR per holding and overall, asset allocation, realised gains and estimated tax per "
        "financial year, and flags such as holdings below cost for over 12 months. "
        "benchmark_code (AMFI scheme code, optional) adds the opportunity cost of each fund "
        "against that benchmark. Use for any question about 'my portfolio'."))
    def get_portfolio_summary(benchmark_code: int = 0) -> dict:
        from quant.portfolio import summary
        s = summary(_con(), benchmark_code=benchmark_code or None)
        if not s["holdings"]:
            return {"error": "No holdings imported yet. Run `python cli.py import-cas <pdf>` first."}
        return s

    @reg.register(description=(
        "Portfolio overlap between two mutual funds by AMFI scheme code, from their latest "
        "disclosed holdings: the common portion (0-1) and the top shared stocks. High overlap "
        "means the second fund adds little diversification."))
    def get_overlap(scheme_a: int, scheme_b: int) -> dict:
        from quant.overlap import overlap
        con = _con()
        w = {}
        for code in (scheme_a, scheme_b):
            rows = con.execute("""SELECT isin, weight FROM fund_holdings WHERE scheme_code = ?
                                  AND as_of = (SELECT max(as_of) FROM fund_holdings WHERE scheme_code = ?)""",
                               [code, code]).fetchall()
            if not rows:
                return {"error": f"No disclosed holdings for scheme {code}; load its AMC portfolio first."}
            w[code] = dict(rows)
        return overlap(w[scheme_a], w[scheme_b])

    return reg


def register_suggestion_tools(reg: ToolRegistry, db_path: str | None = None,
                              profile_path: str | None = None) -> ToolRegistry:
    """Phase 2 tools. All read-only; the LLM gets decisions, never makes them."""
    def _con():
        from store import db
        return db.connect(db_path)

    def _profile():
        from policy import profile
        return profile.load(profile_path)

    @reg.register(description=(
        "Scorecard for one mutual fund (AMFI scheme code) against its category peers: score, rank, "
        "Sortino/Sharpe/capture/alpha over 5y and 3y with percentiles, TER and reason codes."))
    def get_fund_scorecard(scheme_code: int) -> dict:
        from datetime import date

        from quant.scorecard import scorecard_for_category
        con = _con()
        row = con.execute("SELECT category FROM schemes WHERE scheme_code = ?", [scheme_code]).fetchone()
        if not row:
            return {"error": f"Unknown scheme code {scheme_code}."}
        bench = None
        try:
            bench = _profile().benchmark_code
        except FileNotFoundError:
            pass
        for s in scorecard_for_category(con, row[0], date.today(), bench):
            if s.scheme_code == scheme_code:
                return s.to_dict()
        return {"error": f"Scheme {scheme_code} is not a direct-growth plan; scorecards cover direct-growth peers."}

    @reg.register(description=(
        "The decision packet: where this month's investment should go per goal bucket, with ranked "
        "eligible funds, reason codes and data date, plus any band breaches and flags. Explain it; "
        "do not change it."))
    def get_suggestions() -> dict:
        from policy.suggest import build_packet
        try:
            return build_packet(_con(), _profile())
        except FileNotFoundError as e:
            return {"error": str(e)}

    @reg.register(description=(
        "Rebalance plan per goal: current vs target share of each bucket, band breaches, how to split "
        "this month's new money (cash flow first), and any sale with its estimated realised gain."))
    def get_rebalance_plan() -> dict:
        from policy.suggest import build_packet
        try:
            p = build_packet(_con(), _profile())
        except FileNotFoundError as e:
            return {"error": str(e)}
        return {"as_of": p["as_of"], "plans": p["plans"], "sell_only_at_profit": p["sell_only_at_profit"]}

    @reg.register(description=(
        "Price profile of one NSE stock (ISIN, symbol or name): 12-1 and 6-1 month momentum, "
        "momentum relative to the benchmark index fund, drop from 52-week high, position in the "
        "52-week range, 200-day average, volatility, median daily traded value, and reason codes. "
        "Split/bonus adjusted. No shareholding or pledge data."))
    def get_stock_profile(stock: str) -> dict:
        from quant.stocks import profile, resolve_stock
        con = _con()
        isin = resolve_stock(con, stock)
        if not isin:
            return {"error": f"No NSE stock matches {stock!r}."}
        bench = None
        try:
            bench = _profile().benchmark_code
        except FileNotFoundError:
            pass
        return profile(con, isin, benchmark_code=bench)

    return reg
