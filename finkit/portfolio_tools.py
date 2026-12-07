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
