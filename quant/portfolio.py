"""Portfolio summary over the local store: positions, XIRR, gains, flags.

Reads my_holdings / my_transactions written by ingest.cas_import and
ingest.groww_export. Everything here is read-only.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date

from quant.allocation import allocation
from quant.returns import value_on, xirr
from quant.tax import fifo, gains_report, tax_class

TAX_TYPES = {"STT_TAX", "STAMP_DUTY_TAX", "TDS_TAX"}
LOSS_AGE_DAYS = 365


def investor_flow(t: dict) -> float:
    """Cash flow from the investor's side: buys negative, money back positive."""
    amt = t.get("amount") or 0.0
    if t["type"] == "DIVIDEND_PAYOUT":
        return abs(amt)
    if t["type"] in TAX_TYPES:
        return -abs(amt)
    if not t.get("units"):
        return 0.0
    return -amt


def latest_positions(con) -> list[dict]:
    """Latest snapshot per (source, account, isin), MFs valued at the newest
    NAV we have when it is newer than the statement."""
    rows = con.execute("""
        WITH latest AS (
            SELECT source, max(as_of) AS as_of FROM my_holdings GROUP BY source)
        SELECT h.as_of, h.source, h.kind, h.isin, h.account, h.scheme_code, h.name,
               h.units, h.price, h.value, h.cost, s.category,
               n.nav, n.as_of AS nav_date
        FROM my_holdings h JOIN latest l USING (source, as_of)
        LEFT JOIN schemes s ON s.scheme_code = h.scheme_code
        LEFT JOIN (SELECT scheme_code, arg_max(nav, as_of) AS nav, max(as_of) AS as_of
                   FROM nav GROUP BY scheme_code) n ON n.scheme_code = h.scheme_code
        WHERE h.units > 0
    """).fetchall()
    cols = ["as_of", "source", "kind", "isin", "account", "scheme_code", "name", "units",
            "price", "value", "cost", "category", "nav", "nav_date"]
    out = []
    for r in rows:
        p = dict(zip(cols, r))
        if p["nav"] is not None and p["nav_date"] > p["as_of"]:
            p["price"], p["value"], p["value_date"] = p["nav"], p["units"] * p["nav"], p["nav_date"]
        else:
            p["value_date"] = p["as_of"]
        out.append(p)
    return out


def transactions(con) -> dict[tuple[str, str], list[dict]]:
    rows = con.execute("""SELECT account, isin, seq, scheme_code, name, date, type, units, amount, price
                          FROM my_transactions ORDER BY account, isin, seq""").fetchall()
    cols = ["account", "isin", "seq", "scheme_code", "name", "date", "type", "units", "amount", "price"]
    by: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        t = dict(zip(cols, r))
        by[(t["account"], t["isin"])].append(t)
    return by


def nav_series(con, scheme_code: int) -> list[tuple[date, float]]:
    return [(d, v) for d, v in con.execute(
        "SELECT as_of, nav FROM nav WHERE scheme_code = ? ORDER BY as_of", [scheme_code]).fetchall()]


def opportunity_cost(txns: list[dict], current_value: float, bench: list[tuple[date, float]],
                     on: date) -> dict | None:
    """Replay the same rupee flows into a benchmark NAV series. Returns what the
    benchmark position would be worth on `on` and the gap to the actual value."""
    units = 0.0
    for t in txns:
        f = investor_flow(t)
        if t["type"] in TAX_TYPES or f == 0:
            continue
        nav = value_on(bench, t["date"])
        if nav is None:
            return None                         # benchmark history too short
        units += -f / nav                       # buy when f<0, sell when f>0
    end_nav = value_on(bench, on)
    if end_nav is None:
        return None
    bench_value = units * end_nav
    return {"benchmark_value": round(bench_value, 2), "gap": round(bench_value - current_value, 2)}


def summary(con, today: date | None = None, benchmark_code: int | None = None) -> dict:
    today = today or date.today()
    positions = latest_positions(con)
    ledgers = transactions(con)
    bench = nav_series(con, benchmark_code) if benchmark_code else []

    all_flows: list[tuple[date, float]] = []
    realised_all = []
    holdings_out = []
    flags = []
    for p in positions:
        cls = tax_class(p["kind"], p["category"])
        h = {k: p[k] for k in ("name", "isin", "kind", "source", "category", "units", "value", "cost")}
        h["value_date"] = str(p["value_date"])
        h["tax_class"] = cls
        txns = ledgers.get((p["account"], p["isin"]), [])
        if txns:
            flows = [(t["date"], investor_flow(t)) for t in txns]
            flows.append((p["value_date"], p["value"] or 0.0))
            all_flows += flows
            h["xirr"] = _round(xirr(flows))
            lots, realised = fifo([t for t in txns if t["type"] not in TAX_TYPES])
            realised_all += [(cls, r) for r in realised]
            h["cost"] = round(sum(l.cost for l in lots), 2)
            price = p["price"] or 0.0
            old_losers = [l for l in lots
                          if (p["value_date"] - l.buy_date).days > LOSS_AGE_DAYS and price * l.units < l.cost]
            if old_losers:
                loss = sum(l.cost - price * l.units for l in old_losers)
                flags.append({"name": p["name"], "flag": "below_cost_over_12m",
                              "lots": len(old_losers), "unrealised_loss": round(loss, 2),
                              "oldest": str(min(l.buy_date for l in old_losers))})
            if bench:
                oc = opportunity_cost(txns, p["value"] or 0.0, bench, p["value_date"])
                if oc:
                    h["opportunity_cost"] = oc
        elif p["cost"] and p["value"] is not None and p["value"] < p["cost"]:
            flags.append({"name": p["name"], "flag": "below_cost_age_unknown",
                          "unrealised_loss": round(p["cost"] - p["value"], 2)})
        if h["cost"] and h["value"] is not None:
            h["unrealised_gain"] = round(h["value"] - h["cost"], 2)
        holdings_out.append(h)

    alloc = allocation([{"kind": p["kind"], "category": p["category"], "value": p["value"]}
                        for p in positions])
    holdings_out.sort(key=lambda h: -(h["value"] or 0))
    return {
        "as_of": str(max((p["value_date"] for p in positions), default=today)),
        "total_value": alloc["total_value"] if positions else 0.0,
        "portfolio_xirr": _round(xirr(all_flows)) if all_flows else None,
        "allocation": alloc,
        "holdings": holdings_out,
        "flags": flags,
        "realised_gains": gains_report(realised_all),
        "benchmark_code": benchmark_code,
    }


def _round(x):
    return round(x, 4) if x is not None else None
