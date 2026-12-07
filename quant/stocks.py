"""Price-based screen for direct-equity (satellite) holdings.

Inputs are NSE bhavcopy rows only. There is no corporate-action feed, so a
split or bonus would look like a crash in raw closes; but NSE restates
PREVCLOSE on the ex-date, so chaining close/prev_close day to day gives a
split- and bonus-adjusted series with no extra data.

Metrics (all as of a date, nothing later read):
  ret_12_1 / ret_6_1   momentum over 12 / 6 months, skipping the last month
  rel_12_1             ret_12_1 minus the benchmark's (index fund NAV)
  dd_52w               drop from the 52-week high
  pos_52w              where the price sits in its 52-week range (0 low .. 1 high)
  above_200d           price above its 200-day average
  vol_ann              annualised daily volatility
  value_cr_median      median daily traded value over 60 sessions, Rs crore
Reason codes turn these into flags; thresholds live in THRESHOLDS.
"""
from __future__ import annotations

import math
import statistics
from datetime import date, timedelta

TRADING_DAYS = 250
SKIP = 21                         # skip the latest month (short-term reversal)
THRESHOLDS = {"deep_drawdown": 0.30, "illiquid_cr": 1.0, "high_vol": 0.45,
              "momentum_strong": 0.10, "momentum_weak": -0.10}


def adjusted_series(rows: list[tuple[date, float, float | None]]) -> list[tuple[date, float]]:
    """rows: (date, close, prev_close) sorted by date -> adjusted closes, the
    latest equal to the latest close. A missing/zero prev_close breaks no chain:
    that day's return falls back to close / previous close."""
    if not rows:
        return []
    rets = [1.0]
    for (_, c0, _), (_, c1, p1) in zip(rows, rows[1:]):
        base = p1 if p1 else c0
        rets.append(c1 / base if base else 1.0)
    adj = [0.0] * len(rows)
    adj[-1] = rows[-1][1]
    for i in range(len(rows) - 1, 0, -1):
        adj[i - 1] = adj[i] / rets[i]
    return [(d, a) for (d, _, _), a in zip(rows, adj)]


def _ret(series, end_idx: int, back: int) -> float | None:
    start = end_idx - back
    if start < 0 or end_idx < 0:
        return None
    return series[end_idx][1] / series[start][1] - 1


def bench_return(bench: list[tuple[date, float]], start: date, end: date) -> float | None:
    s = [v for d, v in bench if d <= start]
    e = [v for d, v in bench if d <= end]
    return e[-1] / s[-1] - 1 if s and e else None


def metrics(adj: list[tuple[date, float]], values_cr: list[float], as_of: date,
            bench: list[tuple[date, float]] | None = None) -> dict:
    adj = [(d, v) for d, v in adj if d <= as_of]
    n = len(adj)
    out: dict = {"sessions": n, "price_date": str(adj[-1][0]) if adj else None}
    if n < 60:
        out["reasons"] = ["INSUFFICIENT_PRICE_HISTORY"]
        return out
    last = n - 1
    out["ret_12_1"] = _ret(adj, last - SKIP, TRADING_DAYS - SKIP) if n > TRADING_DAYS else None
    out["ret_6_1"] = _ret(adj, last - SKIP, TRADING_DAYS // 2 - SKIP) if n > TRADING_DAYS // 2 else None
    if bench and out["ret_12_1"] is not None:
        b = bench_return(bench, adj[last - TRADING_DAYS][0], adj[last - SKIP][0])
        out["rel_12_1"] = out["ret_12_1"] - b if b is not None else None
    year = [v for _, v in adj[-TRADING_DAYS:]]
    hi, lo, px = max(year), min(year), adj[-1][1]
    out["dd_52w"] = 1 - px / hi
    out["pos_52w"] = (px - lo) / (hi - lo) if hi > lo else 1.0
    if n >= 200:
        out["above_200d"] = px > statistics.fmean(v for _, v in adj[-200:])
    daily = [b / a - 1 for (_, a), (_, b) in zip(adj[-TRADING_DAYS - 1:], adj[-TRADING_DAYS:])]
    out["vol_ann"] = statistics.pstdev(daily) * math.sqrt(TRADING_DAYS)
    vals = [v for v in values_cr[-60:] if v is not None]
    out["value_cr_median"] = statistics.median(vals) if vals else None
    out["reasons"] = reasons(out)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def reasons(m: dict) -> list[str]:
    t, r = THRESHOLDS, []
    mom = m.get("rel_12_1", m.get("ret_12_1"))
    if mom is not None:
        r.append("MOMENTUM_STRONG" if mom >= t["momentum_strong"] else
                 "MOMENTUM_WEAK" if mom <= t["momentum_weak"] else "MOMENTUM_NEUTRAL")
    else:
        r.append("SHORT_PRICE_HISTORY")
    if m.get("dd_52w", 0) >= t["deep_drawdown"]:
        r.append("DEEP_DRAWDOWN")
    if m.get("above_200d") is False:
        r.append("BELOW_200D_AVERAGE")
    if m.get("vol_ann", 0) >= t["high_vol"]:
        r.append("HIGH_VOLATILITY")
    if m.get("value_cr_median") is not None and m["value_cr_median"] < t["illiquid_cr"]:
        r.append("ILLIQUID")
    return r


# --- store-backed -----------------------------------------------------------------

def stock_rows(con, isin: str, as_of: date, days: int = 420):
    return con.execute("""SELECT as_of, close, prev_close, volume FROM prices
                          WHERE isin = ? AND as_of <= ? AND as_of > ? ORDER BY as_of""",
                       [isin, as_of, as_of - timedelta(days=days)]).fetchall()


def profile(con, isin: str, as_of: date | None = None, benchmark_code: int | None = None) -> dict:
    as_of = as_of or date.today()
    meta = con.execute("SELECT symbol, name FROM stocks WHERE isin = ?", [isin]).fetchone()
    rows = stock_rows(con, isin, as_of)
    adj = adjusted_series([(d, c, p) for d, c, p, _ in rows])
    values = [c * v / 1e7 if v else None for _, c, _, v in rows]          # Rs crore
    bench = None
    if benchmark_code:
        bench = con.execute("SELECT as_of, nav FROM nav WHERE scheme_code = ? AND as_of <= ? ORDER BY as_of",
                            [benchmark_code, as_of]).fetchall()
    m = metrics(adj, values, as_of, bench)
    return {"isin": isin, "symbol": meta[0] if meta else None, "name": meta[1] if meta else None,
            "as_of": str(as_of), **m}


def screen_holdings(con, as_of: date | None = None, benchmark_code: int | None = None) -> list[dict]:
    from quant.portfolio import latest_positions
    held = [p for p in latest_positions(con) if p["kind"] == "equity"]
    out = []
    for p in held:
        prof = profile(con, p["isin"], as_of, benchmark_code)
        prof["value"] = p["value"]
        out.append(prof)
    return sorted(out, key=lambda x: -(x["value"] or 0))


def resolve_stock(con, query: str) -> str | None:
    """ISIN, NSE symbol or a name fragment -> ISIN."""
    q = query.strip()
    r = con.execute("SELECT isin FROM stocks WHERE isin = ? OR upper(symbol) = upper(?)", [q, q]).fetchone()
    if r:
        return r[0]
    r = con.execute("""SELECT isin FROM stocks WHERE name ILIKE ? ORDER BY last_seen DESC, length(name) LIMIT 1""",
                    [f"%{q}%"]).fetchone()
    return r[0] if r else None
