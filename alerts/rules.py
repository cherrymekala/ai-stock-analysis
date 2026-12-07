"""Alert rules. Each rule reads the store and returns Alert objects; none of
them sends anything. The engine dedupes and delivers.

Reason codes are stable strings so alerts can be filtered and counted.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass
from datetime import date, timedelta

from quant.portfolio import latest_positions, transactions
from quant.tax import fifo

DRAWDOWN_LEVELS = (0.10, 0.20, 0.30)
Z_THRESHOLD = 2.0
LTCG_EXEMPTION = 125_000
AMFI_URL = "https://www.amfiindia.com/net-asset-value"
NSE_QUOTE = "https://www.nseindia.com/get-quotes/equity?symbol={symbol}"
MFAPI_URL = "https://www.mfapi.in/mf/{code}"


@dataclass
class Alert:
    rule: str            # reason code, e.g. BIG_MOVE
    subject: str         # what it is about (ISIN, scheme code, feed, goal)
    title: str
    body: str
    source: str = ""     # link a human can open to check the claim
    severity: str = "info"   # info | warn

    def text(self) -> str:
        s = f"**[{self.rule}] {self.title}**\n{self.body}"
        return s + (f"\nSource: <{self.source}>" if self.source else "")


# --- helpers ------------------------------------------------------------------

def _held(con):
    """Held positions with a price series key: (position, series, link)."""
    out = []
    for p in latest_positions(con):
        if p["kind"] == "mf" and p["scheme_code"]:
            s = con.execute("SELECT as_of, nav FROM nav WHERE scheme_code = ? ORDER BY as_of",
                            [p["scheme_code"]]).fetchall()
            out.append((p, s, MFAPI_URL.format(code=p["scheme_code"])))
        elif p["kind"] == "equity":
            from ingest.nse_bhavcopy import adjusted_close
            sym = con.execute("SELECT symbol FROM stocks WHERE isin = ?", [p["isin"]]).fetchone()
            out.append((p, adjusted_close(con, p["isin"]),
                        NSE_QUOTE.format(symbol=sym[0]) if sym and sym[0] else ""))
    return out


def _name(p):
    return p["name"] or p["isin"]


# --- price rules ----------------------------------------------------------------

def big_moves(con, today: date, lookback_days: int = 365) -> list[Alert]:
    """Latest daily move beyond 2 sigma of the past year's daily moves.
    Only fires when the latest point is today or yesterday (no stale alerts)."""
    out = []
    for p, s, link in _held(con):
        s = [(d, v) for d, v in s if d <= today]
        if len(s) < 60 or (today - s[-1][0]).days > 1:
            continue
        rets = [(d1, v1 / v0 - 1) for (_, v0), (d1, v1) in zip(s, s[1:]) if v0]
        hist = [r for d, r in rets[:-1] if d >= today - timedelta(days=lookback_days)]
        if len(hist) < 50:
            continue
        sd = statistics.pstdev(hist)
        d, r = rets[-1]
        if sd and abs(r) / sd > Z_THRESHOLD:
            out.append(Alert("BIG_MOVE", p["isin"], f"{_name(p)} {r:+.1%} on {d}",
                             f"A {abs(r) / sd:.1f}-sigma day (typical daily move {sd:.1%}).",
                             link, "warn" if r < 0 else "info"))
    return out


def drawdowns(con, today: date) -> list[Alert]:
    """Fires on the day a holding first falls through 10/20/30% below its 1-year high."""
    out = []
    for p, s, link in _held(con):
        s = [(d, v) for d, v in s if d <= today and d >= today - timedelta(days=366)]
        if len(s) < 2 or (today - s[-1][0]).days > 1:
            continue
        peak_now = max(v for _, v in s)
        peak_prev = max(v for _, v in s[:-1])
        dd_now = 1 - s[-1][1] / peak_now
        dd_prev = 1 - s[-2][1] / peak_prev
        crossed = [lvl for lvl in DRAWDOWN_LEVELS if dd_prev < lvl <= dd_now]
        if crossed:
            lvl = max(crossed)
            out.append(Alert(f"DRAWDOWN_{int(lvl * 100)}", p["isin"],
                             f"{_name(p)} is {dd_now:.0%} below its 1-year high",
                             f"High {peak_now:,.2f}, now {s[-1][1]:,.2f} ({s[-1][0]}).", link, "warn"))
    return out


# --- news and fund changes ------------------------------------------------------

def announcements(con, today: date) -> list[Alert]:
    held = {p["isin"]: p for p in latest_positions(con) if p["kind"] == "equity"}
    if not held:
        return []
    rows = con.execute(f"""SELECT isin, published_at, title, url FROM announcements
                           WHERE isin IN ({','.join('?' * len(held))})
                           AND CAST(published_at AS DATE) >= ? AND CAST(published_at AS DATE) <= ?
                           ORDER BY published_at""",
                       [*held, today - timedelta(days=1), today]).fetchall()
    by: dict[str, list] = {}
    for isin, ts, title, url in rows:
        by.setdefault(isin, []).append((ts, title, url))
    out = []
    for isin, items in by.items():          # one alert per stock per day, listing all
        body = "\n".join(f"- {t:%d %b %H:%M} {title}" + (f" <{url}>" if url else "") for t, title, url in items[:5])
        if len(items) > 5:
            body += f"\n- and {len(items) - 5} more"
        out.append(Alert("NEW_ANNOUNCEMENT", isin, f"{_name(held[isin])}: {len(items)} new announcement(s)",
                         body, items[-1][2] or ""))
    return out


def fund_changes(con, today: date) -> list[Alert]:
    """Category, riskometer or manager change on a held fund. The first sighting
    only records the value; an alert needs a change from a recorded value."""
    from store import db
    out = []
    for p in latest_positions(con):
        code = p["scheme_code"]
        if p["kind"] != "mf" or not code:
            continue
        meta = con.execute("""SELECT arg_max(riskometer, as_of), arg_max(coalesce(managers,
                                     CAST(manager_since AS VARCHAR)), as_of)
                              FROM scheme_meta WHERE scheme_code = ? AND as_of <= ?""", [code, today]).fetchone()
        current = {"category": p["category"], "riskometer": meta[0] if meta else None,
                   "manager": meta[1] if meta else None}
        for field, value in current.items():
            if value is None:
                continue
            key = f"{field}:{code}"
            prev = con.execute("SELECT value FROM alert_state WHERE key = ?", [key]).fetchone()
            if prev is not None and prev[0] != str(value):
                rule = {"category": "CATEGORY_CHANGE", "riskometer": "RISKOMETER_CHANGE",
                        "manager": "MANAGER_CHANGE"}[field]
                out.append(Alert(rule, str(code), f"{_name(p)}: {field} changed",
                                 f"{prev[0]} -> {value}. Check the fund still fits its goal bucket.",
                                 MFAPI_URL.format(code=code), "warn"))
            db.upsert(con, "alert_state", [{"key": key, "value": str(value), "updated_at": db.now_utc()}])
    return out


# --- portfolio rules -----------------------------------------------------------

def band_breaches(con, today: date, profile) -> list[Alert]:
    if profile is None:
        return []
    from policy.suggest import build_packet
    out = []
    for plan in build_packet(con, profile, today)["plans"]:
        for b in plan["buckets"]:
            if b["breach"]:
                out.append(Alert("BAND_BREACH", f"{plan['goal']}:{b['bucket']}",
                                 f"{plan['goal']}: {b['bucket']} at {b['current']:.0%} (target {b['target']:.0%})",
                                 "Run `python cli.py suggest` for the cash-flow-first fix.", "", "warn"))
    return out


def overlaps(con, today: date, threshold: float = 0.5) -> list[Alert]:
    from quant.overlap import overlap
    codes = sorted({p["scheme_code"] for p in latest_positions(con) if p["kind"] == "mf" and p["scheme_code"]})
    w = {}
    for c in codes:
        rows = con.execute("""SELECT isin, weight FROM fund_holdings WHERE scheme_code = ? AND as_of =
                              (SELECT max(as_of) FROM fund_holdings WHERE scheme_code = ? AND as_of <= ?)""",
                           [c, c, today]).fetchall()
        if rows:
            w[c] = dict(rows)
    out = []
    have = sorted(w)
    for i, a in enumerate(have):
        for b in have[i + 1:]:
            o = overlap(w[a], w[b])["overlap"]
            if o >= threshold:
                out.append(Alert("HIGH_OVERLAP", f"{a}-{b}", f"Funds {a} and {b} overlap {o:.0%}",
                                 "The second fund adds little diversification.", ""))
    return out


def ltcg_harvest(con, today: date) -> list[Alert]:
    """1 Feb - 31 Mar: unused equity LTCG exemption that booking gains could use.
    Realise-and-rebuy resets cost basis; only gains, never losses, are involved."""
    if not (today.month in (2, 3)):
        return []
    from quant.tax import financial_year, is_long_term, tax_class
    fy = financial_year(today)
    realised = 0.0
    unrealised_lt = 0.0
    positions = {(p["account"], p["isin"]): p for p in latest_positions(con)}
    for key, txns in transactions(con).items():
        p = positions.get(key)
        cls = tax_class(p["kind"], p["category"]) if p else "equity"
        if cls != "equity":
            continue
        lots, sold = fifo([t for t in txns if t["type"] not in {"STT_TAX", "STAMP_DUTY_TAX", "TDS_TAX"}])
        realised += sum(r.gain for r in sold if financial_year(r.sell_date) == fy
                        and is_long_term("equity", r.buy_date, r.sell_date))
        if p and p["price"]:
            unrealised_lt += sum(max(p["price"] * l.units - l.cost, 0) for l in lots
                                 if is_long_term("equity", l.buy_date, today))
    room = LTCG_EXEMPTION - max(realised, 0)
    if room <= 1000 or unrealised_lt <= 1000:
        return []
    usable = min(room, unrealised_lt)
    return [Alert("LTCG_HARVEST_WINDOW", fy, f"Rs {usable:,.0f} of tax-free LTCG left for {fy}",
                  f"Exemption left Rs {room:,.0f}; long-term unrealised equity gains Rs {unrealised_lt:,.0f}. "
                  "Booking and re-buying before 31 Mar raises your cost basis at no tax. "
                  "Check exit loads first.", "")]


# --- feeds ---------------------------------------------------------------------

def business_days_between(a: date, b: date) -> int:
    """Weekdays after a up to and including b."""
    n, d = 0, a
    while d < b:
        d += timedelta(days=1)
        n += d.weekday() < 5
    return n


# AMFI publishes each business day's NAV that evening; NSE skips exchange holidays,
# so allow one extra business day before calling a feed stale.
FEED_MAX_BUSINESS_LAG = {"amfi_nav": 1, "nse_bhavcopy": 2}


def feed_health(con, today: date) -> list[Alert]:
    out = []
    for feed, lag in FEED_MAX_BUSINESS_LAG.items():
        last = con.execute("SELECT max(as_of) FROM feed_runs WHERE feed = ? AND ok AND rows > 0",
                           [feed]).fetchone()[0]
        if last is None:
            continue                          # never configured: not a failure
        gap = business_days_between(last, today)
        if gap > lag:
            msg = con.execute("""SELECT arg_max(message, run_at) FROM feed_runs
                                 WHERE feed = ? AND NOT ok""", [feed]).fetchone()[0]
            out.append(Alert("FEED_STALE", feed, f"{feed}: no new data for {gap} business days",
                             f"Last good data {last}." + (f" Last error: {msg}" if msg else ""), "", "warn"))
    return out


ALL_RULES = ["big_moves", "drawdowns", "announcements", "fund_changes", "band_breaches",
             "overlaps", "ltcg_harvest", "feed_health"]
