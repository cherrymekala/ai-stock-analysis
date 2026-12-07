"""Daily feed health check.

Runs after ingest. Reports a feed as stale when its last successful run is
older than the allowed lag in business days (AMFI: 1; NSE: 2, to ride out
exchange holidays), so a Monday run never flags Friday's data as stale. Problems are printed by `ingest-daily`; delivery is
the alert engine's job (alerts/rules.feed_health), deduped to one DM a day.
"""
from __future__ import annotations

from datetime import date, timedelta

MAX_LAG = {"amfi_nav": 1, "nse_bhavcopy": 2}   # business days


def _business_days(a: date, b: date) -> int:
    from alerts.rules import business_days_between
    return business_days_between(a, b)


def check(con, today: date | None = None) -> list[str]:
    today = today or date.today()
    problems = []
    for feed, lag in MAX_LAG.items():
        row = con.execute("SELECT max(as_of) FROM feed_runs WHERE feed = ? AND ok AND rows > 0",
                          [feed]).fetchone()
        last = row[0] if row else None
        if last is None:
            problems.append(f"{feed}: never succeeded")
        elif _business_days(last, today) > lag:
            problems.append(f"{feed}: last data {last}, {_business_days(last, today)} business days old")
    for feed, msg in con.execute("""
            SELECT feed, message FROM feed_runs
            WHERE NOT ok AND run_at > now() - INTERVAL 1 DAY""").fetchall():
        problems.append(f"{feed} failed: {msg}")
    unclassified = con.execute(
        "SELECT count(*) FROM schemes WHERE category = 'unclassified' "
        "AND category_raw LIKE 'Open Ended%' AND last_seen >= ?",
        [today - timedelta(days=7)]).fetchone()[0]
    if unclassified:
        problems.append(f"{unclassified} live schemes have an unmapped SEBI category; "
                        "extend store/categories.py")
    return problems
