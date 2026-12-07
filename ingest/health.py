"""Daily feed health check and Discord DM notification.

Runs after ingest. Reports a feed as stale when its last successful run is
older than the allowed lag (AMFI: 1 day; NSE: 4 days, to ride out weekends
and holidays). Posts to DISCORD_WEBHOOK_URL when set (point it at a private
channel only you can see).
"""
from __future__ import annotations

import os
from datetime import date, timedelta

MAX_LAG = {"amfi_nav": 1, "nse_bhavcopy": 4}


def check(con, today: date | None = None) -> list[str]:
    today = today or date.today()
    problems = []
    for feed, lag in MAX_LAG.items():
        row = con.execute("SELECT max(as_of) FROM feed_runs WHERE feed = ? AND ok AND rows > 0",
                          [feed]).fetchone()
        last = row[0] if row else None
        if last is None:
            problems.append(f"{feed}: never succeeded")
        elif (today - last) > timedelta(days=lag):
            problems.append(f"{feed}: last data {last}, {(today - last).days} days old")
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


def notify(problems: list[str]) -> bool:  # pragma: no cover - network
    url = os.getenv("DISCORD_WEBHOOK_URL")
    if not url or not problems:
        return False
    import requests
    body = "**Feed health**\n" + "\n".join(f"- {p}" for p in problems)
    requests.post(url, json={"content": body[:1900]}, timeout=15)
    return True
