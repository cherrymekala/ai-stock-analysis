"""Run every rule, drop duplicates, deliver, record.

Dedupe key = (day, rule, subject): the same alert never goes out twice in a
day, however often the job runs. An alert is recorded only after delivery
succeeds, so a Discord outage means a retry next run, not a lost alert.
A rule that crashes is logged to feed_runs and skipped; it never becomes an
alert (a broken rule is not a market event).
"""
from __future__ import annotations

from datetime import date

from alerts import rules as R
from store import db


def collect(con, today: date, profile=None) -> list[R.Alert]:
    out: list[R.Alert] = []
    for name in R.ALL_RULES:
        fn = getattr(R, name)
        try:
            out += fn(con, today, profile) if name == "band_breaches" else fn(con, today)
        except Exception as e:  # noqa: BLE001
            db.log_run(con, f"alert_rule:{name}", False, today, 0, f"{type(e).__name__}: {e}")
    return out


def new_only(con, alerts: list[R.Alert], today: date) -> list[R.Alert]:
    sent = {(r, s) for r, s in con.execute("SELECT rule, subject FROM alerts_sent WHERE day = ?",
                                           [today]).fetchall()}
    seen, out = set(), []
    for a in alerts:
        k = (a.rule, a.subject)
        if k in sent or k in seen:
            continue
        seen.add(k)
        out.append(a)
    return out


def chunks(alerts: list[R.Alert], limit: int = 1900) -> list[str]:
    """Pack alerts into Discord-sized messages, warnings first."""
    msgs, cur = [], ""
    for a in sorted(alerts, key=lambda a: a.severity != "warn"):
        t = a.text()[:limit]
        if cur and len(cur) + len(t) + 2 > limit:
            msgs.append(cur)
            cur = ""
        cur = f"{cur}\n\n{t}" if cur else t
    return msgs + ([cur] if cur else [])


def run(con, today: date | None = None, profile=None, send=None, dry_run: bool = False) -> dict:
    """send: callable(str) -> None, raising on failure. dry_run prints nothing and records nothing."""
    today = today or date.today()
    fresh = new_only(con, collect(con, today, profile), today)
    delivered = 0
    if fresh and not dry_run:
        if send is None:
            raise RuntimeError("no delivery channel configured (set DISCORD_BOT_TOKEN and DISCORD_USER_ID)")
        for msg in chunks(fresh):
            send(msg)
        db.upsert(con, "alerts_sent", [dict(day=today, rule=a.rule, subject=a.subject, title=a.title[:200],
                                            sent_at=db.now_utc(), channel="discord") for a in fresh])
        delivered = len(fresh)
    db.log_run(con, "alerts", True, today, delivered, "dry run" if dry_run else "")
    return {"alerts": fresh, "delivered": delivered}
