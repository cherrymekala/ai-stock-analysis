"""Historical NAV backfill.

Primary: mfapi.in (api.mfapi.in/mf/<code>), a free JSON mirror of AMFI that
asks clients to cache. Fallback: AMFI's own history report, which allows at
most 90 days per request, so it is pulled in 30-day chunks.

Only backfill what the scorecard needs: schemes you hold plus their category
peers (direct-growth plans). A full-universe backfill takes ~1 hour and is
rarely worth it.
"""
from __future__ import annotations

import time
from datetime import date, datetime, timedelta

from store import db

MFAPI = "https://api.mfapi.in/mf/{code}"
AMFI_HISTORY = ("https://portal.amfiindia.com/DownloadNAVHistoryReport_Po.aspx"
                "?frmdt={frm}&todt={to}&mf={amc_id}")


def parse_mfapi(payload: dict) -> tuple[int, list[tuple[date, float]]]:
    if payload.get("status", "SUCCESS") != "SUCCESS":
        raise ValueError(f"mfapi status {payload.get('status')}")
    code = int(payload["meta"]["scheme_code"])
    out = []
    for d in payload.get("data", []):
        try:
            nav = float(d["nav"])
        except (ValueError, KeyError):
            continue
        if nav > 0:
            out.append((datetime.strptime(d["date"], "%d-%m-%Y").date(), nav))
    out.sort()
    return code, out


def ingest_mfapi_payload(con, payload: dict, since: date | None = None) -> int:
    code, series = parse_mfapi(payload)
    now = db.now_utc()
    # Never overwrite an AMFI daily row with a mirror value.
    have = {r[0] for r in con.execute(
        "SELECT as_of FROM nav WHERE scheme_code = ? AND source = 'amfi_daily'", [code]).fetchall()}
    rows = [dict(scheme_code=code, as_of=d, nav=v, source="mfapi", ingested_at=now)
            for d, v in series if d not in have and (since is None or d >= since)]
    return db.upsert(con, "nav", rows)


def chunks(start: date, end: date, days: int = 30):
    cur = start
    while cur <= end:
        stop = min(cur + timedelta(days=days - 1), end)
        yield cur, stop
        cur = stop + timedelta(days=1)


def backfill(con, scheme_codes: list[int], since: date | None = None, pause: float = 0.5) -> dict:  # pragma: no cover - network
    from ingest.http import get
    done, failed = 0, []
    for code in scheme_codes:
        try:
            done += ingest_mfapi_payload(con, get(MFAPI.format(code=code)).json(), since)
        except Exception as e:
            failed.append((code, str(e)))
        time.sleep(pause)
    db.log_run(con, "mf_history", not failed, rows=done,
               message=f"failed: {failed[:5]}" if failed else "")
    return {"rows": done, "failed": failed}


def peer_codes(con, scheme_codes: list[int]) -> list[int]:
    """Direct-growth schemes in the same categories as the given ones."""
    if not scheme_codes:
        return []
    q = ("SELECT DISTINCT p.scheme_code FROM schemes s JOIN schemes p ON p.category = s.category "
         "WHERE s.scheme_code IN ({}) AND p.plan = 'direct' AND p.option = 'growth'"
         .format(",".join("?" * len(scheme_codes))))
    return [r[0] for r in con.execute(q, scheme_codes).fetchall()]


def mirror_mismatches(con, payload: dict, tolerance: float = 1e-4) -> list[tuple]:
    """Days where an mfapi payload disagrees with stored AMFI daily NAVs.
    Health check; should be empty. Returns (code, date, amfi_nav, mfapi_nav)."""
    code, series = parse_mfapi(payload)
    amfi = dict(con.execute(
        "SELECT as_of, nav FROM nav WHERE scheme_code = ? AND source = 'amfi_daily'", [code]).fetchall())
    return [(code, d, amfi[d], v) for d, v in series
            if d in amfi and abs(amfi[d] - v) / amfi[d] > tolerance]
