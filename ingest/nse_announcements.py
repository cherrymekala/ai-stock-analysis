"""NSE corporate announcements for held stocks.

NSE's JSON endpoint needs a browser-like session (cookies from the home
page) and changes without notice, so the fetcher is best effort: a failure is
logged and the announcement rule simply has nothing new. Parsing is tested
offline on the documented field names (symbol, desc, attchmntText, an_dt,
attchmntFile, sm_isin).

Status: parser tested; the live fetch is NOT yet verified against NSE.
"""
from __future__ import annotations

from datetime import datetime

from store import db

URL = "https://www.nseindia.com/api/corporate-announcements?index=equities&symbol={symbol}"


def parse(items: list[dict]) -> list[dict]:
    out, ts = [], db.now_utc()
    for it in items:
        isin = (it.get("sm_isin") or "").strip()
        when = it.get("an_dt") or it.get("sort_date")
        title = (it.get("desc") or "").strip()
        detail = (it.get("attchmntText") or "").strip()
        if not (isin and when and title):
            continue
        for fmt in ("%d-%b-%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
            try:
                published = datetime.strptime(when, fmt)
                break
            except ValueError:
                published = None
        if published is None:
            continue
        full = f"{title}: {detail}" if detail and detail.lower() != title.lower() else title
        out.append(dict(isin=isin, published_at=published, title=full[:300],
                        url=it.get("attchmntFile") or None, source="nse", ingested_at=ts))
    return out


def fetch_and_ingest(con, symbols: list[str]) -> dict:  # pragma: no cover - network, unverified
    import requests
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0", "Accept": "application/json",
                      "Referer": "https://www.nseindia.com/"})
    n, failed = 0, []
    try:
        s.get("https://www.nseindia.com/", timeout=15)
    except Exception as e:  # noqa: BLE001
        db.log_run(con, "nse_announcements", False, message=f"session: {e}")
        return {"rows": 0, "failed": symbols}
    for sym in symbols:
        try:
            r = s.get(URL.format(symbol=sym), timeout=20)
            r.raise_for_status()
            n += db.upsert(con, "announcements", parse(r.json()))
        except Exception:  # noqa: BLE001
            failed.append(sym)
    db.log_run(con, "nse_announcements", not failed or n > 0, rows=n,
               message=f"failed: {','.join(failed)}" if failed else "")
    return {"rows": n, "failed": failed}


def held_symbols(con) -> list[str]:
    return [r[0] for r in con.execute("""SELECT DISTINCT s.symbol FROM my_holdings h
                                         JOIN stocks s USING (isin) WHERE h.kind = 'equity'
                                         AND s.symbol IS NOT NULL""").fetchall()]
