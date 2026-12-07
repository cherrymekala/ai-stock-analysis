"""NSE cash-market bhavcopy -> stocks + prices tables.

Since July 2024 NSE publishes the UDiFF format:
  https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_<YYYYMMDD>_F_0000.csv.zip
with columns TradDt, ISIN, TckrSymb, SctySrs, FinInstrmNm, OpnPric, HghPric,
LwPric, ClsPric, PrvsClsgPric, TtlTradgVol, ... Prices are unadjusted for
splits and bonuses; corporate_actions handles that downstream.

Only equity series are kept (EQ, BE, BZ, SM, ST). Prices are keyed on ISIN,
not symbol, because symbols change on renames and ISIN is what CAS
statements and AMC portfolio disclosures use.
"""
from __future__ import annotations

import csv
import io
import zipfile
from datetime import date, datetime

from store import db

URL = ("https://nsearchives.nseindia.com/content/cm/"
       "BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip")
EQUITY_SERIES = {"EQ", "BE", "BZ", "SM", "ST"}


def _f(v: str) -> float | None:
    v = (v or "").strip()
    try:
        return float(v) if v else None
    except ValueError:
        return None


def parse_bhavcopy_csv(text: str) -> list[dict]:
    out = []
    for r in csv.DictReader(io.StringIO(text)):
        r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
        if r.get("SctySrs") not in EQUITY_SERIES or not r.get("ISIN"):
            continue
        close = _f(r.get("ClsPric"))
        if close is None or close <= 0:
            continue
        out.append(dict(
            isin=r["ISIN"], symbol=r.get("TckrSymb"), series=r.get("SctySrs"),
            name=r.get("FinInstrmNm"),
            as_of=datetime.strptime(r["TradDt"], "%Y-%m-%d").date(),
            open=_f(r.get("OpnPric")), high=_f(r.get("HghPric")), low=_f(r.get("LwPric")),
            close=close, prev_close=_f(r.get("PrvsClsgPric")),
            volume=int(_f(r.get("TtlTradgVol")) or 0)))
    return out


def unzip_csv(blob: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        return z.read(z.namelist()[0]).decode("utf-8-sig")


def ingest_rows(con, rows: list[dict]) -> int:
    now = db.now_utc()
    seen = {r[0]: r[1] for r in con.execute("SELECT isin, first_seen FROM stocks").fetchall()}
    db.upsert(con, "stocks", [dict(
        isin=r["isin"], symbol=r["symbol"], bse_code=None, name=r["name"], series=r["series"],
        first_seen=seen.get(r["isin"], r["as_of"]), last_seen=r["as_of"]) for r in rows])
    return db.upsert(con, "prices", [dict(
        isin=r["isin"], as_of=r["as_of"], open=r["open"], high=r["high"], low=r["low"],
        close=r["close"], prev_close=r["prev_close"], volume=r["volume"],
        source="nse_bhavcopy", ingested_at=now) for r in rows])


def fetch_and_ingest(con, day: date) -> dict:  # pragma: no cover - network
    from ingest.http import get
    url = URL.format(ymd=day.strftime("%Y%m%d"))
    try:
        rows = parse_bhavcopy_csv(unzip_csv(get(url).content))
    except Exception as e:
        # 404 on weekends and exchange holidays is expected, not a failure.
        holiday = "404" in str(e) or day.weekday() >= 5
        db.log_run(con, "nse_bhavcopy", holiday, day, 0, "no file (holiday?)" if holiday else str(e))
        return {"rows": 0, "as_of": day, "holiday": holiday}
    n = ingest_rows(con, rows)
    db.log_run(con, "nse_bhavcopy", True, day, n)
    return {"rows": n, "as_of": day}


def adjusted_close(con, isin: str):
    """Close prices adjusted for splits/bonuses (multiply pre-ex-date prices by ratio)."""
    rows = con.execute("SELECT as_of, close FROM prices WHERE isin = ? ORDER BY as_of", [isin]).fetchall()
    acts = con.execute("""SELECT ex_date, ratio FROM corporate_actions
                          WHERE isin = ? AND kind IN ('split','bonus') AND ratio IS NOT NULL""",
                       [isin]).fetchall()
    out = []
    for d, c in rows:
        f = 1.0
        for ex, ratio in acts:
            if d < ex:
                f *= ratio
        out.append((d, c * f))
    return out
