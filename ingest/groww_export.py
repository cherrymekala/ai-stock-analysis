"""Groww holdings export (CSV or XLSX saved as CSV) as a top-up source.

Groww's export headers drift between app versions, so columns are matched by
normalised name rather than position. Expected (any order, case-insensitive):
  stocks:  'Stock Name', 'ISIN', 'Quantity', 'Average buy price', 'Closing price'
  funds:   'Scheme Name', 'ISIN'?, 'Units', 'Invested Value', 'Current Value'
Rows without an ISIN are skipped and reported back (we key everything on ISIN).
"""
from __future__ import annotations

import csv
import io
from datetime import date

from store import db

ALIASES = {
    "name": ("stock name", "scheme name", "name", "company name"),
    "isin": ("isin", "isin code"),
    "units": ("quantity", "units", "qty"),
    "avg": ("average buy price", "avg. buy price", "average price", "avg price"),
    "price": ("closing price", "ltp", "current price", "nav"),
    "cost": ("invested value", "buy value", "invested amount"),
    "value": ("current value", "market value", "closing value"),
}


def _norm(s: str) -> str:
    return " ".join(s.strip().lower().replace("₹", "").replace("(rs)", "").split())


def _f(s) -> float | None:
    s = str(s or "").replace(",", "").replace("₹", "").strip()
    try:
        return float(s) if s else None
    except ValueError:
        return None


def parse_groww_csv(text: str, as_of: date, kind: str = "equity") -> tuple[list[dict], list[str]]:
    lines = text.splitlines()
    # Groww puts a few title lines above the header row; find the header.
    start = next((i for i, l in enumerate(lines) if "isin" in l.lower()), 0)
    reader = csv.DictReader(io.StringIO("\n".join(lines[start:])))
    colmap = {}
    for key, names in ALIASES.items():
        for col in reader.fieldnames or []:
            if _norm(col) in names:
                colmap[key] = col
                break
    if "units" not in colmap:
        raise ValueError(f"no quantity/units column in Groww export: {reader.fieldnames}")
    ts = db.now_utc()
    rows, skipped = [], []
    for r in reader:
        get = lambda k: r.get(colmap[k]) if k in colmap else None  # noqa: E731
        isin = (get("isin") or "").strip()
        units = _f(get("units"))
        if not isin or not units:
            if any((v or "").strip() for v in r.values()):
                skipped.append(str(get("name") or r))
            continue
        price, value, cost = _f(get("price")), _f(get("value")), _f(get("cost"))
        if cost is None and _f(get("avg")) is not None:
            cost = _f(get("avg")) * units
        if value is None and price is not None:
            value = price * units
        rows.append(dict(as_of=as_of, source="groww", kind=kind, isin=isin, account="groww",
                         scheme_code=None, name=get("name"), units=units, price=price,
                         value=value, cost=cost, ingested_at=ts))
    return rows, skipped


def import_groww(con, path: str, as_of: date, kind: str = "equity") -> dict:
    with open(path, encoding="utf-8-sig") as f:
        rows, skipped = parse_groww_csv(f.read(), as_of, kind)
    n = db.upsert(con, "my_holdings", rows)
    db.log_run(con, "groww_export", True, as_of=as_of, rows=n,
               message=f"skipped {len(skipped)} rows without ISIN" if skipped else "")
    return {"holdings": n, "skipped": skipped}
