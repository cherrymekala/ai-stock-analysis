"""Import a Consolidated Account Statement (CAS) PDF into the local store.

Two shapes come out of casparser:
  * CAMS / KFintech CAS (``folios``): mutual funds, detailed statements carry
    every transaction since the folio opened.
  * CDSL / NSDL depository CAS (``accounts``): demat equities and MFs held in
    demat, holdings only (no ledger).

We refuse to import a statement casparser flagged with ``parse_warnings``:
a silently wrong unit balance poisons every return and tax number after it.

The PDF and its password never leave this machine; rows land in the local
DuckDB file under data/ (gitignored).
"""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal

from store import db

# casparser TransactionType values, grouped by what they do to units.
BUY_TYPES = {"PURCHASE", "PURCHASE_SIP", "SWITCH_IN", "SWITCH_IN_MERGER",
             "DIVIDEND_REINVEST", "GIFT_IN"}
SELL_TYPES = {"REDEMPTION", "SWITCH_OUT", "SWITCH_OUT_MERGER", "GIFT_OUT"}


class CASImportError(RuntimeError):
    pass


def _num(x) -> float | None:
    if x is None or x == "":
        return None
    return float(Decimal(str(x)))


def _date(x) -> date:
    if isinstance(x, date):
        return x
    s = str(x)
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    raise CASImportError(f"unrecognised date {s!r}")


def _code(x) -> int | None:
    try:
        return int(x) if x not in (None, "") else None
    except (TypeError, ValueError):
        return None


def parse_pdf(path: str, password: str) -> dict:
    """Run casparser and return a plain dict. Imported lazily: tests and CI
    exercise rows_from_cas() on synthetic dicts and never need casparser."""
    try:
        import casparser
    except ImportError as e:  # pragma: no cover
        raise CASImportError("pip install casparser to read CAS PDFs") from e
    data = casparser.read_cas_pdf(path, password)
    return data.model_dump(mode="json", by_alias=True) if hasattr(data, "model_dump") else data


def rows_from_cas(cas: dict, ingested_at: datetime | None = None) -> tuple[list[dict], list[dict], date]:
    """Turn a casparser dict into (holdings rows, transaction rows, as_of)."""
    warnings = cas.get("parse_warnings") or []
    if warnings:
        raise CASImportError("casparser reported parse warnings; not importing:\n  "
                             + "\n  ".join(map(str, warnings)))
    ts = ingested_at or db.now_utc()
    as_of = _date(cas["statement_period"]["to"])
    holdings: list[dict] = []
    txns: list[dict] = []

    for folio in cas.get("folios") or []:                       # CAMS / KFintech
        account = str(folio.get("folio") or "")
        for s in folio.get("schemes") or []:
            isin = s.get("isin")
            if not isin:
                raise CASImportError(f"scheme without ISIN in folio {account}: {s.get('scheme')!r}")
            val = s.get("valuation") or {}
            holdings.append(dict(
                as_of=as_of, source="cas_cams", kind="mf", isin=isin, account=account,
                scheme_code=_code(s.get("amfi")), name=s.get("scheme"),
                units=_num(s.get("close")) or 0.0, price=_num(val.get("nav")),
                value=_num(val.get("value")), cost=_num(val.get("cost")), ingested_at=ts))
            for i, t in enumerate(s.get("transactions") or []):
                txns.append(dict(
                    source="cas_cams", account=account, isin=isin, seq=i,
                    scheme_code=_code(s.get("amfi")), name=s.get("scheme"),
                    date=_date(t["date"]), type=str(t.get("type") or "UNKNOWN"),
                    units=_num(t.get("units")), amount=_num(t.get("amount")),
                    price=_num(t.get("nav")), ingested_at=ts))

    for acct in cas.get("accounts") or []:                      # CDSL / NSDL demat
        account = f"{acct.get('dp_id') or ''}{acct.get('client_id') or ''}" or str(acct.get("name") or "")
        for e in acct.get("equities") or []:
            holdings.append(dict(
                as_of=as_of, source="cas_cdsl", kind="equity", isin=e["isin"], account=account,
                scheme_code=None, name=e.get("name"), units=_num(e.get("num_shares")) or 0.0,
                price=_num(e.get("price")), value=_num(e.get("value")), cost=None, ingested_at=ts))
        for m in acct.get("mutual_funds") or []:
            holdings.append(dict(
                as_of=as_of, source="cas_cdsl", kind="mf", isin=m["isin"],
                account=str(m.get("folio") or account), scheme_code=_code(m.get("amfi")),
                name=m.get("name"), units=_num(m.get("balance")) or 0.0, price=_num(m.get("nav")),
                value=_num(m.get("value")), cost=_num(m.get("total_cost")), ingested_at=ts))
    return holdings, txns, as_of


def resolve_scheme_codes(con, holdings: list[dict]) -> None:
    """Fill missing AMFI codes from the schemes table by ISIN (in place)."""
    for h in holdings:
        if h["kind"] == "mf" and h["scheme_code"] is None:
            r = con.execute("SELECT scheme_code FROM schemes WHERE isin_growth = ? OR isin_reinvest = ?",
                            [h["isin"], h["isin"]]).fetchone()
            h["scheme_code"] = r[0] if r else None


def import_cas(con, cas: dict) -> dict:
    holdings, txns, as_of = rows_from_cas(cas)
    resolve_scheme_codes(con, holdings)
    n_h = db.upsert(con, "my_holdings", holdings)
    n_t = db.upsert(con, "my_transactions", txns)
    db.log_run(con, "cas_import", True, as_of=as_of, rows=n_h + n_t)
    return {"as_of": as_of, "holdings": n_h, "transactions": n_t}
