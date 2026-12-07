"""AMFI daily NAV file -> schemes + nav tables.

NAVAll.txt is semicolon-delimited, with section headers between rows:

    Scheme Code;ISIN Div Payout/ ISIN Growth;ISIN Div Reinvestment;Scheme Name;Net Asset Value;Date
    Open Ended Schemes(Equity Scheme - Flexi Cap Fund)
    <AMC name>
    122639;INF879O01027;-;Parag Parikh Flexi Cap Fund - Direct Plan - Growth;92.1234;05-Dec-2026

AMFI publishes it after ~9-11 pm IST. The raw file is archived every day
(data/raw/amfi/NAVAll_<date>.txt) because the live file lists only live
schemes: without the archive, merged and wound-up funds vanish and every
later backtest is survivorship-biased.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from store import db
from store.categories import classify

URLS = ["https://www.amfiindia.com/spages/NAVAll.txt",
        "https://portal.amfiindia.com/spages/NAVAll.txt"]
RAW_DIR = db.ROOT / "data" / "raw" / "amfi"


@dataclass
class NavRow:
    scheme_code: int
    scheme_name: str
    amc: str
    category_raw: str
    isin_growth: str | None
    isin_reinvest: str | None
    nav: float
    as_of: date
    plan_raw: str = ""      # AMFI's own Plan column (8-column format); often blank
    option_raw: str = ""    # AMFI's own Option column (8-column format); often blank

    # AMFI's column first, then the scheme name. When neither says, the answer is
    # 'unknown': about 5,700 live rows have blank columns and a bare name, and
    # guessing 'regular'/'growth' for them would put wrong data in peer groups.
    @property
    def plan(self) -> str:
        for text in (self.plan_raw, self.scheme_name):
            if re.search(r"\bdirect\b", text, re.I):
                return "direct"
            if re.search(r"\bregular\b", text, re.I):
                return "regular"
        return "unknown"

    @property
    def option(self) -> str:
        for text in (self.option_raw, self.scheme_name):
            t = text.lower()
            if any(k in t for k in ("idcw", "dividend", "payout", "reinvest", "bonus")):
                return "idcw"
            if "growth" in t:
                return "growth"
        return "unknown"


def _isin(v: str) -> str | None:
    v = v.strip()
    return v if re.fullmatch(r"IN[A-Z0-9]{10}", v) else None


def parse_navall(text: str) -> tuple[list[NavRow], list[str]]:
    """Parse NAVAll.txt. Returns (rows, warnings). Rows with N.A. NAV are skipped."""
    rows: list[NavRow] = []
    warnings: list[str] = []
    category = amc = ""
    # Columns are read by header name: AMFI added Plan and Option columns in 2026
    # (8 columns), and older files have 6. Default to the 6-column layout.
    col = {"name": 3, "nav": 4, "date": 5, "plan": None, "option": None}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("Scheme Code"):
            heads = [h.strip().lower() for h in line.split(";")]
            find = lambda *keys: next((i for i, h in enumerate(heads) if any(k in h for k in keys)), None)
            col = {"name": find("scheme name"), "nav": find("net asset value", "nav"),
                   "date": find("date"), "plan": find("plan"), "option": find("option")}
            if None in (col["name"], col["nav"], col["date"]):
                warnings.append(f"line {lineno}: unrecognised header {line!r}")
                col = {"name": 3, "nav": 4, "date": 5, "plan": None, "option": None}
            continue
        parts = [p.strip() for p in line.split(";")]
        if len(parts) > max(col["name"], col["nav"], col["date"]) and parts[0].isdigit():
            code, isin_g, isin_r = parts[0], parts[1], parts[2]
            name, nav_s, date_s = parts[col["name"]], parts[col["nav"]], parts[col["date"]]
            plan_raw = parts[col["plan"]] if col["plan"] is not None else ""
            option_raw = parts[col["option"]] if col["option"] is not None else ""
            try:
                nav = float(nav_s.replace(",", ""))
            except ValueError:
                continue                                  # 'N.A.' and similar
            try:
                d = datetime.strptime(date_s, "%d-%b-%Y").date()
            except ValueError:
                warnings.append(f"line {lineno}: bad date {date_s!r}")
                continue
            if nav <= 0:
                warnings.append(f"line {lineno}: non-positive NAV for {code}")
                continue
            rows.append(NavRow(int(code), name, amc, category, _isin(isin_g), _isin(isin_r), nav, d,
                               plan_raw, option_raw))
        elif "Schemes(" in line or "Schemes (" in line:
            category = line
        else:
            amc = line                                    # AMC name line
    return rows, warnings


def ingest_text(con, text: str) -> dict:
    rows, warnings = parse_navall(text)
    now = db.now_utc()
    existing = {r[0]: r[1] for r in con.execute("SELECT scheme_code, first_seen FROM schemes").fetchall()}
    schemes, navs = [], []
    unclassified = set()
    for r in rows:
        cat = classify(r.category_raw)
        if cat == "unclassified":
            unclassified.add(r.category_raw)
        schemes.append(dict(
            scheme_code=r.scheme_code, scheme_name=r.scheme_name, amc=r.amc,
            category_raw=r.category_raw, category=cat, plan=r.plan, option=r.option,
            isin_growth=r.isin_growth, isin_reinvest=r.isin_reinvest,
            first_seen=existing.get(r.scheme_code, r.as_of), last_seen=r.as_of))
        navs.append(dict(scheme_code=r.scheme_code, as_of=r.as_of, nav=r.nav,
                         source="amfi_daily", ingested_at=now))
    db.upsert(con, "schemes", schemes)
    db.upsert(con, "nav", navs)
    as_of = max((r.as_of for r in rows), default=None)
    return {"rows": len(navs), "as_of": as_of, "warnings": warnings,
            "unclassified_categories": sorted(unclassified)}


def archive(text: str, as_of: date | None) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    p = RAW_DIR / f"NAVAll_{(as_of or date.today()).isoformat()}.txt"
    p.write_text(text)
    return p


def fetch_and_ingest(con) -> dict:  # pragma: no cover - network
    from ingest.http import get
    last = None
    for url in URLS:
        try:
            # AMFI serves UTF-8 without a charset header, so requests would decode it
            # as Latin-1 and turn "Children’s" into mojibake. Decode explicitly.
            text = get(url).content.decode("utf-8", errors="replace")
            break
        except Exception as e:
            last = e
    else:
        db.log_run(con, "amfi_nav", False, message=str(last))
        raise RuntimeError(f"AMFI NAV unavailable: {last}")
    result = ingest_text(con, text)
    if result["rows"] == 0:
        # A file full of scheme rows that parses to nothing means the format changed.
        # Fail loudly so the health check alerts, instead of logging a quiet success.
        candidates = sum(1 for ln in text.splitlines() if ln.split(";", 1)[0].strip().isdigit())
        msg = f"parsed 0 NAV rows from {candidates} scheme lines; format may have changed"
        db.log_run(con, "amfi_nav", False, message=msg)
        raise RuntimeError(f"AMFI NAV: {msg}")
    archive(text, result["as_of"])
    msg = f"unclassified: {result['unclassified_categories']}" if result["unclassified_categories"] else ""
    db.log_run(con, "amfi_nav", True, result["as_of"], result["rows"], msg)
    return result
