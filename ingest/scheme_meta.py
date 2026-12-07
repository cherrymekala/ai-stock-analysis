"""Fund facts for the Phase 2 rules: AUM, TER, managers, riskometer.

Source: Kuvera's public fund API through the open-source mirror at
mf.captnemo.in (keyed by ISIN). It is an unofficial source: every row keeps
`source` and the TER's own date, and AMC factsheets remain the reference.

Units: Kuvera's `aum` is in Rs million (checked against PPFAS factsheets),
so crore = aum / 10. `crisil_rating` holds the SEBI riskometer label.

Manager tenure: the source lists the current team but not start dates.
`manager_since` is therefore derived from what we observe:
  * first sighting: unknown (NULL) -> rules report DATA_MISSING_MANAGER;
  * team unchanged: carried forward;
  * more than half of the previous team gone: set to the date we saw it.
So tenure becomes real from the first observed turnover onwards, and a team
that merely adds a debt or overseas co-manager is not treated as new.
"""
from __future__ import annotations

import time
from datetime import date

from store import db

URL = "https://mf.captnemo.in/kuvera/{isin}"
RISKOMETER = {"low": 1, "low to moderate": 2, "moderate": 3, "moderately high": 4, "high": 5, "very high": 6}


def riskometer_level(label: str | None) -> int | None:
    if not label:
        return None
    key = label.lower().replace("risk", "").strip()
    return RISKOMETER.get(key)


def parse_record(rec: dict) -> dict:
    """One Kuvera record -> the fields we keep (no store state)."""
    aum = rec.get("aum")
    ter = rec.get("expense_ratio")
    managers = [m.strip() for m in (rec.get("fund_manager") or "").split(";") if m.strip()]
    ter_date = rec.get("expense_ratio_date")
    return {
        "aum_cr": round(float(aum) / 10, 2) if aum not in (None, "") else None,
        "ter": round(float(ter) / 100, 6) if ter not in (None, "") else None,   # percent -> fraction
        "ter_date": date.fromisoformat(ter_date) if ter_date else None,
        "riskometer": riskometer_level(rec.get("crisil_rating")),
        "managers": managers,
    }


def team_turned_over(previous: list[str], current: list[str]) -> bool:
    if not previous:
        return False
    gone = [m for m in previous if m not in current]
    return len(gone) > len(previous) / 2


def to_row(con, scheme_code: int, fields: dict, as_of: date) -> dict:
    prev = con.execute("""SELECT managers, manager_since FROM scheme_meta
                          WHERE scheme_code = ? AND as_of < ? ORDER BY as_of DESC LIMIT 1""",
                       [scheme_code, as_of]).fetchone()
    prev_team = [m for m in (prev[0] or "").split("; ") if m] if prev else []
    since = prev[1] if prev else None
    if team_turned_over(prev_team, fields["managers"]):
        since = as_of
    return dict(scheme_code=scheme_code, as_of=as_of, aum_cr=fields["aum_cr"], ter=fields["ter"],
                manager_since=since, riskometer=fields["riskometer"], exit_load=None,
                ingested_at=db.now_utc(), managers="; ".join(fields["managers"]) or None,
                ter_date=fields["ter_date"], source="kuvera")


def target_codes(con, categories: list[str]) -> list[tuple[int, str]]:
    """Held schemes plus direct-growth schemes in the given categories, with ISINs."""
    rows = con.execute(f"""
        SELECT DISTINCT s.scheme_code, s.isin_growth FROM schemes s
        WHERE s.isin_growth IS NOT NULL AND (
              s.scheme_code IN (SELECT scheme_code FROM my_holdings WHERE scheme_code IS NOT NULL)
           OR (s.plan = 'direct' AND s.option = 'growth'
               AND s.category IN ({','.join('?' * len(categories)) or "''"})))
        ORDER BY 1""", categories).fetchall()
    return [(c, i) for c, i in rows]


def fetch_and_ingest(con, codes: list[tuple[int, str]], as_of: date | None = None,
                     pause_s: float = 0.2) -> dict:  # pragma: no cover - network
    from ingest.http import get
    as_of = as_of or date.today()
    rows, failed = [], []
    for code, isin in codes:
        try:
            data = get(URL.format(isin=isin)).json()
            rec = data[0] if isinstance(data, list) else data
            rows.append(to_row(con, code, parse_record(rec), as_of))
        except Exception as e:  # noqa: BLE001
            failed.append((code, str(e)[:80]))
        time.sleep(pause_s)
    n = db.upsert(con, "scheme_meta", rows)
    ok = n > 0 and len(failed) <= len(codes) // 5        # tolerate a few dead ISINs
    db.log_run(con, "scheme_meta", ok, as_of, n, f"{len(failed)} failed" if failed else "")
    return {"rows": n, "failed": failed}
