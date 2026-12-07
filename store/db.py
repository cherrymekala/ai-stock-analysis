"""DuckDB connection and small write helpers.

The database lives at data/invest.duckdb by default (data/ is gitignored).
Writes are upserts keyed on the table's primary key, so re-running a day's
ingest is idempotent.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "invest.duckdb"
SCHEMA = Path(__file__).with_name("schema.sql")


def connect(path: str | Path | None = None) -> duckdb.DuckDBPyConnection:
    path = Path(path or os.getenv("INVEST_DB", DEFAULT_DB))
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(SCHEMA.read_text())
    return con


def now_utc() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def upsert(con, table: str, rows: list[dict]) -> int:
    """INSERT OR REPLACE a list of dicts. Returns rows written."""
    if not rows:
        return 0
    cols = list(rows[0])
    sql = (f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) "
           f"VALUES ({', '.join('?' for _ in cols)})")
    con.executemany(sql, [[r[c] for c in cols] for r in rows])
    return len(rows)


def log_run(con, feed: str, ok: bool, as_of=None, rows: int | None = None, message: str = "") -> None:
    con.execute("INSERT INTO feed_runs VALUES (?, ?, ?, ?, ?, ?)",
                [feed, now_utc(), as_of, ok, rows, message[:500]])
