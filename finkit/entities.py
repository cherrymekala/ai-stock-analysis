"""Entity registry and resolution for the Indian corpus.

An entity is a fund scheme, an AMC or a listed company. Questions are scoped
to one entity BEFORE ranking (same reason as ticker scoping: a question about
one fund answered from its sibling's page is confident and wrong).
Resolution: exact ISIN / AMFI code / NSE symbol tokens first, then the
longest alias found in the question.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
MONTHS["sept"] = 9


@dataclass
class Entity:
    id: str
    type: str
    aliases: list[str] = field(default_factory=list)
    codes: list[str] = field(default_factory=list)     # ISINs, AMFI codes, NSE symbols


def _norm(s: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", s.lower()).strip() + " "


class EntityResolver:
    def __init__(self, entities: list[Entity]):
        self.entities = {e.id: e for e in entities}
        self._aliases = sorted(((_norm(a), e.id) for e in entities for a in e.aliases),
                               key=lambda x: -len(x[0]))
        self._codes = {c.upper(): e.id for e in entities for c in e.codes}

    @classmethod
    def from_manifest(cls, manifest: dict) -> "EntityResolver":
        return cls([Entity(id=k, type=v.get("type", "other"), aliases=v.get("aliases", []),
                           codes=[str(c) for c in v.get("amfi", [])] + v.get("isin", []) + v.get("symbols", []))
                    for k, v in manifest["entities"].items()])

    def __call__(self, query: str) -> str | None:
        for tok in re.findall(r"[A-Za-z0-9]+", query):
            if tok.upper() in self._codes:
                return self._codes[tok.upper()]
        q = _norm(query)
        for alias, eid in self._aliases:
            if alias in q:
                return eid
        return None


def parse_as_of(query: str) -> date | None:
    """'October 2025', 'Oct-2025', '31 October 2025', '2025-10' -> month end (or the day given)."""
    q = query.lower()
    m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]+)\s*,?\s+(\d{4})\b", q)
    if m and m.group(2) in MONTHS:
        return date(int(m.group(3)), MONTHS[m.group(2)], int(m.group(1)))
    m = re.search(r"\b([a-z]+)[\s\-']+(\d{4})\b", q)
    if m and m.group(1) in MONTHS:
        y, mo = int(m.group(2)), MONTHS[m.group(1)]
        return date(y, mo, calendar.monthrange(y, mo)[1])
    m = re.search(r"\b(\d{4})-(\d{2})\b", q)
    if m and 1 <= int(m.group(2)) <= 12:
        y, mo = int(m.group(1)), int(m.group(2))
        return date(y, mo, calendar.monthrange(y, mo)[1])
    return None
