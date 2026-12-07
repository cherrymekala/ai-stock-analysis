"""FIFO tax lots and Indian capital-gains classification.

Rules encoded (sales on or after 23 Jul 2024, Finance (No. 2) Act 2024):
  * equity (listed shares, equity-oriented funds): long-term after 12 months;
    LTCG 12.5% on gains above Rs 1.25 lakh per financial year; STCG 20%.
  * debt ("specified mutual fund") bought on or after 1 Apr 2023: always
    taxed at the slab rate, whatever the holding period.
  * other (debt bought before 1 Apr 2023, gold/overseas/FoF, other hybrids):
    long-term after 24 months at 12.5% without indexation; short-term at slab.
Sales before 23 Jul 2024 use the earlier equity rates (LTCG 10% over Rs 1 lakh,
STCG 15%). Not modelled: 31 Jan 2018 grandfathering, surcharge/cess,
set-off of losses across heads. This is an estimate, not tax advice.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

BUDGET_2024 = date(2024, 7, 23)
SPECIFIED_MF_FROM = date(2023, 4, 1)

EQUITY_CATEGORIES_EXTRA = {"hybrid.aggressive", "hybrid.arbitrage", "hybrid.equity_savings"}


def tax_class(kind: str, category: str | None) -> str:
    """'equity' | 'debt' | 'other' for a holding."""
    if kind == "equity":
        return "equity"
    c = category or ""
    if c.startswith("equity.") or c in EQUITY_CATEGORIES_EXTRA:
        return "equity"
    if c.startswith("debt.") or c == "hybrid.conservative":
        return "debt"
    return "other"


@dataclass
class Lot:
    buy_date: date
    units: float
    cost: float                       # total cost of the remaining units

    @property
    def unit_cost(self) -> float:
        return self.cost / self.units if self.units else 0.0


@dataclass
class Realised:
    buy_date: date
    sell_date: date
    units: float
    cost: float
    proceeds: float

    @property
    def gain(self) -> float:
        return self.proceeds - self.cost


def _add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    day = min(d.day, [31, 29 if (d.year + y) % 4 == 0 else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m])
    return date(d.year + y, m + 1, day)


def is_long_term(cls: str, buy: date, sell: date) -> bool | None:
    """None = holding period irrelevant (specified MF, slab)."""
    if cls == "debt" and buy >= SPECIFIED_MF_FROM:
        return None
    months = 12 if cls == "equity" else 24 if sell >= BUDGET_2024 else 36
    return sell > _add_months(buy, months)


def fifo(txns: list[dict]) -> tuple[list[Lot], list[Realised]]:
    """Walk transactions (dicts with date, units, amount, type) in order.
    Positive units open a lot at abs(amount); negative units close the oldest
    lots first. Returns (open lots, realised slices)."""
    lots: list[Lot] = []
    realised: list[Realised] = []
    for t in sorted(txns, key=lambda t: (t["date"], t.get("seq", 0))):
        u = t.get("units") or 0.0
        amt = abs(t.get("amount") or 0.0)
        if u > 0:
            lots.append(Lot(t["date"], u, amt))
        elif u < 0:
            to_sell, price = -u, amt / -u if u else 0.0
            while to_sell > 1e-9 and lots:
                lot = lots[0]
                take = min(lot.units, to_sell)
                cost = lot.unit_cost * take
                realised.append(Realised(lot.buy_date, t["date"], take, cost, price * take))
                lot.units -= take
                lot.cost -= cost
                to_sell -= take
                if lot.units <= 1e-9:
                    lots.pop(0)
            if to_sell > 1e-6:
                raise ValueError(f"sold {to_sell:.4f} more units than held on {t['date']}")
    return lots, realised


def financial_year(d: date) -> str:
    y = d.year if d.month >= 4 else d.year - 1
    return f"FY{y}-{str(y + 1)[-2:]}"


def gains_report(realised_by_class: list[tuple[str, Realised]]) -> dict[str, dict]:
    """Bucket realised gains per financial year and estimate equity tax.
    Slab-rate gains are reported, not taxed (the slab is the user's)."""
    out: dict[str, dict] = {}
    for cls, r in realised_by_class:
        fy = out.setdefault(financial_year(r.sell_date), {
            "equity_stcg": 0.0, "equity_ltcg": 0.0, "slab": 0.0, "other_ltcg": 0.0,
            "_new_regime": False})
        lt = is_long_term(cls, r.buy_date, r.sell_date)
        if cls == "equity":
            fy["equity_ltcg" if lt else "equity_stcg"] += r.gain
        elif lt:
            fy["other_ltcg"] += r.gain
        else:
            fy["slab"] += r.gain
        fy["_new_regime"] |= r.sell_date >= BUDGET_2024
    for fy in out.values():
        new = fy.pop("_new_regime")
        st_rate, lt_rate, exempt = (0.20, 0.125, 125_000) if new else (0.15, 0.10, 100_000)
        fy["equity_tax_estimate"] = round(
            max(fy["equity_stcg"], 0) * st_rate
            + max(fy["equity_ltcg"] - exempt, 0) * lt_rate
            + max(fy["other_ltcg"], 0) * 0.125, 2)
    return out
