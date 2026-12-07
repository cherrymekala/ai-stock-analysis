"""Risk/return metrics on monthly returns built from a NAV series.

Monthly (month-end) returns keep holidays and stale NAVs from distorting the
numbers. Everything takes an `as_of` cut: no NAV after it is ever read.
"""
from __future__ import annotations

import math
from datetime import date

RF_ANNUAL = 0.065          # proxy for the Indian risk-free rate (91-day T-bill area)


def month_end_series(series: list[tuple[date, float]], as_of: date) -> list[tuple[date, float]]:
    """Last NAV of each calendar month up to as_of."""
    out: dict[tuple[int, int], tuple[date, float]] = {}
    for d, v in series:
        if d <= as_of:
            out[(d.year, d.month)] = (d, v)
    return [out[k] for k in sorted(out)]


def monthly_returns(series: list[tuple[date, float]], as_of: date, months: int) -> list[tuple[date, float]] | None:
    """The last `months` monthly returns ending at as_of, or None if history is short
    or the series has a gap (a missing month would hide a move)."""
    me = month_end_series(series, as_of)
    if len(me) < months + 1:
        return None
    me = me[-(months + 1):]
    for (d0, _), (d1, _) in zip(me, me[1:]):
        if (d1.year - d0.year) * 12 + d1.month - d0.month != 1:
            return None
    return [(d1, v1 / v0 - 1) for (_, v0), (d1, v1) in zip(me, me[1:])]


def _mean(x):
    return sum(x) / len(x)


def _std(x):
    m = _mean(x)
    return math.sqrt(sum((a - m) ** 2 for a in x) / (len(x) - 1)) if len(x) > 1 else 0.0


def sharpe(r: list[float], rf: float = RF_ANNUAL) -> float | None:
    ex = [a - rf / 12 for a in r]
    s = _std(ex)
    return _mean(ex) / s * math.sqrt(12) if s else None


def sortino(r: list[float], rf: float = RF_ANNUAL) -> float | None:
    ex = [a - rf / 12 for a in r]
    dd = math.sqrt(sum(min(a, 0) ** 2 for a in ex) / len(ex))
    return _mean(ex) / dd * math.sqrt(12) if dd else None


def capture(r: list[float], b: list[float]) -> tuple[float | None, float | None]:
    """Up and down capture ratios (geometric, per Morningstar)."""
    def ratio(pairs):
        if not pairs:
            return None
        f = math.prod(1 + x for x, _ in pairs) ** (12 / len(pairs)) - 1
        g = math.prod(1 + y for _, y in pairs) ** (12 / len(pairs)) - 1
        return f / g if g else None
    up = [(x, y) for x, y in zip(r, b) if y > 0]
    down = [(x, y) for x, y in zip(r, b) if y < 0]
    return ratio(up), ratio(down)


def alpha_beta(r: list[float], b: list[float], rf: float = RF_ANNUAL) -> tuple[float | None, float | None]:
    """CAPM alpha (annualised) and beta on monthly excess returns."""
    x = [a - rf / 12 for a in b]
    y = [a - rf / 12 for a in r]
    mx, my = _mean(x), _mean(y)
    vx = sum((a - mx) ** 2 for a in x)
    if not vx:
        return None, None
    beta = sum((a - mx) * (c - my) for a, c in zip(x, y)) / vx
    return (my - beta * mx) * 12, beta


def rolling_beat_pct(r: list[float], b: list[float], window: int = 12) -> float | None:
    """Share of rolling `window`-month periods where the fund beat the benchmark."""
    if len(r) < window:
        return None
    wins = total = 0
    for i in range(window, len(r) + 1):
        f = math.prod(1 + a for a in r[i - window:i])
        g = math.prod(1 + a for a in b[i - window:i])
        wins += f > g
        total += 1
    return wins / total
