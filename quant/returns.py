"""Money-weighted (XIRR) and time-weighted (CAGR) returns."""
from __future__ import annotations

from datetime import date


def xirr(flows: list[tuple[date, float]], guess: float = 0.1) -> float | None:
    """Annualised IRR of dated cash flows (investor view: buys negative,
    sales and current value positive). Newton with a bisection fallback.
    Returns None when the flows have no sign change."""
    flows = sorted((d, a) for d, a in flows if a)
    if not flows or not (any(a < 0 for _, a in flows) and any(a > 0 for _, a in flows)):
        return None
    d0 = flows[0][0]
    ts = [((d - d0).days / 365.0, a) for d, a in flows]

    def npv(r):
        return sum(a / (1 + r) ** t for t, a in ts)

    def dnpv(r):
        return sum(-t * a / (1 + r) ** (t + 1) for t, a in ts)

    r = guess
    for _ in range(100):
        f, df = npv(r), dnpv(r)
        if df == 0:
            break
        nr = r - f / df
        if nr <= -0.9999:
            break
        if abs(nr - r) < 1e-10:
            return nr
        r = nr
    lo, hi = -0.9999, 10.0                     # bisection: npv falls as r rises
    if npv(lo) * npv(hi) > 0:
        return None
    for _ in range(300):
        mid = (lo + hi) / 2
        if npv(lo) * npv(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def cagr(start_value: float, end_value: float, years: float) -> float | None:
    if start_value <= 0 or end_value <= 0 or years <= 0:
        return None
    return (end_value / start_value) ** (1 / years) - 1


def value_on(series: list[tuple[date, float]], d: date) -> float | None:
    """Last value on or before d (series sorted by date)."""
    v = None
    for sd, sv in series:
        if sd > d:
            break
        v = sv
    return v


def rolling_cagr(series: list[tuple[date, float]], years: int, step_days: int = 30) -> list[tuple[date, float]]:
    """CAGR over every `years`-long window ending on dates stepped through the
    series. Uses the last NAV on or before each window start (no look-ahead)."""
    series = sorted(series)
    if not series:
        return []
    out = []
    first = series[0][0]
    for i in range(0, len(series)):
        end_d, end_v = series[i]
        if out and (end_d - out[-1][0]).days < step_days:
            continue
        try:
            start_d = end_d.replace(year=end_d.year - years)
        except ValueError:                     # 29 Feb
            start_d = end_d.replace(year=end_d.year - years, day=28)
        if start_d < first:
            continue
        sv = value_on(series, start_d)
        c = cagr(sv, end_v, (end_d - start_d).days / 365.0) if sv else None
        if c is not None:
            out.append((end_d, c))
    return out
