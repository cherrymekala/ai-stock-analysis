"""Within-category fund scorecard.

Each fund is scored against its own category peers (direct plan, growth
option) on data up to `as_of` only:
  * per window (5y = 60 months, 3y = 36 months): Sortino, Sharpe and, with a
    benchmark, rolling 1-year beat %, down capture and alpha;
  * each metric becomes a percentile within the category (1.0 = best);
  * window score = weighted percentiles; final = 0.6 * 5y + 0.4 * 3y
    (3y only when 5y history is missing, flagged SHORT_HISTORY);
  * TER, when known, takes 10% of the final score (cheaper = better).
Reason codes explain every score so the LLM never has to invent one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from quant import risk

WINDOWS = {"5y": 60, "3y": 36}
WINDOW_WEIGHTS = {"5y": 0.6, "3y": 0.4}
# metric -> (weight, higher_is_better)
WEIGHTS_BENCH = {"sortino": (0.40, True), "sharpe": (0.20, True), "beat_pct": (0.15, True),
                 "down_capture": (0.15, False), "alpha": (0.10, True)}
WEIGHTS_SOLO = {"sortino": (0.6, True), "sharpe": (0.4, True)}
TER_WEIGHT = 0.10


@dataclass
class FundScore:
    scheme_code: int
    name: str
    category: str
    score: float | None = None
    rank: int | None = None
    peers: int = 0
    metrics: dict = field(default_factory=dict)        # window -> metric -> value
    percentiles: dict = field(default_factory=dict)    # window -> metric -> pct
    ter: float | None = None
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        r = lambda x: round(x, 4) if isinstance(x, float) else x  # noqa: E731
        return {"scheme_code": self.scheme_code, "name": self.name, "category": self.category,
                "score": r(self.score), "rank": self.rank, "peers": self.peers, "ter": self.ter,
                "metrics": {w: {k: r(v) for k, v in m.items()} for w, m in self.metrics.items()},
                "percentiles": {w: {k: r(v) for k, v in m.items()} for w, m in self.percentiles.items()},
                "reasons": self.reasons}


def percentiles(values: dict[int, float], higher_is_better: bool = True) -> dict[int, float]:
    """Percentile rank in [0, 1], ties share the average rank; 1.0 = best."""
    items = sorted(values.items(), key=lambda kv: kv[1], reverse=not higher_is_better)
    n = len(items)
    if n == 1:
        return {items[0][0]: 1.0}
    out, i = {}, 0
    while i < n:
        j = i
        while j + 1 < n and items[j + 1][1] == items[i][1]:
            j += 1
        avg_rank = (i + j) / 2                         # 0 = worst
        for k in range(i, j + 1):
            out[items[k][0]] = avg_rank / (n - 1)
        i = j + 1
    return out


def window_metrics(series, bench, as_of: date, months: int) -> dict | None:
    r = risk.monthly_returns(series, as_of, months)
    if r is None:
        return None
    vals = [x for _, x in r]
    m = {"sortino": risk.sortino(vals), "sharpe": risk.sharpe(vals),
         "cagr": _cagr(vals)}
    if bench:
        b = risk.monthly_returns(bench, as_of, months)
        if b is not None and [d for d, _ in b] == [d for d, _ in r]:
            bv = [x for _, x in b]
            up, down = risk.capture(vals, bv)
            alpha, beta = risk.alpha_beta(vals, bv)
            m.update(beat_pct=risk.rolling_beat_pct(vals, bv), up_capture=up, down_capture=down,
                     alpha=alpha, beta=beta)
    return {k: v for k, v in m.items() if v is not None}


def _cagr(monthly: list[float]) -> float:
    g = 1.0
    for x in monthly:
        g *= 1 + x
    return g ** (12 / len(monthly)) - 1


def score_category(navs: dict[int, list[tuple[date, float]]], names: dict[int, str], category: str,
                   as_of: date, bench=None, ters: dict[int, float] | None = None) -> list[FundScore]:
    """navs: scheme_code -> NAV series (any length; cut at as_of here)."""
    ters = ters or {}
    funds = {c: FundScore(c, names.get(c, str(c)), category) for c in navs}
    for c, f in funds.items():
        for w, months in WINDOWS.items():
            m = window_metrics(navs[c], bench, as_of, months)
            if m:
                f.metrics[w] = m
    weights = WEIGHTS_BENCH if bench else WEIGHTS_SOLO
    window_scores: dict[str, dict[int, float]] = {}
    for w in WINDOWS:
        have = {c: f for c, f in funds.items() if w in f.metrics}
        if len(have) < 2:
            continue
        per_metric = {}
        for metric, (_, hib) in weights.items():
            vals = {c: f.metrics[w][metric] for c, f in have.items() if metric in f.metrics[w]}
            if len(vals) >= 2:
                per_metric[metric] = percentiles(vals, hib)
        ws = {}
        for c, f in have.items():
            got = {m: p[c] for m, p in per_metric.items() if c in p}
            f.percentiles[w] = got
            tw = sum(weights[m][0] for m in got)
            if tw:
                ws[c] = sum(weights[m][0] * p for m, p in got.items()) / tw
        window_scores[w] = ws
    ter_pct = percentiles({c: t for c, t in ters.items() if c in funds}, higher_is_better=False) \
        if len([c for c in ters if c in funds]) >= 2 else {}
    for c, f in funds.items():
        s5, s3 = window_scores.get("5y", {}).get(c), window_scores.get("3y", {}).get(c)
        if s5 is not None and s3 is not None:
            base = WINDOW_WEIGHTS["5y"] * s5 + WINDOW_WEIGHTS["3y"] * s3
        elif s3 is not None:
            base = s3
            f.reasons.append("SHORT_HISTORY")
        else:
            f.reasons.append("INSUFFICIENT_HISTORY")
            continue
        f.ter = ters.get(c)
        if c in ter_pct:
            base = (1 - TER_WEIGHT) * base + TER_WEIGHT * ter_pct[c]
            if ter_pct[c] <= 0.25:
                f.reasons.append("HIGH_TER")
            elif ter_pct[c] >= 0.75:
                f.reasons.append("LOW_TER")
        f.score = base
        p = f.percentiles.get("5y") or f.percentiles.get("3y") or {}
        if p.get("sortino", 0) >= 0.75:
            f.reasons.append("SORTINO_TOP_QUARTILE")
        if p.get("down_capture", 0) >= 0.75:
            f.reasons.append("LOW_DOWN_CAPTURE")
        m = f.metrics.get("5y") or f.metrics.get("3y") or {}
        if m.get("beat_pct") is not None:
            f.reasons.append("BEATS_BENCHMARK_ROLLING" if m["beat_pct"] >= 0.6 else
                             "LAGS_BENCHMARK_ROLLING" if m["beat_pct"] < 0.4 else "MIXED_VS_BENCHMARK")
    ranked = sorted((f for f in funds.values() if f.score is not None), key=lambda f: -f.score)
    n = len(ranked)
    for i, f in enumerate(ranked):
        f.rank, f.peers = i + 1, n
        if n >= 5 and i < max(1, n // 5):
            f.reasons.insert(0, "TOP_QUINTILE")
        elif n >= 5 and i >= n - max(1, n // 5):
            f.reasons.insert(0, "BOTTOM_QUINTILE")
    return ranked + [f for f in funds.values() if f.score is None]


# --- store-backed helpers -----------------------------------------------------

def category_peers(con, category: str) -> dict[int, str]:
    return dict(con.execute("""SELECT scheme_code, scheme_name FROM schemes
                               WHERE category = ? AND plan = 'direct' AND option = 'growth'""",
                            [category]).fetchall())


def load_navs(con, codes: list[int], as_of: date) -> dict[int, list[tuple[date, float]]]:
    if not codes:
        return {}
    rows = con.execute(f"""SELECT scheme_code, as_of, nav FROM nav
                           WHERE scheme_code IN ({','.join('?' * len(codes))}) AND as_of <= ?
                           ORDER BY scheme_code, as_of""", [*codes, as_of]).fetchall()
    out: dict[int, list] = {}
    for c, d, v in rows:
        out.setdefault(c, []).append((d, v))
    return out


def latest_meta(con, codes: list[int], as_of: date) -> dict[int, dict]:
    if not codes:
        return {}
    rows = con.execute(f"""SELECT scheme_code, arg_max(aum_cr, as_of), arg_max(ter, as_of),
                                  arg_max(manager_since, as_of), arg_max(riskometer, as_of)
                           FROM scheme_meta WHERE scheme_code IN ({','.join('?' * len(codes))})
                           AND as_of <= ? GROUP BY scheme_code""", [*codes, as_of]).fetchall()
    return {r[0]: {"aum_cr": r[1], "ter": r[2], "manager_since": r[3], "riskometer": r[4]} for r in rows}


def scorecard_for_category(con, category: str, as_of: date, benchmark_code: int | None = None) -> list[FundScore]:
    names = category_peers(con, category)
    navs = load_navs(con, list(names), as_of)
    bench = load_navs(con, [benchmark_code], as_of).get(benchmark_code) if benchmark_code else None
    meta = latest_meta(con, list(names), as_of)
    ters = {c: m["ter"] for c, m in meta.items() if m.get("ter") is not None}
    return score_category(navs, names, category, as_of, bench, ters)
