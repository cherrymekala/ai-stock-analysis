"""Load the user profile and run the risk questionnaire.

The risk profile is min(capacity, tolerance): how much loss you can afford
caps how much you say you can stomach, never the other way round.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

LEVELS = ["conservative", "moderate", "aggressive"]
# Highest SEBI riskometer level (1 low .. 6 very high) allowed per profile.
RISKOMETER_CAP = {"conservative": 3, "moderate": 5, "aggressive": 6}
DEFAULT_PATH = Path(__file__).with_name("user_profile.yaml")
EXAMPLE_PATH = Path(__file__).with_name("user_profile.example.yaml")

QUIZ = [
    # (question, [(answer, points)])  tolerance: how you would react
    ("Your portfolio falls 20% in three months. You:",
     [("sell to stop the loss", 0), ("wait it out", 1), ("invest more", 2)]),
    ("Which one-year outcome range would you pick?",
     [("-2% to +8%", 0), ("-10% to +20%", 1), ("-25% to +40%", 2)]),
    ("How much investing experience do you have?",
     [("none or under 2 years", 0), ("2-5 years through at least one fall", 1), ("over 5 years", 2)]),
]
CAPACITY_QUIZ = [
    ("Emergency fund outside these investments?",
     [("under 3 months of expenses", 0), ("3-6 months", 1), ("over 6 months", 2)]),
    ("Income stability:", [("irregular", 0), ("salaried", 1), ("salaried with a second income", 2)]),
    ("When do you need most of this money?", [("within 3 years", 0), ("3-7 years", 1), ("7+ years", 2)]),
]


def score_to_level(points: int, max_points: int) -> str:
    f = points / max_points
    return LEVELS[0] if f < 0.34 else LEVELS[1] if f < 0.75 else LEVELS[2]


def combine(capacity: str, tolerance: str) -> str:
    return LEVELS[min(LEVELS.index(capacity), LEVELS.index(tolerance))]


def run_quiz(answers_tolerance: list[int], answers_capacity: list[int]) -> dict:
    """answers are option indexes per question. Returns the three levels."""
    def pts(quiz, ans):
        return sum(quiz[i][1][a][1] for i, a in enumerate(ans)), 2 * len(quiz)
    t = score_to_level(*pts(QUIZ, answers_tolerance))
    c = score_to_level(*pts(CAPACITY_QUIZ, answers_capacity))
    return {"risk_tolerance": t, "risk_capacity": c, "risk_profile": combine(c, t)}


@dataclass
class Goal:
    name: str
    allocation: dict[str, tuple[float, float]]
    holdings: list[str] = field(default_factory=list)
    default: bool = False
    needed_by: str | None = None

    def target(self, bucket: str) -> float:
        lo, hi = self.allocation.get(bucket, (0.0, 0.0))
        return (lo + hi) / 2


@dataclass
class Profile:
    risk_profile: str
    goals: list[Goal]
    sell_only_at_profit: bool = True
    monthly_investment: float = 0.0
    tax_regime: str = "new"
    benchmark_code: int | None = None
    rules: dict = field(default_factory=dict)

    @property
    def riskometer_cap(self) -> int:
        return RISKOMETER_CAP[self.risk_profile]

    def goal_for(self, isin: str) -> Goal:
        for g in self.goals:
            if isin in g.holdings:
                return g
        return next((g for g in self.goals if g.default), self.goals[-1])


def from_dict(d: dict) -> Profile:
    goals = [Goal(name=g["name"], allocation={k: tuple(map(float, v)) for k, v in g["allocation"].items()},
                  holdings=list(g.get("holdings") or []), default=bool(g.get("default")),
                  needed_by=str(g.get("needed_by")) if g.get("needed_by") else None)
             for g in d.get("goals") or []]
    if not goals:
        raise ValueError("profile needs at least one goal")
    for g in goals:
        for b, (lo, hi) in g.allocation.items():
            if not 0 <= lo <= hi <= 1:
                raise ValueError(f"goal {g.name}: bad band for {b}: {lo}-{hi}")
    tol = d.get("risk_tolerance", "moderate")
    cap = d.get("risk_capacity", tol)
    return Profile(risk_profile=combine(cap, tol), goals=goals,
                   sell_only_at_profit=bool(d.get("sell_only_at_profit", True)),
                   monthly_investment=float(d.get("monthly_investment") or 0),
                   tax_regime=d.get("tax_regime", "new"),
                   benchmark_code=int(d.get("benchmark_code") or 0) or None,
                   rules=dict(d.get("rules") or {}))


def load(path: str | Path | None = None) -> Profile:
    import yaml
    p = Path(path) if path else DEFAULT_PATH
    if not p.exists():
        raise FileNotFoundError(f"{p} not found; copy {EXAMPLE_PATH.name} to user_profile.yaml and edit it")
    return from_dict(yaml.safe_load(p.read_text()))
