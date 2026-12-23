"""The chance that several legs all hit.

Multiplying the legs is only right when they are unrelated. Legs in the same game are not:
the same minutes, pace and shots feed all of them. So each leg becomes a threshold on a
hidden bell curve, the curves are correlated as measured on held-out games
(`ml/evaluation/parlay_correlation.py`), and the joint chance is counted by simulation. This
is a Gaussian copula. It keeps every single-leg probability exactly as the model gave it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.stats import norm

CORRELATIONS = Path(__file__).with_name("parlay_correlations.json")
DRAWS = 200_000
#: Never treat a leg as certain: beyond the outer quantiles the model has no evidence.
P_FLOOR = 0.01
MAX_LEGS = 12
#: Percentage points taken off every leg in the "what if the model is a bit off" figure.
STRESS = 0.03


@dataclass(frozen=True)
class Leg:
    game_id: str
    team_id: int
    player_id: int
    stat: str
    over: bool
    p: float  # chance that this side hits, if he plays
    line: float
    scoring: float  # his projected median points, whatever stat this leg is on


def relationship(a: Leg, b: Leg) -> str | None:
    """Which measured correlation applies; None for different games, taken as unrelated."""
    if a.game_id != b.game_id:
        return None
    if a.player_id == b.player_id:
        return "same_player"
    return "teammates" if a.team_id == b.team_id else "opponents"


def key(relation: str, stat_a: str, stat_b: str) -> str:
    return f"{relation}:{'+'.join(sorted((stat_a, stat_b)))}"


def load_correlations() -> dict:
    return json.loads(CORRELATIONS.read_text())["rho"]


def pair_correlation(a: Leg, b: Leg, rho: dict) -> float:
    """The measured value for this pair, before allowing for over/under.

    For one player it depends on how much he scores: a role player's stats rise and fall
    together with his minutes, a star's far less. One average overpriced star parlays.
    """
    relation = relationship(a, b)
    if relation is None:
        return 0.0
    value = rho[key(relation, a.stat, b.stat)]
    if relation == "same_player":
        return float(np.interp(a.scoring, value["scoring"], value["rho"]))
    return value


def impossible(legs: list[Leg]) -> str | None:
    """Points under and threes over on one player can contradict each other: four threes
    are at least 12 points. The curves do not know that, so check it."""
    for a in legs:
        for b in legs:
            if (relationship(a, b) == "same_player" and a.stat == "points" and not a.over
                    and b.stat == "three_pointers_made" and b.over):
                threes = int(np.floor(b.line)) + 1
                if 3 * threes > a.line:
                    return f"{threes} threes are already {3 * threes} points, so both legs cannot hit."
    return None


def correlation_matrix(legs: list[Leg], rho: dict) -> np.ndarray:
    """Correlations between the legs' hidden curves, signed so that up means "hits"."""
    matrix = np.eye(len(legs))
    for i, a in enumerate(legs):
        for j, b in enumerate(legs[:i]):
            sign = 1.0 if a.over == b.over else -1.0
            matrix[i, j] = matrix[j, i] = sign * pair_correlation(a, b, rho)
    # Pairwise averages need not fit together exactly; move to the nearest valid matrix.
    values, vectors = np.linalg.eigh(matrix)
    if values.min() < 1e-6:
        matrix = vectors @ np.diag(values.clip(1e-6)) @ vectors.T
        scale = np.sqrt(np.diag(matrix))
        matrix = matrix / np.outer(scale, scale)
    return matrix


def hit_distribution(p: np.ndarray, matrix: np.ndarray, *, draws: int = DRAWS) -> np.ndarray:
    """P(exactly k legs hit) for k = 0..n. Fixed seed: the same slip gives the same answer."""
    n = len(p)
    half = np.random.default_rng(0).standard_normal((draws // 2, n))
    normal = np.vstack([half, -half]) @ np.linalg.cholesky(matrix).T
    hits = (normal < norm.ppf(np.clip(p, P_FLOOR, 1 - P_FLOOR))).sum(axis=1)
    return np.bincount(hits, minlength=n + 1) / len(hits)


def as_fraction(profit: float) -> str:
    """Profit per unit staked in the owner's style: 3/1, 22/10, 45/100. Rounded."""
    if profit >= 10 or abs(profit - round(profit)) < 0.05 and profit >= 0.95:
        return f"{profit:.0f}/1"
    return f"{profit * 10:.0f}/10" if profit >= 1 else f"{max(profit * 100, 1):.0f}/100"


def offered_fraction(decimal: float) -> str:
    """Odds the owner typed, as an exact fraction: 3.2 -> 22/10, 3.75 -> 11/4."""
    profit = decimal - 1
    for denominator in (1, 10):
        if abs(profit * denominator - round(profit * denominator)) < 1e-6:
            return f"{profit * denominator:.0f}/{denominator}"
    exact = Fraction(profit).limit_denominator(1000)
    return f"{exact.numerator}/{exact.denominator}"


ODDS_HELP = "Write the odds as a fraction, like 22/10 or 3/1."


def decimal_odds(value: str) -> float:
    """Reads "22/10" as decimal odds; "+220" and "3.20" work too. ValueError otherwise.

    A bare "3" is refused: it could mean 3/1 or decimal 3, which pay differently.
    """
    value = value.strip().lower()
    if value in ("evens", "even"):
        return 2.0
    if "/" in value:
        top, bottom = (float(part) for part in value.split("/"))
        if not (0 < top < 1e6 and 0 < bottom < 1e6):
            raise ValueError(ODDS_HELP)
        return 1 + top / bottom
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(ODDS_HELP)
    if value[:1] in "+-":
        if abs(number) < 100:
            raise ValueError("American odds are at least 100")
        return 1 + (number / 100 if number > 0 else 100 / -number)
    if "." not in value or not 1 < number < 100_000:
        raise ValueError(ODDS_HELP)
    return number


def evaluate(legs: list[Leg], *, odds: float | None = None) -> dict:
    """Everything the parlay page shows. `odds` are the offered decimal odds."""
    if not 2 <= len(legs) <= MAX_LEGS:
        raise ValueError(f"a parlay needs 2 to {MAX_LEGS} legs")
    if len({(leg.game_id, leg.player_id, leg.stat) for leg in legs}) < len(legs):
        raise ValueError("the same player and stat can only be used once")
    if any(leg.line % 1 != 0.5 for leg in legs):
        raise ValueError("parlay lines must end in .5")
    if impossible(legs):
        raise ValueError(impossible(legs))
    p = np.array([leg.p for leg in legs])
    matrix = correlation_matrix(legs, load_correlations())
    counts = hit_distribution(p, matrix)
    joint = float(counts[-1])
    out = {
        "p": joint,
        "independent": float(np.prod(np.clip(p, P_FLOOR, 1 - P_FLOOR))),
        "stressed": float(hit_distribution(p - STRESS, matrix)[-1]),
        "counts": counts.tolist(),
        "one_short": float(counts[-2]),
        "fair": as_fraction(1 / joint - 1) if joint else "–",
        "same_game": any(relationship(a, b) for i, a in enumerate(legs) for b in legs[:i]),
    }
    if odds is not None:
        out |= {
            "odds": odds, "break_even": 1 / odds,
            "value": joint * odds - 1, "stressed_value": out["stressed"] * odds - 1,
        }
    return out
