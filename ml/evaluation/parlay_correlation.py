"""Measures how same-game legs move together, and tests it on later games.

    python -m ml.evaluation.parlay_correlation          # test only
    python -m ml.evaluation.parlay_correlation --save   # refit on everything and save

Uses the held-out predictions of compare_features (models trained through 2023-24), so the
correlations are those left over AFTER the model's own forecast. For each kind of pair, finds
the hidden-curve correlation at which the predicted joint hit rate equals the observed one.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations_with_replacement

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from ml.evaluation.compare_features import MATRIX, OUT, TRAIN_THROUGH, typical_line
from ml.models.parlay import CORRELATIONS, Leg, correlation_matrix, key
from ml.models.player_statlines import STATLINE_TARGETS
from ml.models.quantiles import prob_exceeds

#: Players who get prop lines. Fringe players' stats behave differently.
MIN_MINUTES = 18
SERVED = {"points": "team_defence"}  # the variant each stat is served with


def load() -> pd.DataFrame:
    matrix = pd.read_parquet(MATRIX)
    rows = matrix[matrix["season"] > TRAIN_THROUGH].reset_index(drop=True)
    out = rows[["game_id", "season", "team_id", "player_id", "expected_minutes"]].copy()
    for stat in STATLINE_TARGETS:
        q = np.load(OUT / f"{stat}__{SERVED.get(stat, 'baseline')}.npy")
        assert len(q) == len(rows), "rerun compare_features: predictions and matrix differ"
        line = typical_line(rows, stat)
        out[f"{stat}_line"] = line
        if stat == "points":
            out["scoring"] = q[:, 3]
        out[f"{stat}_p"] = [prob_exceeds(a, b)[0] for a, b in zip(q, line)]
        out[f"{stat}_hit"] = (rows[stat].to_numpy() > line).astype(float)
    return out[out["expected_minutes"] >= MIN_MINUTES].reset_index(drop=True)


def pairs(rows: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Row numbers (i, j) of every pair, by relationship."""
    index = rows[["game_id", "team_id"]].assign(i=np.arange(len(rows)))
    both = index.merge(index, on="game_id")
    both = both[both["i_x"] != both["i_y"]]
    mates = both["team_id_x"] == both["team_id_y"]
    same = np.arange(len(rows))
    return {
        "same_player": (same, same),
        "teammates": (both.loc[mates, "i_x"].to_numpy(), both.loc[mates, "i_y"].to_numpy()),
        "opponents": (both.loc[~mates, "i_x"].to_numpy(), both.loc[~mates, "i_y"].to_numpy()),
    }


def joint_excess(z1: np.ndarray, z2: np.ndarray, rho: float, terms: int = 8) -> np.ndarray:
    """P(both) minus the product of the two, as a series in rho (tetrachoric expansion)."""
    total, h1, h2 = np.zeros_like(z1), [np.ones_like(z1), z1], [np.ones_like(z2), z2]
    factorial = 1.0
    for n in range(1, terms + 1):
        factorial *= n
        total += rho**n / factorial * h1[n - 1] * h2[n - 1]
        h1.append(z1 * h1[n] - n * h1[n - 1])
        h2.append(z2 * h2[n] - n * h2[n - 1])
    return total * norm.pdf(z1) * norm.pdf(z2)


#: One player's correlations are fitted per group of projected points, then interpolated.
SCORING_GROUPS = 4


def fit(rows: pd.DataFrame) -> dict:
    p = {s: rows[f"{s}_p"].clip(0.01, 0.99).to_numpy() for s in STATLINE_TARGETS}
    z = {s: norm.ppf(p[s]) for s in STATLINE_TARGETS}
    # Centred by the average error, so a small overall bias is not mistaken for correlation.
    miss = {s: rows[f"{s}_hit"].to_numpy() - p[s] for s in STATLINE_TARGETS}
    miss = {s: m - m.mean() for s, m in miss.items()}
    group = pd.qcut(rows["scoring"], SCORING_GROUPS, labels=False).to_numpy()
    centres = rows["scoring"].groupby(group).median().round(1).tolist()

    def solve(a, b, i, j) -> float:
        # Centred within the pairs used, for the same reason.
        m1, m2 = miss[a][i] - miss[a][i].mean(), miss[b][j] - miss[b][j].mean()
        observed = (m1 * m2).mean()
        return round(
            brentq(lambda r: joint_excess(z[a][i], z[b][j], r).mean() - observed, -0.9, 0.9), 3
        )

    out = {}
    for relation, (i, j) in pairs(rows).items():
        for a, b in combinations_with_replacement(STATLINE_TARGETS, 2):
            if relation == "same_player" and a == b:
                continue
            out[key(relation, a, b)] = solve(a, b, i, j) if relation != "same_player" else {
                "scoring": centres,
                "rho": [solve(a, b, i[group == g], j[group == g]) for g in range(SCORING_GROUPS)],
            }
    return out


def simulate_slips(rows: pd.DataFrame, rho: dict, *, legs: int, kind: str, n: int = 6000):
    """Random same-game slips from `rows`: predicted (both ways) and whether they hit."""
    from scipy.stats import multivariate_normal

    rng = np.random.default_rng(legs)
    if kind == "stars":  # the top quarter by projected points
        rows = rows[rows["scoring"] >= rows["scoring"].quantile(0.75)].reset_index(drop=True)
    groups = [g.to_numpy() for _, g in pd.Series(rows.index).groupby(rows["game_id"])]
    record = rows.to_dict("records")
    result = []
    while len(result) < n:
        group = groups[rng.integers(len(groups))]
        if kind in ("same_player", "stars"):
            picks = [(int(rng.choice(group)), s) for s in rng.permutation(STATLINE_TARGETS)[:legs]]
            picks = [(picks[0][0], s) for _, s in picks]
        else:
            if len(group) < legs:
                continue
            picks = [(int(i), str(rng.choice(STATLINE_TARGETS))) for i in rng.choice(group, legs, False)]
        slip, hit = [], 1.0
        # Overs together is how people build these; "favourites" backs the likelier side.
        for i, stat in picks:
            r = record[i]
            over = True if kind != "favourites" else r[f"{stat}_p"] >= 0.5
            p = r[f"{stat}_p"] if over else 1 - r[f"{stat}_p"]
            slip.append(Leg(r["game_id"], r["team_id"], r["player_id"], stat, over, min(max(p, 0.01), 0.99),
                            r[f"{stat}_line"], r["scoring"]))
            hit *= r[f"{stat}_hit"] if over else 1 - r[f"{stat}_hit"]
        p = np.array([leg.p for leg in slip])
        joint = multivariate_normal.cdf(
            norm.ppf(p), cov=correlation_matrix(slip, rho), abseps=1e-3, releps=1e-3
        )
        result.append((joint, p.prod(), hit))
    return np.array(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    rows = load()
    first, later = rows[rows["season"] == "2024-25"], rows[rows["season"] > "2024-25"]
    first, later = first.reset_index(drop=True), later.reset_index(drop=True)
    early, check, final = fit(first), fit(later), fit(rows)
    print(f"{len(first)} player-games to fit, {len(later)} later ones to test\n")
    print(pd.DataFrame({"2024-25": early, "later": check, "all": final}).to_string())
    print("\nSlips from LATER games, correlations from 2024-25 only:")
    table = []
    for kind, sizes in (("same_player", (2, 3)), ("stars", (2, 3)), ("overs", (2, 3, 4)), ("favourites", (2, 3, 4))):
        for legs in sizes:
            r = simulate_slips(later, early, legs=legs, kind=kind)
            joint, naive, hit = r.T
            loss = lambda q: -(hit * np.log(q) + (1 - hit) * np.log(1 - q)).mean()  # noqa: E731
            table.append({"slips": kind, "legs": legs, "hit rate": hit.mean(), "correlated": joint.mean(),
                          "multiplied": naive.mean(), "se": hit.std() / len(hit) ** 0.5,
                          "logloss correlated": loss(joint), "logloss multiplied": loss(naive)})
    print(pd.DataFrame(table).round(4).to_string(index=False))
    if args.save:
        CORRELATIONS.write_text(json.dumps(
            {"about": "Residual correlations of same-game legs. Made by ml.evaluation.parlay_correlation.",
             "seasons": sorted(rows["season"].unique()), "player_games": len(rows), "rho": final},
            indent=1) + "\n")
        print("saved", CORRELATIONS)


if __name__ == "__main__":
    main()
