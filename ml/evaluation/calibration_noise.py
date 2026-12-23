"""Is a calibration difference between two feature sets real, or noise?

    python -m ml.evaluation.calibration_noise      # selection seasons only

Bootstraps whole games and recomputes the line ECE of each variant and the baseline on
the same draw. Also reports ECE and pinball for each selection season on its own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.evaluation.compare_features import (
    CONFIGS, MATRIX, OUT, SELECTION, TRAIN_THROUGH, row_pinball, typical_line,
)
from ml.models.player_statlines import STATLINE_TARGETS
from ml.models.quantiles import prob_exceeds

BINS = 10


def _bins(prob, hit, codes, n_games):
    """Per game and bin: the sum of (predicted - observed), so a draw is just a sum."""
    index = np.clip((prob * BINS).astype(int), 0, BINS - 1)
    out = np.zeros((n_games, BINS))
    np.add.at(out, (codes, index), prob - hit)
    return out


def main(draws: int = 1000) -> None:
    matrix = pd.read_parquet(MATRIX)
    test = matrix[matrix["season"] > TRAIN_THROUGH].reset_index(drop=True)
    mask = test["season"].isin(SELECTION).to_numpy()
    rows = test[mask]
    codes, games = pd.factorize(rows["game_id"])
    size = np.bincount(codes)
    pick = np.random.default_rng(0).integers(0, len(games), (draws, len(games)))
    weights = np.stack([np.bincount(p, minlength=len(games)) for p in pick])
    totals = weights @ size
    out = []
    for target in STATLINE_TARGETS:
        y, line = rows[target].to_numpy(float), typical_line(rows, target)
        hit = (y > line).astype(float)
        ece, pin = {}, {}
        for name in CONFIGS:
            q = np.load(OUT / f"{target}__{name}.npy")[mask]
            prob = np.array([prob_exceeds(a, b)[0] for a, b in zip(q, line)])
            per_game = _bins(prob, hit, codes, len(games))
            seasons = {}
            for s in SELECTION:
                keep = (rows["season"] == s).to_numpy()
                gap = _bins(prob[keep], hit[keep], codes[keep], len(games)).sum(axis=0)
                seasons[s] = np.abs(gap).sum() / keep.sum()
                pin[name, s] = row_pinball(y[keep], q[keep]).mean()
            ece[name] = (
                np.abs(per_game.sum(axis=0)).sum() / len(y),
                np.abs(weights @ per_game).sum(axis=1) / totals,
                seasons, float((prob - hit).mean()),
            )
        for name in CONFIGS:
            low, high = np.quantile(ece[name][1] - ece["baseline"][1], [0.025, 0.975])
            out.append(
                {"stat": target, "features": name, "ece": ece[name][0],
                 "ece_diff": ece[name][0] - ece["baseline"][0], "diff_low": low, "diff_high": high,
                 "bias": ece[name][3],
                 **{f"ece_{s}": ece[name][2][s] for s in SELECTION},
                 **{f"pin%_{s}": 100 * (pin[name, s] / pin["baseline", s] - 1) for s in SELECTION}}
            )
    print(pd.DataFrame(out).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
