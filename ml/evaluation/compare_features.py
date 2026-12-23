"""Does each opponent feature group beat the baseline on the same held-out games?

    python -m ml.evaluation.compare_features            # all stats, ~5 min
    python -m ml.evaluation.compare_features --report   # selection seasons only
    python -m ml.evaluation.compare_features --report --confirm   # only AFTER choosing

Trains through 2023-24. Groups are CHOSEN on 2024-25 + 2025-26; 2026-27 to date is
only a confirmation and must not be used for choosing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ml.evaluation.metrics import expected_calibration_error, interval_coverage, pinball_loss
from ml.features.opponent import GROUPS
from ml.models.player_statlines import (
    STATLINE_TARGETS,
    feature_columns,
    predict_statline,
    train_statline,
)
from ml.models.quantiles import QUANTILE_GRID, prob_exceeds

MATRIX = Path("data/statline_matrix.parquet")
OUT = Path("data/experiments")
TRAIN_THROUGH = "2023-24"
SELECTION, CONFIRMATION = ("2024-25", "2025-26"), ("2026-27",)
CONFIGS: dict[str, tuple[str, ...]] = {
    "baseline": (),
    "team_defence": ("team_defence",),
    "versus_opponent": ("versus_opponent",),
    "tracked_defenders": ("tracked_defenders",),
    "all": tuple(GROUPS),
}


def typical_line(rows: pd.DataFrame, target: str) -> np.ndarray:
    """A half-point line near the player's recent average, roughly where a book posts."""
    return np.floor(rows[f"{target}_last20"].fillna(0).to_numpy()) + 0.5


def score(rows: pd.DataFrame, quantiles: np.ndarray, target: str) -> dict[str, float]:
    y = rows[target].to_numpy(dtype="float64")
    line = typical_line(rows, target)
    over = np.array([prob_exceeds(q, t)[0] for q, t in zip(quantiles, line)])
    hit = (y > line).astype(float)
    return {
        "n": len(y),
        "pinball": pinball_loss(y, quantiles, QUANTILE_GRID),
        "mae": float(np.abs(y - quantiles[:, 3]).mean()),
        "cover_80": interval_coverage(y, quantiles, QUANTILE_GRID, 0.10, 0.90),
        "line_ece": expected_calibration_error(over, hit),
        "line_brier": float(((over - hit) ** 2).mean()),
    }


def row_pinball(y: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    diff = y.reshape(-1, 1) - quantiles
    grid = np.asarray(QUANTILE_GRID)
    return np.where(diff >= 0, grid * diff, (grid - 1) * diff).mean(axis=1)


def paired_interval(diff: np.ndarray, games: np.ndarray, *, draws: int = 1000) -> tuple[float, float]:
    """95% bootstrap interval of the mean difference, resampling whole games because
    players in one game share its pace and are not independent."""
    codes = pd.factorize(games)[0]
    total, count = np.bincount(codes, weights=diff), np.bincount(codes)
    pick = np.random.default_rng(0).integers(0, len(total), (draws, len(total)))
    means = total[pick].sum(axis=1) / count[pick].sum(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def run(targets: list[str], threads: int) -> None:
    matrix = pd.read_parquet(MATRIX)
    test = matrix[matrix["season"] > TRAIN_THROUGH].reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for target in targets:
        for name, groups in CONFIGS.items():
            columns = feature_columns(groups)
            model = train_statline(
                matrix, target, train_through=TRAIN_THROUGH, columns=columns, threads=threads
            )
            np.save(OUT / f"{target}__{name}.npy", predict_statline(model, test, columns))
            print(f"{target} {name} done", flush=True)


def report(*, confirm: bool = False) -> pd.DataFrame:
    matrix = pd.read_parquet(MATRIX)
    test = matrix[matrix["season"] > TRAIN_THROUGH].reset_index(drop=True)
    lines = []
    for period, seasons in [("confirmation", CONFIRMATION) if confirm else ("selection", SELECTION)]:
        mask = test["season"].isin(seasons).to_numpy()
        rows = test[mask]
        for target in STATLINE_TARGETS:
            y = rows[target].to_numpy(dtype="float64")
            base = row_pinball(y, np.load(OUT / f"{target}__baseline.npy")[mask])
            for name in CONFIGS:
                q = np.load(OUT / f"{target}__{name}.npy")[mask]
                diff = row_pinball(y, q) - base
                low, high = paired_interval(diff, rows["game_id"].to_numpy())
                lines.append(
                    {"period": period, "stat": target, "features": name, **score(rows, q, target),
                     "vs_base_%": 100 * diff.mean() / base.mean(),
                     "low_%": 100 * low / base.mean(), "high_%": 100 * high / base.mean()}
                )
    return pd.DataFrame(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--targets", nargs="*", default=list(STATLINE_TARGETS))
    parser.add_argument("--threads", type=int, default=-1)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if args.report:
        print(report(confirm=args.confirm).round(4).to_string(index=False))
    else:
        run(args.targets, args.threads)


if __name__ == "__main__":
    main()
