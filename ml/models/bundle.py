"""Saves and loads everything needed to project a slate, as ONE file.

One file because the parts only make sense together: the statline models were trained on
this availability model's expected minutes and on this exact column list.

    python -m ml.models.bundle --version v1-baseline
    python -m ml.models.bundle --version v2-x --groups points=team_defence --activate
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd

from ml.features.opponent import GROUPS
from ml.models.availability import AvailabilityModels, build_pool, train_availability
from ml.models.player_statlines import (
    STATLINE_TARGETS,
    build_statline_matrix,
    feature_columns,
    train_statline,
)
from ml.models.quantiles import QUANTILE_GRID

ARTIFACTS = Path(__file__).parent / "artifacts"
#: Names the version the app serves. Committed, so git history records every switch.
ACTIVE_FILE = Path(__file__).parent / "active_model.txt"
MATRIX_CACHE = Path("data/statline_matrix.parquet")
LIBRARIES = ("catboost", "pandas", "numpy", "scikit-learn")


@dataclass
class Bundle:
    version: str
    train_through: str
    trained_at: str
    #: Opponent feature groups and the exact input columns, per stat.
    groups: dict[str, tuple[str, ...]]
    columns: dict[str, list[str]]
    availability: AvailabilityModels
    statlines: dict
    quantiles: tuple[float, ...]
    libraries: dict[str, str]
    n_train_rows: int


def path_for(name: str) -> Path:
    return ARTIFACTS / f"props__{name}.joblib"


def save(bundle: Bundle) -> Path:
    path = path_for(bundle.version)
    if path.exists():
        raise SystemExit(f"{path} exists. Versions are never overwritten; pick a new name.")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load(name: str | None = None) -> Bundle:
    """The named version, or the active one."""
    name = name or ACTIVE_FILE.read_text().strip()
    path = path_for(name)
    if not path.exists():
        raise SystemExit(
            f"Model {name} is not on disk (artifacts are not in git). "
            "Rebuild it with python -m ml.models.bundle; see docs/results.md."
        )
    return joblib.load(path)


def train(matrix: pd.DataFrame, pool: pd.DataFrame, *, name: str, groups: dict, train_through: str) -> Bundle:
    groups = {t: tuple(groups.get(t, ())) for t in STATLINE_TARGETS}
    columns = {t: feature_columns(groups[t]) for t in STATLINE_TARGETS}
    return Bundle(
        version=name,
        train_through=train_through,
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        groups=groups,
        columns=columns,
        availability=train_availability(pool, train_through=train_through),
        statlines={
            t: train_statline(matrix, t, train_through=train_through, columns=columns[t])
            for t in STATLINE_TARGETS
        },
        quantiles=QUANTILE_GRID,
        libraries={lib: version(lib) for lib in LIBRARIES},
        n_train_rows=int((matrix["season"] <= train_through).sum()),
    )


def main() -> None:
    from ml.data.utils.db import session_scope

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True)
    parser.add_argument(
        "--groups", nargs="*", default=[], metavar="STAT=GROUP[,GROUP]",
        help=f"opponent groups per stat, from {list(GROUPS)}; others stay baseline",
    )
    # The season in progress stays out, so its games remain an honest test.
    parser.add_argument("--train-through", default="2025-26")
    parser.add_argument(
        "--cached-matrix", action="store_true",
        help="reuse data/statline_matrix.parquet; only right after building it",
    )
    parser.add_argument("--activate", action="store_true", help="serve this version")
    args = parser.parse_args()
    groups = {}
    for item in args.groups:
        stat, _, names = item.partition("=")
        groups[stat] = tuple(names.split(","))
        if stat not in STATLINE_TARGETS or not set(groups[stat]) <= set(GROUPS):
            parser.error(f"unknown stat or group in {item!r}")

    with session_scope() as session:
        if not args.cached_matrix or not MATRIX_CACHE.exists():
            MATRIX_CACHE.parent.mkdir(exist_ok=True)
            build_statline_matrix(session).to_parquet(MATRIX_CACHE)
        pool = build_pool(session)
    matrix = pd.read_parquet(MATRIX_CACHE)
    bundle = train(
        matrix, pool, name=args.version, groups=groups, train_through=args.train_through
    )
    print("saved", save(bundle))
    if args.activate:
        ACTIVE_FILE.write_text(args.version + "\n")


if __name__ == "__main__":
    # Via the import, not __main__, so the pickled class is `ml.models.bundle.Bundle`.
    from ml.models.bundle import main as _main

    _main()
