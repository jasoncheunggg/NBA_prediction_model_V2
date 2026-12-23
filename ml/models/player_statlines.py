"""Per-player stat projections, as distributions.

Quantile regression per stat, because the question is "what is the chance he goes over
24.5" and a point estimate cannot answer it.

**The workload input is `expected_minutes`, never actual minutes.** Actual minutes are
the strongest predictor of most counting stats, so a model trained on them backtests
beautifully and cannot be used: nobody knows them before the game. The training values
are walk-forward (each season scored by a model fitted only on earlier ones).

**Every distribution is conditional on the player appearing**, since training rows are
appearances. That matches how books treat props (no appearance, bet void).

`add_statline_features` builds the rows for training AND for tonight's slate. Keep it
that way: a second path is how a model ends up served inputs it was never tested on.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sqlalchemy import text

from ml.features.availability import HISTORY_FROM_SEASON
from ml.features.opponent import GROUPS, add_opponent_features
from ml.features.windows import feature_names, rolling_means_frame_inclusive
from ml.models.availability import (
    availability_seasons,
    build_pool,
    expected_minutes,
    train_availability,
)
from ml.models.quantiles import QUANTILE_GRID

logger = logging.getLogger(__name__)

STATLINE_TARGETS: tuple[str, ...] = (
    "points", "rebounds", "assists", "three_pointers_made",
)

#: Player columns rolled into features (prior games only).
_ROLL = (
    "minutes", "started", "points", "rebounds", "assists", "steals", "blocks",
    "turnovers", "field_goals_made", "field_goals_attempted",
    "three_pointers_made", "three_pointers_attempted",
    "free_throws_made", "free_throws_attempted",
)


def feature_columns(groups: tuple[str, ...] = ()) -> list[str]:
    """Model inputs, listed by name and never selected by prefix.

    `groups` adds opponent feature groups (`ml.features.opponent.GROUPS`). The default
    is the baseline, which knows nothing about the opponent.
    """
    return [
        "expected_minutes", "is_home", "appearances_to_date",
        "days_since_last_appearance", *feature_names(_ROLL),
        *(name for group in groups for name in GROUPS[group]),
    ]


def add_statline_features(
    session, rows: pd.DataFrame, pool: pd.DataFrame, *, opponent: bool = True
) -> pd.DataFrame:
    """Attach every pre-game feature to `rows`, a subset of `pool` with
    `expected_minutes` filled in. Used by training and serving alike."""
    appearances = pd.read_sql(
        text(
            f"""
            SELECT pgs.player_id, g.game_date, g.game_id, pgs.started::int AS started,
                   {", ".join("pgs." + c for c in _ROLL if c != "started")}
              FROM player_game_stats pgs JOIN games g ON g.game_id = pgs.game_id
             WHERE NOT g.cancelled AND g.season >= :since AND pgs.player_id = ANY(:ids)
             ORDER BY g.game_date, pgs.game_id
            """
        ).bindparams(
            since=HISTORY_FROM_SEASON, ids=[int(i) for i in rows["player_id"].unique()]
        ),
        session.connection(),
    )
    pieces = []
    for player_id, group in appearances.groupby("player_id", sort=False):
        rolled = rolling_means_frame_inclusive(group, _ROLL, require_full_window=False)
        pieces.append(
            rolled.assign(
                player_id=player_id, _asof=pd.to_datetime(group["game_date"].to_numpy())
            )
        )
    rolls = pd.concat(pieces, ignore_index=True).sort_values("_asof", kind="stable")

    rows = rows.assign(game_date=pd.to_datetime(rows["game_date"]))
    # The pool carries a narrow version of the same windows (minutes, started).
    rows = rows.drop(columns=[c for c in rolls if c in rows and c != "player_id"])
    rows = pd.merge_asof(
        rows.sort_values("game_date", kind="stable"), rolls,
        left_on="game_date", right_on="_asof", by="player_id",
        direction="backward", allow_exact_matches=False,  # strictly before the game
    ).drop(columns="_asof")
    return add_opponent_features(session, rows, pool) if opponent else rows


def walk_forward_minutes(pool: pd.DataFrame) -> pd.Series:
    """Expected minutes for each season from a model trained only on earlier seasons.
    The first season has no predecessor and stays NaN."""
    out = pd.Series(np.nan, index=pool.index)
    seasons = sorted(pool["season"].unique())
    for previous, season in zip(seasons, seasons[1:]):
        models = train_availability(pool, train_through=previous)
        mask = pool["season"] == season
        out[mask] = expected_minutes(models, pool[mask])
    return out


def build_statline_matrix(session, *, seasons: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Training rows: one per appearance, with pre-game features and actual outcomes."""
    pool = build_pool(session, seasons=list(seasons or availability_seasons()))
    pool["expected_minutes"] = walk_forward_minutes(pool)
    logger.info("pool: %d candidate rows", len(pool))
    matrix = add_statline_features(session, pool[pool["played"] > 0], pool)
    outcomes = pd.read_sql(
        text(f"SELECT game_id, player_id, {', '.join(STATLINE_TARGETS)} FROM player_game_stats"),
        session.connection(),
    )
    return matrix.merge(outcomes, on=["game_id", "player_id"], how="inner", validate="one_to_one")


def train_statline(
    matrix: pd.DataFrame,
    target: str,
    *,
    train_through: str,
    columns: list[str] | None = None,
    seed: int = 20260830,
    threads: int = -1,
) -> CatBoostRegressor:
    """One MultiQuantile model for one stat, over the shared grid."""
    train = matrix[(matrix["season"] <= train_through) & matrix[target].notna()]
    model = CatBoostRegressor(
        loss_function=f"MultiQuantile:alpha={','.join(str(q) for q in QUANTILE_GRID)}",
        iterations=500, depth=6, learning_rate=0.05,
        random_seed=seed, verbose=False, allow_writing_files=False, thread_count=threads,
    )
    model.fit(train[columns or feature_columns()], train[target])
    return model


def predict_statline(
    model: CatBoostRegressor, rows: pd.DataFrame, columns: list[str] | None = None
) -> np.ndarray:
    """Quantile predictions, sorted (a crossed distribution is not one) and clipped at
    zero (no box score stat is negative)."""
    raw = np.asarray(model.predict(rows[columns or feature_columns()]), dtype="float64")
    return np.clip(np.sort(raw, axis=1), 0.0, None)
