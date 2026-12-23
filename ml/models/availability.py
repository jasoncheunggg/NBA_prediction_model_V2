"""Predicts whether a player will play, and for how many minutes.

Two models rather than one, because they answer different questions and are needed
separately downstream:

- **availability** -- P(player appears), a classifier.
- **minutes given appearance** -- E[minutes | he plays], a regressor fitted only on
  appearances.

Expected minutes is their product, `expected_minutes()`. Splitting it this way keeps
each model on a clean target: a single regressor on all candidates would have to
learn "is he playing at all" and "how long" at once, and would spend most of its
capacity on the zeros, which the classifier already handles better.

**This is the model the leakage rule points at.** CLAUDE.md: "Player box score
projections consume *predicted* minutes from the availability model, never actual
minutes played." Actual minutes are the strongest predictor of most counting stats,
so a statline model trained on them backtests beautifully and cannot be served. The
outputs here are what Week 12 is allowed to use.

Features come from `ml/features/availability.py`, every one of them pre-game:
reported injury status, rolling workload from appearances strictly before the game,
and days since the player last appeared.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor

from ml.data.utils.seasons import current_season, season_range

#: Pre-game features. `status_rank` and `days_since_last_appearance` are the two that
#: carry most of the signal, and they are complementary: the report says what the team
#: has declared, and the gap says what has actually been happening.
FEATURE_COLUMNS: tuple[str, ...] = (
    "status_rank",
    "hours_before_tipoff",
    "days_since_last_appearance",
    "appearances_to_date",
    "minutes_last5",
    "minutes_last10",
    "minutes_last20",
    "minutes_season",
    "started_last5",
    "started_last10",
    "started_last20",
    "started_season",
)

AVAILABILITY_TARGET = "played"
MINUTES_TARGET = "minutes"


@dataclass
class AvailabilityModels:
    """The pair, plus what they were trained on."""

    availability: CatBoostClassifier
    minutes: CatBoostRegressor
    feature_columns: tuple[str, ...]
    train_through_season: str
    n_train_rows: int


def chronological_split(
    pool: pd.DataFrame, *, train_through: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by season, never at random -- the Week 4 rule, unchanged at this grain."""
    train = pool[pool["season"] <= train_through]
    test = pool[pool["season"] > train_through]
    return train, test


def train_availability(
    pool: pd.DataFrame, *, train_through: str, seed: int = 20260830
) -> AvailabilityModels:
    """Fit both models on candidates from seasons through `train_through`.

    The minutes regressor sees only rows where the player actually appeared. Fitting
    it on the full pool would make it a zero-inflated regression wearing a plain
    regressor's clothes, and its errors would be dominated by did-not-plays that the
    classifier is already responsible for.
    """
    train, _ = chronological_split(pool, train_through=train_through)
    x_train = train[list(FEATURE_COLUMNS)]

    availability = CatBoostClassifier(
        iterations=500, depth=4, learning_rate=0.05, loss_function="Logloss",
        random_seed=seed, verbose=False, allow_writing_files=False,
    )
    availability.fit(x_train, train[AVAILABILITY_TARGET])

    played = train[train[AVAILABILITY_TARGET] > 0]
    minutes = CatBoostRegressor(
        iterations=500, depth=4, learning_rate=0.05, loss_function="RMSE",
        random_seed=seed, verbose=False, allow_writing_files=False,
    )
    minutes.fit(played[list(FEATURE_COLUMNS)], played[MINUTES_TARGET])

    return AvailabilityModels(
        availability=availability,
        minutes=minutes,
        feature_columns=FEATURE_COLUMNS,
        train_through_season=train_through,
        n_train_rows=len(train),
    )


def predict_availability(models: AvailabilityModels, rows: pd.DataFrame) -> np.ndarray:
    """P(the player appears), one probability per row."""
    return models.availability.predict_proba(rows[list(models.feature_columns)])[:, 1]


def predict_minutes_if_playing(
    models: AvailabilityModels, rows: pd.DataFrame
) -> np.ndarray:
    """E[minutes | the player appears]. Clipped at zero: negative minutes are not a
    thing, and a regressor will occasionally produce them at the edges."""
    raw = models.minutes.predict(rows[list(models.feature_columns)])
    return np.clip(raw, 0.0, None)


def expected_minutes(models: AvailabilityModels, rows: pd.DataFrame) -> np.ndarray:
    """P(appears) x E[minutes | appears] -- the number Week 11 and Week 12 consume.

    This, not actual minutes, is what a statline model is allowed to see. It is also
    what a lineup-strength adjustment should weight players by, since a star listed
    Questionable contributes his minutes discounted by the chance he does not play.
    """
    return predict_availability(models, rows) * predict_minutes_if_playing(models, rows)


def availability_seasons() -> tuple[str, ...]:
    """Seasons with both injury reports and starter flags, which begin in 2019-20.
    A coverage limit, not a choice."""
    return tuple(season_range("2019-20", current_season()))


def build_pool(session, *, seasons=None, slate_date=None, cutoffs=None) -> pd.DataFrame:
    """The feature-complete candidate pool, for whole seasons or for one slate."""
    from ml.features.availability import (
        add_injury_features,
        add_player_features,
        build_candidate_pool,
    )

    scope = (
        {"slate_date": slate_date}
        if slate_date is not None
        else {"seasons": list(seasons or availability_seasons())}
    )
    pool = build_candidate_pool(session, **scope)
    pool = add_injury_features(session, pool, **scope, cutoffs=cutoffs)
    return add_player_features(session, pool)
