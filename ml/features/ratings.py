"""Per-game efficiency measures: pace, offensive/defensive/net rating.

Raw box score totals conflate quality with tempo: a team that scores 118 a game might
be efficient, or might just play fast. Normalising by possessions separates the two,
which is why ratings-per-100-possessions are the standard currency of team strength.
These are computed as *per-game columns* appended to a team's history frame, so the
existing window machinery rolls them at all four horizons and the prior-season
carry-over summarises them, with no special cases anywhere downstream.

Possessions are not recorded in box scores, so they are estimated with the standard
formula: FGA - OREB + TOV + 0.44 * FTA. A possession ends with a shot attempt, a
turnover, or free throws -- offensive rebounds extend a possession rather than start
one, and only ~44% of free-throw trips end a possession (and-ones, technicals and the
first of two do not). Both teams' estimates are averaged, since possessions alternate
and the two sides of a game can differ only by fractions.

Two honesty notes:

  - `pace` is estimated possessions **per game**, not per 48 minutes. The box score
    table carries no minutes column, so overtime games read slightly fast. The ratings
    are unaffected -- points and possessions both grow with extra minutes, so the
    per-100 normalisation cancels them out.
  - A row missing any input column yields NaN ratings for that game, consistent with
    "missing means missing" (CLAUDE.md). No fallback to a one-sided estimate: a
    different formula wearing the same column name is the exact failure mode the NaN
    convention exists to prevent.

The bulk training-matrix path must apply `add_rating_columns` to history *before*
calling `windows.rolling_means_frame`, exactly as `_team_features` does before
`rolling_means` -- same columns in, same windows out, or train and serve skew apart.
"""

from __future__ import annotations

from typing import Final

import pandas as pd

from ml.features.loaders import ROLLABLE_COLUMNS

#: Fraction of free-throw attempts that end a possession.
FT_POSSESSION_WEIGHT: Final[float] = 0.44

#: Per-game columns `add_rating_columns` appends, in output order.
RATING_COLUMNS: Final[tuple[str, ...]] = (
    "pace",
    "off_rating",
    "def_rating",
    "net_rating",
)

#: Everything the rolling windows and prior-season carry-over are taken over: the raw
#: rollable columns plus the ratings family. This, not `ROLLABLE_COLUMNS`, is the
#: feature-set-facing list.
ROLLABLE_FEATURE_COLUMNS: Final[tuple[str, ...]] = ROLLABLE_COLUMNS + RATING_COLUMNS

#: Input columns for one side's possession estimate, in formula order.
_POSSESSION_INPUTS: Final[tuple[str, ...]] = (
    "field_goals_attempted",
    "offensive_rebounds",
    "turnovers",
    "free_throws_attempted",
)


def _possession_estimate(history: pd.DataFrame, prefix: str) -> pd.Series:
    """One side's estimated possessions per game: FGA - OREB + TOV + 0.44 * FTA."""
    fga, oreb, tov, fta = (
        history[f"{prefix}{name}"].astype("float64") for name in _POSSESSION_INPUTS
    )
    return fga - oreb + tov + FT_POSSESSION_WEIGHT * fta


def add_rating_columns(history: pd.DataFrame) -> pd.DataFrame:
    """Return `history` with the `RATING_COLUMNS` appended, one value per game.

    Expects a frame from `loaders.load_team_history` -- own box score columns plus the
    `opp_` possession inputs. The input frame is not mutated. NaN in any input, or a
    non-positive possession estimate (only possible on corrupt data), yields NaN
    ratings for that row.
    """
    possessions = (
        _possession_estimate(history, "") + _possession_estimate(history, "opp_")
    ) / 2.0
    possessions = possessions.where(possessions > 0)

    result = history.copy()
    result["pace"] = possessions
    result["off_rating"] = 100.0 * history["points"].astype("float64") / possessions
    result["def_rating"] = (
        100.0 * history["points_allowed"].astype("float64") / possessions
    )
    result["net_rating"] = result["off_rating"] - result["def_rating"]
    return result
