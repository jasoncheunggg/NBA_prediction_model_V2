"""Parallel rolling windows over a team's prior games.

Rather than pick a lookback length up front, every statistic is emitted at four
horizons at once -- last 5, last 10, last 20, and season-to-date -- and the model is
left to weight them. The right window is an empirical question (recent form matters
more late in a season, less in October) and hand-picking one bakes in an assumption
that tree ensembles are perfectly capable of learning instead.

The input frame must already be strictly prior to the game being predicted; that is
`loaders.load_team_history`'s job. Nothing here shifts or drops a row, so passing a
frame that contains the current game would leak it silently.

**Insufficient history yields NaN, never a substitute value.** A "last 10" average
computed from 3 games is not a last-10 average -- it is a noisier statistic wearing
the same column name, and the model has no way to tell the two apart. XGBoost,
LightGBM and CatBoost all handle NaN natively during split-finding (learning a default
direction per split), so a genuine missing value is more informative than an invented
one. Season-to-date is the exception: it is defined from the first game onward, so it
carries signal in October when the fixed windows cannot.
"""

from __future__ import annotations

import math
from typing import Final

import pandas as pd

#: Fixed lookbacks, emitted in parallel. Named `lastN` in output columns.
ROLLING_WINDOWS: Final[tuple[int, ...]] = (5, 10, 20)

#: Suffix for the expanding (season-to-date) window.
SEASON_SUFFIX: Final[str] = "season"


def window_suffixes() -> tuple[str, ...]:
    """Every suffix `rolling_means` can emit, in output order."""
    return tuple(f"last{n}" for n in ROLLING_WINDOWS) + (SEASON_SUFFIX,)


def feature_names(columns: tuple[str, ...] | list[str]) -> list[str]:
    """The full set of column names `rolling_means` will produce.

    Useful for asserting a training matrix has the columns it should, and for
    building an empty row without running a query.
    """
    return [f"{column}_{suffix}" for column in columns for suffix in window_suffixes()]


def rolling_means(
    history: pd.DataFrame,
    columns: tuple[str, ...] | list[str],
    *,
    require_full_window: bool = True,
) -> dict[str, float]:
    """Mean of each column at each horizon, for the *next* game after `history`.

    Args:
        history: prior games, oldest first. Must not contain the game being predicted.
        columns: which columns to aggregate.
        require_full_window: when True (the default) a `lastN` mean is NaN unless at
            least N prior games exist. Set False only with a reason -- a partial window
            silently changes what the column means.

    Returns a flat dict keyed `{column}_last5`, `{column}_last10`, `{column}_last20`,
    `{column}_season`, with `float("nan")` wherever history is too short.
    """
    features: dict[str, float] = {}
    games_available = len(history)

    for column in columns:
        series = history[column] if column in history.columns else None

        for window in ROLLING_WINDOWS:
            key = f"{column}_last{window}"
            if series is None or games_available == 0:
                features[key] = math.nan
            elif require_full_window and games_available < window:
                features[key] = math.nan
            else:
                features[key] = float(series.tail(window).mean())

        season_key = f"{column}_{SEASON_SUFFIX}"
        if series is None or games_available == 0:
            features[season_key] = math.nan
        else:
            features[season_key] = float(series.mean())

    return features


def rolling_means_frame(
    history: pd.DataFrame,
    columns: tuple[str, ...] | list[str],
    *,
    require_full_window: bool = True,
) -> pd.DataFrame:
    """Vectorised equivalent of `rolling_means`, evaluated at every row of `history`.

    Row *i* of the result holds what `rolling_means` would return given only rows
    `0..i-1` -- i.e. the features as they stood before that game was played. The
    `.shift(1)` is what enforces that, and it is the whole reason this function can be
    used to build a training matrix in one pass instead of one query per game.

    Kept deliberately close to `rolling_means` so the two can be tested for agreement;
    a divergence between the bulk path and the per-game path is exactly the kind of
    train/serve skew that CLAUDE.md warns about.
    """
    result: dict[str, pd.Series] = {}
    index = history.index

    for column in columns:
        if column not in history.columns:
            for suffix in window_suffixes():
                result[f"{column}_{suffix}"] = pd.Series(math.nan, index=index)
            continue

        series = history[column].astype("float64")
        prior = series.shift(1)

        for window in ROLLING_WINDOWS:
            min_periods = window if require_full_window else 1
            result[f"{column}_last{window}"] = prior.rolling(
                window=window, min_periods=min_periods
            ).mean()

        result[f"{column}_{SEASON_SUFFIX}"] = prior.expanding(min_periods=1).mean()

    return pd.DataFrame(result, index=index)


def rolling_means_frame_inclusive(
    history: pd.DataFrame,
    columns: tuple[str, ...] | list[str],
    *,
    require_full_window: bool = True,
) -> pd.DataFrame:
    """Like `rolling_means_frame`, but row *i* includes row *i* itself.

    `rolling_means_frame` answers "what was known before game i", which is what a
    training matrix needs when every row *is* a game the entity played. The
    availability model asks a different question: what was known before an arbitrary
    date, including dates on which the player did not appear at all. Those dates are
    not rows in his history, so there is no row *i* to look up.

    The inclusive form is what makes that reachable. Pairing it with a backward
    `merge_asof` that excludes exact matches gives "the state after his last
    appearance strictly before date D" -- which is precisely the pre-game state for a
    game on D, whether or not he played in it.

    **This must stay in step with `rolling_means_frame`.** The two differ by exactly
    one row of shift, and `test_windows.py` asserts it; a divergence would put the
    training matrix and the availability features on different definitions of the
    same window.
    """
    result: dict[str, pd.Series] = {}
    index = history.index

    for column in columns:
        if column not in history.columns:
            for suffix in window_suffixes():
                result[f"{column}_{suffix}"] = pd.Series(math.nan, index=index)
            continue

        series = history[column].astype("float64")

        for window in ROLLING_WINDOWS:
            min_periods = window if require_full_window else 1
            result[f"{column}_last{window}"] = series.rolling(
                window=window, min_periods=min_periods
            ).mean()

        result[f"{column}_{SEASON_SUFFIX}"] = series.expanding(min_periods=1).mean()

    return pd.DataFrame(result, index=index)
