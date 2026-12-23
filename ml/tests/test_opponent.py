"""Opponent features on small hand-checked frames. The common thread: nothing from the
game itself, or from later, may reach the row."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.features import opponent
from ml.features.opponent import (
    DEFENCE_COLUMNS,
    GROUPS,
    STATS,
    add_team_defence,
    add_tracked_defenders,
    add_versus_opponent,
)
from ml.features.windows import rolling_means
from ml.models.player_statlines import STATLINE_TARGETS, feature_columns


def _defence_log(n: int = 25) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({c: rng.normal(100, 10, n) for c in DEFENCE_COLUMNS})
    return frame.assign(
        team_id=1, season="2025-26", game_date=pd.date_range("2025-11-01", periods=n, freq="2D")
    )


def test_team_defence_equals_the_per_game_path() -> None:
    log = _defence_log()
    rows = pd.DataFrame(
        {"game_date": log["game_date"].iloc[[0, 7, 24]], "opponent_id": 1, "season": "2025-26"}
    )
    bulk = add_team_defence(rows, log)
    for i, day in enumerate(rows["game_date"]):
        single = rolling_means(log[log["game_date"] < day], DEFENCE_COLUMNS)
        for name, value in single.items():
            assert bulk.loc[i, f"opp_def_{name}"] == pytest.approx(value, nan_ok=True)


def test_versus_opponent_ignores_the_game_itself_and_later_ones() -> None:
    n = 12
    log = pd.DataFrame(
        {
            "player_id": 7, "game_id": [f"{i:02d}" for i in range(n)],
            "game_date": pd.date_range("2025-11-01", periods=n), "season": "2025-26",
            "opponent_id": [2] * 6 + [3, 2, 2, 2, 3, 3], **{s: 10.0 for s in STATS},
        }
    )
    log.loc[6, "points"] = 18.0  # the first meeting with team 3: 8 above his form
    log.loc[[10, 11], "points"] = 99.0  # the predicted game and a later one
    row = pd.DataFrame(
        {"player_id": [7], "opponent_id": [3], "game_date": [log["game_date"][10]]}
    )
    out = add_versus_opponent(row, log).iloc[0]
    assert out["vs_opp_meetings"] == 1
    assert out["vs_opp_points_diff"] == pytest.approx(8.0)


def test_no_meetings_is_nan() -> None:
    log = pd.DataFrame(
        {"player_id": [7], "game_id": ["1"], "game_date": pd.to_datetime(["2025-11-01"]),
         "season": ["2025-26"], "opponent_id": [2], **{s: [10.0] for s in STATS}}
    )
    row = pd.DataFrame(
        {"player_id": [7], "opponent_id": [9], "game_date": pd.to_datetime(["2025-12-01"])}
    )
    assert add_versus_opponent(row, log).iloc[0][["vs_opp_meetings", "vs_opp_points_diff"]].isna().all()


def _tracked(season: str, points: float) -> pd.DataFrame:
    return pd.DataFrame(
        {"season": season, "player_id": [7, 7], "defender_id": [50, 51], "poss": [100.0, 100.0],
         "points": [points, 20.0], "assists": [0.0, 0.0], "three_pointers_made": [0.0, 0.0]}
    )


def test_tracked_matchups_read_only_the_previous_season() -> None:
    pool = pd.DataFrame(
        {"game_id": ["g"], "team_id": [2], "season": ["2025-26"], "player_id": [50],
         "expected_minutes": [48.0]}
    )
    rows = pd.DataFrame(
        {"game_id": ["g"], "opponent_id": [2], "player_id": [7], "season": ["2025-26"]}
    )
    last, current = _tracked("2024-25", 40.0), _tracked("2025-26", 9999.0)
    out = add_tracked_defenders(rows, pool, pd.concat([last, current])).iloc[0]
    # 40 on this defender against 30 per 100 overall.
    assert out["prior_matchup_points_edge"] == pytest.approx(10.0)
    assert out["prior_matchup_poss"] == pytest.approx(100.0)
    none = add_tracked_defenders(rows, pool, current).iloc[0]
    assert np.isnan(none["prior_matchup_points_edge"])


def test_feature_lists_hold_no_outcome() -> None:
    columns = feature_columns(tuple(GROUPS))
    assert len(columns) == len(set(columns))
    assert not {*STATLINE_TARGETS, "minutes", "played"} & set(columns)
    assert opponent.MEETINGS > 0
