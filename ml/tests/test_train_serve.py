"""Tonight's rows must be built exactly like the training rows.

Replays a date that has been played: its slate rows, built the way the app builds them,
must equal the rows the training path produces for the same players.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from ml.features.opponent import GROUPS
from ml.models.availability import FEATURE_COLUMNS, build_pool
from ml.models.player_statlines import add_statline_features, feature_columns


def test_slate_rows_equal_training_rows(session) -> None:
    day = session.scalar(
        text(
            "SELECT max(g.game_date) FROM games g JOIN scheduled_games s USING (game_id) "
            "WHERE EXISTS (SELECT 1 FROM injury_report_entries e WHERE e.game_id = g.game_id)"
        )
    )
    if day is None:
        pytest.skip("no played game in the cached schedule")
    season = session.scalar(
        text("SELECT season FROM scheduled_games WHERE game_date = :d LIMIT 1"), {"d": day}
    )
    trained = build_pool(session, seasons=[season])
    trained = trained[pd.to_datetime(trained["game_date"]).dt.date == day]
    served = build_pool(session, slate_date=day)
    served = served[served["game_id"].isin(trained["game_id"])]
    assert len(served) > 0

    frames = []
    for pool in (trained, served):
        # Any fixed stand-in works: this tests the inputs, not the minutes model.
        pool = pool.assign(expected_minutes=pool["minutes_last5"].fillna(0.0))
        rows = add_statline_features(session, pool, pool)
        frames.append(rows.sort_values(["game_id", "team_id", "player_id"]).reset_index(drop=True))
    columns = sorted({*feature_columns(tuple(GROUPS)), *FEATURE_COLUMNS})
    assert frames[0]["player_id"].tolist() == frames[1]["player_id"].tolist()
    np.testing.assert_allclose(
        frames[0][columns].astype("float64"), frames[1][columns].astype("float64"), equal_nan=True
    )
