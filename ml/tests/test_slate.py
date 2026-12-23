"""What tonight's numbers use when a team has not filed its injury report."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from ml.features.loaders import INJURY_STATUS_ORDER, NO_ENTRY_STATUS
from ml.slate import use_last_report


def test_last_report_fills_in_only_for_teams_that_have_not_filed() -> None:
    pool = pd.DataFrame({
        "game_id": "g", "team_id": [1, 1, 2], "player_id": [10, 11, 20],
        "status": [None, None, "Questionable"], "hours_before_tipoff": [float("nan")] * 2 + [2.0],
        "status_rank": [NO_ENTRY_STATUS] * 2 + [INJURY_STATUS_ORDER["Questionable"]],
    })
    known = pd.DataFrame({
        "team_id": [1], "player_id": [10.0], "last_status": ["Out"], "report_for": [date(2026, 12, 22)],
        "edition": [pd.Timestamp("2026-12-22 17:30")], "tipoff_et": [pd.Timestamp("2026-12-23 20:00")],
    })
    out = use_last_report(pool, known)
    assert out["status"].tolist() == ["Out", None, "Questionable"]
    assert out["status_rank"].tolist() == [INJURY_STATUS_ORDER["Out"], NO_ENTRY_STATUS,
                                           INJURY_STATUS_ORDER["Questionable"]]
    assert out["hours_before_tipoff"].iloc[0] == pytest.approx(26.5)
    assert out["no_report"].tolist() == [True, True, False]
    unchanged = use_last_report(pool, known.iloc[:0])
    pd.testing.assert_frame_equal(unchanged[pool.columns], pool, check_dtype=False)
