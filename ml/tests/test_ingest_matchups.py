"""Tests for the tracked-matchup row builder."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml.data.ingest_matchups import (
    FIRST_MATCHUP_SEASON,
    build_matchup_rows,
    ingest_matchups,
    parse_matchup_minutes,
    season_type_plan,
)

LEBRON = 2544
KAWHI = 202695


def matchup_record(**overrides: Any) -> dict[str, Any]:
    record = {
        "SEASON_ID": "22023",
        "OFF_PLAYER_ID": LEBRON,
        "OFF_PLAYER_NAME": "LeBron James",
        "DEF_PLAYER_ID": KAWHI,
        "DEF_PLAYER_NAME": "Kawhi Leonard",
        "GP": 3,
        "MATCHUP_MIN": "12:30",
        "PARTIAL_POSS": 24.5,
        "PLAYER_PTS": 14,
        "TEAM_PTS": 31,
        "MATCHUP_AST": 2,
        "MATCHUP_TOV": 1,
        "MATCHUP_BLK": 1,
        "MATCHUP_FGM": 5,
        "MATCHUP_FGA": 11,
        "MATCHUP_FG_PCT": 0.455,
        "MATCHUP_FG3M": 1,
        "MATCHUP_FG3A": 4,
        "MATCHUP_FG3_PCT": 0.25,
        "HELP_BLK": 0,
        "HELP_FGM": 2,
        "HELP_FGA": 3,
        "HELP_FG_PERC": 0.667,
        "MATCHUP_FTM": 3,
        "MATCHUP_FTA": 4,
        "SFL": 2,
    }
    record.update(overrides)
    return record


def test_build_matchup_rows_maps_every_column() -> None:
    rows = build_matchup_rows(
        pd.DataFrame([matchup_record()]), season="2023-24", season_type="regular"
    )

    assert len(rows) == 1
    row = rows[0]
    # Key comes from the request, not the response's own SEASON_ID encoding.
    assert row["season"] == "2023-24"
    assert row["season_type"] == "regular"
    assert row["off_player_id"] == LEBRON
    assert row["def_player_id"] == KAWHI
    assert row["games_played"] == 3
    assert row["matchup_minutes"] == pytest.approx(12.5)
    assert row["partial_possessions"] == pytest.approx(24.5)
    assert row["player_points"] == 14
    assert row["team_points"] == 31
    assert row["field_goals_made"] == 5
    assert row["field_goals_attempted"] == 11
    assert row["field_goal_pct"] == pytest.approx(0.455)
    assert row["shooting_fouls"] == 2


def test_help_columns_stay_separate_from_matchup_columns() -> None:
    """`HELP_` stats are shots contested off the primary matchup -- a different fact
    from what the offensive player did while guarded, so they must not merge."""
    rows = build_matchup_rows(
        pd.DataFrame([matchup_record()]), season="2023-24", season_type="regular"
    )
    row = rows[0]

    assert row["blocks"] == 1 and row["help_blocks"] == 0
    assert row["field_goals_made"] == 5 and row["help_field_goals_made"] == 2
    assert row["field_goals_attempted"] == 11 and row["help_field_goals_attempted"] == 3
    # The source spells this one PERC, not PCT -- the mapping has to know that.
    assert row["help_field_goal_pct"] == pytest.approx(0.667)


def test_rows_without_both_player_ids_are_dropped() -> None:
    frame = pd.DataFrame(
        [
            matchup_record(),
            matchup_record(OFF_PLAYER_ID=None),
            matchup_record(DEF_PLAYER_ID=np.nan),
        ]
    )
    rows = build_matchup_rows(frame, season="2023-24", season_type="regular")

    # Both sides are primary key columns; a row missing either cannot be stored.
    assert len(rows) == 1


def test_missing_stats_stay_none_rather_than_zero() -> None:
    """A stat the source omits is unknown, not zero -- the same rule the box score
    tables follow, so an absent value can never be read as an observed one."""
    rows = build_matchup_rows(
        pd.DataFrame([matchup_record(MATCHUP_FG3_PCT=None, HELP_BLK=np.nan)]),
        season="2023-24",
        season_type="regular",
    )
    row = rows[0]

    assert row["three_point_pct"] is None
    assert row["help_blocks"] is None


def test_empty_frame_builds_no_rows() -> None:
    assert build_matchup_rows(pd.DataFrame(), season="2023-24", season_type="regular") == []


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("12:30", 12.5),
        ("0:36", 0.6),
        ("5", 5.0),
        (7.25, 7.25),
        ("", None),
        (None, None),
        ("garbage", None),
        ("12:xx", None),
    ],
)
def test_parse_matchup_minutes(value: Any, expected: float | None) -> None:
    result = parse_matchup_minutes(value)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


def test_empty_response_is_recorded_as_failed_not_success(monkeypatch) -> None:
    """A unit that produced no rows must not be marked successful.

    Otherwise the resume logic skips it on every later run, and a request the
    endpoint rejects becomes indistinguishable from a season that genuinely has no
    data. This is exactly what the 2026-08-06 playoff pulls hit.
    """
    from ml.data import ingest_matchups as module

    logged: list[tuple[str, str, int | None]] = []

    monkeypatch.setattr(module, "completed_keys", lambda session, source: set())
    monkeypatch.setattr(module, "ingest_season_type", lambda *a, **k: 0)
    monkeypatch.setattr(
        module,
        "log_ingestion",
        lambda session, source, key, status, **kw: logged.append(
            (key, status, kw.get("rows_ingested"))
        ),
    )

    class FakeSession:
        def commit(self) -> None:
            pass

    total = ingest_matchups(
        FakeSession(), ["2023-24"], include_play_in=True  # type: ignore[arg-type]
    )

    assert total == 0
    assert logged == [
        ("2023-24:regular", module.STATUS_FAILED, 0),
        ("2023-24:playin", module.STATUS_FAILED, 0),
    ]


def test_playoffs_are_never_requested() -> None:
    """The endpoint has no playoff matchups: four request variants across two
    seasons returned zero rows on 2026-08-06 while the regular-season controls
    returned full data. Asking anyway would burn calls relearning that."""
    for season in ("2017-18", "2023-24", "2025-26"):
        plan = season_type_plan(season, include_play_in=True)
        assert "Playoffs" not in {api_type for api_type, _ in plan}
        assert "playoff" not in {stored for _, stored in plan}


def test_play_in_only_from_the_season_it_existed() -> None:
    """The play-in tournament began in 2020-21. Requesting it for earlier seasons
    would produce empty pulls that now (correctly) record as failures."""
    assert season_type_plan("2019-20", include_play_in=True) == [
        ("Regular Season", "regular")
    ]
    assert season_type_plan("2020-21", include_play_in=True) == [
        ("Regular Season", "regular"),
        ("PlayIn", "playin"),
    ]
    assert season_type_plan("2023-24", include_play_in=False) == [
        ("Regular Season", "regular")
    ]


def test_seasons_before_coverage_are_refused() -> None:
    """2016-17 returns a 97-row fragment. Ingesting it would put rows in the table
    that read as a thin season rather than as an artefact, so it is refused loudly
    instead of quietly returning nothing."""
    with pytest.raises(ValueError, match=FIRST_MATCHUP_SEASON):
        ingest_matchups(session=None, seasons=["2016-17", "2017-18"])  # type: ignore[arg-type]
