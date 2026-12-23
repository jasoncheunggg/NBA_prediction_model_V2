"""The track record: written before tip-off, never edited, graded from the box score."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from app import record


@pytest.fixture
def game(session):
    """A real finished game with a player who scored."""
    return session.execute(
        text(
            "SELECT s.game_id, s.player_id, s.points, g.game_date FROM player_game_stats s "
            "JOIN games g USING (game_id) WHERE s.points > 10 ORDER BY g.game_date DESC LIMIT 1"
        )
    ).one()


def _check(session, game, line, *, minutes_before=30, p_over=0.6):
    tipoff = datetime.combine(game.game_date, datetime.min.time()) + timedelta(hours=19)
    record.add_check(
        session, checked_at_et=tipoff - timedelta(minutes=minutes_before), game_id=game.game_id,
        game_date=game.game_date, tipoff_et=tipoff, player_id=game.player_id, stat="points",
        line=line, p_over=p_over, median=20.0, expected_minutes=30.0, model_version="test",
    )


def _mine(session):
    frame = record.graded(session)
    return frame[frame["model_version"] == "test"]


def test_grading(session, game) -> None:
    for line in (game.points - 0.5, game.points + 0.5, float(game.points)):
        _check(session, game, line)
    results = dict(zip(_mine(session)["line"], _mine(session)["result"]))
    assert results == {
        game.points - 0.5: "over", game.points + 0.5: "under", float(game.points): "void",
    }


def test_only_the_last_check_counts(session, game) -> None:
    _check(session, game, 9.5, minutes_before=60, p_over=0.4)
    _check(session, game, 9.5, minutes_before=5, p_over=0.7)
    frame = _mine(session)
    assert frame.loc[frame["counts"], "p_over"].tolist() == [0.7]


def test_after_tipoff_is_refused(session, game) -> None:
    with pytest.raises(DBAPIError):
        _check(session, game, 9.5, minutes_before=-1)


@pytest.mark.parametrize("sql", ["UPDATE line_checks SET p_over = 1", "DELETE FROM line_checks"])
def test_the_database_refuses_edits(session, game, sql) -> None:
    _check(session, game, 9.5)
    with pytest.raises(DBAPIError, match="append-only"):
        session.execute(text(sql))


def test_calibration_buckets() -> None:
    frame = pd.DataFrame(
        {"p_over": [0.62, 0.66, 0.1, 0.9], "result": ["over", "under", "under", "pending"],
         "counts": True}
    )
    table = record.calibration(frame).set_index("bucket")
    assert table.loc["60–80%", ["n", "actual"]].tolist() == [2, 0.5]
    assert "80–100%" not in table.index
