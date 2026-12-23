"""What the background updater decides to do. Most runs must cost no nba_api calls."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from ml import auto

NOW = datetime(2026, 12, 23, 22, 0)


def _state(**changes) -> auto.State:
    base = dict(now=NOW, last_full=NOW - timedelta(hours=3), last_attempt=NOW - timedelta(hours=3), last_report=NOW - timedelta(minutes=5),
                awaited=0, no_box_score=0, no_starters=0, games_ahead=True)
    return auto.State(**{**base, **changes})


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, set()),
        ({"last_full": None}, {"full"}),
        ({"last_full": NOW - timedelta(hours=13)}, {"full"}),
        # A full run failed ten minutes ago: do not hammer the API with another.
        ({"last_full": NOW - timedelta(hours=13), "last_attempt": NOW - timedelta(minutes=10)}, set()),
        ({"no_box_score": 1, "last_attempt": NOW - timedelta(minutes=10)}, set()),
        ({"awaited": 2}, {"check_games"}),
        ({"no_box_score": 1}, {"full"}),  # a killed run left a game half-stored
        ({"no_starters": 1}, {"starters"}),  # published late; not worth a full run
        ({"last_report": NOW - timedelta(hours=1)}, {"injuries"}),
        ({"last_report": NOW - timedelta(hours=1), "games_ahead": False}, set()),
        ({"awaited": 1, "last_report": None}, {"check_games", "injuries"}),
    ],
)
def test_decide(changes, expected) -> None:
    assert auto.decide(_state(**changes)) == expected


def test_state_query_runs(session) -> None:
    state = auto.read_state(session)
    assert state.awaited >= 0 and isinstance(state.games_ahead, bool)


def test_steps_aside_when_another_update_runs(postgres, monkeypatch) -> None:
    from ml.data.utils.db import update_lock

    monkeypatch.setattr(auto, "read_state", lambda s: pytest.fail("should not get this far"))
    with update_lock(), update_lock(wait=False) as second:
        assert second is False
        assert auto.main() == 0
