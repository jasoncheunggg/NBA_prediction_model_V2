"""The daily-use fixes on top of the salvaged one-off backfill scripts."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import pytest

from ml.data import ingest_games, ingest_injuries, ingest_schedule
from ml.data.utils import db, nba_api_client, seasons


def test_current_season_is_never_marked_done(monkeypatch) -> None:
    monkeypatch.setattr(seasons, "nba_today", lambda: date(2026, 12, 23))
    assert db.pulled_status("2026-27") == db.STATUS_PARTIAL
    assert db.pulled_status("2025-26") == db.STATUS_SUCCESS


def _log(wl, pts, day="2026-12-22"):
    return pd.DataFrame({"GAME_ID": ["1", "1"], "GAME_DATE": [day] * 2, "WL": wl, "PTS": pts})


def test_game_in_progress_is_dropped(monkeypatch) -> None:
    monkeypatch.setattr(ingest_games, "nba_today", lambda: date(2026, 12, 23))
    assert ingest_games.drop_unfinished(_log([None, None], [95, 81])).empty
    assert ingest_games.drop_unfinished(_log([None, None], [0, 0])).empty  # tip-off
    assert len(ingest_games.drop_unfinished(_log(["W", "L"], [100, 99]))) == 2


def test_old_cancelled_game_is_kept(monkeypatch) -> None:
    monkeypatch.setattr(ingest_games, "nba_today", lambda: date(2026, 12, 23))
    assert len(ingest_games.drop_unfinished(_log([None, None], [0, 0], "2013-04-16"))) == 2


def test_vpn_failure_is_one_call_and_a_readable_message(monkeypatch) -> None:
    import requests
    from nba_api.stats.endpoints import leaguestandings

    calls = []

    def boom(**kwargs):
        calls.append(kwargs)
        raise requests.ReadTimeout("hung")

    monkeypatch.setattr(leaguestandings, "LeagueStandings", boom)
    with pytest.raises(SystemExit, match="is the VPN on"):
        nba_api_client.check_connectivity()
    assert len(calls) == 1


@pytest.mark.parametrize(("day", "status"), [(22, "absent"), (23, "failed")])
def test_missing_report_is_only_permanent_for_past_dates(monkeypatch, day, status) -> None:
    logged = []

    class FakeSession:
        def commit(self): ...

    monkeypatch.setattr(ingest_injuries, "nba_today", lambda: date(2026, 12, 23))
    monkeypatch.setattr(ingest_injuries, "nba_now", lambda: datetime(2026, 12, 23, 18))
    monkeypatch.setattr(ingest_injuries, "settled_keys", lambda s: set())
    monkeypatch.setattr(ingest_injuries, "_load_lookups", lambda s: ({}, []))
    monkeypatch.setattr(ingest_injuries, "_roster_pool", lambda s: {})
    monkeypatch.setattr(ingest_injuries, "log_ingestion", lambda s, src, key, st, **k: logged.append(st))

    def missing(ts):
        raise RuntimeError("403 Forbidden")

    monkeypatch.setattr(ingest_injuries, "fetch_report", missing)
    ingest_injuries.ingest_injuries(FakeSession(), [date(2026, 12, day)], hours=[17])
    assert logged == [status]


def test_schedule_keeps_only_countable_decided_games() -> None:
    base = {
        "gameDateEst": "2026-12-23T00:00:00Z", "gameDateTimeEst": "2026-12-23T19:30:00Z",
        "gameStatus": 1, "gameStatusText": "7:30 pm ET", "isNeutral": False,
        "homeTeam_teamId": 1, "awayTeam_teamId": 2, "postponedStatus": "N",
    }
    frame = pd.DataFrame(
        [
            {**base, "gameId": "0022600426"},
            {**base, "gameId": "0012600001"},  # pre-season
            {**base, "gameId": "0022600999", "homeTeam_teamId": 0},  # undecided
            {**base, "gameId": "0022600998", "postponedStatus": "Y"},
        ]
    )
    rows = ingest_schedule.build_schedule_rows(frame, "2026-27")
    assert [r["game_id"] for r in rows] == ["0022600426"]
    assert rows[0]["tipoff_et"] == datetime(2026, 12, 23, 19, 30)  # New York time, not UTC


def test_starters_without_box_score_rows_are_retried(monkeypatch) -> None:
    from ml.data import ingest_starters as module

    logged = []

    class FakeSession:
        def commit(self): ...

    monkeypatch.setattr(module, "completed_keys", lambda *a: set())
    monkeypatch.setattr(module, "games_to_pull", lambda *a: ["g"])
    monkeypatch.setattr(module, "fetch_starters", lambda g: ({i: True for i in range(10)}, ""))
    monkeypatch.setattr(module, "apply_starters", lambda *a: 0)
    monkeypatch.setattr(module, "log_ingestion", lambda s, src, key, st, **k: logged.append(st))
    module.ingest_starters(FakeSession(), ["2026-27"])
    assert logged == ["failed"]


def test_an_empty_box_score_response_does_not_abort_the_batch() -> None:
    class Broken:
        def __init__(self, **kwargs):
            raise AttributeError("'NoneType' object has no attribute 'keys'")

    with pytest.raises(nba_api_client.NBAApiError):
        nba_api_client.call_endpoint(Broken, delay_seconds=0, max_attempts=1)


@pytest.mark.parametrize("network", [True, False])
def test_unpublished_box_scores_are_not_mistaken_for_the_vpn(monkeypatch, network) -> None:
    import requests

    from ml.data import ingest_starters as module

    class FakeSession:
        def commit(self): ...

    def fail(game_id):
        cause = requests.ReadTimeout() if network else AttributeError("null box score")
        raise nba_api_client.NBAApiError("failed") from cause

    asked = []
    monkeypatch.setattr(module, "completed_keys", lambda *a: set())
    monkeypatch.setattr(module, "games_to_pull", lambda *a: list("abcde"))
    monkeypatch.setattr(module, "fetch_starters", lambda g: asked.append(g) or fail(g))
    monkeypatch.setattr(module, "log_ingestion", lambda *a, **k: None)
    if network:
        with pytest.raises(SystemExit, match="is the VPN on"):
            module.ingest_starters(FakeSession(), ["2026-27"])
        assert len(asked) == module.MAX_FAILURES_IN_A_ROW
    else:
        module.ingest_starters(FakeSession(), ["2026-27"])
        assert len(asked) == 5
