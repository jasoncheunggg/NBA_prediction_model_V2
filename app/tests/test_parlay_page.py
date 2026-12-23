"""Building, saving and grading a parlay through the routes."""

from __future__ import annotations

from datetime import timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from app import main, record
from app.tests.test_pages import slate  # noqa: F401  (a one-player slate fixture)
from ml.data.utils.seasons import nba_now


@pytest.fixture
def client(slate, monkeypatch):  # noqa: F811
    monkeypatch.setattr(main, "next_game_day", lambda s: slate.iloc[0]["game_date"])
    return TestClient(main.app)


def _add(client, slate, stat, line=20.5, side="over", **extra):  # noqa: F811
    r = slate.iloc[0]
    return client.post("/parlay/add", data={
        "day": str(r["game_date"]), "stat": stat, "line": line, "side": side,
        "player": f"{r['full_name']} ({r['team']})", **extra})


def _saved(session):
    return session.scalar(text("SELECT count(*) FROM parlay_checks WHERE model_version = 'test'"))


def test_build_price_and_save(session, client, slate) -> None:  # noqa: F811
    assert "Add at least one more leg" in _add(client, slate, "points").text
    page = _add(client, slate, "three_pointers_made")
    assert "All 2 legs hit" in page.text and "Legs in the same game are linked" in page.text
    assert "Value at +450" in client.get("/parlay", params={"odds": "+450"}).text
    assert "Saved to your record" in client.post("/parlay/save", data={"odds": "+450"}).text
    assert _saved(session) == 1
    saved = session.execute(text("SELECT p_all, p_independent, decimal_odds FROM parlay_checks "
                                 "WHERE model_version = 'test'")).one()
    assert saved.p_all > saved.p_independent > 0.2 and saved.decimal_odds == 5.5
    assert "Parlays saved" in client.get("/record").text
    with pytest.raises(DBAPIError, match="append-only"):
        session.execute(text("DELETE FROM parlay_checks"))


def test_same_stat_replaces_the_old_leg_and_legs_can_go(client, slate) -> None:  # noqa: F811
    _add(client, slate, "points", 20.5)
    assert "over 24.5 points" in _add(client, slate, "points", 24.5).text
    page = client.get("/parlay").text
    assert "over 20.5" not in page
    assert "No legs yet" in client.post("/parlay/remove", data={"index": 0}).text


def test_unknown_names_are_not_guessed(client, slate) -> None:  # noqa: F811
    name = slate.iloc[0]["full_name"][:-1]
    assert "Pick a player from the list" in _add(client, slate, "points", player=name).text


def test_not_saved_after_tipoff(session, client, slate) -> None:  # noqa: F811
    _add(client, slate, "points"), _add(client, slate, "assists")
    slate.loc[0, "tipoff_et"] = pd.Timestamp(nba_now() - timedelta(minutes=1))
    assert "already tipped off" in client.post("/parlay/save", data={}).text
    assert _saved(session) == 0


def test_typed_odds_and_a_changed_chance(session, client, slate) -> None:  # noqa: F811
    _add(client, slate, "points")
    page = _add(client, slate, "assists").text
    # One form holds the odds and both buttons, so odds typed but not compared are kept.
    assert 'form="odds" formmethod="post" formaction="/parlay/save"' in page
    moved = client.post("/parlay/save", data={"odds": "+300", "seen": 0.5}).text
    assert "new data moved the chance" in moved and _saved(session) == 0


def test_a_started_game_is_flagged_and_not_priced(client, slate) -> None:  # noqa: F811
    _add(client, slate, "points"), _add(client, slate, "assists")
    slate.loc[0, "tipoff_et"] = pd.Timestamp(nba_now() - timedelta(minutes=1))
    page = client.get("/parlay").text
    assert "already tipped off" in page and "Save to my record" not in page


def test_a_broken_cookie_is_ignored(client) -> None:
    for bad in ("not json", '[["2026-12-23","1",Infinity,"points",1,1]]', "[1]", "{}"):
        client.cookies.set("slip", bad)
        assert client.get("/parlay").status_code == 200


def test_grading_rules() -> None:
    leg = {"game_id": "g", "player_id": 1, "stat": "points", "line": 20.5, "over": True}
    actual = {("g", 1, "points"): 25}
    assert record.leg_result(leg, {"g"}, actual) == "won"
    assert record.leg_result({**leg, "over": False}, {"g"}, actual) == "lost"
    assert record.leg_result({**leg, "line": 25.0}, {"g"}, actual) == "void"
    assert record.leg_result({**leg, "player_id": 2}, {"g"}, actual) == "void"  # did not play
    assert record.leg_result(leg, set(), {}) == "pending"
    assert record.parlay_result(["won", "won"]) == "won"
    assert record.parlay_result(["won", "lost", "pending"]) == "lost"
    assert record.parlay_result(["won", "pending"]) == "pending"
    assert record.parlay_result(["won", "void"]) == "won, reduced"
    assert record.parlay_result(["void", "void"]) == "void"


def test_whole_lines_and_contradictions_are_explained(client, slate) -> None:  # noqa: F811
    assert "must end in .5" in _add(client, slate, "points", 20.0).text
    _add(client, slate, "points", 10.5, "under")
    assert "both legs cannot hit" in _add(client, slate, "three_pointers_made", 3.5).text
