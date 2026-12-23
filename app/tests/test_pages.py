"""The routes, on a made-up one-player slate and a rolled-back transaction."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app import main
from app.core.db import get_db
from ml.data.utils.seasons import nba_now


@pytest.fixture
def slate(session, monkeypatch):
    game = session.execute(
        text(
            "SELECT g.game_id, g.game_date, g.season, s.player_id, p.full_name, s.team_id, "
            "CASE WHEN g.home_team_id = s.team_id THEN g.away_team_id ELSE g.home_team_id END "
            "AS opponent_id FROM player_game_stats s JOIN games g USING (game_id) "
            "JOIN players p USING (player_id) WHERE s.points > 10 "
            "ORDER BY g.game_date DESC LIMIT 1"
        )
    ).mappings().one()
    grid = np.array([5.0, 8.0, 14.0, 20.0, 26.0, 32.0, 36.0])
    row = {
        **game, "tipoff_et": pd.Timestamp(nba_now() + timedelta(hours=2)).floor("s"),
        "position": "G", "status": None, "no_report": False, "last_status": None,
        "last_status_date": None, "team": "AAA", "opponent": "BBB", "home": "AAA",
        "away": "BBB", "p_play": 0.9, "minutes_if_playing": 30.0, "expected_minutes": 27.0,
        **{f"{s}_q": grid for s in main.record.STATS},
    }
    frame = pd.DataFrame([row])
    monkeypatch.setattr(main, "get_slate", lambda *a: frame)
    monkeypatch.setattr(
        main, "bundle", lambda: SimpleNamespace(version="test", train_through="2025-26", groups={})
    )
    main.app.dependency_overrides[get_db] = lambda: session
    yield frame
    main.app.dependency_overrides.clear()


def _post(client, slate, **changes):
    r = slate.iloc[0]
    form = {"day": str(r["game_date"]), "game_id": r["game_id"], "player_id": int(r["player_id"]),
            "stat": "points", "line": 20.0, **changes}
    return client.post("/check", data=form)


def _saved(session):
    return session.scalar(text("SELECT count(*) FROM line_checks WHERE model_version = 'test'"))


def test_check_saves_once_and_shows_the_odds(session, slate) -> None:
    client = TestClient(main.app)
    page = _post(client, slate)
    assert page.status_code == 200
    assert "Saved to your record" in page.text
    assert "Exactly 20.0 (void)" in page.text  # a whole-number line can land exactly
    client.get(str(page.url))  # a refresh must not save again
    assert _saved(session) == 1
    assert slate.iloc[0]["full_name"] in client.get("/record").text


def test_a_team_without_a_report_is_not_called_healthy(session, slate) -> None:
    client, r = TestClient(main.app), slate.iloc[0]
    url = f"/player/{r['game_date']}/{r['game_id']}/{r['player_id']}"
    assert "Not on the injury report" in client.get(url).text
    slate["no_report"], slate["last_status"] = True, "Out"
    slate["last_status_date"] = r["game_date"]
    for text_ in (client.get(url).text, client.get(f"/?day={r['game_date']}").text):
        assert "has not filed an injury report" in text_ and "Not on the injury report" not in text_


def test_after_tipoff_nothing_is_saved(session, slate) -> None:
    slate.loc[0, "tipoff_et"] = pd.Timestamp(nba_now() - timedelta(minutes=1))
    assert "already tipped off" in _post(TestClient(main.app), slate).text
    assert _saved(session) == 0


def test_bad_input_is_refused(session, slate) -> None:
    client = TestClient(main.app)
    assert _post(client, slate, stat="minutes").status_code == 422
    assert _post(client, slate, player_id=1).status_code == 404
    assert client.get("/").status_code == 200


