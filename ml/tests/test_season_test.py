"""The test of the model must itself be right."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from ml.data import ingest_odds
from ml.evaluation import season_test as st
from ml.models.quantiles import QUANTILE_GRID


def test_benchmark_uses_only_earlier_games() -> None:
    days = pd.date_range("2026-11-01", periods=30)
    history = pd.DataFrame({"player_id": 1, "game_date": days, "points": np.arange(30.0)})
    rows = pd.DataFrame({"player_id": [1, 1, 2], "game_date": [days[25], days[3], days[25]]})
    out = st.benchmark_quantiles(history, rows, "points")
    assert out[0, 3] == np.median(np.arange(5, 25))  # the 20 before day 25, not day 25
    assert np.isnan(out[1]).all() and np.isnan(out[2]).all()


def _scored(n_games=60, shift=0.0, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = pd.DataFrame({"game_id": np.repeat([f"{i}" for i in range(n_games)], 10),
                         "team_id": np.tile([1] * 5 + [2] * 5, n_games),
                         "player_id": np.tile(np.arange(10), n_games), "scoring": 15.0})
    rows["game_date"] = pd.Timestamp("2026-12-23") + pd.to_timedelta(rows["game_id"].astype(int) // 6, "D")
    for s in st.STATLINE_TARGETS:
        true = rng.uniform(0.3, 0.7, len(rows))
        rows[f"{s}_p"], rows[f"{s}_hit"] = true + shift, (rng.random(len(rows)) < true).astype(float)
        rows[f"{s}_loss"], rows[f"{s}_bench"] = 1 + rng.normal(0, 0.1, len(rows)), 1.2
    return rows


def test_a_right_model_passes_and_a_biased_one_fails() -> None:
    right = st.evaluate(_scored())["stats"]
    assert sum(r["passed"] for r in right.values()) >= 3
    wrong = st.evaluate(_scored(shift=0.12))["stats"]
    assert not any(r["passed"] or r["gap_normal"] for r in wrong.values())


def _odds(**changes) -> pd.DataFrame:
    base = {"game_id": "1", "player_id": 3, "stat": "points", "bookmaker": "a", "line": 20.5,
            "fetched_at_et": pd.Timestamp("2026-12-23 17:00"), "over": 1 + 10 / 11, "under": 1 + 10 / 11}
    return pd.DataFrame([{**base, **c} for c in changes.pop("rows", [{}])])


def _model_rows() -> pd.DataFrame:
    q = np.array([5.0, 8.0, 14.0, 20.5, 26.0, 32.0, 36.0])
    return pd.DataFrame({"game_id": ["1"], "player_id": [3], "game_date": [pd.Timestamp("2026-12-23")],
                         "points_q": [q]})


def test_margin_is_removed_and_only_the_last_look_counts() -> None:
    late = pd.Timestamp("2026-12-23 18:30")
    odds = _odds(rows=[
        {"over": 5.0, "under": 1.1},
        {"bookmaker": "gone", "over": 9.0},  # not offered at the last look: not a real price
        {"fetched_at_et": late},
        {"bookmaker": "moved", "line": 22.0, "fetched_at_et": late},
    ])
    row = st.market_rows(_model_rows(), odds).iloc[0]
    assert row["market"] == pytest.approx(0.5) and row["books"] == 1
    assert row["over"] == pytest.approx(1 + 10 / 11)
    assert row["model"] == pytest.approx(0.5)


def test_reports_after_the_price_are_hidden(session) -> None:
    from ml.features.loaders import load_injury_status

    everything = load_injury_status(session, seasons=["2025-26"])
    game = everything["game_id"].iloc[0]
    hidden = load_injury_status(session, seasons=["2025-26"], cutoffs={game: pd.Timestamp("2000-01-01")})
    assert game not in set(hidden["game_id"])
    assert len(hidden) == (everything["game_id"] != game).sum()  # other games are untouched


def test_a_game_is_looked_at_once_per_window(session) -> None:
    from ml.data.utils.db import log_ingestion

    first = ingest_odds.due_games(session)
    for game in first:
        log_ingestion(session, "odds", game["key"], "success")
    assert ingest_odds.due_games(session) == []


def test_bets_need_value_after_the_stress() -> None:
    outcomes = pd.DataFrame({"game_id": ["1"], "player_id": [3], "points": [30.0]})
    fair = st.evaluate_market(st.market_rows(_model_rows(), _odds()), outcomes)
    assert fair["bets"] == 0 and not fair["enough"]
    long = st.evaluate_market(st.market_rows(_model_rows(), _odds(rows=[{"over": 2.5}])), outcomes)
    assert long["bets"] == 1 and long["profit"] == pytest.approx(1.5)


EVENT = {
    "teams": {"home": {"names": {"long": "Boston Celtics"}}, "away": {"names": {"long": "LA Clippers"}}},
    "players": {"JT_NBA": {"name": "Jayson Tatum"}},
    "odds": {
        f"{stat}-{who}-{period}-ou-{side}": {
            "statID": stat, "statEntityID": who, "periodID": period, "betTypeID": "ou", "sideID": side,
            "byBookmaker": {
                "draftkings": {"odds": "-110", "overUnder": "26.5", "available": True},
                "closed": {"odds": "-110", "overUnder": "26.5", "available": False},
                "moved": {"odds": "-110", "overUnder": "26.5" if side == "over" else "27.5", "available": True},
            },
        }
        for stat in ("points", "steals") for who in ("JT_NBA", "home") for period in ("game", "1q")
        for side in ("over", "under")
    },
}


def test_only_open_two_sided_full_game_player_props_are_read() -> None:
    rows = ingest_odds.parse_event(EVENT)
    assert len(rows) == 1
    assert rows[0]["bookmaker"] == "draftkings" and rows[0]["over"] == pytest.approx(1 + 100 / 110)


def test_games_are_matched_by_both_full_names() -> None:
    games = [{"home": "Boston Celtics", "away": "Los Angeles Clippers"}]
    assert ingest_odds.match_game(EVENT, games) is games[0]
    assert ingest_odds.match_game(EVENT, [{"home": "Boston Celtics", "away": "Los Angeles Lakers"}]) is None


@pytest.mark.parametrize("sql", [
    "INSERT INTO prop_odds VALUES ('x', {p}, 'points', 'b', 20.5, '2026-01-01 20:00', '2026-01-01 19:00', 1.9, 1.9)",
    "UPDATE prop_odds SET line = 1",
])
def test_odds_after_tipoff_and_edits_are_refused(session, sql) -> None:
    player = session.scalar(text("SELECT min(player_id) FROM players"))
    with pytest.raises(DBAPIError):
        session.execute(text(sql.format(p=player)))


def test_grid_has_the_median_where_expected() -> None:
    assert QUANTILE_GRID[3] == 0.5
