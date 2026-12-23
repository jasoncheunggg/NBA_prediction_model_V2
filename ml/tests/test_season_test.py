"""The test of the model must itself be right."""

from __future__ import annotations

from datetime import date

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
            "tipoff_et": pd.Timestamp("2026-12-23 19:00"), "over": 1 + 10 / 11, "under": 1 + 10 / 11}
    return pd.DataFrame([{**base, **c} for c in changes.pop("rows", [{}, {"bookmaker": "b"}])])


def _model_rows() -> pd.DataFrame:
    q = np.array([5.0, 8.0, 14.0, 20.5, 26.0, 32.0, 36.0])
    return pd.DataFrame({"game_id": ["1"], "player_id": [3], "game_date": [pd.Timestamp("2026-12-23")],
                         "points_q": [q]})


def test_margin_is_removed_and_odd_prices_are_left_out() -> None:
    odds = _odds(rows=[
        {}, {"bookmaker": "b"},
        {"bookmaker": "impossible", "over": 9.0},  # adds up to less than 100%
        {"bookmaker": "alone", "line": 22.5},
        {"bookmaker": "whole", "line": 22.0},
    ])
    row = st.market_rows(_model_rows(), odds).iloc[0]
    assert row["market"] == pytest.approx(0.5) and row["books"] == 2 and row["line"] == 20.5
    assert row["over"] == pytest.approx(1 + 10 / 11)
    assert row["model"] == pytest.approx(0.5)


def test_one_bookmaker_is_not_a_market() -> None:
    assert st.market_rows(_model_rows(), _odds(rows=[{}])).empty


def test_reports_after_the_price_are_hidden(session) -> None:
    from ml.features.loaders import load_injury_status

    everything = load_injury_status(session, seasons=["2025-26"])
    game = everything["game_id"].iloc[0]
    hidden = load_injury_status(session, seasons=["2025-26"], cutoffs={game: pd.Timestamp("2000-01-01")})
    assert game not in set(hidden["game_id"])
    assert len(hidden) == (everything["game_id"] != game).sum()  # other games are untouched


def test_a_priced_game_is_not_asked_about_again(session) -> None:
    from ml.data.utils.db import log_ingestion

    session.execute(text("DELETE FROM ingestion_log WHERE source = 'odds'"))  # rolled back
    games = ingest_odds.due_games(session)
    assert games
    for i, game in enumerate(games):  # one that had no prices is not retried straight away
        log_ingestion(session, "odds", game["game_id"], "success" if i else "failed")
    assert ingest_odds.due_games(session) == []


def test_consecutive_days_share_a_request() -> None:
    d = [date(2026, 12, n) for n in (20, 21, 21, 23)]
    assert ingest_odds.date_ranges(d) == [(d[0], d[1]), (d[3], d[3])]


def test_bets_need_value_after_the_stress() -> None:
    outcomes = pd.DataFrame({"game_id": ["1"], "player_id": [3], "points": [30.0]})
    fair = st.evaluate_market(st.market_rows(_model_rows(), _odds()), outcomes)
    assert fair["bets"] == 0 and not fair["enough"]
    long = st.evaluate_market(st.market_rows(_model_rows(), _odds(rows=[
        {"over": 2.2, "under": 1.7}, {"bookmaker": "b", "over": 2.3, "under": 1.7}])), outcomes)
    assert long["bets"] == 1 and long["profit"] == pytest.approx(1.25)  # the average price


EVENT = {
    "status": {"startsAt": "2026-12-23T00:30:00.000Z"},  # 22 December in New York
    "teams": {"home": {"names": {"long": "Boston Celtics"}}, "away": {"names": {"long": "LA Clippers"}}},
    "players": {"JT_NBA": {"name": "Jayson Tatum"}},
    "odds": {
        f"{stat}-{who}-{period}-ou-{side}": {
            "statID": stat, "statEntityID": who, "periodID": period, "betTypeID": "ou", "sideID": side,
            "byBookmaker": {
                # odds/overUnder are the last price during the game: they know the result
                "draftkings": {"odds": "+900", "overUnder": "31.5", "closeOdds": "-110", "closeOverUnder": "26.5"},
                "live only": {"odds": "-110", "overUnder": "26.5"},
                "moved": {"closeOdds": "-110", "closeOverUnder": "26.5" if side == "over" else "27.5"},
            },
        }
        for stat in ("points", "steals") for who in ("JT_NBA", "home") for period in ("game", "1q")
        for side in ("over", "under")
    },
}


def test_only_two_sided_closing_prices_are_read() -> None:
    rows = ingest_odds.parse_event(EVENT)
    assert len(rows) == 1
    assert rows[0]["bookmaker"] == "draftkings" and rows[0]["line"] == 26.5 and rows[0]["over"] == pytest.approx(1 + 100 / 110)


def test_games_are_matched_by_date_and_both_full_names() -> None:
    game = {"game_date": date(2026, 12, 22), "home": "Boston Celtics", "away": "Los Angeles Clippers"}
    assert ingest_odds.match_game(EVENT, [game]) is game
    assert ingest_odds.match_game(EVENT, [{**game, "away": "Los Angeles Lakers"}]) is None
    assert ingest_odds.match_game(EVENT, [{**game, "game_date": date(2026, 12, 23)}]) is None


def test_edited_odds_are_refused(session) -> None:
    with pytest.raises(DBAPIError):
        session.execute(text("UPDATE prop_odds SET line = 1"))


def test_grid_has_the_median_where_expected() -> None:
    assert QUANTILE_GRID[3] == 0.5
