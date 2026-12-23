"""Declared neutral-site rules, and the backfill that applies them.

The bubble rule is a date range, so the tests that matter are its edges: the last
pre-shutdown game must not be swept in, and the first restart game must be.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from app.models import Game, Team
from ml.data.backfill_neutral_sites import apply_rules
from ml.data.ingest_games import build_game_rows
from ml.data.neutral_sites import (
    BUBBLE_FIRST_DATE,
    BUBBLE_SEASON,
    is_declared_neutral,
)
from ml.data.utils.db import upsert
import pandas as pd

HOME_TEAM = 1610612747
AWAY_TEAM = 1610612738


class TestDeclaredRules:
    @pytest.mark.parametrize(
        ("season", "game_date", "expected"),
        [
            # The bubble opened on 30 July 2020; everything from then on was Orlando.
            (BUBBLE_SEASON, date(2020, 7, 30), True),
            (BUBBLE_SEASON, date(2020, 8, 14), True),
            (BUBBLE_SEASON, date(2020, 10, 11), True),  # game 6 of the Finals
            # The last game before the March shutdown belongs to the same season but
            # was played in a real arena in front of a real crowd.
            (BUBBLE_SEASON, date(2020, 3, 11), False),
            (BUBBLE_SEASON, date(2019, 10, 22), False),
            # 2020-21 was played in home arenas without crowds. Not neutral -- travel
            # and familiarity were intact, and conflating the two would make the
            # column mean two different things.
            ("2020-21", date(2021, 1, 5), False),
            ("2021-22", date(2022, 1, 5), False),
        ],
    )
    def test_bubble_window(self, season: str, game_date: date, expected: bool) -> None:
        assert is_declared_neutral("0021900001", season, game_date) is expected

    def test_the_day_before_the_restart_is_excluded(self) -> None:
        """Pins the boundary itself, so moving the constant breaks a test."""
        day_before = date(
            BUBBLE_FIRST_DATE.year, BUBBLE_FIRST_DATE.month, BUBBLE_FIRST_DATE.day - 1
        )

        assert is_declared_neutral("0021900001", BUBBLE_SEASON, day_before) is False
        assert (
            is_declared_neutral("0021900001", BUBBLE_SEASON, BUBBLE_FIRST_DATE) is True
        )


class TestIngestionHonoursDeclaredRules:
    """Re-running ingestion must not undo a declared flag.

    `upsert` writes non-key columns straight through, so an ingest that computed
    `neutral_site=False` would overwrite a backfilled True. Consulting the rules during
    row-building is what stops that, and is why this is tested at `build_game_rows`
    rather than only in the backfill.
    """

    def _game_log(self, game_date: str) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "GAME_ID": "0021900900",
                    "TEAM_ID": HOME_TEAM,
                    "MATCHUP": "LAL vs. BOS",
                    "GAME_DATE": game_date,
                    "PTS": 110,
                },
                {
                    "GAME_ID": "0021900900",
                    "TEAM_ID": AWAY_TEAM,
                    "MATCHUP": "BOS @ LAL",
                    "GAME_DATE": game_date,
                    "PTS": 104,
                },
            ]
        )

    def test_bubble_game_is_flagged_despite_a_normal_matchup_string(self) -> None:
        """The feed gives bubble games an ordinary "vs."/"@" pair, so detection alone
        sees nothing unusual. The declared rule is the only thing that catches them."""
        rows, skipped = build_game_rows(
            self._game_log("2020-08-05"), BUBBLE_SEASON, "regular"
        )

        assert skipped == []
        assert rows[0]["neutral_site"] is True

    def test_pre_shutdown_game_in_the_same_season_is_not_flagged(self) -> None:
        rows, _ = build_game_rows(
            self._game_log("2020-01-05"), BUBBLE_SEASON, "regular"
        )

        assert rows[0]["neutral_site"] is False


@pytest.mark.usefixtures("postgres")
class TestBackfill:
    BUBBLE_GAME = "0021900801"
    EARLY_GAME = "0021900802"

    @pytest.fixture
    def seeded(self, session: Any) -> None:
        upsert(
            session,
            Team,
            [
                {
                    "team_id": team_id,
                    "full_name": f"Team {team_id}",
                    "abbreviation": abbrev,
                    "conference": "West",
                    "division": "Pacific",
                }
                for team_id, abbrev in ((HOME_TEAM, "LAL"), (AWAY_TEAM, "BOS"))
            ],
        )
        upsert(
            session,
            Game,
            [
                {
                    "game_id": game_id,
                    "season": BUBBLE_SEASON,
                    "game_date": game_date,
                    "season_type": "regular",
                    "home_team_id": HOME_TEAM,
                    "away_team_id": AWAY_TEAM,
                    "home_score": 110,
                    "away_score": 104,
                    "neutral_site": False,
                    "cancelled": False,
                }
                for game_id, game_date in (
                    (self.BUBBLE_GAME, date(2020, 8, 5)),
                    (self.EARLY_GAME, date(2020, 1, 5)),
                )
            ],
        )
        session.flush()

    def _flag(self, session: Any, game_id: str) -> bool:
        return session.get(Game, game_id).neutral_site

    def test_backfill_flags_only_bubble_games(
        self, session: Any, seeded: None
    ) -> None:
        apply_rules(session)

        assert self._flag(session, self.BUBBLE_GAME) is True
        assert self._flag(session, self.EARLY_GAME) is False

    def test_dry_run_changes_nothing(self, session: Any, seeded: None) -> None:
        counts = apply_rules(session, dry_run=True)

        assert counts["bubble"] >= 1
        assert self._flag(session, self.BUBBLE_GAME) is False

    def test_backfill_is_idempotent(self, session: Any, seeded: None) -> None:
        apply_rules(session)
        second = apply_rules(session, dry_run=True)

        assert second["bubble"] == 0

    def test_backfill_never_clears_an_existing_flag(
        self, session: Any, seeded: None
    ) -> None:
        """The feed-based detector flags games these rules don't know about.

        A backfill that reset anything to False would undo that work.
        """
        game = session.get(Game, self.EARLY_GAME)
        game.neutral_site = True
        session.flush()

        apply_rules(session)

        assert self._flag(session, self.EARLY_GAME) is True
