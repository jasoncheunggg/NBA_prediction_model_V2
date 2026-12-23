"""SQLAlchemy ORM models for the raw NBA data layer.

Schema follows `docs/week2-data-pipeline.md`. These tables hold the complete
historical record exactly as pulled from nba_api -- including game outcomes.
Storing outcomes here is not a leakage risk: the point-in-time cutoff is enforced
in feature engineering (Week 3), not by withholding data from raw storage.

Deliberately absent, and why (see the Week 2 doc for the full reasoning):
  - No standings/team-record table. A record changes after every game, so storing
    it would mean rewriting rows, breaking "raw data is append-only". It is
    derivable from `games`.
  - No `current_team_id` on `players`. Players get traded; same mutation problem.
    A player's team for a given game is derivable from `player_game_stats`.

Box score stats live in `team_game_stats` and `player_game_stats`. Those columns are
never valid pre-game features for the game they describe -- see "Preventing Data
Leakage" in CLAUDE.md.
"""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base


class Team(Base):
    """One row per franchise. `team_id` is the stable nba.com franchise id, so a
    relocation (Seattle -> Oklahoma City) keeps the same id and old games still
    resolve their foreign keys."""

    __tablename__ = "teams"

    team_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    full_name: Mapped[str] = mapped_column(String(64), nullable=False)
    abbreviation: Mapped[str] = mapped_column(String(8), nullable=False)
    conference: Mapped[str | None] = mapped_column(String(16))
    division: Mapped[str | None] = mapped_column(String(16))

    def __repr__(self) -> str:
        return f"<Team {self.team_id} {self.abbreviation}>"


class Player(Base):
    """One row per player who appears anywhere in the ingested range."""

    __tablename__ = "players"

    player_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    full_name: Mapped[str] = mapped_column(String(96), nullable=False)
    position: Mapped[str | None] = mapped_column(String(16))

    def __repr__(self) -> str:
        return f"<Player {self.player_id} {self.full_name}>"


class Game(Base):
    """One row per game. The two per-team rows nba_api returns are pivoted into a
    single home/away row here so downstream code never has to guess which side is
    which."""

    __tablename__ = "games"

    game_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    season: Mapped[str] = mapped_column(String(7), nullable=False)
    game_date: Mapped[date] = mapped_column(Date, nullable=False)
    season_type: Mapped[str] = mapped_column(String(16), nullable=False)
    home_team_id: Mapped[int] = mapped_column(
        ForeignKey("teams.team_id"), nullable=False
    )
    away_team_id: Mapped[int] = mapped_column(
        ForeignKey("teams.team_id"), nullable=False
    )
    home_score: Mapped[int | None] = mapped_column(Integer)
    away_score: Mapped[int | None] = mapped_column(Integer)

    # True for games played at neither team's arena (Mexico City, Paris, the NBA Cup
    # knockout rounds in Las Vegas). The NBA still designates a nominal home team --
    # which is what home_team_id holds -- but there is no home-court advantage to
    # model, so Week 3 must zero out that feature when this is set rather than
    # treating the designated home team as if it were playing at home.
    neutral_site: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )

    # True for a game that was scheduled but never played. The source reports these
    # with a 0-0 score and no box score at all, which would otherwise read as a real
    # game where both teams scored nothing -- poisoning rolling scoring averages and
    # creating a target with no winner. Week 3 must exclude these from features and
    # training. Exactly one exists in the ingested range: Celtics vs Pacers,
    # 16 April 2013, cancelled after the Boston Marathon bombing and never made up.
    cancelled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )

    # Week 3 feature engineering walks games chronologically per team, so these are
    # the access patterns worth indexing up front.
    __table_args__ = (
        Index("ix_games_season", "season"),
        Index("ix_games_game_date", "game_date"),
        Index("ix_games_home_team_id", "home_team_id"),
        Index("ix_games_away_team_id", "away_team_id"),
    )

    def __repr__(self) -> str:
        return f"<Game {self.game_id} {self.game_date} {self.away_team_id}@{self.home_team_id}>"


class TeamGameStats(Base):
    """One row per team per game -- the team-level box score.

    None of these columns is a valid pre-game feature for the game they belong to;
    they only exist once the game has been played. Week 3 must build rolling
    aggregates that stop strictly before each game's date.
    """

    __tablename__ = "team_game_stats"

    game_id: Mapped[str] = mapped_column(
        String(16), ForeignKey("games.game_id"), primary_key=True
    )
    team_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("teams.team_id"), primary_key=True
    )

    points: Mapped[int | None] = mapped_column(Integer)
    offensive_rebounds: Mapped[int | None] = mapped_column(Integer)
    defensive_rebounds: Mapped[int | None] = mapped_column(Integer)
    rebounds: Mapped[int | None] = mapped_column(Integer)
    assists: Mapped[int | None] = mapped_column(Integer)
    steals: Mapped[int | None] = mapped_column(Integer)
    blocks: Mapped[int | None] = mapped_column(Integer)
    turnovers: Mapped[int | None] = mapped_column(Integer)
    personal_fouls: Mapped[int | None] = mapped_column(Integer)

    field_goals_made: Mapped[int | None] = mapped_column(Integer)
    field_goals_attempted: Mapped[int | None] = mapped_column(Integer)
    field_goal_pct: Mapped[float | None] = mapped_column(Float)
    three_pointers_made: Mapped[int | None] = mapped_column(Integer)
    three_pointers_attempted: Mapped[int | None] = mapped_column(Integer)
    three_point_pct: Mapped[float | None] = mapped_column(Float)
    free_throws_made: Mapped[int | None] = mapped_column(Integer)
    free_throws_attempted: Mapped[int | None] = mapped_column(Integer)
    free_throw_pct: Mapped[float | None] = mapped_column(Float)

    plus_minus: Mapped[float | None] = mapped_column(Float)

    __table_args__ = (Index("ix_team_game_stats_team_id", "team_id"),)

    def __repr__(self) -> str:
        return f"<TeamGameStats {self.game_id}/{self.team_id} pts={self.points}>"


class PlayerGameStats(Base):
    """One row per player per game.

    Only players who actually appeared are present -- a did-not-play produces no
    row. `minutes` is stored as a float, since the source reports whole minutes in
    some seasons and MM:SS in others.

    `team_id` is the team the player was logged under *for this game*, which is how
    a mid-season trade is represented. There is deliberately no "current team" on
    `players`; this column is the point-in-time truth.
    """

    __tablename__ = "player_game_stats"

    game_id: Mapped[str] = mapped_column(
        String(16), ForeignKey("games.game_id"), primary_key=True
    )
    player_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("players.player_id"), primary_key=True
    )
    team_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("teams.team_id"), nullable=False
    )

    minutes: Mapped[float | None] = mapped_column(Float)

    # Did this player start? Filled by `ml/data/ingest_starters.py`, which is a
    # separate per-game pull -- the season-level game log that fills every other
    # column here does not carry it, and no season-level endpoint does.
    #
    # **NULL means not yet backfilled, not "came off the bench."** The distinction
    # matters: this is the only column in the table with partial coverage, so
    # anything reading it must handle the three-state case rather than treating
    # falsy as bench.
    #
    # Not derivable from `minutes`, which was measured rather than assumed: taking
    # the five highest-minute players names the exact starting five in only 25% of
    # team-games (`ml/data/diagnose_starter_proxy.py`, 64 team-games sampled). The
    # error is systematic -- a sixth man routinely out-plays the fifth starter -- and
    # minutes are a post-game outcome anyway, so a minutes-derived flag could never
    # be a model feature without breaking the leakage rule.
    started: Mapped[bool | None] = mapped_column(Boolean)

    points: Mapped[int | None] = mapped_column(Integer)
    offensive_rebounds: Mapped[int | None] = mapped_column(Integer)
    defensive_rebounds: Mapped[int | None] = mapped_column(Integer)
    rebounds: Mapped[int | None] = mapped_column(Integer)
    assists: Mapped[int | None] = mapped_column(Integer)
    steals: Mapped[int | None] = mapped_column(Integer)
    blocks: Mapped[int | None] = mapped_column(Integer)
    turnovers: Mapped[int | None] = mapped_column(Integer)
    personal_fouls: Mapped[int | None] = mapped_column(Integer)

    field_goals_made: Mapped[int | None] = mapped_column(Integer)
    field_goals_attempted: Mapped[int | None] = mapped_column(Integer)
    field_goal_pct: Mapped[float | None] = mapped_column(Float)
    three_pointers_made: Mapped[int | None] = mapped_column(Integer)
    three_pointers_attempted: Mapped[int | None] = mapped_column(Integer)
    three_point_pct: Mapped[float | None] = mapped_column(Float)
    free_throws_made: Mapped[int | None] = mapped_column(Integer)
    free_throws_attempted: Mapped[int | None] = mapped_column(Integer)
    free_throw_pct: Mapped[float | None] = mapped_column(Float)

    plus_minus: Mapped[float | None] = mapped_column(Float)

    __table_args__ = (
        Index("ix_player_game_stats_player_id", "player_id"),
        Index("ix_player_game_stats_team_id", "team_id"),
    )

    def __repr__(self) -> str:
        return f"<PlayerGameStats {self.game_id}/{self.player_id} pts={self.points}>"


class PlayerMatchup(Base):
    """Tracked defender-vs-offensive-player totals, one row per pair per season.

    The source for the research hub's "who guards who" panel. This is **tracked**
    data -- the league's own player-tracking record of who actually defended whom --
    not an inference from positions, so anything derived from it may be presented as
    observed rather than labelled inferred.

    The grain is the season, not the game. That is what the endpoint serves in one
    call, and it is what the panel displays (season-to-date matchup history for an
    upcoming game). Per-game matchups exist at `BoxScoreMatchupsV3` but cost one call
    per game; nothing currently specified needs them.

    **These are post-game observations.** A season aggregate necessarily includes
    every game in it, so if this table ever feeds a model rather than a display, it
    must go through `ml/features/loaders.py` with the usual strict `before` bound --
    an aggregate containing the game being predicted is leakage like any other. See
    "Preventing Data Leakage" in CLAUDE.md.

    Coverage begins at 2017-18. Earlier seasons predate the tracking data: 2016-17
    returns a 97-row fragment that is not real coverage and is deliberately not
    ingested.
    """

    __tablename__ = "player_matchups"

    season: Mapped[str] = mapped_column(String(8), primary_key=True)
    season_type: Mapped[str] = mapped_column(String(16), primary_key=True)
    off_player_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("players.player_id"), primary_key=True
    )
    def_player_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("players.player_id"), primary_key=True
    )

    games_played: Mapped[int | None] = mapped_column(Integer)
    # Minutes the two were matched up, and the possessions the tracking system
    # credited only partly to this pair (a possession can span several defenders).
    matchup_minutes: Mapped[float | None] = mapped_column(Float)
    partial_possessions: Mapped[float | None] = mapped_column(Float)

    # Points by the offensive player while guarded by this defender, and his team's
    # points over the same matchup.
    player_points: Mapped[int | None] = mapped_column(Integer)
    team_points: Mapped[int | None] = mapped_column(Integer)

    assists: Mapped[int | None] = mapped_column(Integer)
    turnovers: Mapped[int | None] = mapped_column(Integer)
    blocks: Mapped[int | None] = mapped_column(Integer)
    field_goals_made: Mapped[int | None] = mapped_column(Integer)
    field_goals_attempted: Mapped[int | None] = mapped_column(Integer)
    field_goal_pct: Mapped[float | None] = mapped_column(Float)
    three_pointers_made: Mapped[int | None] = mapped_column(Integer)
    three_pointers_attempted: Mapped[int | None] = mapped_column(Integer)
    three_point_pct: Mapped[float | None] = mapped_column(Float)
    free_throws_made: Mapped[int | None] = mapped_column(Integer)
    free_throws_attempted: Mapped[int | None] = mapped_column(Integer)
    shooting_fouls: Mapped[int | None] = mapped_column(Integer)

    # "Help" columns describe the defender contesting a shot he was not the primary
    # matchup for, so they are a different fact from the matchup columns above.
    help_blocks: Mapped[int | None] = mapped_column(Integer)
    help_field_goals_made: Mapped[int | None] = mapped_column(Integer)
    help_field_goals_attempted: Mapped[int | None] = mapped_column(Integer)
    help_field_goal_pct: Mapped[float | None] = mapped_column(Float)

    __table_args__ = (
        Index("ix_player_matchups_def_player_id", "def_player_id"),
        Index("ix_player_matchups_season_def", "season", "def_player_id"),
    )

    def __repr__(self) -> str:
        return (
            f"<PlayerMatchup {self.season} off={self.off_player_id} "
            f"def={self.def_player_id} min={self.matchup_minutes}>"
        )


class InjuryReportEntry(Base):
    """One line of one published NBA injury report.

    The grain is **(report, game, player)**, not (game, player): the league
    republishes the report hourly and a player's status changes between editions, so
    the report's publish time is part of the key. Storing every fetched edition keeps
    this table a raw record -- "what was known at time T" -- and leaves the
    point-in-time choice where it belongs, in feature engineering: pick the latest
    entry strictly before that game's tip-off. Collapsing to one row per player-game
    here would bake a policy into raw storage and throw away the evidence for it.

    `game_time_et` makes that bound enforceable. It is the only place this schema
    learns tip-off times -- `games` has none, which is why feature code otherwise
    uses a strict date bound (see "Feature Engineering" in CLAUDE.md).

    **`team_submitted` is the point of this table's shape.** A report can say a team
    has not filed yet ("NOT YET SUBMITTED"), which is a different fact from a team
    filing an empty list. Those rows carry `team_submitted=False`, an empty
    `player_name_raw` and a NULL status. Treating them as "no injuries" would encode
    a false negative for every player on that team.

    `player_id` is nullable on purpose. A name that cannot be resolved
    *unambiguously* is stored unresolved rather than dropped or guessed, so it can be
    fixed later without re-fetching -- see `ml/data/utils/player_names.py` for why
    guessing is dangerous here.
    """

    __tablename__ = "injury_report_entries"

    # Naive local (US/Eastern) publish time, matching the report's own filename.
    report_timestamp: Mapped[datetime] = mapped_column(DateTime, primary_key=True)
    game_date: Mapped[date] = mapped_column(Date, primary_key=True)
    matchup: Mapped[str] = mapped_column(String(16), primary_key=True)
    team_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("teams.team_id"), primary_key=True
    )
    # Empty string for a not-yet-submitted row. Both teams in one matchup can be
    # unsubmitted in the same report, which is why team_id is part of the key.
    player_name_raw: Mapped[str] = mapped_column(String(64), primary_key=True)

    player_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("players.player_id")
    )
    game_id: Mapped[str | None] = mapped_column(String(16), ForeignKey("games.game_id"))

    team_submitted: Mapped[bool] = mapped_column(Boolean, nullable=False)
    # Out / Doubtful / Questionable / Probable / Available. NULL when unsubmitted.
    status: Mapped[str | None] = mapped_column(String(16))
    reason: Mapped[str | None] = mapped_column(Text)
    game_time_et: Mapped[str | None] = mapped_column(String(16))

    __table_args__ = (
        Index("ix_injury_entries_game_date", "game_date"),
        Index("ix_injury_entries_player_id", "player_id"),
        Index("ix_injury_entries_game_id", "game_id"),
    )

    def __repr__(self) -> str:
        return (
            f"<InjuryReportEntry {self.report_timestamp:%Y-%m-%d %H%p} "
            f"{self.player_name_raw or '(unsubmitted)'} {self.status}>"
        )


class IngestionLog(Base):
    """Tracks which units of work have already been pulled successfully.

    A "unit" is whatever the calling script resumes at: a season for
    `ingest_games.py` and `ingest_box_scores.py`. This is what lets an interrupted
    backfill resume instead of restarting.
    """

    __tablename__ = "ingestion_log"

    source: Mapped[str] = mapped_column(String(32), primary_key=True)
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    rows_ingested: Mapped[int | None] = mapped_column(Integer)
    detail: Mapped[str | None] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    def __repr__(self) -> str:
        return f"<IngestionLog {self.source}:{self.key} {self.status}>"
