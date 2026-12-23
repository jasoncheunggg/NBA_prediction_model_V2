"""Tables this app adds on top of the salvaged raw layer."""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base


class ScheduledGame(Base):
    """The league schedule, cached so the app never calls nba_api live.

    Separate from `games` on purpose: every loader treats a `games` row as a finished
    game with a box score, and mixing in future rows would break that silently.
    Times are New York wall-clock, like the injury reports'.
    """

    __tablename__ = "scheduled_games"

    game_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    season: Mapped[str] = mapped_column(String(7), nullable=False)
    game_date: Mapped[date] = mapped_column(Date, nullable=False)
    tipoff_et: Mapped[datetime | None] = mapped_column(DateTime)
    home_team_id: Mapped[int] = mapped_column(ForeignKey("teams.team_id"), nullable=False)
    away_team_id: Mapped[int] = mapped_column(ForeignKey("teams.team_id"), nullable=False)
    neutral_site: Mapped[bool] = mapped_column(Boolean, nullable=False)
    #: 1 = not started, 2 = in progress, 3 = final, as of the last pull.
    game_status: Mapped[int] = mapped_column(Integer, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (Index("ix_scheduled_games_date", "game_date"),)


class CurrentRoster(Base):
    """Which team each player is on right now, replaced on every daily pull.

    Only for games not played yet. It says nothing about the past, so it must never be
    used to build a historical row.
    """

    __tablename__ = "current_rosters"

    player_id: Mapped[int] = mapped_column(ForeignKey("players.player_id"), primary_key=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.team_id"), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class LineCheck(Base):
    """Every line the owner checks before tip-off. Append-only.

    The forecast columns are written once and never updated: a track record that can be
    edited afterwards proves nothing. Grades are not stored here at all, they are
    computed from the box score by `app/record.py`. A database trigger (see
    `ml/data/utils/db.py`) refuses UPDATE and DELETE.
    """

    __tablename__ = "line_checks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    checked_at_et: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    game_id: Mapped[str] = mapped_column(String(16), nullable=False)
    game_date: Mapped[date] = mapped_column(Date, nullable=False)
    tipoff_et: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    player_id: Mapped[int] = mapped_column(ForeignKey("players.player_id"), nullable=False)
    stat: Mapped[str] = mapped_column(String(32), nullable=False)
    line: Mapped[float] = mapped_column(Float, nullable=False)
    p_over: Mapped[float] = mapped_column(Float, nullable=False)
    median: Mapped[float] = mapped_column(Float, nullable=False)
    expected_minutes: Mapped[float] = mapped_column(Float, nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)

    __table_args__ = (
        CheckConstraint("checked_at_et < tipoff_et", name="ck_line_checks_before_tipoff"),
        CheckConstraint("p_over >= 0 AND p_over <= 1", name="ck_line_checks_probability"),
        Index("ix_line_checks_game_id", "game_id"),
    )


class ParlayCheck(Base):
    """A parlay saved before its first tip-off. Append-only, like `line_checks`.

    Legs are stored as they were priced, in JSON because they are only read back whole.
    """

    __tablename__ = "parlay_checks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    checked_at_et: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    first_tipoff_et: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    legs: Mapped[list] = mapped_column(JSONB, nullable=False)
    p_all: Mapped[float] = mapped_column(Float, nullable=False)
    p_independent: Mapped[float] = mapped_column(Float, nullable=False)
    decimal_odds: Mapped[float | None] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)

    __table_args__ = (
        CheckConstraint("checked_at_et < first_tipoff_et", name="ck_parlay_checks_before_tipoff"),
    )


class PropOdds(Base):
    """Bookmaker player-prop prices, collected before tip-off, as decimal odds.

    Rows cannot be edited or added after tip-off. They CAN be deleted, unlike the track
    record: the provider's terms require deleting its data if the account is closed.
    """

    __tablename__ = "prop_odds"

    game_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    player_id: Mapped[int] = mapped_column(ForeignKey("players.player_id"), primary_key=True)
    stat: Mapped[str] = mapped_column(String(32), primary_key=True)
    bookmaker: Mapped[str] = mapped_column(String(32), primary_key=True)
    line: Mapped[float] = mapped_column(Float, primary_key=True)
    fetched_at_et: Mapped[datetime] = mapped_column(DateTime, primary_key=True)
    tipoff_et: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    over: Mapped[float] = mapped_column(Float, nullable=False)
    under: Mapped[float] = mapped_column(Float, nullable=False)

    __table_args__ = (
        CheckConstraint("fetched_at_et < tipoff_et", name="ck_prop_odds_before_tipoff"),
        CheckConstraint('"over" > 1 AND under > 1', name="ck_prop_odds_decimal"),
    )
