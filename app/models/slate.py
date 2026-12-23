"""Tables this app adds on top of the salvaged raw layer."""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import Boolean, Date, DateTime, Float, ForeignKey, Index, Integer, String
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
