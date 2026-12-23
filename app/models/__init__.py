"""SQLAlchemy ORM models.

Importing them here means `Base.metadata` is fully populated by the time anything
creates tables or inspects the schema, regardless of which module was imported first.
"""

from app.models.raw import (
    Game,
    IngestionLog,
    InjuryReportEntry,
    Player,
    PlayerGameStats,
    PlayerMatchup,
    Team,
    TeamGameStats,
)
from app.models.slate import CurrentRoster, LineCheck, ParlayCheck, PropOdds, ScheduledGame

__all__ = [
    "CurrentRoster",
    "Game",
    "IngestionLog",
    "InjuryReportEntry",
    "LineCheck",
    "ParlayCheck",
    "PropOdds",
    "Player",
    "PlayerGameStats",
    "PlayerMatchup",
    "ScheduledGame",
    "Team",
    "TeamGameStats",
]
