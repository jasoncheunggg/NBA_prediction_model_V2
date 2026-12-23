"""Season label helpers.

nba_api identifies a season by its start year in `YYYY-YY` form ("2004-05"). Both
ingestion scripts need to build and validate those labels, so the logic lives here
rather than being duplicated (or, worse, one script importing the other).
"""

from __future__ import annotations

import re
from datetime import date, datetime
from zoneinfo import ZoneInfo

# The ingestion floor from docs/week2-data-pipeline.md: the season after the
# hand-checking ban, which is the real structural break toward the modern game.
FIRST_INGESTED_SEASON = "2004-05"

# An NBA season is named for the calendar year it starts in, and regular seasons
# tip off in October.
SEASON_START_MONTH = 10

#: The league's calendar. The Mac running this may be many hours ahead, where
#: `date.today()` is already tomorrow while tonight's games have not tipped off.
NBA_TZ = ZoneInfo("America/New_York")


def nba_now() -> datetime:
    """Current New York wall-clock time, naive, like every timestamp we store."""
    return datetime.now(NBA_TZ).replace(tzinfo=None)


def nba_today() -> date:
    return nba_now().date()


_SEASON_PATTERN = re.compile(r"^(\d{4})-(\d{2})$")


def parse_season(season: str) -> int:
    """Return the start year of a `YYYY-YY` season label.

    Raises:
        ValueError: The label is malformed or the two years aren't consecutive.
    """
    match = _SEASON_PATTERN.match(season)
    if match is None:
        raise ValueError(f"Season must look like '2004-05', got {season!r}")
    start_year = int(match.group(1))
    if f"{start_year + 1:04d}"[-2:] != match.group(2):
        raise ValueError(f"Season {season!r} does not span consecutive years")
    return start_year


def format_season(start_year: int) -> str:
    """Build a `YYYY-YY` label from a season's start year."""
    return f"{start_year:04d}-{(start_year + 1) % 100:02d}"


def current_season(today: date | None = None) -> str:
    """The most recent season that has started as of `today`.

    Between July and September no season is under way; that gap resolves to the
    season that just finished, which is the one with complete data to ingest.
    """
    today = today or nba_today()
    start_year = today.year if today.month >= SEASON_START_MONTH else today.year - 1
    return format_season(start_year)


def season_range(start: str, end: str) -> list[str]:
    """Every season label from `start` to `end`, inclusive."""
    start_year = parse_season(start)
    end_year = parse_season(end)
    if end_year < start_year:
        raise ValueError(f"End season {end!r} precedes start season {start!r}")
    return [format_season(year) for year in range(start_year, end_year + 1)]
