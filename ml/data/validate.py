"""Validation checks for the ingested raw data (Week 2 doc, section 5).

"Clean" is not automatic. This script answers the question "is this dataset
actually usable for Week 3?" and exits non-zero if not, so it can gate a backfill.

Checks cover `teams`, `players`, `games`, `team_game_stats` and `player_game_stats`.
The box score checks report a single warning and stop early when those tables are
still empty, so the report stays readable before box scores have been ingested.

Usage (from the repo root):
    python -m ml.data.validate
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from ml.data.utils.seasons import nba_today
from ml.data.neutral_sites import (
    BUBBLE_FIRST_DATE,
    BUBBLE_GAME_COUNT,
    BUBBLE_SEASON,
    CURATED_SEASONS,
    GLOBAL_GAME_IDS,
)
from ml.data.ingest_matchups import FIRST_MATCHUP_SEASON
from ml.data.utils.db import session_scope
from ml.data.utils.seasons import parse_season
from app.models import (
    Game,
    InjuryReportEntry,
    Player,
    PlayerGameStats,
    PlayerMatchup,
    Team,
    TeamGameStats,
)

logger = logging.getLogger(__name__)

EXPECTED_TEAM_COUNT = 30

# A normal season is 1,230 regular-season games (30 teams x 82 / 2). These three are
# genuinely short, so a low count for them is expected rather than a failed pull.
SHORTENED_SEASONS: dict[str, int] = {
    "2011-12": 990,  # lockout
    "2019-20": 1059,  # COVID shutdown, bubble restart with a partial schedule
    "2020-21": 1080,  # COVID, 72-game schedule
}
STANDARD_REGULAR_SEASON_GAMES = 1230

# The lowest final score in the ingested range is in the fifties. Anything below this
# that isn't flagged cancelled is a data fault, not a defensive masterclass.
MIN_PLAUSIBLE_SCORE = 50

# A full regular season produced 123,605-147,303 matchup pairs across the nine tracked
# seasons (2026-08-06 backfill), the low end being COVID-shortened 2019-20. A season
# well under this was truncated rather than merely quiet.
MIN_PLAUSIBLE_SEASON_MATCHUPS = 100_000

# Share of submitted injury-report entries allowed to have no player_id. Not zero:
# the report names two-way and G-League players who never appear in an NBA box score
# and so are legitimately absent from `players`. The 2026-08-06 backfill sits at
# 0.34%; this fails only if that rises far enough to mean the alias list has gone
# stale, and warns in between so the number stays visible.
MAX_UNRESOLVED_INJURY_NAME_RATE = 0.01

# Starter flags are backfilled from 2019-20 (ml/data/ingest_starters.py). Earlier
# seasons are legitimately NULL, so coverage is only checked from here.
FIRST_STARTER_SEASON_CHECKED = "2019-20"
STARTERS_PER_GAME = 10

# A season is treated as finished once the Finals are safely over, so its row count
# is checked strictly rather than excused as "still in progress". Mid-June is after
# every Finals in the ingested range except 2019-20, which is handled below.
SEASON_COMPLETE_MONTH = 6
SEASON_COMPLETE_DAY = 30


def is_season_complete(season: str, today: date) -> bool:
    """Has `season` finished as of `today`?

    Date-driven rather than "is this the newest season we hold", because the newest
    season stops being in progress the moment its Finals end -- and a stale
    in-progress exemption silently hides a short pull.
    """
    end_year = parse_season(season) + 1
    return today >= date(end_year, SEASON_COMPLETE_MONTH, SEASON_COMPLETE_DAY)


@dataclass
class CheckResult:
    """One validation check's outcome. `passed=False` means the dataset is not
    ready; warnings are worth reading but don't block."""

    name: str
    passed: bool
    detail: str
    warning: bool = False

    @property
    def label(self) -> str:
        if not self.passed:
            return "FAIL"
        return "WARN" if self.warning else "PASS"


def expected_regular_season_games(season: str) -> int:
    return SHORTENED_SEASONS.get(season, STANDARD_REGULAR_SEASON_GAMES)


def check_teams(session: Session) -> list[CheckResult]:
    count = session.scalar(select(func.count()).select_from(Team)) or 0
    results = [
        CheckResult(
            "teams: row count",
            count == EXPECTED_TEAM_COUNT,
            f"{count} teams (expected {EXPECTED_TEAM_COUNT})",
        )
    ]

    missing = (
        session.scalar(
            select(func.count()).select_from(Team).where(Team.conference.is_(None))
        )
        or 0
    )
    results.append(
        CheckResult(
            "teams: conference/division populated",
            True,
            f"{missing} team(s) missing conference"
            + (" -- standings enrichment did not run" if missing else ""),
            warning=missing > 0,
        )
    )
    return results


def check_players(session: Session) -> list[CheckResult]:
    count = session.scalar(select(func.count()).select_from(Player)) or 0
    with_position = (
        session.scalar(
            select(func.count()).select_from(Player).where(Player.position.isnot(None))
        )
        or 0
    )
    return [
        CheckResult("players: row count", count > 0, f"{count} players"),
        CheckResult(
            "players: positions populated",
            True,
            f"{with_position}/{count} have a position",
            warning=with_position == 0,
        ),
    ]


def check_game_counts(session: Session, today: date) -> list[CheckResult]:
    """Per-season regular-season row counts against what the schedule should be."""
    rows = session.execute(
        select(Game.season, func.count())
        .where(Game.season_type == "regular")
        .group_by(Game.season)
        .order_by(Game.season)
    ).all()

    if not rows:
        return [CheckResult("games: seasons present", False, "no regular-season games")]

    results: list[CheckResult] = []
    for season, count in rows:
        expected = expected_regular_season_games(season)
        if is_season_complete(season, today):
            results.append(
                CheckResult(
                    f"games: {season} count",
                    count == expected,
                    f"{count} games (expected {expected})",
                )
            )
        else:
            # An in-progress season legitimately has fewer games than the full
            # schedule; only flag it if it somehow has more.
            results.append(
                CheckResult(
                    f"games: {season} count",
                    count <= expected,
                    f"{count} games (in progress, full schedule {expected})",
                    warning=count < expected,
                )
            )
    return results


def check_team_game_counts(session: Session, today: date) -> list[CheckResult]:
    """Every team should play exactly 82 games in a completed standard season.

    A league-wide count can look right while individual teams are short, and the
    per-team view is what identifies *which* fixtures are missing.
    """
    rows = session.execute(
        text(
            """
            WITH team_games AS (
                SELECT season, home_team_id AS team_id FROM games WHERE season_type='regular'
                UNION ALL
                SELECT season, away_team_id FROM games WHERE season_type='regular'
            )
            SELECT season, COUNT(*) FILTER (WHERE games <> 82) AS teams_off, MIN(games)
            FROM (SELECT season, team_id, COUNT(*) AS games FROM team_games GROUP BY 1,2) s
            GROUP BY season ORDER BY season
            """
        )
    ).all()

    results: list[CheckResult] = []
    for season, teams_off, fewest in rows:
        # Only standard-length completed seasons have a meaningful 82-game rule.
        if season in SHORTENED_SEASONS or not is_season_complete(season, today):
            continue
        results.append(
            CheckResult(
                f"games: {season} per-team count",
                teams_off == 0,
                f"{teams_off} team(s) not on 82 games (fewest: {fewest})",
            )
        )
    return results


def check_game_integrity(session: Session) -> list[CheckResult]:
    results: list[CheckResult] = []

    same_team = (
        session.scalar(
            select(func.count())
            .select_from(Game)
            .where(Game.home_team_id == Game.away_team_id)
        )
        or 0
    )
    results.append(
        CheckResult(
            "games: home team != away team",
            same_team == 0,
            f"{same_team} game(s) with the same team on both sides",
        )
    )

    missing_scores = (
        session.scalar(
            select(func.count())
            .select_from(Game)
            .where(Game.home_score.is_(None) | Game.away_score.is_(None))
        )
        or 0
    )
    results.append(
        CheckResult(
            "games: scores present",
            missing_scores == 0,
            f"{missing_scores} game(s) missing a score",
        )
    )

    # "Present" is not the same as "plausible". A cancelled game arrives as 0-0, not
    # NULL, so the check above waves it through -- which is exactly how one phantom
    # 0-0 game sat in the data unnoticed. The lowest real final score in the ingested
    # range is in the fifties, so anything under 50 that isn't flagged as cancelled is
    # either a new cancellation or a parsing fault, and both need a human look.
    implausible = (
        session.scalar(
            select(func.count())
            .select_from(Game)
            .where(
                Game.cancelled.is_(False),
                (Game.home_score < MIN_PLAUSIBLE_SCORE)
                | (Game.away_score < MIN_PLAUSIBLE_SCORE),
            )
        )
        or 0
    )
    results.append(
        CheckResult(
            "games: scores plausible",
            implausible == 0,
            f"{implausible} non-cancelled game(s) scoring under {MIN_PLAUSIBLE_SCORE}",
        )
    )

    cancelled = (
        session.scalar(
            select(func.count()).select_from(Game).where(Game.cancelled.is_(True))
        )
        or 0
    )
    results.append(
        CheckResult(
            "games: cancelled games flagged",
            True,
            f"{cancelled} game(s) scheduled but never played",
            warning=False,
        )
    )

    # game_id is the primary key, so exact duplicates are impossible. This catches
    # the subtler failure: the same fixture ingested twice under different ids
    # (which is what a season-boundary or season_type mix-up would look like).
    duplicate_fixtures = (
        session.scalar(
            text(
                """
                SELECT COUNT(*) FROM (
                    SELECT 1 FROM games
                    GROUP BY game_date, home_team_id, away_team_id
                    HAVING COUNT(*) > 1
                ) AS duplicates
                """
            )
        )
        or 0
    )
    results.append(
        CheckResult(
            "games: no duplicate fixtures",
            duplicate_fixtures == 0,
            f"{duplicate_fixtures} (date, home, away) combination(s) appearing twice",
        )
    )

    orphans = (
        session.scalar(
            text(
                """
                SELECT COUNT(*) FROM games g
                WHERE NOT EXISTS (SELECT 1 FROM teams t WHERE t.team_id = g.home_team_id)
                   OR NOT EXISTS (SELECT 1 FROM teams t WHERE t.team_id = g.away_team_id)
                """
            )
        )
        or 0
    )
    results.append(
        CheckResult(
            "games: foreign keys resolve",
            orphans == 0,
            f"{orphans} game(s) referencing an unknown team",
        )
    )

    results.extend(check_neutral_sites(session))

    return results


def check_neutral_sites(session: Session) -> list[CheckResult]:
    """Neutral-site coverage.

    `neutral_site` has been characterised wrongly more than once, always because it was
    read as a complete record when it is a partial one. These two checks make the
    database state the thing that answers the question:

      - the declared rules are actually applied (a hard failure -- the rules are
        deterministic, so a shortfall means the backfill has not been run);
      - the still-uncurated seasons are reported as an explicit standing warning, so
        the gap is restated on every run rather than being remembered.
    """
    results: list[CheckResult] = []

    bubble_total = (
        session.scalar(
            select(func.count())
            .select_from(Game)
            .where(Game.season == BUBBLE_SEASON, Game.game_date >= BUBBLE_FIRST_DATE)
        )
        or 0
    )
    bubble_flagged = (
        session.scalar(
            select(func.count())
            .select_from(Game)
            .where(
                Game.season == BUBBLE_SEASON,
                Game.game_date >= BUBBLE_FIRST_DATE,
                Game.neutral_site.is_(True),
            )
        )
        or 0
    )
    results.append(
        CheckResult(
            "games: 2020 bubble flagged neutral",
            bubble_flagged == bubble_total == BUBBLE_GAME_COUNT,
            f"{bubble_flagged}/{bubble_total} bubble game(s) flagged "
            f"(expected {BUBBLE_GAME_COUNT}) -- "
            "run `python -m ml.data.backfill_neutral_sites` if short",
        )
    )

    declared_unflagged = (
        session.scalar(
            select(func.count())
            .select_from(Game)
            .where(Game.game_id.in_(GLOBAL_GAME_IDS), Game.neutral_site.is_(False))
        )
        or 0
    )
    results.append(
        CheckResult(
            "games: declared Global Games flagged",
            declared_unflagged == 0,
            f"{declared_unflagged} declared game(s) not flagged "
            f"of {len(GLOBAL_GAME_IDS)} -- "
            "run `python -m ml.data.backfill_neutral_sites` if non-zero",
        )
    )

    uncurated = sorted(
        season
        for (season,) in session.execute(select(Game.season).distinct())
        if season not in CURATED_SEASONS and season != BUBBLE_SEASON
    )
    results.append(
        CheckResult(
            "games: neutral-site coverage",
            True,
            f"{len(uncurated)} season(s) not yet swept ({uncurated[0]}..{uncurated[-1]})"
            if uncurated
            else f"all {len(CURATED_SEASONS)} seasons swept; "
            f"{len(GLOBAL_GAME_IDS)} Global Games declared from schedule knowledge, "
            "not from a venue field -- accurate in what it lists, unproven in what "
            "it omits",
            warning=bool(uncurated),
        )
    )

    return results


def check_box_scores(session: Session) -> list[CheckResult]:
    """Box score coverage and integrity.

    Skipped entirely when the tables are empty, so the report stays readable before
    box scores have been ingested.
    """
    team_rows = session.scalar(select(func.count()).select_from(TeamGameStats)) or 0
    player_rows = session.scalar(select(func.count()).select_from(PlayerGameStats)) or 0
    if team_rows == 0 and player_rows == 0:
        return [
            CheckResult(
                "box scores: ingested",
                True,
                "not ingested yet -- run ml.data.ingest_box_scores",
                warning=True,
            )
        ]

    results: list[CheckResult] = []

    # Every game should have exactly two team rows. One row means half a game was
    # written; three means a stale row survived a schedule correction.
    wrong_team_count = (
        session.scalar(
            text(
                """
                SELECT COUNT(*) FROM (
                    SELECT game_id FROM team_game_stats
                    GROUP BY game_id HAVING COUNT(*) <> 2
                ) AS bad
                """
            )
        )
        or 0
    )
    results.append(
        CheckResult(
            "box scores: two team rows per game",
            wrong_team_count == 0,
            f"{wrong_team_count} game(s) without exactly 2 team rows",
        )
    )

    # Cancelled games are excluded: they were scheduled but never played, so they have
    # no box score to be missing. The schedule counts above still include them, since
    # those checks ask "did we pull the whole schedule", not "what was played".
    games_total = (
        session.scalar(
            select(func.count()).select_from(Game).where(Game.cancelled.is_(False))
        )
        or 0
    )
    games_covered = (
        session.scalar(
            text(
                "SELECT COUNT(DISTINCT s.game_id) FROM team_game_stats s "
                "JOIN games g ON g.game_id = s.game_id WHERE NOT g.cancelled"
            )
        )
        or 0
    )
    results.append(
        CheckResult(
            "box scores: team coverage",
            games_covered == games_total,
            f"{games_covered}/{games_total} played games have team box scores",
        )
    )

    players_covered = (
        session.scalar(
            text(
                "SELECT COUNT(DISTINCT s.game_id) FROM player_game_stats s "
                "JOIN games g ON g.game_id = s.game_id WHERE NOT g.cancelled"
            )
        )
        or 0
    )
    results.append(
        CheckResult(
            "box scores: player coverage",
            players_covered == games_total,
            f"{players_covered}/{games_total} played games have player box scores",
        )
    )

    # Foreign keys enforce this at write time; checked anyway so a report on a
    # restored or hand-edited database still tells the truth.
    orphans = (
        session.scalar(
            text(
                """
                SELECT (SELECT COUNT(*) FROM team_game_stats s
                        WHERE NOT EXISTS (SELECT 1 FROM games g WHERE g.game_id = s.game_id)
                           OR NOT EXISTS (SELECT 1 FROM teams t WHERE t.team_id = s.team_id))
                     + (SELECT COUNT(*) FROM player_game_stats s
                        WHERE NOT EXISTS (SELECT 1 FROM games g WHERE g.game_id = s.game_id)
                           OR NOT EXISTS (SELECT 1 FROM players p WHERE p.player_id = s.player_id)
                           OR NOT EXISTS (SELECT 1 FROM teams t WHERE t.team_id = s.team_id))
                """
            )
        )
        or 0
    )
    results.append(
        CheckResult(
            "box scores: foreign keys resolve",
            orphans == 0,
            f"{orphans} stat row(s) referencing something that doesn't exist",
        )
    )

    # The team box score's points must agree with the score already stored on the
    # game. Disagreement means one of the two ingests wrote something wrong.
    score_mismatch = (
        session.scalar(
            text(
                """
                SELECT COUNT(*) FROM games g
                JOIN team_game_stats h ON h.game_id = g.game_id AND h.team_id = g.home_team_id
                JOIN team_game_stats a ON a.game_id = g.game_id AND a.team_id = g.away_team_id
                WHERE h.points IS DISTINCT FROM g.home_score
                   OR a.points IS DISTINCT FROM g.away_score
                """
            )
        )
        or 0
    )
    results.append(
        CheckResult(
            "box scores: team points match game score",
            score_mismatch == 0,
            f"{score_mismatch} game(s) where box score points disagree with the score",
        )
    )

    # A team's players should account for the team's points. Any gap means player
    # rows are missing for that game.
    points_mismatch = (
        session.scalar(
            text(
                """
                SELECT COUNT(*) FROM team_game_stats t
                JOIN (
                    SELECT game_id, team_id, SUM(points) AS pts
                    FROM player_game_stats GROUP BY game_id, team_id
                ) p ON p.game_id = t.game_id AND p.team_id = t.team_id
                WHERE p.pts IS DISTINCT FROM t.points
                """
            )
        )
        or 0
    )
    results.append(
        CheckResult(
            "box scores: player points sum to team points",
            points_mismatch == 0,
            f"{points_mismatch} team-game(s) where player points don't sum to the team total",
        )
    )

    return results


def check_season_dates(session: Session) -> list[CheckResult]:
    """Games should fall inside their season's calendar window.

    The failure this catches is a season label attached to the wrong rows, which is
    a year-scale error, so the window only has to be roughly right.

    2019-20 is the exception and is not an error: COVID suspended the season in March
    2020 and the bubble restart pushed the Finals to 11 October 2020. Those five
    Finals games are correctly labelled 2019-20 despite falling in the calendar month
    when a normal 2020-21 season would already be under way.
    """
    out_of_range = (
        session.scalar(
            text(
                """
                SELECT COUNT(*) FROM games
                WHERE game_date < make_date(CAST(LEFT(season, 4) AS INT), 7, 1)
                   OR game_date > CASE season
                        WHEN '2019-20' THEN DATE '2020-10-31'
                        ELSE make_date(CAST(LEFT(season, 4) AS INT) + 1, 8, 1)
                      END
                """
            )
        )
        or 0
    )
    return [
        CheckResult(
            "games: dates inside their season",
            out_of_range == 0,
            f"{out_of_range} game(s) dated outside their season window",
        )
    ]


def check_matchups(session: Session) -> list[CheckResult]:
    """Tracked defender-matchup coverage and integrity.

    Skipped when the table is empty, like the box score checks, so the report stays
    readable before matchups have been ingested.

    There is deliberately no playoff coverage check: `LeagueSeasonMatchups` serves no
    playoff matchups at all (established 2026-08-06, see
    `ml/data/diagnose_playoff_matchups.py`), so absent playoff rows are the source's
    limit rather than an incomplete pull.
    """
    rows = session.scalar(select(func.count()).select_from(PlayerMatchup)) or 0
    if rows == 0:
        return [
            CheckResult(
                "matchups: ingested",
                True,
                "not ingested yet -- run ml.data.ingest_matchups",
                warning=True,
            )
        ]

    results: list[CheckResult] = []

    # Every season from the first tracked one should be present. A gap here means a
    # pull was skipped, which the ingestion_log resume logic would otherwise hide.
    seasons_present = {
        season
        for (season,) in session.execute(
            select(PlayerMatchup.season)
            .where(PlayerMatchup.season_type == "regular")
            .distinct()
        )
    }
    expected_seasons = {
        season
        for season in {game_season for (game_season,) in session.execute(
            select(Game.season).distinct()
        )}
        if season >= FIRST_MATCHUP_SEASON
    }
    missing = sorted(expected_seasons - seasons_present)
    results.append(
        CheckResult(
            "matchups: every tracked season present",
            not missing,
            f"missing regular-season matchups for {', '.join(missing)}"
            if missing
            else f"{len(seasons_present)} season(s) from {FIRST_MATCHUP_SEASON}",
        )
    )

    # A player cannot guard himself. This is the cheapest signal that the off/def
    # columns got crossed somewhere in parsing.
    self_matchups = (
        session.scalar(
            select(func.count())
            .select_from(PlayerMatchup)
            .where(PlayerMatchup.off_player_id == PlayerMatchup.def_player_id)
        )
        or 0
    )
    results.append(
        CheckResult(
            "matchups: no player guards himself",
            self_matchups == 0,
            f"{self_matchups} row(s) with off_player_id == def_player_id",
        )
    )

    # Minutes arrive as "MM:SS" and are parsed to a float; anything unparsed lands as
    # NULL. A negative value would mean the parse produced nonsense rather than
    # failing honestly.
    bad_minutes = (
        session.scalar(
            select(func.count())
            .select_from(PlayerMatchup)
            .where(PlayerMatchup.matchup_minutes < 0)
        )
        or 0
    )
    unparsed = (
        session.scalar(
            select(func.count())
            .select_from(PlayerMatchup)
            .where(PlayerMatchup.matchup_minutes.is_(None))
        )
        or 0
    )
    results.append(
        CheckResult(
            "matchups: minutes parsed and non-negative",
            bad_minutes == 0,
            f"{bad_minutes} negative, {unparsed} unparsed (NULL)",
        )
    )

    # A full season is ~130k pairs. Well under that means a truncated response was
    # stored as if it were complete -- a warning, not a failure, since the current
    # season is legitimately partial while it is being played.
    thin = [
        (season, count)
        for season, count in session.execute(
            select(PlayerMatchup.season, func.count())
            .where(PlayerMatchup.season_type == "regular")
            .group_by(PlayerMatchup.season)
            .order_by(PlayerMatchup.season)
        )
        if count < MIN_PLAUSIBLE_SEASON_MATCHUPS
    ]
    results.append(
        CheckResult(
            "matchups: season row counts plausible",
            True,
            f"{len(thin)} season(s) under {MIN_PLAUSIBLE_SEASON_MATCHUPS:,} rows"
            + (f": {', '.join(f'{s} ({c:,})' for s, c in thin)}" if thin else ""),
            warning=bool(thin),
        )
    )

    return results


def check_injury_reports(session: Session) -> list[CheckResult]:
    """Injury report coverage and integrity.

    Skipped when the table is empty, like the box score and matchup checks.

    The two states worth separating here are "no player" and "team had not filed".
    An entry with `team_submitted = false` carries no player by design, so the
    resolution check counts only submitted rows -- otherwise every unfiled team would
    look like a failed name match.
    """
    rows = session.scalar(select(func.count()).select_from(InjuryReportEntry)) or 0
    if rows == 0:
        return [
            CheckResult(
                "injuries: ingested",
                True,
                "not ingested yet -- run ml.data.ingest_injuries",
                warning=True,
            )
        ]

    results: list[CheckResult] = []

    # Unresolved names are a *rate*, not a defect count, and demanding zero would
    # fail forever on correct data. The injury report names two-way and G-League
    # players who never appear in an NBA box score, so they are legitimately absent
    # from `players` -- 20 such names across the 2026-08-06 backfill, alongside
    # genuinely ambiguous ones (two `Chris Smith`s, two `Johnny Davis`es) that are
    # correctly refused rather than guessed. The actionable signal is the rate
    # *rising*, which means the alias list has gone stale against a real change.
    submitted, resolved = session.execute(
        select(
            func.count(),
            func.count(InjuryReportEntry.player_id),
        ).where(InjuryReportEntry.team_submitted.is_(True))
    ).one()
    unresolved = submitted - resolved
    rate = unresolved / submitted if submitted else 0.0
    results.append(
        CheckResult(
            "injuries: player names resolve",
            rate <= MAX_UNRESOLVED_INJURY_NAME_RATE,
            f"{unresolved:,} of {submitted:,} submitted entries unresolved "
            f"({rate:.2%}; fails above {MAX_UNRESOLVED_INJURY_NAME_RATE:.0%})"
            + (
                " -- check ml.data.utils.player_names.NAME_ALIASES"
                if rate > MAX_UNRESOLVED_INJURY_NAME_RATE
                else ""
            ),
            warning=0 < rate <= MAX_UNRESOLVED_INJURY_NAME_RATE,
        )
    )

    # A not-submitted row must never carry a player or a status; if it does, the
    # "has not filed" and "filed nobody" states have been conflated somewhere.
    contaminated = (
        session.scalar(
            select(func.count())
            .select_from(InjuryReportEntry)
            .where(
                InjuryReportEntry.team_submitted.is_(False),
                (InjuryReportEntry.player_id.is_not(None))
                | (InjuryReportEntry.status.is_not(None))
                | (InjuryReportEntry.player_name_raw != ""),
            )
        )
        or 0
    )
    results.append(
        CheckResult(
            "injuries: unsubmitted rows carry no player",
            contaminated == 0,
            f"{contaminated} unsubmitted row(s) carry a player or status",
        )
    )

    # Statuses are a closed vocabulary. A new value is not necessarily wrong, but it
    # is something feature code will not know how to rank, so it must be seen.
    known = {"Out", "Doubtful", "Questionable", "Probable", "Available"}
    seen = {
        status
        for (status,) in session.execute(
            select(InjuryReportEntry.status).where(InjuryReportEntry.status.is_not(None)).distinct()
        )
    }
    unexpected = sorted(seen - known)
    results.append(
        CheckResult(
            "injuries: statuses are the known set",
            not unexpected,
            f"unexpected status value(s): {', '.join(unexpected)}"
            if unexpected
            else f"{len(seen)} value(s), all known",
        )
    )

    # game_id is filled by a second pass and is legitimately NULL for games outside
    # the ingested schedule, so this reports the rate rather than demanding zero.
    linked = (
        session.scalar(
            select(func.count())
            .select_from(InjuryReportEntry)
            .where(InjuryReportEntry.game_id.is_not(None))
        )
        or 0
    )
    pct = 100.0 * linked / rows if rows else 0.0
    results.append(
        CheckResult(
            "injuries: entries linked to a game",
            True,
            f"{linked:,}/{rows:,} ({pct:.1f}%) resolved to a game_id"
            + ("" if pct >= 95 else " -- run ingest_injuries --resolve-only"),
            warning=pct < 95,
        )
    )

    return results


def check_starters(session: Session) -> list[CheckResult]:
    """Starter-flag coverage and internal consistency.

    Only games from `FIRST_STARTER_SEASON_CHECKED` are examined: the backfill scope
    starts there, so a NULL in 2015 is correct rather than missing.
    """
    filled = (
        session.scalar(
            text(
                "SELECT COUNT(p.started) FROM player_game_stats p "
                "  JOIN games g ON g.game_id = p.game_id WHERE g.season >= :first"
            ).bindparams(first=FIRST_STARTER_SEASON_CHECKED)
        )
        or 0
    )
    if filled == 0:
        return [
            CheckResult(
                "starters: ingested",
                True,
                "not ingested yet -- run ml.data.ingest_starters",
                warning=True,
            )
        ]

    results: list[CheckResult] = []

    # Exactly ten starters per game, five a side. This is the strongest check
    # available: it catches a half-written game, a double-write, and a parse that
    # silently flagged the wrong column, none of which a row count would show.
    wrong = session.execute(
        text(
            """
            SELECT COUNT(*) FROM (
                SELECT p.game_id FROM player_game_stats p
                  JOIN games g ON g.game_id = p.game_id
                 WHERE g.season >= :first AND NOT g.cancelled
                 GROUP BY p.game_id
                HAVING COUNT(*) FILTER (WHERE p.started) <> :per_game
            ) bad
            """
        ).bindparams(first=FIRST_STARTER_SEASON_CHECKED, per_game=STARTERS_PER_GAME)
    ).scalar() or 0
    results.append(
        CheckResult(
            "starters: ten per game",
            wrong == 0,
            f"{wrong} game(s) without exactly {STARTERS_PER_GAME} starters",
        )
    )

    # Unfilled rows are reported rather than forbidden. The two sources genuinely
    # disagree occasionally -- a player with a season-game-log row who is absent from
    # the per-game box score keeps a NULL flag, which is the honest record of "not
    # known" (see apply_starters). One such row existed after the 2026-08-28 backfill.
    total = (
        session.scalar(
            text(
                "SELECT COUNT(*) FROM player_game_stats p "
                "  JOIN games g ON g.game_id = p.game_id WHERE g.season >= :first"
            ).bindparams(first=FIRST_STARTER_SEASON_CHECKED)
        )
        or 0
    )
    unfilled = total - filled
    results.append(
        CheckResult(
            "starters: flags populated",
            True,
            f"{filled:,}/{total:,} rows filled from {FIRST_STARTER_SEASON_CHECKED} "
            f"({unfilled} unfilled -- box score and game log disagree)",
            warning=unfilled > 0,
        )
    )

    return results


def run_checks(session: Session, today: date) -> list[CheckResult]:
    return [
        *check_teams(session),
        *check_players(session),
        *check_game_counts(session, today),
        *check_team_game_counts(session, today),
        *check_game_integrity(session),
        *check_season_dates(session),
        *check_box_scores(session),
        *check_matchups(session),
        *check_injury_reports(session),
        *check_starters(session),
    ]


def render(results: Sequence[CheckResult]) -> str:
    width = max(len(result.name) for result in results)
    lines = [f"[{r.label}] {r.name.ljust(width)}  {r.detail}" for r in results]

    failures = sum(1 for r in results if not r.passed)
    warnings = sum(1 for r in results if r.passed and r.warning)
    lines.append("")
    lines.append(
        f"{len(results)} checks: {len(results) - failures - warnings} passed, "
        f"{warnings} warnings, {failures} failures"
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the ingested raw NBA data.")
    parser.add_argument(
        "--as-of",
        default=None,
        type=date.fromisoformat,
        help="Date used to decide which seasons have finished (default: today)",
    )
    args = parser.parse_args(argv)

    with session_scope() as session:
        results = run_checks(session, args.as_of or nba_today())

    print(render(results))
    return 1 if any(not result.passed for result in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
