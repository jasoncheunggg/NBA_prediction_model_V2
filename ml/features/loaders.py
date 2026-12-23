"""The only door feature code uses to reach the database.

Two rules are enforced here rather than left to the caller to remember:

1. **Cancelled games never come out of this module.** Every public loader builds its
   query from `_played_games()`, which carries the `cancelled IS FALSE` predicate. It
   is not a default argument and there is no flag to turn it off -- a cancelled game
   is stored as a real-looking 0-0 row, so a caller who forgets gets a plausible wrong
   answer rather than an error. Making it structural is the only way to be sure.

2. **History is strictly prior.** `load_team_history` takes a `before` date and emits
   only games played strictly before it. Feature code therefore never has to `.shift()`
   anything to drop the current game -- the frame it receives cannot contain the game
   being predicted in the first place. See "Preventing Data Leakage" in CLAUDE.md.

Neutral-site games are deliberately *not* filtered. They were really played and their
box scores are real, so they belong in rolling statistics. What they must not do is
confer home-court advantage; that is handled in `build_features.py`, not here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd
from sqlalchemy import Select, and_, select
from sqlalchemy.orm import Session, aliased

from app.models.raw import Game, TeamGameStats

# Box score columns carried on every history row. Derived measures (offensive rating,
# pace, net rating) are built on top of these in the feature set proper -- this list is
# the raw material, not the feature list.
BOX_SCORE_COLUMNS: tuple[str, ...] = (
    "points",
    "offensive_rebounds",
    "defensive_rebounds",
    "rebounds",
    "assists",
    "steals",
    "blocks",
    "turnovers",
    "personal_fouls",
    "field_goals_made",
    "field_goals_attempted",
    "three_pointers_made",
    "three_pointers_attempted",
    "free_throws_made",
    "free_throws_attempted",
)

# Columns computed from the opponent's side of the same game. `points_allowed` is what
# every defensive measure is eventually built from.
DERIVED_COLUMNS: tuple[str, ...] = ("points_allowed", "won", "margin")

# Opponent box score columns carried alongside, prefixed `opp_`. These exist for one
# purpose: the possession estimate in `ml/features/ratings.py` averages both teams'
# sides of the game. They are raw material like BOX_SCORE_COLUMNS, not features, and
# are deliberately not rolled -- opponent quality is captured by the ratings built
# from them, not by averaging opponents' box scores directly.
OPPONENT_COLUMNS: tuple[str, ...] = (
    "opp_field_goals_attempted",
    "opp_free_throws_attempted",
    "opp_offensive_rebounds",
    "opp_turnovers",
)

#: Columns a rolling window may be taken over.
ROLLABLE_COLUMNS: tuple[str, ...] = BOX_SCORE_COLUMNS + DERIVED_COLUMNS


@dataclass(frozen=True)
class GameContext:
    """The pre-game facts about the game being predicted.

    Everything here is known before tip-off, which is why scores are absent: this is
    what a forecaster is allowed to see, not the result.
    """

    game_id: str
    season: str
    game_date: date
    season_type: str
    home_team_id: int
    away_team_id: int
    neutral_site: bool


def _played_games() -> Select:
    """Base select over games that were actually played.

    Every public loader in this module starts from this. Do not write a bare
    `select(Game)` elsewhere in `ml/features/` -- see the module docstring.
    """
    return select(Game).where(Game.cancelled.is_(False))


def load_game_context(session: Session, game_id: str) -> GameContext:
    """Look up the game being predicted.

    Raises `LookupError` if the id is unknown *or* refers to a cancelled game. A
    cancelled game has no meaningful forecast -- refusing loudly is better than
    returning features for a game that never happened.
    """
    stmt = _played_games().where(Game.game_id == game_id)
    game = session.execute(stmt).scalar_one_or_none()
    if game is None:
        raise LookupError(
            f"game_id {game_id!r} is not a played game "
            "(unknown id, or the game was cancelled)"
        )
    return GameContext(
        game_id=game.game_id,
        season=game.season,
        game_date=game.game_date,
        season_type=game.season_type,
        home_team_id=game.home_team_id,
        away_team_id=game.away_team_id,
        neutral_site=game.neutral_site,
    )


def load_played_games(
    session: Session,
    *,
    seasons: list[str] | None = None,
) -> pd.DataFrame:
    """Every played game, oldest first, with its pre-game context and final score.

    The bulk counterpart to `load_game_context`, for building a training matrix in one
    pass (`ml/features/training_matrix.py`). It lives here rather than in that module so
    the `cancelled IS FALSE` predicate keeps coming from `_played_games()` -- this module
    is the only door to the database precisely so that filter cannot be forgotten.

    Scores are included, unlike `load_game_context`, because the caller needs them to
    build the training targets. They are outcomes: nothing derived from them may become
    a feature.
    """
    stmt = (
        _played_games()
        .with_only_columns(
            Game.game_id,
            Game.season,
            Game.game_date,
            Game.season_type,
            Game.home_team_id,
            Game.away_team_id,
            Game.neutral_site,
            Game.home_score,
            Game.away_score,
        )
        .order_by(Game.game_date, Game.game_id)
    )
    if seasons:
        stmt = stmt.where(Game.season.in_(seasons))
    return pd.read_sql(stmt, session.connection())


def load_team_history(
    session: Session,
    team_id: int,
    *,
    before: date,
    season: str | None = None,
    since: date | None = None,
) -> pd.DataFrame:
    """Every game `team_id` played strictly before `before`, oldest first.

    Args:
        before: exclusive upper bound on `game_date`. Strict on purpose -- a game
            played on the same date as the one being predicted is not usable, since
            tip-off times are not stored and same-day ordering is unknowable.
        season: restrict to one season, for season-to-date measures.
        since: inclusive lower bound, for bounding how far back a query reads.

    Returns a frame with one row per game, carrying the team's own box score plus
    `points_allowed`, `won` and `margin` derived from the opponent's row. Empty (with
    the right columns) when the team has no prior games -- an October opener, or a
    team's first season in the data.

    Note the join to `team_game_stats` is inner: a played game with no box score rows
    would be absent from history entirely. That is currently vacuous -- `validate.py`
    holds box score coverage at 100% of played games -- but if a future backfill lands
    games ahead of their box scores, this silently shortens history rather than
    failing. The coverage check is what keeps that honest.
    """
    own = aliased(TeamGameStats)
    opp = aliased(TeamGameStats)

    columns = [
        Game.game_id,
        Game.game_date,
        Game.season,
        Game.season_type,
        Game.neutral_site,
        (Game.home_team_id == team_id).label("is_home"),
        *[getattr(own, name).label(name) for name in BOX_SCORE_COLUMNS],
        opp.points.label("points_allowed"),
        *[
            getattr(opp, name.removeprefix("opp_")).label(name)
            for name in OPPONENT_COLUMNS
        ],
    ]

    stmt = (
        _played_games()
        .with_only_columns(*columns)
        .join(own, and_(own.game_id == Game.game_id, own.team_id == team_id))
        .join(opp, and_(opp.game_id == Game.game_id, opp.team_id != team_id))
        .where(Game.game_date < before)
        .order_by(Game.game_date, Game.game_id)
    )
    if season is not None:
        stmt = stmt.where(Game.season == season)
    if since is not None:
        stmt = stmt.where(Game.game_date >= since)

    frame = pd.read_sql(stmt, session.connection())

    if frame.empty:
        # Give callers a correctly-shaped empty frame so rolling code can run
        # unconditionally and produce NaN, rather than branching on emptiness.
        return _empty_history()

    frame["margin"] = frame["points"] - frame["points_allowed"]
    frame["won"] = (frame["margin"] > 0).astype(float)
    return frame


def _empty_history() -> pd.DataFrame:
    columns = [
        "game_id",
        "game_date",
        "season",
        "season_type",
        "neutral_site",
        "is_home",
        *ROLLABLE_COLUMNS,
        *OPPONENT_COLUMNS,
    ]
    return pd.DataFrame({name: pd.Series(dtype="float64") for name in columns})


#: Statuses the NBA injury report uses, ordered from least to most likely to play.
#: Ordinal rather than one-hot because the ladder is real and monotonic, measured on
#: the 2019-20+ backfill: Out 0.2% played, Doubtful 2.3%, Questionable 50.5%,
#: Available 80.3%, Probable 91.3%. A tree can split an ordinal at any threshold, and
#: the encoding tells it the order rather than making it rediscover it.
INJURY_STATUS_ORDER: dict[str, int] = {
    "Out": 0,
    "Doubtful": 1,
    "Questionable": 2,
    "Available": 3,
    "Probable": 4,
}

#: What a player with no report entry gets. **Absence is a signal, not a gap**: the
#: report lists only players with something to declare, so most player-games have no
#: entry. Encoding that as NaN would discard the most common case.
#:
#: Placed between Questionable and Available, which is where it was *measured* rather
#: than where intuition puts it. Against a roster-based candidate pool for 2024-25:
#: Out 0.2% played, Doubtful 1.7%, Questionable 47.4%, **no entry 59.6%**, Available
#: 81.9%, Probable 91.6%. It sits below Available because "nothing to declare" covers
#: both rotation regulars and healthy deep-bench players who simply do not get
#: minutes -- being unlisted says a player is not hurt, not that he plays.
#:
#: The placement holds under the tighter pool the model actually trains on
#: (`availability.build_candidate_pool`, 30-day lookback): Questionable 47.5%, no
#: entry 79.1%, Available 81.2%, Probable 90.9%. The gap to Available narrows sharply
#: once deep-bench players are excluded from the pool -- unlisted players in a real
#: rotation are nearly as likely to play as declared-available ones -- but the order
#: is unchanged, which is what the encoding depends on.
#:
#: The value is a half-step so the listed ladder keeps its integer spacing and no
#: real status has to be renumbered if this is ever re-measured.
NO_ENTRY_STATUS = 2.5

#: NBA tip-offs run from noon to late evening, and `game_time_et` is a 12-hour clock
#: with no meridiem -- "07:00 (ET)" is 7pm. Every observed value falls in hours 1..12
#: (checked across all 30 distinct values in the backfill), so 12 means noon and
#: everything else is PM. Parsing these naively as 24-hour times would place an
#: evening game at 7am, before the morning report, and silently discard every entry
#: for it.
_NOON_HOUR = 12


def parse_tipoff_hour(game_time_et: str | None) -> int | None:
    """`"07:00 (ET)"` -> 19. Returns None if unparseable.

    Returns the hour on a 24-hour clock so it can be compared with a report's
    publish timestamp. See `_NOON_HOUR` for why the meridiem is inferred rather than
    read: the source does not record it.
    """
    if not game_time_et:
        return None
    head = str(game_time_et).strip().split(":")[0].strip()
    if not head.isdigit():
        return None
    hour = int(head)
    if not 1 <= hour <= 12:
        return None
    return hour if hour == _NOON_HOUR else hour + 12


def parse_tipoff_minutes(game_time_et: str | None) -> float:
    """`"07:30 (ET)"` -> 1170, minutes after midnight. NaN if unparseable."""
    hour = parse_tipoff_hour(game_time_et)
    minute = str(game_time_et).split(":")[1][:2] if hour is not None and ":" in str(game_time_et) else ""
    return hour * 60.0 + int(minute) if minute.isdigit() else float("nan")


def load_injury_status(
    session: Session,
    *,
    seasons: list[str] | None = None,
    slate_date: date | None = None,
    cutoffs: dict[str, pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Pre-game reported status per (game, player), from the latest valid report.

    Returns `game_id, player_id, team_id, status, status_rank, hours_before_tipoff`.

    **The point-in-time bound is enforced here, not by the caller.** A report edition
    is usable for a game only if it was published strictly before that game's
    tip-off, and this returns the latest edition satisfying that. Raw storage
    deliberately keeps every edition, including ones published after an early game
    started (see `raw.py`), so without this filter a feature could describe a game
    using information from after it began -- the exact failure "Preventing Data
    Leakage" exists to stop.

    Players with no entry are **not** returned. Absence means the report had nothing
    to declare about them, which callers should encode as `NO_ENTRY_STATUS` rather
    than as missing; `load_injury_status` cannot do it here because it does not know
    the full roster.
    """
    from app.models import InjuryReportEntry, ScheduledGame

    schedule = aliased(ScheduledGame)
    # An upcoming game has no `games` row, so match it by date and team instead.
    if slate_date is None:
        source, matched = Game, Game.game_id == InjuryReportEntry.game_id
    else:
        source, matched = ScheduledGame, and_(
            ScheduledGame.game_date == InjuryReportEntry.game_date,
            InjuryReportEntry.team_id.in_(
                [ScheduledGame.home_team_id, ScheduledGame.away_team_id]
            ),
        )

    stmt = (
        select(
            source.game_id,
            InjuryReportEntry.player_id,
            InjuryReportEntry.team_id,
            InjuryReportEntry.status,
            InjuryReportEntry.report_timestamp,
            InjuryReportEntry.game_time_et,
            source.game_date,
            source.season,
            schedule.tipoff_et,
        )
        .join(source, matched)
        .outerjoin(schedule, schedule.game_id == source.game_id)
        .where(
            InjuryReportEntry.player_id.is_not(None),
            InjuryReportEntry.team_submitted.is_(True),
            InjuryReportEntry.status.is_not(None),
        )
    )
    if slate_date is not None:
        stmt = stmt.where(ScheduledGame.game_date == slate_date)
    else:
        stmt = stmt.where(Game.cancelled.is_(False))
        if seasons:
            stmt = stmt.where(Game.season.in_(seasons))

    frame = pd.read_sql(stmt, session.connection())
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "game_id", "player_id", "team_id", "status", "status_rank",
                "hours_before_tipoff",
            ]
        )

    # The schedule's tip-off wins where we have it (2026-27 on). The report's clock has no
    # AM/PM, and a 10:30 AM London game read as 10:30 PM would let in post-tip reports.
    minutes = frame["game_time_et"].map(parse_tipoff_minutes)
    tipoff = pd.to_datetime(frame["tipoff_et"]).fillna(
        pd.to_datetime(frame["game_date"]) + pd.to_timedelta(minutes, unit="min")
    )
    published = pd.to_datetime(frame["report_timestamp"])

    # Strictly before tip-off. Rows with an unparseable tip-off are dropped rather
    # than assumed safe -- an unknown start time cannot be shown to precede anything.
    frame = frame.assign(
        _tipoff=tipoff,
        hours_before_tipoff=(tipoff - published).dt.total_seconds() / 3600.0,
    )
    frame = frame[frame["hours_before_tipoff"] > 0]
    if cutoffs:
        # For comparing with a bookmaker price taken at a known time: later reports would
        # give the model news the price did not contain.
        limit = pd.to_datetime(frame["game_id"].map(cutoffs))
        frame = frame[limit.isna() | (pd.to_datetime(frame["report_timestamp"]) <= limit)]
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "game_id", "player_id", "team_id", "status", "status_rank",
                "hours_before_tipoff",
            ]
        )

    # Latest usable edition per (game, player).
    frame = (
        frame.sort_values("report_timestamp")
        .groupby(["game_id", "player_id"], as_index=False)
        .last()
    )
    frame["status_rank"] = frame["status"].map(INJURY_STATUS_ORDER)
    return frame[
        ["game_id", "player_id", "team_id", "status", "status_rank", "hours_before_tipoff"]
    ]


#: Per-player box score columns carried into history. `minutes` and `started` lead
#: because the availability model is about those two; the rest support the Week 12
#: statline models that reuse this loader.
PLAYER_BOX_COLUMNS: tuple[str, ...] = (
    "minutes",
    "started",
    "points",
    "rebounds",
    "assists",
    "steals",
    "blocks",
    "turnovers",
    "field_goals_made",
    "field_goals_attempted",
    "three_pointers_made",
    "three_pointers_attempted",
    "free_throws_made",
    "free_throws_attempted",
    "plus_minus",
)


def load_player_history(
    session: Session,
    player_id: int,
    *,
    before: date,
    season: str | None = None,
    since: date | None = None,
) -> pd.DataFrame:
    """Every game `player_id` **appeared in** strictly before `before`, oldest first.

    The player-grain twin of `load_team_history`, and the same two rules apply: the
    bound is strict, and cancelled games can never come out.

    **"Appeared in" is the load-bearing difference.** `player_game_stats` holds a row
    only for players who actually played, so this frame is a list of appearances, not
    of team games. Two consequences the caller must not forget, both named in
    CLAUDE.md's player-grain note:

    - A "last 10 games" window means the player's last 10 *appearances*, which may
      span far more calendar time than a team's last 10 games. `days_rest` is
      therefore returned per row, computed from the gap between appearances, so
      staleness is visible rather than implied by position in the frame.
    - Absence from this frame does not mean the player was unavailable. He may have
      been a healthy scratch, or not yet on the roster. Anything that needs "was he
      available and did not play" must get that from the injury report, which is the
      only pre-game source for it.

    Returns one row per appearance with the player's box score, his team and opponent
    for that game, and `days_rest`. Empty (correctly shaped) when there is no prior
    appearance -- a debut, or a player's first season in the data.
    """
    from app.models.raw import PlayerGameStats

    own = aliased(PlayerGameStats)

    stmt = (
        _played_games()
        .with_only_columns(
            Game.game_id,
            Game.game_date,
            Game.season,
            Game.season_type,
            own.team_id,
            (Game.home_team_id == own.team_id).label("is_home"),
            *[getattr(own, name).label(name) for name in PLAYER_BOX_COLUMNS],
        )
        .join(own, and_(own.game_id == Game.game_id, own.player_id == player_id))
        .where(Game.game_date < before)
        .order_by(Game.game_date, Game.game_id)
    )
    if season is not None:
        stmt = stmt.where(Game.season == season)
    if since is not None:
        stmt = stmt.where(Game.game_date >= since)

    frame = pd.read_sql(stmt, session.connection())
    if frame.empty:
        return _empty_player_history()

    # Gap since the previous *appearance*, not since the team's previous game. NaN on
    # the first row: there is no prior appearance to measure from, and a filled-in
    # zero would read as "played yesterday".
    dates = pd.to_datetime(frame["game_date"])
    frame["days_rest"] = dates.diff().dt.days
    return frame


def _empty_player_history() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "game_id",
            "game_date",
            "season",
            "season_type",
            "team_id",
            "is_home",
            *PLAYER_BOX_COLUMNS,
            "days_rest",
        ]
    )
