"""Who was plausibly available for a game, and did they play?

The availability model needs rows for players who *did not* play, and those rows do
not exist anywhere: `player_game_stats` holds one row per appearance, so a
did-not-play is an absence rather than a record. The training set therefore has to be
constructed -- a candidate pool per game, labelled by whether each candidate appears
in the box score.

**Both sources of the pool are strictly pre-game, and that is the whole design.**

1. *Players who appeared for the team before this game.* Point-in-time by
   construction. Fails only at the start of a season, when nobody has appeared yet.
2. *Players named on this game's injury report.* Published before tip-off (the bound
   is enforced by `loaders.load_injury_status`), and it covers exactly the case the
   first source misses: opening night, and a player acquired since his last
   appearance.

A season-wide roster would be simpler and is wrong. 539 player-seasons in the
ingested data span more than one team, so "appeared for this team this season" would
place a February trade acquisition on his new team's roster in October -- a feature
built from the future, which is the failure "Preventing Data Leakage" exists to stop.

The pool is a *plausible* roster, not the official one. It will include a player who
was waived last week and exclude a two-way call-up who has never appeared and is not
on the report. That imprecision is acknowledged rather than hidden: the model learns
from it, and `unavailable_rate` below reports how much of the pool is noise.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from ml.data.utils.seasons import nba_today
from ml.features.loaders import (
    INJURY_STATUS_ORDER,
    NO_ENTRY_STATUS,
    load_injury_status,
)

#: How far back a player's appearance keeps him in a team's pool. A player who last
#: appeared for a team two months ago has almost certainly moved on; one who appeared
#: last week is plausibly still there. Chosen to be generous rather than tight -- the
#: cost of an extra candidate is a row the model learns to score low, while the cost
#: of a missing candidate is a training example that never exists.
ROSTER_LOOKBACK_DAYS = 30

#: Where player history starts, for training and serving alike. The `_season` windows and
#: `appearances_to_date` accumulate from here, so a different start would change what the
#: columns mean. Not derived from the pool: a one-night slate must see the same history.
HISTORY_FROM_SEASON = "2019-20"


def build_candidate_pool(
    session: Session,
    *,
    seasons: list[str] | None = None,
    slate_date: date | None = None,
) -> pd.DataFrame:
    """One row per (game, team, player) plausibly available, with a `played` label.

    Give `seasons` for played games (training), or `slate_date` for the games scheduled
    on that date, whether or not they have been played. Both go through the same query
    so that tonight's rows cannot be built differently from the training rows.

    Returns `game_id, game_date, season, team_id, opponent_id, is_home, player_id,
    played, minutes`, where
    `played` is 1.0 when the player appears in that game's box score and 0.0
    otherwise, and `minutes` is his actual minutes or 0.0.

    **`played` and `minutes` are outcomes, never features.** They are the targets.
    Anything predicting them must use only the pre-game columns joined in by
    `add_injury_features`.
    """
    if (seasons is None) == (slate_date is None):
        raise ValueError("give exactly one of seasons or slate_date")

    # Source 1: appeared for this team recently, strictly before this game.
    recent = f"""
        SELECT DISTINCT gt.*, pgs.player_id
          FROM game_teams gt
          JOIN player_game_stats pgs ON pgs.team_id = gt.team_id
          JOIN games pg ON pg.game_id = pgs.game_id
         WHERE pg.game_date < gt.game_date
           AND pg.game_date >= gt.game_date - INTERVAL '{ROSTER_LOOKBACK_DAYS} days'"""

    if slate_date is None:
        scoped = """
        SELECT game_id, game_date, season, home_team_id, away_team_id, neutral_site
          FROM games WHERE season = ANY(:seasons) AND NOT cancelled"""
        params: dict = {"seasons": list(seasons or [])}
        # Resolved once the game is in `games`.
        report_match = "e.game_id = gt.game_id"
    else:
        scoped = """
        SELECT game_id, game_date, season, home_team_id, away_team_id, neutral_site
          FROM scheduled_games WHERE game_date = :slate_date"""
        params = {"slate_date": slate_date}
        # `game_id` is still NULL for an unplayed game. A team plays at most once a day.
        report_match = "e.game_date = gt.game_date"
        # Tonight's team is known, so use it: a traded player's last appearance was for
        # his old team. Never for a played date, where today's rosters are the future.
        if slate_date >= nba_today() and session.scalar(
            text("SELECT EXISTS (SELECT 1 FROM current_rosters)")
        ):
            recent = """
        SELECT DISTINCT gt.*, r.player_id
          FROM game_teams gt JOIN current_rosters r ON r.team_id = gt.team_id"""

    sql = f"""
    WITH scoped AS ({scoped}
    ),
    game_teams AS (
        SELECT game_id, game_date, season, home_team_id AS team_id,
               away_team_id AS opponent_id,
               CASE WHEN neutral_site THEN 0.0 ELSE 1.0 END AS is_home FROM scoped
        UNION ALL
        SELECT game_id, game_date, season, away_team_id, home_team_id, 0.0 FROM scoped
    ),
    recent AS ({recent}
    ),
    -- Source 2: named on this game's injury report, which is published pre-game.
    reported AS (
        SELECT DISTINCT gt.*, e.player_id
          FROM game_teams gt
          JOIN injury_report_entries e
            ON {report_match} AND e.team_id = gt.team_id
         WHERE e.player_id IS NOT NULL AND e.team_submitted
    ),
    pool AS (
        SELECT *, false AS report_only FROM recent
        UNION ALL
        (SELECT *, true FROM reported EXCEPT SELECT *, true FROM recent)
    )
    SELECT p.game_id, p.game_date, p.season, p.team_id, p.opponent_id, p.is_home,
           p.player_id, p.report_only,
           CASE WHEN pgs.player_id IS NULL THEN 0.0 ELSE 1.0 END AS played,
           COALESCE(pgs.minutes, 0.0) AS minutes
      FROM pool p
      -- Matched on team as well as player, which is not redundant: a player traded
      -- between two clubs can sit in *both* pools when they meet, and matching on
      -- player alone would label him as having played for the team he left. 34 of
      -- 46,022 rows in 2024-25, all correct only because of this clause.
      LEFT JOIN player_game_stats pgs
             ON pgs.game_id = p.game_id AND pgs.player_id = p.player_id
            AND pgs.team_id = p.team_id
     ORDER BY p.game_date, p.game_id, p.team_id, p.player_id
    """
    return pd.read_sql(text(sql).bindparams(**params), session.connection())


def add_injury_features(
    session: Session,
    pool: pd.DataFrame,
    *,
    seasons: list[str] | None = None,
    slate_date: date | None = None,
    cutoffs: dict | None = None,
) -> pd.DataFrame:
    """Join pre-game reported status onto a candidate pool.

    Adds `status`, `status_rank` and `hours_before_tipoff`. A candidate with no entry
    gets `status_rank = NO_ENTRY_STATUS` and a null status, because absence from the
    report is a signal in its own right rather than a missing value -- see
    `loaders.NO_ENTRY_STATUS` for where that value came from and why it is not the
    top of the ladder.
    """
    status = load_injury_status(
        session, seasons=seasons, slate_date=slate_date, cutoffs=cutoffs
    )
    if status.empty:
        pool = pool[~pool["report_only"]].drop(columns="report_only")
        return pool.assign(
            status=None, status_rank=NO_ENTRY_STATUS, hours_before_tipoff=float("nan")
        )

    # Joined on team too, for the same reason the label is: a traded player can be
    # in both teams' pools for one game, and each row must carry the status the team
    # that listed him reported.
    merged = pool.merge(
        status[
            ["game_id", "player_id", "team_id", "status", "status_rank",
             "hours_before_tipoff"]
        ],
        on=["game_id", "player_id", "team_id"],
        how="left",
        validate="one_to_one",
    )
    # The pool query sees every report edition, but `status` only those published before
    # tip-off. A player known solely from a later edition was not knowable: drop him.
    merged = merged[~merged["report_only"] | merged["status"].notna()]
    merged = merged.drop(columns="report_only").reset_index(drop=True)
    merged["status_rank"] = merged["status_rank"].fillna(NO_ENTRY_STATUS)
    return merged


def unavailable_rate(pool: pd.DataFrame) -> dict[str, float]:
    """Summary of how much of the pool is noise, for judging the pool itself.

    A pool that is mostly did-not-plays is too wide to learn from; one that is almost
    all appearances is not teaching the model anything about absence. Reported rather
    than asserted, since the right width is an empirical question.
    """
    if pool.empty:
        return {"rows": 0.0, "played_rate": float("nan"), "rows_per_team_game": float("nan")}

    team_games = pool.groupby(["game_id", "team_id"], sort=False).ngroups
    return {
        "rows": float(len(pool)),
        "played_rate": float(pool["played"].mean()),
        "rows_per_team_game": float(len(pool) / team_games) if team_games else float("nan"),
    }


#: Player columns rolled into availability features. Deliberately short: this model
#: predicts whether a player is on the floor and for how long, so it wants his usual
#: workload and role, not his scoring profile. The Week 12 statline models reuse
#: `loaders.load_player_history` and can roll whatever else they need.
AVAILABILITY_ROLL_COLUMNS: tuple[str, ...] = ("minutes", "started")


def _appearance_features(appearances: pd.DataFrame) -> pd.DataFrame:
    """Per-appearance rolling state, inclusive of the appearance itself.

    Inclusive because these rows are looked up by date, not by position: a pool row
    for a game the player missed has no row of his own to read, so it takes the state
    left behind by his last appearance before it. See
    `windows.rolling_means_frame_inclusive`.
    """
    from ml.features.windows import rolling_means_frame_inclusive

    pieces: list[pd.DataFrame] = []
    for player_id, group in appearances.groupby("player_id", sort=False):
        group = group.sort_values(["game_date", "game_id"])
        rolled = rolling_means_frame_inclusive(
            group, AVAILABILITY_ROLL_COLUMNS, require_full_window=False
        )
        rolled = rolled.assign(
            player_id=player_id,
            game_date=group["game_date"].to_numpy(),
            # Appearance count to date: a durability signal that rolling means cannot
            # express, since a mean says nothing about how many games it came from.
            appearances_to_date=range(1, len(group) + 1),
        )
        pieces.append(rolled)

    if not pieces:
        return pd.DataFrame()
    return pd.concat(pieces, ignore_index=True).sort_values(["game_date", "player_id"])


def add_player_features(session: Session, pool: pd.DataFrame) -> pd.DataFrame:
    """Join each candidate's pre-game rolling state onto the pool.

    **Every feature here is read as of the player's last appearance strictly before
    the game.** That is what `merge_asof(..., allow_exact_matches=False)` enforces: a
    game on date D can only see appearances dated before D, never D itself. The bound
    is strict for the same reason `load_team_history`'s is -- tip-off times are not
    stored, so same-day ordering is unknowable.

    Adds the rolled columns plus:

    - `days_since_last_appearance` -- the strongest availability signal that is not
      the injury report itself. A player who has not appeared in two weeks is
      probably hurt, whether or not anyone filed a form saying so.
    - `appearances_to_date` -- how many games back the rolling means are drawn from,
      so a 5-game mean built from a debut week is distinguishable from a settled one.

    Players with no prior appearance at all keep NaN across these columns. That is the
    honest encoding: a debutant has no workload history, and CLAUDE.md's
    missing-means-missing rule says an imputed number would be indistinguishable from
    an observed one.
    """
    if pool.empty:
        return pool

    appearances = pd.read_sql(
        text(
            """
            SELECT pgs.player_id, g.game_date, g.game_id,
                   pgs.minutes, pgs.started::int AS started
              FROM player_game_stats pgs
              JOIN games g ON g.game_id = pgs.game_id
             WHERE NOT g.cancelled
               AND g.season >= :first_season
               AND g.game_date <= :last
             ORDER BY g.game_date, g.game_id
            """
        ).bindparams(
            first_season=HISTORY_FROM_SEASON, last=pd.to_datetime(pool["game_date"]).max().date()
        ),
        session.connection(),
    )
    if appearances.empty:
        return pool

    features = _appearance_features(appearances)
    if features.empty:
        return pool

    left = pool.copy()
    left["game_date"] = pd.to_datetime(left["game_date"])
    features["game_date"] = pd.to_datetime(features["game_date"])
    features = features.rename(columns={"game_date": "last_appearance_date"})
    features["_asof"] = features["last_appearance_date"]

    merged = pd.merge_asof(
        left.sort_values("game_date"),
        features.sort_values("_asof"),
        left_on="game_date",
        right_on="_asof",
        by="player_id",
        direction="backward",
        allow_exact_matches=False,  # strictly before the game being predicted
    )
    merged["days_since_last_appearance"] = (
        merged["game_date"] - merged["last_appearance_date"]
    ).dt.days
    return merged.drop(columns=["_asof", "last_appearance_date"])
