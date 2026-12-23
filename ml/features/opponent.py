"""Features describing tonight's opponent. Every one is known before tip-off.

Three groups, kept separate so each can be tested, and dropped, on its own:

- `TEAM_DEFENCE`: the opponent's rolling defence this season.
- `VERSUS_OPPONENT`: how the player did against this team in earlier meetings.
- `TRACKED_DEFENDERS`: last season's tracked matchups against the defenders the
  opponent is expected to play tonight.

**Tracked matchups are season totals**, so the current season's total contains games
after the one being predicted. Only the PREVIOUS season is ever read here.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from ml.data.utils.seasons import format_season, parse_season
from ml.features.ratings import add_rating_columns
from ml.features.windows import feature_names, rolling_means_frame_inclusive

STATS: Final = ("points", "rebounds", "assists", "three_pointers_made")

# ------------------------------------------------------------------ team defence

DEFENCE_COLUMNS: Final = (
    "def_rating", "pace", "points_allowed", "opp_rebounds", "opp_assists",
    "opp_three_pointers_made", "opp_three_pointers_attempted",
)
TEAM_DEFENCE: Final = tuple(f"opp_def_{n}" for n in feature_names(DEFENCE_COLUMNS))


def load_team_defence_log(session: Session, *, since_season: str) -> pd.DataFrame:
    """One row per team per played game: its own box score beside the opponent's."""
    frame = pd.read_sql(
        text(
            """
            SELECT g.game_id, g.game_date, g.season, own.team_id,
                   own.points, own.field_goals_attempted, own.offensive_rebounds,
                   own.turnovers, own.free_throws_attempted,
                   opp.points AS points_allowed,
                   opp.field_goals_attempted AS opp_field_goals_attempted,
                   opp.offensive_rebounds AS opp_offensive_rebounds,
                   opp.turnovers AS opp_turnovers,
                   opp.free_throws_attempted AS opp_free_throws_attempted,
                   opp.rebounds AS opp_rebounds, opp.assists AS opp_assists,
                   opp.three_pointers_made AS opp_three_pointers_made,
                   opp.three_pointers_attempted AS opp_three_pointers_attempted
              FROM games g
              JOIN team_game_stats own ON own.game_id = g.game_id
              JOIN team_game_stats opp ON opp.game_id = g.game_id
                                      AND opp.team_id <> own.team_id
             WHERE NOT g.cancelled AND g.season >= :since
             ORDER BY g.game_date, g.game_id
            """
        ).bindparams(since=since_season),
        session.connection(),
    )
    return add_rating_columns(frame)


def add_team_defence(rows: pd.DataFrame, log: pd.DataFrame) -> pd.DataFrame:
    """The opponent's windows as of its last game strictly before each row's game.

    Windows restart every season: last April's defence is a different roster. So the
    first games of a season are NaN rather than stale.
    """
    pieces = []
    for (team_id, season), group in log.groupby(["team_id", "season"], sort=False):
        rolled = rolling_means_frame_inclusive(group, DEFENCE_COLUMNS).add_prefix("opp_def_")
        pieces.append(
            rolled.assign(
                opponent_id=team_id, season=season,
                _asof=pd.to_datetime(group["game_date"]).to_numpy(),
            )
        )
    return _asof_join(rows, pd.concat(pieces, ignore_index=True), ["opponent_id", "season"])


# ---------------------------------------------------------- player vs this opponent

#: Meetings counted. Old meetings describe a different roster on both sides.
MEETINGS: Final = 10
#: His own form going into each meeting, which the meeting is compared against.
BASELINE_GAMES: Final = 20
VERSUS_OPPONENT: Final = ("vs_opp_meetings",) + tuple(f"vs_opp_{s}_diff" for s in STATS)


def load_player_log(session: Session, player_ids: list[int] | None = None) -> pd.DataFrame:
    """Every appearance since 2004-05 with the opponent faced."""
    only = "AND p.player_id = ANY(:ids)" if player_ids is not None else ""
    stmt = text(
        f"""
        SELECT p.player_id, g.game_id, g.game_date, g.season,
               CASE WHEN g.home_team_id = p.team_id THEN g.away_team_id
                    ELSE g.home_team_id END AS opponent_id,
               p.points, p.rebounds, p.assists, p.three_pointers_made
          FROM player_game_stats p JOIN games g ON g.game_id = p.game_id
         WHERE NOT g.cancelled {only}
         ORDER BY g.game_date, g.game_id
        """
    )
    if player_ids is not None:
        stmt = stmt.bindparams(ids=[int(i) for i in player_ids])
    return pd.read_sql(stmt, session.connection())


def add_versus_opponent(rows: pd.DataFrame, log: pd.DataFrame) -> pd.DataFrame:
    """How much he beat or missed his own form in the last meetings. NaN with none.

    Compared with his form *at the time*: a raw average against this team would mostly
    say whether those meetings fell early or late in his career.
    """
    log = log.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    stats = log[list(STATS)].astype("float64")
    by_player = stats.groupby(log["player_id"])
    form = by_player.transform(
        lambda s: s.shift(1).rolling(BASELINE_GAMES, min_periods=5).mean()
    )
    diff = stats - form
    keys = [log["player_id"], log["opponent_id"]]
    state = (
        diff.groupby(keys)
        .transform(lambda s: s.rolling(MEETINGS, min_periods=1).mean())
        .rename(columns=lambda s: f"vs_opp_{s}_diff")
    )
    state["vs_opp_meetings"] = log.groupby(["player_id", "opponent_id"]).cumcount() + 1.0
    state["player_id"], state["opponent_id"] = log["player_id"], log["opponent_id"]
    state["_asof"] = pd.to_datetime(log["game_date"])
    return _asof_join(rows, state, ["player_id", "opponent_id"])


# --------------------------------------------------------------- tracked defenders

_TRACKED: Final = {
    "points": "player_points",
    "assists": "assists",
    "three_pointers_made": "three_pointers_made",
}
TRACKED_DEFENDERS: Final = (
    ("prior_matchup_poss",)
    + tuple(f"prior_matchup_{s}_edge" for s in _TRACKED)
    + tuple(f"opp_defenders_{s}_edge" for s in _TRACKED)
)


def load_tracked(session: Session) -> pd.DataFrame:
    return pd.read_sql(
        text(
            """
            SELECT season, off_player_id AS player_id, def_player_id AS defender_id,
                   partial_possessions AS poss, player_points AS points, assists,
                   three_pointers_made
              FROM player_matchups
             WHERE season_type = 'regular' AND partial_possessions > 0
            """
        ),
        session.connection(),
    )


def add_tracked_defenders(
    rows: pd.DataFrame, pool: pd.DataFrame, tracked: pd.DataFrame
) -> pd.DataFrame:
    """Last season's matchups against the defenders expected to play tonight.

    `*_edge` is per 100 possessions relative to the scorer's own average, so a defender
    who mostly guards stars is not marked down for it.

    - `prior_matchup_*`: this player against these defenders.
    - `opp_defenders_*`: these defenders against everybody.

    Defenders are weighted by their *expected* minutes, never by who actually played.
    """
    rows = rows.reset_index(drop=True)
    before = {s: format_season(parse_season(s) - 1) for s in rows["season"].unique()}

    tracked = tracked[tracked["season"].isin(before.values())].copy()
    own = tracked.groupby(["season", "player_id"])[["poss", *_TRACKED]].transform("sum")
    for stat in _TRACKED:  # what he did beyond his own rate over those possessions
        tracked[f"{stat}_extra"] = tracked[stat] - tracked["poss"] * own[stat] / own["poss"]
    extras = [f"{s}_extra" for s in _TRACKED]

    defence = pool.loc[
        pool["expected_minutes"] > 0,
        ["game_id", "team_id", "season", "player_id", "expected_minutes"],
    ].rename(columns={"team_id": "opponent_id", "player_id": "defender_id"})
    defence["season"] = defence["season"].map(before)

    # These defenders against everybody.
    quality = tracked.groupby(["season", "defender_id"], as_index=False)[["poss", *extras]].sum()
    merged = defence.merge(quality, on=["season", "defender_id"])
    out = pd.DataFrame({"w": merged["expected_minutes"]})
    for stat in _TRACKED:
        out[f"opp_defenders_{stat}_edge"] = (
            100 * merged[f"{stat}_extra"] / merged["poss"] * out["w"]
        )
    grouped = out.groupby([merged["game_id"], merged["opponent_id"]]).sum()
    team = grouped.drop(columns="w").div(grouped["w"], axis=0).reset_index()

    # This player against these defenders. Shares of a 48-minute night as weights.
    keyed = rows[["game_id", "opponent_id", "player_id"]].assign(_row=rows.index)
    keyed["season"] = rows["season"].map(before)
    pairs = keyed.merge(
        tracked, on=["season", "player_id"]
    ).merge(
        defence.drop(columns="season"), on=["game_id", "opponent_id", "defender_id"]
    )
    share = pairs["expected_minutes"] / 48.0
    weighted = pairs[["poss", *extras]].mul(share, axis=0).groupby(pairs["_row"]).sum()
    pair = pd.DataFrame({"prior_matchup_poss": weighted["poss"]})
    for stat in _TRACKED:
        pair[f"prior_matchup_{stat}_edge"] = 100 * weighted[f"{stat}_extra"] / weighted["poss"]

    return rows.join(pair).merge(team, on=["game_id", "opponent_id"], how="left")


def _asof_join(rows: pd.DataFrame, state: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Attach the latest `state` strictly before each row's game date."""
    rows = rows.assign(game_date=pd.to_datetime(rows["game_date"]))
    return pd.merge_asof(
        rows.sort_values("game_date", kind="stable"),
        state.sort_values("_asof", kind="stable"),
        left_on="game_date", right_on="_asof", by=by,
        direction="backward", allow_exact_matches=False,
    ).drop(columns="_asof")


GROUPS: Final = {
    "team_defence": TEAM_DEFENCE,
    "versus_opponent": VERSUS_OPPONENT,
    "tracked_defenders": TRACKED_DEFENDERS,
}


def add_opponent_features(session: Session, rows: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    """All three groups. `pool` must hold every candidate of the games in `rows`."""
    from ml.features.availability import HISTORY_FROM_SEASON

    ids = rows["player_id"].unique().tolist()
    rows = add_team_defence(rows, load_team_defence_log(session, since_season=HISTORY_FROM_SEASON))
    rows = add_versus_opponent(rows, load_player_log(session, ids))
    return add_tracked_defenders(rows, pool, load_tracked(session))
