"""Queries behind the matchup panel. History for display, never a model input.

The model may not read this season's tracked totals (see CLAUDE.md); this page may.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session


def _read(session: Session, sql: str, **params) -> pd.DataFrame:
    return pd.read_sql(text(sql).bindparams(**params), session.connection())


def games_against(session: Session, player_id: int, opponent_id: int, day: date) -> pd.DataFrame:
    """Every earlier meeting, newest first."""
    return _read(
        session,
        """
        SELECT g.game_date, g.season, g.season_type, (g.home_team_id = s.team_id) AS is_home,
               t.abbreviation AS team, s.minutes, s.points, s.rebounds, s.assists,
               s.three_pointers_made, s.field_goals_made, s.field_goals_attempted
          FROM player_game_stats s
          JOIN games g USING (game_id) JOIN teams t ON t.team_id = s.team_id
         WHERE s.player_id = :player AND g.game_date < :day AND NOT g.cancelled
           AND s.team_id <> :opponent AND :opponent IN (g.home_team_id, g.away_team_id)
         ORDER BY g.game_date DESC
        """,
        player=player_id, opponent=opponent_id, day=day,
    )


def averages(games: pd.DataFrame) -> dict | None:
    if games.empty:
        return None
    columns = ["minutes", "points", "rebounds", "assists", "three_pointers_made"]
    return {"games": len(games), **games[columns].mean().round(1).to_dict()}


def season_averages(session: Session, player_id: int, season: str, day: date) -> dict | None:
    return averages(
        _read(
            session,
            """
            SELECT s.minutes, s.points, s.rebounds, s.assists, s.three_pointers_made
              FROM player_game_stats s JOIN games g USING (game_id)
             WHERE s.player_id = :player AND g.season = :season AND g.game_date < :day
               AND NOT g.cancelled
            """,
            player=player_id, season=season, day=day,
        )
    )


def tracked_defenders(
    session: Session, player_id: int, defender_ids: list[int], *, per_season: int = 8
) -> pd.DataFrame:
    """Who, among tonight's opponents, has guarded him, by season. Season totals: a
    defender's possessions may come from when he played for another team."""
    return _read(
        session,
        """
        SELECT * FROM (
            SELECT m.season, d.full_name AS defender, m.matchup_minutes AS minutes,
                   m.partial_possessions AS poss, m.player_points AS points,
                   m.field_goals_made AS fgm, m.field_goals_attempted AS fga,
                   m.three_pointers_made AS tpm, m.three_pointers_attempted AS tpa,
                   row_number() OVER (PARTITION BY m.season
                                      ORDER BY m.matchup_minutes DESC NULLS LAST) AS rank
              FROM player_matchups m JOIN players d ON d.player_id = m.def_player_id
             WHERE m.off_player_id = :player AND m.season_type = 'regular'
               AND m.def_player_id = ANY(:defenders)) ranked
         WHERE rank <= :per_season ORDER BY season DESC, rank
        """,
        player=player_id, defenders=defender_ids, per_season=per_season,
    )


def defence_table(session: Session, season: str, day: date) -> pd.DataFrame:
    """Every team's defence this season, ranked. Rank 1 allows the least."""
    from ml.features.opponent import load_team_defence_log

    log = load_team_defence_log(session, since_season=season)
    log = log[(log["season"] == season) & (pd.to_datetime(log["game_date"]).dt.date < day)]
    if log.empty:
        return pd.DataFrame()
    columns = {
        "def_rating": "Defensive rating", "points_allowed": "Points allowed",
        "opp_rebounds": "Rebounds allowed", "opp_assists": "Assists allowed",
        "opp_three_pointers_made": "Threes allowed", "pace": "Pace",
    }
    table = log.groupby("team_id")[list(columns)].mean()
    ranks = table.rank(method="min").astype(int).add_suffix("_rank")
    return table.join(ranks).rename(columns=columns)


def inferred_defender(slate: pd.DataFrame, player: pd.Series) -> str | None:
    """A guess from listed position and expected minutes. Always label it inferred."""
    first = str(player["position"] or "")[:1]
    if not first:
        return None
    rivals = slate[
        (slate["game_id"] == player["game_id"])
        & (slate["team_id"] == player["opponent_id"])
        & (slate["position"].fillna("").str[:1] == first)
    ]
    return None if rivals.empty else rivals.nlargest(1, "expected_minutes")["full_name"].iloc[0]
