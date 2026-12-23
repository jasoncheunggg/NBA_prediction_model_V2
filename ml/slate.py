"""Projections for one date's games.

    python -m ml.slate                       # today, New York time
    python -m ml.slate --date 2026-12-25 --team BOS
    python -m ml.slate --player "Jayson Tatum" --line points 26.5

Reads only the database. Run `python -m ml.daily` first.
"""

from __future__ import annotations

import argparse
from datetime import date

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from ml.data.utils.seasons import nba_today
from ml.features.loaders import INJURY_STATUS_ORDER
from ml.models.availability import build_pool, predict_availability, predict_minutes_if_playing
from ml.models.bundle import Bundle, load
from ml.models.player_statlines import STATLINE_TARGETS, add_statline_features, predict_statline
from ml.models.quantiles import prob_exceeds

#: Below this the player is on the fringe of the rotation and is hidden by default.
MIN_EXPECTED_MINUTES = 8.0


def slate_features(session: Session, bundle: Bundle, day: date) -> pd.DataFrame:
    """One feature row per candidate, through the same functions as training."""
    pool = build_pool(session, slate_date=day)
    if pool.empty:
        return pool
    pool = use_last_report(pool, last_known_status(session, day))
    pool["p_play"] = predict_availability(bundle.availability, pool)
    pool["minutes_if_playing"] = predict_minutes_if_playing(bundle.availability, pool)
    pool["expected_minutes"] = pool["p_play"] * pool["minutes_if_playing"]
    # `played` and `minutes` are outcomes. Drop them so nothing below can see them.
    pool = pool.drop(columns=["played", "minutes"])
    return add_statline_features(session, pool, pool, opponent=any(bundle.groups.values()))


def last_known_status(session: Session, day: date) -> pd.DataFrame:
    """For teams that have not filed a report for `day`: who was listed for their last game.

    Teams often file only hours before the game. Until then the report says nothing about
    them, which is not the same as everyone being healthy. One row per listed player, or one
    with no player when nobody was listed.
    """
    return pd.read_sql(
        text(
            """
            WITH waiting AS (
                SELECT t.team_id, s.tipoff_et FROM scheduled_games s
                  JOIN teams t ON t.team_id IN (s.home_team_id, s.away_team_id)
                 WHERE s.game_date = :day AND NOT EXISTS (
                       SELECT 1 FROM injury_report_entries e
                        WHERE e.team_id = t.team_id AND e.game_date = :day AND e.team_submitted)
            )
            SELECT w.team_id, e.player_id, e.status AS last_status,
                   last.game_date AS report_for, last.edition, w.tipoff_et
              FROM waiting w
              LEFT JOIN LATERAL (
                   SELECT game_date, max(report_timestamp) AS edition FROM injury_report_entries
                    WHERE team_id = w.team_id AND team_submitted
                      AND game_date < :day AND game_date >= CAST(:day AS date) - 7
                    GROUP BY game_date ORDER BY game_date DESC LIMIT 1) last ON true
              LEFT JOIN injury_report_entries e
                ON e.team_id = w.team_id AND e.game_date = last.game_date
               AND e.report_timestamp = last.edition AND e.player_id IS NOT NULL
            """
        ).bindparams(day=day),
        session.connection(),
    )


def use_last_report(pool: pd.DataFrame, known: pd.DataFrame) -> pd.DataFrame:
    """Until a team files, assume the statuses of its previous game still hold.

    Someone listed Out plays the next game about 1 time in 10, so this is far better than
    reading silence as good health. Only for upcoming games: every played game has its own
    report, so training rows and rebuilt forecasts never need it.
    """
    pool = pool.copy()
    pool["no_report"] = pool["team_id"].isin(known["team_id"])
    pool["report_for"] = pool["team_id"].map(known.groupby("team_id")["report_for"].first())
    listed = known.dropna(subset=["player_id", "last_status"]).astype({"player_id": "int64"})
    pool = pool.merge(listed[["team_id", "player_id", "last_status", "edition", "tipoff_et"]],
                      on=["team_id", "player_id"], how="left", validate="many_to_one")
    fill = pool["last_status"].notna()
    pool["status"] = pool["status"].astype(object).where(~fill, pool["last_status"])
    pool.loc[fill, "status_rank"] = pool.loc[fill, "last_status"].map(INJURY_STATUS_ORDER)
    age = (pd.to_datetime(pool["tipoff_et"]) - pd.to_datetime(pool["edition"])).dt.total_seconds() / 3600
    pool["hours_before_tipoff"] = pool["hours_before_tipoff"].where(~fill, age)
    return pool.drop(columns=["last_status", "edition", "tipoff_et"])


def project_slate(session: Session, bundle: Bundle, day: date) -> pd.DataFrame:
    """Every candidate with names, minutes and a `{stat}_q` array of quantiles."""
    rows = slate_features(session, bundle, day)
    if rows.empty:
        return rows
    for stat in STATLINE_TARGETS:
        rows[f"{stat}_q"] = list(predict_statline(bundle.statlines[stat], rows, bundle.columns[stat]))
    names = pd.read_sql(
        text(
            """
            SELECT p.player_id, p.full_name, p.position,
                   COALESCE(CASE WHEN :live THEN r.team_id END, last.team_id) AS current_team_id
              FROM players p
              LEFT JOIN current_rosters r USING (player_id)
              LEFT JOIN LATERAL (
                   SELECT s.team_id FROM player_game_stats s JOIN games g USING (game_id)
                    WHERE s.player_id = p.player_id AND g.game_date < :day
                    ORDER BY g.game_date DESC LIMIT 1) last ON true
             WHERE p.player_id = ANY(:ids)
            """
        ).bindparams(day=day, live=day >= nba_today(), ids=[int(i) for i in rows["player_id"].unique()]),
        session.connection(),
    )
    games = pd.read_sql(
        text(
            """
            SELECT s.game_id, s.tipoff_et, h.abbreviation AS home, a.abbreviation AS away,
                   h.team_id AS home_team_id
              FROM scheduled_games s
              JOIN teams h ON h.team_id = s.home_team_id
              JOIN teams a ON a.team_id = s.away_team_id
             WHERE s.game_date = :day
            """
        ).bindparams(day=day),
        session.connection(),
    )
    rows = rows.merge(names, on="player_id").merge(games, on="game_id")
    at_home = rows["team_id"] == rows["home_team_id"]
    rows["team"] = np.where(at_home, rows["home"], rows["away"])
    rows["opponent"] = np.where(at_home, rows["away"], rows["home"])
    # A traded player can be in two pools. Keep him on his current team; for someone on no
    # roster, trust the injury report that lists him.
    rows = rows[
        (rows["current_team_id"] == rows["team_id"])
        | (rows["current_team_id"].isna() & rows["status"].notna())
    ]
    return rows.sort_values(
        ["tipoff_et", "game_id", "team", "expected_minutes"], ascending=[True, True, True, False]
    ).reset_index(drop=True)


def note(r) -> str:
    if not isinstance(r.status, str):
        return ""
    return f"{r.status} last game, no report yet" if r.no_report else r.status


def main() -> None:
    from ml.data.utils.db import session_scope

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", type=date.fromisoformat, default=None)
    parser.add_argument("--team", help="abbreviation, e.g. BOS")
    parser.add_argument("--player", help="exact full name, any case")
    parser.add_argument("--line", nargs=2, metavar=("STAT", "LINE"))
    parser.add_argument("--all", action="store_true", help="include fringe players")
    args = parser.parse_args()
    day, bundle = args.date or nba_today(), load()

    with session_scope() as session:
        rows = project_slate(session, bundle, day)
    print(f"{day} (New York) | model {bundle.version}, trained through {bundle.train_through}")
    if rows.empty:
        raise SystemExit("No games cached for this date. Has python -m ml.daily been run?")
    if not args.all and not args.player:
        rows = rows[(rows["expected_minutes"] >= MIN_EXPECTED_MINUTES) & (rows["status"] != "Out")]
    if args.team:
        rows = rows[rows["team"] == args.team.upper()]
    if args.player:
        rows = rows[rows["full_name"].str.casefold() == args.player.casefold()]
        if rows.empty:
            raise SystemExit(f"No player named exactly {args.player!r} on this slate.")
    print("Each stat: median (10-90% range), if he plays.\n")
    for (_, away, home), game in rows.groupby(["game_id", "away", "home"], sort=False):
        tipoff = game["tipoff_et"].iloc[0]
        print(f"{away} @ {home}  {'TBD' if pd.isna(tipoff) else f'{tipoff:%H:%M} ET'}")
        for r in game.itertuples():
            cells = "  ".join(
                f"{label} {q[3]:4.1f} ({q[1]:.0f}-{q[5]:.0f})"
                for label, q in (
                    ("PTS", r.points_q), ("REB", r.rebounds_q),
                    ("AST", r.assists_q), ("3PM", r.three_pointers_made_q),
                )
            )
            print(f"  {r.team} {r.full_name:<26}{r.expected_minutes:5.1f} min  {cells}  {note(r)}")
    if args.line and args.player:
        stat, line = args.line[0], float(args.line[1])
        stat = {"threes": "three_pointers_made"}.get(stat, stat)
        over = prob_exceeds(rows.iloc[0][f"{stat}_q"], line)[0]
        print(f"\n{stat} {line}: over {over:.1%}, under {1 - over:.1%}")


if __name__ == "__main__":
    main()
