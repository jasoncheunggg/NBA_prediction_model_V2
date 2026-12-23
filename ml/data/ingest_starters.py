"""Backfills `player_game_stats.started` from per-game box scores.

Week 9's expected lineups need to know who started, and nothing else in this pipeline
records it. `ingest_box_scores.py` pulls season-level game logs, which carry no
starter field, and a survey of every nba_api endpoint exposing `START_POSITION` found
seven -- all of them per-game box scores. There is no season-level source, so this is
the one ingestion here that genuinely costs one call per game.

**Why that price is paid, when `ingest_box_scores.py` refused the same trade:** there
the per-game endpoint offered nothing the schema stored, so 270x the calls bought
nothing. Here it is the only way to get the column at all. The free alternative was
measured and rejected: taking the five highest-minute players names the exact starting
five in just 25% of team-games (`diagnose_starter_proxy.py`, 64 sampled), the error is
systematic rather than noisy -- a sixth man routinely out-plays the fifth starter --
and `minutes` is a post-game outcome, so a minutes-derived flag could not be a model
feature without breaking the leakage rule regardless of its accuracy.

Scope: defaults to 2019-20 onward, matching the injury-report era, which is the window
where availability work has features on both sides. About 9,000 games at roughly one
second of pacing each -- call it three hours. Extending to the full 2004-05 history is
just a wider `--start-season` and about 28,000 games; nothing here assumes the range.

Resumable per game via `ingestion_log`, so an interrupted run costs only its current
game. A game whose box score returns no starters is recorded **failed**, not
successful -- an empty unit is not a completed one, the rule `ingest_matchups.py`
learned the hard way.

Needs the VPN **off**: this reads stats.nba.com, unlike the injury reports.

Usage (from the repo root, VPN off):
    python -m ml.data.ingest_starters
    python -m ml.data.ingest_starters --start-season 2023-24 --end-season 2023-24
    python -m ml.data.ingest_starters --start-season 2004-05     # full history
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from typing import Any

import pandas as pd
import requests
from nba_api.stats.endpoints.boxscoretraditionalv2 import BoxScoreTraditionalV2
from nba_api.stats.endpoints.boxscoretraditionalv3 import BoxScoreTraditionalV3
from sqlalchemy import text
from sqlalchemy.orm import Session

from ml.data.utils.db import (
    STATUS_FAILED,
    STATUS_SUCCESS,
    completed_keys,
    ensure_tables,
    log_ingestion,
    session_scope,
)
from ml.data.utils.nba_api_client import (
    UNREACHABLE_MESSAGE,
    NBAApiError,
    call_endpoint,
)
from ml.data.utils.seasons import current_season, season_range

logger = logging.getLogger(__name__)

STARTERS_SOURCE = "starters"

#: Matches the first season with usable injury reports, so availability work has
#: features on both sides of the same window.
FIRST_STARTER_SEASON = "2019-20"

#: Ten per game, five a side. A game returning materially fewer has been parsed
#: wrong or is genuinely incomplete, and either way should not be marked done.
EXPECTED_STARTERS_PER_GAME = 10

#: The VPN came on mid-run, most likely. Stop rather than time out on every game left.
MAX_FAILURES_IN_A_ROW = 3


#: The player-id and starter columns, per endpoint generation. V2 shouts in
#: snake-case caps and V3 uses camelCase; the meaning is identical, and a starter is
#: simply a player with a non-empty position.
ID_COLUMNS = ("PLAYER_ID", "personId")
POSITION_COLUMNS = ("START_POSITION", "position")


def _starter_frame(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """The first returned frame that carries per-player starter information.

    Picked by inspecting columns rather than by index: V3 returns PlayerStats
    alongside TeamStarterBenchStats and TeamStats, and relying on ordering would
    break quietly if that ever changed.
    """
    for frame in frames:
        if frame is None or frame.empty:
            continue
        if any(c in frame.columns for c in ID_COLUMNS) and any(
            c in frame.columns for c in POSITION_COLUMNS
        ):
            return frame
    return pd.DataFrame()


def parse_starters(box_score: pd.DataFrame) -> dict[int, bool]:
    """{player_id: started} for every player in one game's box score.

    Understands both endpoint generations: the position field holds a string ("G",
    "F", "C") for starters and is empty for everyone else, so presence is the flag.
    Players who appear at all get an explicit False rather than being omitted -- that
    is what distinguishes "came off the bench" from "not yet backfilled", which is
    the whole reason the column is nullable.
    """
    if box_score.empty:
        return {}

    id_col = next((c for c in ID_COLUMNS if c in box_score.columns), None)
    pos_col = next((c for c in POSITION_COLUMNS if c in box_score.columns), None)
    if id_col is None or pos_col is None:
        return {}

    out: dict[int, bool] = {}
    for record in box_score.to_dict("records"):
        player_id = record.get(id_col)
        if player_id is None or pd.isna(player_id):
            continue
        position = record.get(pos_col)
        position = "" if position is None or pd.isna(position) else str(position).strip()
        out[int(player_id)] = bool(position)
    return out


def fetch_starters(game_id: str) -> tuple[dict[int, bool], str]:
    """Starter flags for one game, trying each endpoint generation in turn.

    V3 goes first: V2 has nothing for most games since 2025-26, so leading with it
    would double the calls.

    **V2 alone is not enough, and the 2026-08-23 backfill is why.** It returned
    starters for 7,710 games and nothing at all for 1,205: every 2024-25 play-in game
    and all of the 2025-26 regular season except the 30-game NBA Cup knockout block.
    Those successes were interleaved by date with the failures -- alternating within
    the same processing minutes -- so it was never throttling or a date cutoff; V2
    simply has no data for certain game-id ranges.

    Returns (flags, description) where the description names which endpoint answered
    and how many rows it returned, so a failure in the log says what actually came
    back rather than only that the count was short.
    """
    attempts: list[str] = []
    best: dict[int, bool] = {}

    for label, endpoint in (("v3", BoxScoreTraditionalV3), ("v2", BoxScoreTraditionalV2)):
        frames = call_endpoint(endpoint, game_id=game_id)
        frame = _starter_frame(frames or [])
        starters = parse_starters(frame)
        attempts.append(f"{label}: {len(frame)} rows, {sum(starters.values())} starters")
        if sum(starters.values()) >= EXPECTED_STARTERS_PER_GAME:
            return starters, "; ".join(attempts)
        if len(starters) > len(best):
            best = starters

    return best, "; ".join(attempts)


def games_to_pull(session: Session, seasons: Sequence[str]) -> list[str]:
    """Played game ids in the requested seasons, oldest first."""
    return list(
        session.scalars(
            text(
                "SELECT game_id FROM games "
                " WHERE season = ANY(:seasons) AND NOT cancelled "
                " ORDER BY game_date, game_id"
            ).bindparams(seasons=list(seasons))
        )
    )


def apply_starters(session: Session, game_id: str, starters: dict[int, bool]) -> int:
    """Write the flags for one game. Returns rows updated.

    An UPDATE rather than an upsert: the row already exists from the box score
    ingest, and this fills one column of it. A player in the box score but missing
    from `player_game_stats` simply updates nothing, which is the honest outcome --
    inventing a stat row from a starter flag would be worse.

    The reverse also happens, and leaves the flag NULL by design. After the
    2026-08-28 backfill exactly one row in 190,000 was unfilled: Dennis Schroder in
    0022200140 (2022-11-06), who has a season-game-log row of 0 minutes and 0 points
    but does not appear in that game's per-game box score at all. The two sources
    disagree about whether he was there. NULL is the correct record of that -- it
    says "not known", where False would assert he came off the bench and True would
    assert he started.
    """
    updated = 0
    for player_id, started in starters.items():
        updated += session.execute(
            text(
                "UPDATE player_game_stats SET started = :started "
                " WHERE game_id = :game AND player_id = :player"
            ),
            {"started": started, "game": game_id, "player": player_id},
        ).rowcount
    return updated


def ingest_starters(
    session: Session, seasons: Sequence[str], *, force: bool = False
) -> tuple[int, int]:
    """Backfill starter flags, resuming from `ingestion_log`.

    Returns (games_done, rows_updated).
    """
    already_done = set() if force else completed_keys(session, STARTERS_SOURCE)
    game_ids = games_to_pull(session, seasons)
    pending = [g for g in game_ids if g not in already_done]
    logger.info(
        "%d game(s) in range, %d already done, %d to pull",
        len(game_ids),
        len(game_ids) - len(pending),
        len(pending),
    )

    games_done = rows_updated = failures_in_a_row = 0
    for index, game_id in enumerate(pending, start=1):
        try:
            starters, attempts = fetch_starters(game_id)
        except NBAApiError as exc:
            logger.error("%s failed: %s", game_id, str(exc)[:160])
            log_ingestion(
                session, STARTERS_SOURCE, game_id, STATUS_FAILED, detail=str(exc)[:500]
            )
            session.commit()
            # Only network failures hint at the VPN. A box score the league has not
            # published yet is a normal answer, and several games can be in that state.
            network = isinstance(exc.__cause__, requests.RequestException)
            failures_in_a_row = failures_in_a_row + 1 if network else 0
            if failures_in_a_row >= MAX_FAILURES_IN_A_ROW:
                raise SystemExit(f"{UNREACHABLE_MESSAGE} Finished games are saved; re-run to resume.")
            continue

        failures_in_a_row = 0
        started_count = sum(starters.values())
        if started_count < EXPECTED_STARTERS_PER_GAME:
            # Not a completed unit. Recorded failed so it is retried rather than
            # silently left half-filled.
            logger.error(
                "%s: %d starter(s), expected %d -- recorded failed (%s)",
                game_id,
                started_count,
                EXPECTED_STARTERS_PER_GAME,
                attempts,
            )
            log_ingestion(
                session,
                STARTERS_SOURCE,
                game_id,
                STATUS_FAILED,
                rows_ingested=0,
                detail=attempts[:500],
            )
            session.commit()
            continue

        updated = apply_starters(session, game_id, starters)
        if updated < EXPECTED_STARTERS_PER_GAME:
            # The box score rows are missing. "success" would lose these flags for good.
            logger.error("%s: only %d rows to update, will retry", game_id, updated)
            log_ingestion(
                session, STARTERS_SOURCE, game_id, STATUS_FAILED,
                rows_ingested=updated, detail="player_game_stats rows missing",
            )
            session.commit()
            continue
        games_done += 1
        rows_updated += updated
        log_ingestion(
            session,
            STARTERS_SOURCE,
            game_id,
            STATUS_SUCCESS,
            rows_ingested=updated,
            detail=f"starters={started_count} rows={updated} ({attempts})"[:500],
        )
        # Commit per game so an interrupted backfill keeps everything before it.
        session.commit()

        if index % 100 == 0:
            logger.info("  %d/%d games (%d rows so far)", index, len(pending), rows_updated)

    return games_done, rows_updated


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Backfill starter flags per game.")
    parser.add_argument(
        "--start-season",
        default=FIRST_STARTER_SEASON,
        help=f"First season (default: {FIRST_STARTER_SEASON}, the injury-report era)",
    )
    parser.add_argument("--end-season", default=None, help="Last season (default: current)")
    parser.add_argument(
        "--force", action="store_true", help="Re-pull games already marked successful"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    )
    args = build_parser().parse_args(argv)
    seasons = season_range(args.start_season, args.end_season or current_season())

    logger.info("Backfilling starters for %d season(s)", len(seasons))
    ensure_tables()
    with session_scope() as session:
        games, rows = ingest_starters(session, seasons, force=args.force)

    logger.info("Starter backfill complete: %d games, %d rows updated", games, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
