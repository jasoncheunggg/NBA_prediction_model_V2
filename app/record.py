"""The owner's track record: lines checked before tip-off, graded from box scores."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.models import LineCheck

#: Whitelist: the stat name goes into SQL as a column below.
STATS = {
    "points": "Points", "rebounds": "Rebounds", "assists": "Assists",
    "three_pointers_made": "Threes",
}


def add_check(session: Session, **values) -> None:
    session.add(LineCheck(**values))
    session.commit()


def graded(session: Session) -> pd.DataFrame:
    """Every check with its outcome.

    Pending until the box score is in; void if he did not play or the line was hit
    exactly. Repeated checks are all kept, but `counts` marks the last one before
    tip-off per (game, player, stat, line), so asking twice does not count twice.
    """
    value = " ".join(f"WHEN '{s}' THEN s.{s}" for s in STATS)
    frame = pd.read_sql(
        text(
            f"""
            SELECT c.*, p.full_name, g.game_id IS NOT NULL AS final,
                   CASE c.stat {value} END AS actual
              FROM line_checks c
              JOIN players p USING (player_id)
              LEFT JOIN games g ON g.game_id = c.game_id AND NOT g.cancelled
              LEFT JOIN player_game_stats s
                     ON s.game_id = c.game_id AND s.player_id = c.player_id
             ORDER BY c.checked_at_et DESC, c.id DESC
            """
        ),
        session.connection(),
    )

    def result(r) -> str:
        if not r.final:
            return "pending"
        if pd.isna(r.actual) or r.actual == r.line:
            return "void"
        return "over" if r.actual > r.line else "under"

    frame["result"] = [result(r) for r in frame.itertuples()]
    frame["counts"] = ~frame.duplicated(["game_id", "player_id", "stat", "line"], keep="first")
    return frame


def calibration(frame: pd.DataFrame, bins: int = 5) -> pd.DataFrame:
    """Predicted against actual over rate, in equal-width probability buckets."""
    done = frame[frame["counts"] & frame["result"].isin(["over", "under"])]
    if done.empty:
        return pd.DataFrame(columns=["bucket", "n", "predicted", "actual"])
    bucket = (done["p_over"] * bins).astype(int).clip(upper=bins - 1)
    table = (
        done.assign(hit=(done["result"] == "over").astype(float))
        .groupby(bucket).agg(n=("hit", "size"), predicted=("p_over", "mean"), actual=("hit", "mean"))
    )
    width = 100 // bins
    table.insert(0, "bucket", [f"{i * width}–{(i + 1) * width}%" for i in table.index])
    return table.reset_index(drop=True)
