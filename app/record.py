"""The owner's track record: lines checked before tip-off, graded from box scores."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.models import LineCheck, ParlayCheck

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


def add_parlay(session: Session, **values) -> None:
    session.add(ParlayCheck(**values))
    session.commit()


def leg_result(leg: dict, final: set[str], actual: dict) -> str:
    """won, lost, void (did not play, or landed exactly on the line) or pending."""
    if leg["game_id"] not in final:
        return "pending"
    value = actual.get((leg["game_id"], leg["player_id"], leg["stat"]))
    if value is None or value == leg["line"]:
        return "void"
    return "won" if (value > leg["line"]) == leg["over"] else "lost"


def parlay_result(results: list[str]) -> str:
    """One lost leg loses it. Void legs drop out, as books usually do; a parlay with any
    void is marked, because what was left is not the parlay that was priced."""
    if "lost" in results:
        return "lost"
    if "pending" in results:
        return "pending"
    if "void" in results:
        return "void" if set(results) == {"void"} else "won, reduced"
    return "won"


def graded_parlays(session: Session) -> list[dict]:
    parlays = session.query(ParlayCheck).order_by(ParlayCheck.id.desc()).all()
    games = list({leg["game_id"] for p in parlays for leg in p.legs})
    rows = session.execute(
        text(
            f"""
            SELECT g.game_id, s.player_id, {", ".join("s." + c for c in STATS)}
              FROM games g LEFT JOIN player_game_stats s USING (game_id)
             WHERE g.game_id = ANY(:games) AND NOT g.cancelled
            """
        ),
        {"games": games},
    ).mappings().all()
    # A game counts as final only once its player stats are in, or every leg would be void.
    final = {r["game_id"] for r in rows if r["player_id"] is not None}
    actual = {(r["game_id"], r["player_id"], c): r[c] for r in rows for c in STATS}
    out = []
    for p in parlays:
        legs = [{**leg, "result": leg_result(leg, final, actual)} for leg in p.legs]
        out.append({"check": p, "legs": legs, "result": parlay_result([x["result"] for x in legs])})
    return out


def parlay_summary(parlays: list[dict]) -> dict | None:
    """Expected against actual wins. Only parlays where every leg counted."""
    done = [p for p in parlays if p["result"] == "won"
            or p["result"] == "lost" and all(x["result"] in ("won", "lost") for x in p["legs"])]
    if not done:
        return None
    return {"n": len(done), "expected": sum(p["check"].p_all for p in done),
            "won": sum(p["result"] == "won" for p in done)}
