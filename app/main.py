"""The page. Run from the repo root:

    .venv/bin/python -m app.main        # then open http://127.0.0.1:8000

Pages read only the local database and the saved model. New data arrives through
`app/updater.py`, in a separate process, so pages keep working with the VPN on.
"""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from datetime import date
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import text
from sqlalchemy.orm import Session

from app import matchup, record, slip, updater
from app.core.db import SessionLocal, get_db
from ml.data.utils.db import ensure_tables
from ml.data.utils.seasons import nba_now, nba_today
from ml.models.bundle import Bundle, load
from ml.models.parlay import offered_fraction
from ml.models.quantiles import line_chances
from ml.slate import MIN_EXPECTED_MINUTES, project_slate


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_tables()
    updater.start(after=warm_tonight)
    yield
    updater.stop()


app = FastAPI(title="NBA Props", lifespan=lifespan)
app.include_router(slip.router)
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")
templates.env.globals.update(stats=record.STATS, isna=pd.isna, offered_fraction=offered_fraction)

_slates: dict[tuple, pd.DataFrame] = {}
_lock = threading.Lock()


@lru_cache(maxsize=1)
def bundle() -> Bundle:
    return load()


def get_slate(session: Session, day: date) -> pd.DataFrame:
    """The day's projections, recomputed only when new data has been ingested."""
    stamp = session.execute(
        text(
            "SELECT (SELECT max(updated_at) FROM ingestion_log),"
            " (SELECT max(updated_at) FROM scheduled_games),"
            " (SELECT max(report_timestamp) FROM injury_report_entries),"
            " (SELECT count(*) FROM injury_report_entries)"
        )
    ).one()
    key = (day, *stamp)
    with _lock:  # two tabs opening at once must not both do the work
        if key not in _slates:
            if len(_slates) > 8:
                _slates.clear()
            _slates[key] = project_slate(session, bundle(), day)
        return _slates[key]


def next_game_day(session: Session) -> date:
    """Tonight, or the next date with games when there are none (Christmas Eve, say)."""
    return session.scalar(
        text("SELECT min(game_date) FROM scheduled_games WHERE game_date >= :today"),
        {"today": nba_today()},
    ) or nba_today()


def warm_tonight() -> None:
    with SessionLocal() as session:
        get_slate(session, next_game_day(session))


def freshness(session: Session) -> dict:
    return dict(
        session.execute(
            text(
                "SELECT (SELECT max(game_date) FROM games WHERE NOT cancelled) AS latest_game,"
                " (SELECT max(report_timestamp) FROM injury_report_entries) AS latest_report"
            )
        ).mappings().one()
    )


def page(request: Request, name: str, session: Session, **context):
    return templates.TemplateResponse(
        request, name,
        {"bundle": bundle(), "fresh": freshness(session), "now": nba_now(), "update": updater.status,
         **context},
    )


@app.get("/")
def tonight(request: Request, day: date | None = None, session: Session = Depends(get_db)):
    day = day or next_game_day(session)
    slate = get_slate(session, day)
    games = []
    if not slate.empty:
        shown = slate[(slate["expected_minutes"] >= MIN_EXPECTED_MINUTES) | slate["status"].notna()
                      | slate["last_status"].notna()]
        for _, rows in slate.groupby("game_id", sort=False):
            first = rows.iloc[0]
            mine = shown[shown["game_id"] == first["game_id"]]
            games.append(
                {
                    "away": first["away"], "home": first["home"], "tipoff": first["tipoff_et"],
                    "teams": [
                        (team, mine[mine["team"] == team].to_dict("records"))
                        for team in (first["away"], first["home"])
                    ],
                }
            )
    return page(request, "tonight.html", session, day=day, games=games)


def find_player(session: Session, day: date, game_id: str, player_id: int):
    slate = get_slate(session, day)
    if not slate.empty:
        rows = slate[(slate["game_id"] == game_id) & (slate["player_id"] == player_id)]
        if not rows.empty:
            return slate, rows.iloc[0]
    raise HTTPException(404, "That player is not on this date's slate.")


@app.get("/player/{day}/{game_id}/{player_id}")
def player(
    request: Request, day: date, game_id: str, player_id: int,
    stat: str = "points", line: float | None = None, logged: str = "",
    session: Session = Depends(get_db),
):
    if stat not in record.STATS:
        raise HTTPException(422, "Unknown stat.")
    slate, p = find_player(session, day, game_id, player_id)
    opponent_id = int(p["opponent_id"])
    meetings = matchup.games_against(session, player_id, opponent_id, day)
    defenders = slate[(slate["game_id"] == game_id) & (slate["team_id"] == opponent_id)]
    tracked = matchup.tracked_defenders(
        session, player_id, [int(i) for i in defenders["player_id"]]
    )
    table = matchup.defence_table(session, p["season"], day)
    return page(
        request, "player.html", session, day=day, p=p, stat=stat, line=line, logged=logged,
        chances=None if line is None else line_chances(p[f"{stat}_q"], line),
        season_avg=matchup.season_averages(session, player_id, p["season"], day),
        last_avg=matchup.averages(meetings.head(5)), career_avg=matchup.averages(meetings),
        meetings=meetings.head(5).to_dict("records"),
        tracked=[(s, g.to_dict("records")) for s, g in tracked.groupby("season", sort=False)],
        defence=table.loc[opponent_id].to_dict() if opponent_id in table.index else None,
        inferred=matchup.inferred_defender(slate[slate["last_status"] != "Out"], p),
    )


@app.post("/check")
def check(
    day: date = Form(), game_id: str = Form(), player_id: int = Form(),
    stat: str = Form(), line: float = Form(ge=0, le=100), session: Session = Depends(get_db),
):
    """Log the line, then redirect, so that refreshing the result does not log it again."""
    if stat not in record.STATS:
        raise HTTPException(422, "Unknown stat.")
    _, p = find_player(session, day, game_id, player_id)
    now, tipoff = nba_now(), p["tipoff_et"]
    logged = "no-tipoff" if pd.isna(tipoff) else "late" if now >= tipoff else "yes"
    if logged == "yes":
        over, under, _ = line_chances(p[f"{stat}_q"], line)
        record.add_check(
            session, checked_at_et=now, game_id=game_id, game_date=day,
            tipoff_et=pd.Timestamp(tipoff).to_pydatetime(), player_id=player_id, stat=stat,
            line=line,
            # Exact hits are void and never graded, so store the chance given no exact hit.
            p_over=over / (over + under),
            median=float(p[f"{stat}_q"][3]), expected_minutes=float(p["expected_minutes"]),
            model_version=bundle().version,
        )
    query = urlencode({"stat": stat, "line": line, "logged": logged})
    return RedirectResponse(f"/player/{day}/{game_id}/{player_id}?{query}", status_code=303)


@app.get("/record")
def track_record(request: Request, session: Session = Depends(get_db)):
    checks, parlays = record.graded(session), record.graded_parlays(session)
    return page(
        request, "record.html", session, checks=checks.head(200).to_dict("records"),
        buckets=record.calibration(checks).to_dict("records"),
        parlays=parlays[:100], summary=record.parlay_summary(parlays),
    )


@app.get("/test")
def model_test(request: Request, session: Session = Depends(get_db)):
    """Results of docs/test-plan.md, written by ml.evaluation.season_test."""
    from ml.data.ingest_odds import api_key
    from ml.evaluation.season_test import MIN_NIGHTS, read_results

    return page(request, "test.html", session, result=read_results(), min_nights=MIN_NIGHTS,
                has_key=api_key() is not None)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000)
