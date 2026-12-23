"""The parlay page. The slip being built lives in a cookie; only a saved one is stored."""

from __future__ import annotations

import json
from datetime import date

import pandas as pd
from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from app import record
from app.core.db import get_db
from ml.data.utils.seasons import nba_now
from ml.models import parlay
from ml.models.quantiles import prob_exceeds

router = APIRouter(prefix="/parlay")
COOKIE = "slip"


def read_slip(request: Request) -> list[dict]:
    """The legs in the cookie. Anything malformed is dropped rather than trusted."""
    legs = []
    try:
        for day, game_id, player_id, stat, line, over in json.loads(request.cookies.get(COOKIE, "[]")):
            if stat in record.STATS and 0 < float(line) <= 100 and float(line) % 1 == 0.5:
                legs.append(
                    {"day": str(date.fromisoformat(day)), "game_id": str(game_id),
                     "player_id": int(player_id), "stat": stat, "line": float(line), "over": bool(over)}
                )
    except (ValueError, TypeError, OverflowError):
        return []
    return legs[: parlay.MAX_LEGS]


def back(legs: list[dict], message: str = "", odds: str = "") -> RedirectResponse:
    from urllib.parse import urlencode

    query = urlencode({k: v for k, v in {"message": message, "odds": odds}.items() if v})
    response = RedirectResponse("/parlay" + (f"?{query}" if query else ""), status_code=303)
    response.set_cookie(
        COOKIE, json.dumps([list(leg.values()) for leg in legs]),
        max_age=3 * 86400, httponly=True, samesite="strict",
    )
    return response


def price(session: Session, legs: list[dict]) -> list[dict]:
    """Each leg with tonight's numbers. `problem` is set when it cannot be priced."""
    from app.main import get_slate

    out = []
    for leg in legs:
        slate = get_slate(session, date.fromisoformat(leg["day"]))
        rows = slate if slate.empty else slate[
            (slate["game_id"] == leg["game_id"]) & (slate["player_id"] == leg["player_id"])
        ]
        if rows.empty:
            out.append({**leg, "name": "Player", "problem": "no longer on the slate"})
            continue
        r = rows.iloc[0]
        over = float(prob_exceeds(r[f"{leg['stat']}_q"], leg["line"])[0])
        status = r["status"] if isinstance(r["status"], str) else ""
        if status and r["no_report"]:
            status += " last game, no report yet"  # not confirmed, so the leg is allowed
        tipoff = None if pd.isna(r["tipoff_et"]) else pd.Timestamp(r["tipoff_et"]).to_pydatetime()
        started = tipoff is not None and tipoff <= nba_now()
        out.append(
            {**leg, "name": r["full_name"], "team": r["team"], "opponent": r["opponent"],
             "team_id": int(r["team_id"]), "p": over if leg["over"] else 1 - over,
             "median": float(r[f"{leg['stat']}_q"][3]), "scoring": float(r["points_q"][3]), "p_play": float(r["p_play"]),
             "expected_minutes": float(r["expected_minutes"]), "status": status,
             "tipoff": tipoff,
             "problem": "already tipped off" if started else "listed Out" if status == "Out" else ""}
        )
    return out


def as_legs(priced: list[dict]) -> list[parlay.Leg]:
    return [
        parlay.Leg(x["game_id"], x["team_id"], x["player_id"], x["stat"], x["over"], x["p"],
                   x["line"], x["scoring"])
        for x in priced if not x["problem"]
    ]


def evaluate(priced: list[dict], odds: float | None) -> dict | None:
    if len(priced) < 2 or any(leg["problem"] for leg in priced):
        return None
    if parlay.impossible(as_legs(priced)):
        return None
    result = parlay.evaluate(
        as_legs(priced), odds=odds,
    )
    # Not independent within a game either, but no measured correlation exists for this.
    everyone = 1.0
    for p in {(x["game_id"], x["player_id"]): x["p_play"] for x in priced}.values():
        everyone *= p
    return {**result, "all_play": everyone, "weakest": min(priced, key=lambda x: x["p"])}


@router.get("")
def show(request: Request, odds: str = "", message: str = "", session: Session = Depends(get_db)):
    from app.main import get_slate, next_game_day, page

    priced = price(session, read_slip(request))
    decimal = None
    if odds.strip():
        try:
            decimal = parlay.decimal_odds(odds)
        except ValueError:
            message = parlay.ODDS_HELP
    message = message or parlay.impossible(as_legs(priced)) or ""
    day = next_game_day(session)
    slate = get_slate(session, day)
    players = [] if slate.empty else [
        f"{r.full_name} ({r.team})" for r in slate.sort_values("full_name").itertuples()
        if r.status != "Out" or r.no_report
    ]
    return page(
        request, "parlay.html", session, legs=priced, odds=odds, message=message, day=day,
        players=players, result=evaluate(priced, decimal),
    )


@router.post("/add")
def add(
    request: Request, day: date = Form(), stat: str = Form(), line: float = Form(ge=0, le=100),
    side: str = Form(pattern="^(over|under)$"), game_id: str = Form(""), player_id: int = Form(0),
    player: str = Form(""), odds: str = Form(""), session: Session = Depends(get_db),
):
    """From a player's page (ids) or the parlay page's own form (a name from its list)."""
    from app.main import get_slate

    if stat not in record.STATS:
        raise HTTPException(422, "Unknown stat.")
    legs, slate = read_slip(request), get_slate(session, day)
    if line % 1 != 0.5:
        return back(legs, "Parlay lines must end in .5, like 24.5.", odds)
    if slate.empty:
        return back(legs, "There are no games on that date.", odds)
    if player_id:
        rows = slate[(slate["game_id"] == game_id) & (slate["player_id"] == player_id)]
    else:  # exactly as offered in the list; never a near match
        rows = slate[slate["full_name"] + " (" + slate["team"] + ")" == player.strip()]
    if len(rows) != 1:
        return back(legs, "Pick a player from the list.", odds)
    r = rows.iloc[0]
    leg = {"day": str(day), "game_id": r["game_id"], "player_id": int(r["player_id"]),
           "stat": stat, "line": line, "over": side == "over"}
    # The same player and stat again replaces the old leg: two lines on it are one bet.
    same = ("game_id", "player_id", "stat")
    legs = [x for x in legs if any(x[k] != leg[k] for k in same)]
    if len(legs) >= parlay.MAX_LEGS:
        return back(legs, f"A parlay can have at most {parlay.MAX_LEGS} legs.", odds)
    return back([*legs, leg], odds=odds)


@router.post("/remove")
def remove(request: Request, index: int = Form(), odds: str = Form("")):
    legs = read_slip(request)
    return back([x for i, x in enumerate(legs) if i != index], odds=odds)


@router.post("/clear")
def clear():
    return back([])


@router.post("/save")
def save(
    request: Request, odds: str = Form(""), seen: float | None = Form(None),
    session: Session = Depends(get_db),
):
    """`seen` is the chance the page showed. If new data has moved it, ask again: a saved
    parlay can never be corrected."""
    from app.main import bundle

    legs = read_slip(request)
    priced = price(session, legs)
    try:
        decimal = parlay.decimal_odds(odds) if odds.strip() else None
    except ValueError:
        return back(legs, f"Not saved. {parlay.ODDS_HELP}", odds)
    result, now = evaluate(priced, decimal), nba_now()
    if any(x["problem"] == "already tipped off" for x in priced):
        return back(legs, "Not saved: a game has already tipped off.", odds)
    if result is None:
        return back(legs, "Not saved: it needs two or more legs that can be priced.", odds)
    if seen is not None and abs(seen - result["p"]) > 0.002:
        return back(
            legs, f"Not saved yet: new data moved the chance from {seen:.1%} to "
            f"{result['p']:.1%}. Save again if you still want it.", odds)
    tipoffs = [x["tipoff"] for x in priced]
    if None in tipoffs or now >= min(tipoffs):
        return back(legs, "Not saved: a game has already tipped off, or its time is not known.", odds)
    keep = ("game_id", "player_id", "name", "team", "stat", "line", "over", "p", "expected_minutes")
    record.add_parlay(
        session, checked_at_et=now, first_tipoff_et=min(tipoffs), p_all=result["p"],
        p_independent=result["independent"], decimal_odds=decimal, model_version=bundle().version,
        legs=[{k: x[k] for k in keep} for x in priced],
    )
    return back(legs, f"Saved to your record at {result['p']:.1%}.", odds)
