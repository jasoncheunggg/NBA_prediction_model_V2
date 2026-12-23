"""Tests the served model on games it was never trained on. Rules: docs/test-plan.md.

    python -m ml.evaluation.season_test            # score, print and save for the page
    python -m ml.evaluation.season_test --check    # does the yardstick itself work?

Monte Carlo is used as the yardstick, not as the forecast: if the model were exactly right,
how large a calibration error would luck alone produce on these same games?
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from ml.evaluation.compare_features import paired_interval, row_pinball, typical_line
from ml.evaluation.metrics import expected_calibration_error
from ml.models.parlay import Leg, correlation_matrix, load_correlations
from ml.models.player_statlines import STATLINE_TARGETS, predict_statline
from ml.models.quantiles import QUANTILE_GRID, prob_exceeds

#: From docs/test-plan.md. Changing any of these starts a new test.
FROZEN_VERSION = "v2-points-defence"
FROZEN_SHA256 = "a9d4e870de6d4a58266fd3209bb93ae61b25ebe362a4d7bc577e062506fceca4"
NEW_GAMES_FROM = date(2026, 12, 23)
FIRST_SEASON = "2026-27"
MIN_MINUTES = 18
BENCHMARK_GAMES, BENCHMARK_MIN = 20, 5
DRAWS = 1000
MIN_NIGHTS = 20

RESULTS = Path("data/model_test.json")


def check_frozen() -> None:
    from ml.models.bundle import path_for

    found = hashlib.sha256(path_for(FROZEN_VERSION).read_bytes()).hexdigest()
    if found != FROZEN_SHA256:
        raise SystemExit("The saved model is not the one frozen in docs/test-plan.md.")


def benchmark_quantiles(history: pd.DataFrame, rows: pd.DataFrame, stat: str) -> np.ndarray:
    """Quantiles of each player's previous 20 games; NaN with fewer than 5. `history` holds
    every appearance (player_id, game_date, stat) and only earlier dates are used."""
    groups = {p: (g["game_date"].to_numpy(), g[stat].to_numpy(float))
              for p, g in history.sort_values("game_date").groupby("player_id")}
    out = np.full((len(rows), len(QUANTILE_GRID)), np.nan)
    for i, (player, day) in enumerate(zip(rows["player_id"], rows["game_date"].to_numpy())):
        if player in groups:
            days, values = groups[player]
            past = values[: np.searchsorted(days, day, side="left")][-BENCHMARK_GAMES:]
            if len(past) >= BENCHMARK_MIN:
                out[i] = np.quantile(past, QUANTILE_GRID)
    return out


def score_rows(rows: pd.DataFrame, history: pd.DataFrame, bundle) -> pd.DataFrame:
    """Per player-game: chance at the line, whether it hit, and both pinball losses."""
    rows = rows[rows["expected_minutes"] >= MIN_MINUTES].reset_index(drop=True)
    out = rows[["game_id", "game_date", "team_id", "player_id"]].copy()
    for stat in STATLINE_TARGETS:
        q = predict_statline(bundle.statlines[stat], rows, bundle.columns[stat])
        y, line = rows[stat].to_numpy(float), typical_line(rows, stat)
        out[f"{stat}_line"] = line
        out[f"{stat}_q"] = list(q)
        out[f"{stat}_p"] = [prob_exceeds(a, b)[0] for a, b in zip(q, line)]
        out[f"{stat}_hit"] = (y > line).astype(float)
        out[f"{stat}_loss"] = row_pinball(y, q)
        out[f"{stat}_bench"] = row_pinball(y, benchmark_quantiles(history, rows, stat))
        if stat == "points":
            out["scoring"] = q[:, 3]
    return out


def simulate_hits(scored: pd.DataFrame, draws: int = DRAWS, seed: int = 0) -> dict[str, np.ndarray]:
    """`draws` alternative results for the same games if the model were exactly right."""
    rng, rho = np.random.default_rng(seed), load_correlations()
    hits = {s: np.zeros((draws, len(scored)), dtype=bool) for s in STATLINE_TARGETS}
    for _, game in scored.groupby("game_id"):
        legs = [Leg(r.game_id, r.team_id, r.player_id, s, True, getattr(r, f"{s}_p"), 0.5, r.scoring)
                for r in game.itertuples() for s in STATLINE_TARGETS]
        root = np.linalg.cholesky(correlation_matrix(legs, rho))
        limit = norm.ppf(np.clip([leg.p for leg in legs], 1e-6, 1 - 1e-6))
        result = (rng.standard_normal((draws, len(legs))) @ root.T) < limit
        for k, stat in enumerate(STATLINE_TARGETS):
            hits[stat][:, game.index] = result[:, k :: len(STATLINE_TARGETS)]
    return hits


def calibration(p: np.ndarray, hit: np.ndarray) -> tuple[float, float]:
    """Calibration error, and the gap: predicted minus actual over rate."""
    return expected_calibration_error(p, hit), float((p - hit).mean())


def evaluate(scored: pd.DataFrame, hits: dict[str, np.ndarray] | None = None) -> dict:
    hits = hits or simulate_hits(scored)
    nights = int(scored["game_date"].nunique())
    out = {"nights": nights, "games": int(scored["game_id"].nunique()),
           "player_games": len(scored), "stats": {}}
    for stat in STATLINE_TARGETS:
        p, hit = scored[f"{stat}_p"].to_numpy(), scored[f"{stat}_hit"].to_numpy()
        ece, gap = calibration(p, hit)
        luck = np.array([calibration(p, h) for h in hits[stat]])
        both = scored[f"{stat}_bench"].notna().to_numpy()
        loss, bench = scored.loc[both, f"{stat}_loss"], scored.loc[both, f"{stat}_bench"]
        low, high = paired_interval((loss - bench).to_numpy(), scored.loc[both, "game_id"].to_numpy())
        ece_top = float(np.quantile(luck[:, 0], 0.95))
        gap_band = [float(x) for x in np.quantile(luck[:, 1], [0.025, 0.975])]
        better, calibrated = bool(high < 0), bool(ece <= ece_top)
        out["stats"][stat] = {
            "predicted": float(p.mean()), "actual": float(hit.mean()), "gap": gap, "gap_band": gap_band,
            "gap_normal": bool(gap_band[0] <= gap <= gap_band[1]),
            "ece": ece, "ece_top": ece_top, "calibrated": calibrated,
            "vs_benchmark": float(100 * (loss.mean() / bench.mean() - 1)),
            "vs_low": float(100 * low / bench.mean()), "vs_high": float(100 * high / bench.mean()),
            "better": better, "passed": better and calibrated,
        }
    return out


def breakdown(scored: pd.DataFrame) -> list[dict]:
    """Over gaps for top scorers (top quarter by projected points) against the rest."""
    top = scored["scoring"] >= scored["scoring"].quantile(0.75)
    out = []
    for name, part in (("Top scorers", scored[top]), ("Everyone else", scored[~top])):
        part = part.reset_index(drop=True)
        result = evaluate(part)["stats"]
        out += [{"group": name, "stat": s, "n": len(part), "gap": r["gap"], "band": r["gap_band"],
                 "normal": r["gap_normal"]} for s, r in result.items()]
    return out


def load_rows(session, bundle, cutoffs: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Appearances since 2026-27 with the features the model would have had, and outcomes.
    `cutoffs` (game_id -> time) hides injury reports published later than that."""
    from sqlalchemy import text

    from ml.data.utils.seasons import current_season, season_range
    from ml.features.availability import HISTORY_FROM_SEASON
    from ml.models.availability import build_pool, expected_minutes
    from ml.models.player_statlines import add_statline_features

    stats = ", ".join(f"s.{c}" for c in STATLINE_TARGETS)
    history = pd.read_sql(
        text(f"SELECT s.game_id, s.player_id, g.game_date, {stats} FROM player_game_stats s "
             "JOIN games g USING (game_id) WHERE NOT g.cancelled AND g.season >= :since"),
        session.connection(), params={"since": HISTORY_FROM_SEASON},
    )
    history["game_date"] = pd.to_datetime(history["game_date"])
    pool = build_pool(
        session, seasons=season_range(FIRST_SEASON, current_season()), cutoffs=cutoffs
    )
    pool["expected_minutes"] = expected_minutes(bundle.availability, pool)
    rows = add_statline_features(session, pool[pool["played"] > 0], pool)
    rows = rows.merge(history.drop(columns="game_date"), on=["game_id", "player_id"], validate="one_to_one")
    return rows, history


def main() -> None:
    from ml.data.utils.db import session_scope
    from ml.models.bundle import load

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--if-stale", action="store_true", help="only when there are new games")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.if_stale and (previous := read_results()):
        with session_scope() as session:
            if (previous.get("games_in_db"), previous.get("prices")) == (
                    games_in_db(session), prices_in_db(session)):
                return None
    check_frozen()
    bundle = load(FROZEN_VERSION)
    with session_scope() as session:
        count = games_in_db(session)
        rows, history = load_rows(session, bundle)
    scored = score_rows(rows, history, bundle)
    with session_scope() as session:
        odds = pd.read_sql("SELECT * FROM prop_odds", session.connection())
        priced = None
        if len(odds):
            cutoffs = (odds.groupby("game_id")["tipoff_et"].min() - NEWS_MARGIN).to_dict()
            fair_rows, _ = load_rows(session, bundle, cutoffs=cutoffs)
            fair_rows = fair_rows[fair_rows["game_id"].isin(cutoffs)]
            if len(fair_rows):
                priced = market_rows(score_rows(fair_rows, history, bundle), odds)
    new = scored["game_date"].dt.date >= NEW_GAMES_FROM
    old = scored[~new].reset_index(drop=True)
    if args.check:
        return check_yardstick(old)
    new = scored[new].reset_index(drop=True)
    result = {"scored_at": datetime.now().isoformat(timespec="minutes"), "model": FROZEN_VERSION,
              "games_in_db": count, "last_night": night(new) if len(new) else None,
              "season": evaluate(old), "groups": breakdown(old),
              "new": evaluate(new) if len(new) else None,
              "prices": len(odds), "market": market_group(priced, history, new=True),
              "market_season": market_group(priced, history, new=False)}
    RESULTS.parent.mkdir(exist_ok=True)
    partial = RESULTS.with_suffix(".tmp")  # the page may read at any moment
    partial.write_text(json.dumps(result, indent=1))
    partial.replace(RESULTS)
    print_result("Season so far", result["season"])
    print(pd.DataFrame(result["groups"]).round(4).to_string(index=False))
    if result["new"]:
        print_result("New games", result["new"])
    for title, group in (("Season so far", "market_season"), ("New games", "market")):
        print(f"\nBookmakers, {title.lower()}:", result[group])


def read_results() -> dict | None:
    try:
        return json.loads(RESULTS.read_text())
    except (OSError, ValueError):
        return None


MIN_LINES, MIN_ODDS_NIGHTS, MIN_BOOKS = 500, 10, 2
#: Closing prices have no exact time, so the model gets no news from the last half hour.
NEWS_MARGIN = pd.Timedelta(minutes=30)


def market_rows(scored: pd.DataFrame, odds: pd.DataFrame) -> pd.DataFrame:
    """One row per player and stat with prices: the books' chance and the model's.

    Uses the .5 line most books closed at. `scored` must know nothing later than NEWS_MARGIN
    before the start.
    """
    total = 1 / odds["over"] + 1 / odds["under"]
    # Outside this the two sides cannot be from the same moment.
    odds = odds[(odds["line"] % 1 == 0.5) & total.between(1, 1.25)].copy()
    # The two prices add up to more than 100%. Scaling them back removes the margin.
    odds["fair"] = (1 / odds["over"]) / (1 / odds["over"] + 1 / odds["under"])
    # Average prices, not the best: after the game, a price that had been withdrawn cannot be
    # told apart, and a single stale one would look like value.
    lines = odds.groupby(["game_id", "player_id", "stat", "line"], as_index=False).agg(
        books=("fair", "size"), market=("fair", "mean"), over=("over", "mean"), under=("under", "mean"))
    lines = lines[lines["books"] >= MIN_BOOKS]
    lines = lines.sort_values(["books", "line"]).groupby(
        ["game_id", "player_id", "stat"], as_index=False).last()
    rows = lines.merge(scored, on=["game_id", "player_id"])
    q = [r[f"{r['stat']}_q"] for _, r in rows.iterrows()]
    rows["model"] = [float(prob_exceeds(a, b)[0]) for a, b in zip(q, rows["line"])]
    return rows


def evaluate_market(rows: pd.DataFrame, outcomes: pd.DataFrame) -> dict:
    """Model against the books on the same lines, then one-unit bets at the average price."""
    from ml.models.parlay import STRESS

    actual = outcomes.set_index(["game_id", "player_id"])
    y = np.array([actual.at[(g, p), s] for g, p, s in zip(rows["game_id"], rows["player_id"], rows["stat"])])
    hit = (y > rows["line"].to_numpy()).astype(float)
    model, market = rows["model"].to_numpy(), rows["market"].to_numpy()
    diff = (model - hit) ** 2 - (market - hit) ** 2
    low, high = paired_interval(diff, rows["game_id"].to_numpy())
    # At most one side can qualify in practice; take the better if both do.
    over_value = (model - STRESS) * rows["over"].to_numpy() - 1
    under_value = (1 - model - STRESS) * rows["under"].to_numpy() - 1
    bet, on_over = np.maximum(over_value, under_value) > 0, over_value >= under_value
    price = np.where(on_over, rows["over"], rows["under"])
    profit = np.where(np.where(on_over, hit, 1 - hit) == 1, price - 1, -1.0)[bet]
    nights = int(rows["game_date"].nunique())
    result = {"lines": len(rows), "nights": nights, "brier_model": float(((model - hit) ** 2).mean()),
              "brier_market": float(((market - hit) ** 2).mean()), "low": float(low), "high": float(high),
              "bets": int(bet.sum()), "profit": float(profit.sum()),
              "enough": len(rows) >= MIN_LINES and nights >= MIN_ODDS_NIGHTS}
    if bet.sum() > 1:
        band = paired_interval(profit, rows["game_id"].to_numpy()[bet])
        result |= {"return": float(profit.mean()), "return_low": float(band[0]), "return_high": float(band[1])}
    return result


def market_group(priced: pd.DataFrame | None, history: pd.DataFrame, new: bool) -> dict | None:
    if priced is None:
        return None
    rows = priced[(priced["game_date"].dt.date >= NEW_GAMES_FROM) == new].reset_index(drop=True)
    return evaluate_market(rows, history) if len(rows) else None


def prices_in_db(session) -> int:
    from sqlalchemy import text

    return session.scalar(text("SELECT count(*) FROM prop_odds"))


def games_in_db(session) -> int:
    from sqlalchemy import text

    # Games with player stats: the result row can arrive before its box score.
    return session.scalar(
        text("SELECT count(DISTINCT game_id) FROM player_game_stats JOIN games USING (game_id) "
             "WHERE season >= :first"), {"first": FIRST_SEASON})


def night(new: pd.DataFrame) -> dict:
    """The latest night on its own. Shown for interest; the rules never judge one night."""
    last = new["game_date"].max()
    return {"date": str(last.date()), **evaluate(new[new["game_date"] == last].reset_index(drop=True))}


def print_result(title: str, result: dict) -> None:
    print(f"\n{title}: {result['nights']} nights, {result['games']} games, {result['player_games']} player-games")
    print(pd.DataFrame(result["stats"]).T.drop(columns=["gap_band"]).to_string())


def check_yardstick(scored: pd.DataFrame, trials: int = 200) -> None:
    """A right model should be called calibrated about 95% of the time; one whose overs are
    5 points too high should almost never be."""
    hits = simulate_hits(scored)
    truth = simulate_hits(scored, trials, seed=1)
    for stat in STATLINE_TARGETS:
        p = scored[f"{stat}_p"].to_numpy()
        top = np.quantile([calibration(p, h)[0] for h in hits[stat]], 0.95)
        right = np.mean([calibration(p, h)[0] <= top for h in truth[stat]])
        wrong = np.clip(p + 0.05, 0, 1)
        shifted = np.mean([calibration(wrong, h)[0] <= top for h in truth[stat]])
        print(f"{stat:20} right model passes {right:.0%}, 5 points too high passes {shifted:.0%}")


if __name__ == "__main__":
    main()
