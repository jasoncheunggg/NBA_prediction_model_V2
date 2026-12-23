# NBA player props

A local tool for one person, on one Mac. Pick a player in tonight's slate, type a line
(points / rebounds / assists / threes), and see P(over), P(under), the projected median, a
10–90% range, the expected minutes behind them, and a defensive-matchup panel. Lines can be
combined into a parlay. Lines are
typed by hand. The owner is still learning: explain non-obvious choices in commit messages.

Out of scope for the MVP: deployment, accounts, team-game forecasts, a
separate frontend framework.

## Known issue: VPNs block stats.nba.com

Through a VPN, nba_api calls hang and end in ReadTimeout. That says nothing about whether the
data exists, so never read it as "no data for that season". nba_api scripts stay standalone,
resumable and fail-fast: a short timeout and one quick connectivity check that prints
"stats.nba.com unreachable: is the VPN on?". The injury-report CDN works through a VPN.

## Non-negotiables

*Owner's section: never weaken or remove it without asking.*

- No leakage. Features use only data from strictly before the game. Use PREDICTED minutes,
  never actual. Chronological splits only. Accuracy that looks too good is a bug to hunt.
- Select features from an explicit list, never by name prefix.
- Leave missing values as NaN; no imputation.
- Never fuzzy-match player names.
- Say "edge"/"value", never "arbitrage". Don't claim to beat the books.
- Keep it small: no new frameworks or layers without a concrete reason.

## Working method (non-negotiable)

*Owner's section: never weaken or remove it without consulting the owner.*

- For each task, use agent swarms if it enhances the speed, performance or results to a
  worthwhile degree when appropriate.
- For each decision, use multiple agents as an audit council to make decisions.
- If appropriate, consult the owner to install a plugin or skills to enhance the quality of
  outputs.

## Architecture

- `app/`: SQLAlchemy models (`models/raw.py` = NBA data, `models/slate.py` = ours) and the
  FastAPI page (server-rendered Jinja2, no React).
- `ml/data/`: ingestion. `update.py` is the one nba_api batch; `ingest_injuries.py`
  is separate. `ml/daily.py` runs both and is the manual fallback.
- `ml/features/`: point-in-time features. `ml/models/`: training and the saved bundle.
- `ml/slate.py`: projections for a date. Page requests read only the DB and never
  call nba_api.
- `app/updater.py`: while the page runs, starts `ml.auto` as a separate process every 15
  minutes to fetch only what is missing. So starting the page DOES lead to nba_api calls.
  New games feed the features; model weights change only when a new version is trained.
- `line_checks` and `parlay_checks` are append-only, enforced by a database trigger. Grades are computed, never stored.
- `ml/evaluation/`: backtests. `salvage/` (gitignored): the abandoned project, reference only.
- Flow: candidate pool → availability model → expected minutes → player features → quantiles
  per stat → `prob_exceeds(line)`.

## Modelling standards

- **One feature path.** Training and tonight's slate both go through `build_pool` and
  `add_statline_features`. A test asserts they agree; never add a second path.
- `player_matchups` holds one total per pair per SEASON, so the current season's total
  includes later games. Models may read PRIOR seasons only. The page may show the current one.
- Projections are conditional on the player appearing.
- Judge models by pinball loss and over/under calibration at half-point lines. Interval
  coverage misleads for low-count stats such as threes.
- Never multiply same-game legs. `ml/models/parlay.py` joins them with correlations measured on
  held-out games; one player's depend on how much he scores. Refit after changing the model:
  `python -m ml.evaluation.parlay_correlation --save`.
- Stats are whole numbers, so a whole-number line can push. Use `line_chances`, not
  `prob_exceeds`, for anything shown to the owner; parlays accept only .5 lines.
- Show odds as fractions in the owner's style (3/1, 22/10), never American or decimal.
- A new feature stays only if it beats the active model on the same held-out games.
- Model versions are never overwritten. `ml/models/active_model.txt` names the served one.
- `docs/test-plan.md` holds the frozen rules of the live test. Never change them, or the frozen
  model, once results exist; a change starts a new dated test.
- Against bookmakers, a forecast may only use injury reports published before the price was taken.
  Odds are closing prices, fetched after the games. In a finished game the feed's plain `odds` are
  in-game prices that know the result: use only `closeOdds`.
- Results live in [docs/results.md](docs/results.md), never here.

## Data quirks

- All dates and times are New York time (`nba_today()`, `nba_now()`), never the Mac's clock.
- `LeagueGameLog` returns games in progress (WL is null). They must be dropped.
- Never mark an empty response, or a season still in progress, as successfully ingested.
- `games` holds finished games only; upcoming ones are in `scheduled_games`.
- Starters: use BoxScoreTraditionalV3 first; V2 is missing most games since 2025-26.
- `team_submitted` false means the team has not filed yet, never that it is healthy. Until it
  files, `ml/slate.py` uses its previous game's report and the page says so.
- Injury reports parse from 2019-12-20 and need Java. A missing report for today is not final.
- Tracked matchups start in 2017-18 and have no playoffs. Don't re-check.
- Cancelled games are stored 0-0; exclude them everywhere.
- Name aliases go in `ml/data/utils/player_names.py`, only after checking team and date overlap.
- The NBA data is scraped: never commit or publish it. The same goes for `prop_odds`, which must
  also be deleted if the odds account is closed. The odds key lives only in `.env`.

## Environment and commands

Python 3.12 in `.venv` (pinned; not the `class` env). Postgres 16 in Docker on port **5433**
(the old project owns 5432). No `psql` on the Mac: use
`docker compose exec postgres psql -U nba -d nba_props`.

```bash
docker compose up -d                      # database
.venv/bin/python -m ml.daily              # by hand, if needed: VPN OFF (calls nba_api)
.venv/bin/python -m ml.daily --injuries   # injury reports only: VPN on or off
.venv/bin/python -m ml.data.validate      # data checks
.venv/bin/python -m app.main              # the page, http://127.0.0.1:8000
.venv/bin/python -m ml.slate              # tonight in the terminal
.venv/bin/python -m pytest -q
```

## Keeping this file

Lasting rules only: no task lists, progress, session notes, metrics or results. Under ~150
lines. Update it in the same commit as the change that makes it true. Ask before writing a
change to the project's direction or architecture.
