# How the model and the app work

Written 23 December 2026 for model `v2-points-defence`. Test results are quoted briefly here;
the full tables are in [results.md](results.md).

## In short

For each player on tonight's slate, the app:

1. estimates **how many minutes** he will play,
2. uses those minutes and his recent form to predict **a range of outcomes** for points,
   rebounds, assists and threes, not just one number,
3. reads the chance of going over or under **your line** from that range.

It predicts well-calibrated chances: when it says 60%, it should happen about 60% of the time.
Against bookmakers' closing prices this season it was clearly **less accurate than they were**
(see results.md), so it does not show where a bookmaker is wrong.

---

# Part 1: the model

## The data

Everything is in a Postgres database on your Mac.

| Data | Amount | Covers | Source |
|---|---|---|---|
| Games | 28,816 | 2004-05 to now | stats.nba.com |
| Player box scores | 602,603 | 2004-05 to now | stats.nba.com |
| Injury report entries | 206,794 | December 2019 to now | NBA's official PDFs |
| Defender matchups | 1,299,047 | 2017-18 to now, season totals | stats.nba.com |
| Starting lineups | in the box scores | 2019-20 to now | stats.nba.com |

The model trains on **2019-20 onward**, because injury reports and starting lineups are only
available from then. Older games feed the head-to-head history on the page.

## Two stages

```
who might play  ->  STAGE 1: minutes  ->  STAGE 2: stats  ->  chance at your line
                    will he play?          a range for each
                    for how long?          of 4 stats
```

### Stage 1: expected minutes

Two models work together:

- **Will he play?** Trained on 300,434 cases where a player might have played (62% did).
- **How long, if he does?** Trained on the 185,106 cases where he played.

`expected minutes = chance he plays x minutes if he plays`

Both use the same 12 inputs: his injury status, how many hours before tip-off it was reported,
days since his last game, his number of games so far, and his average minutes and starts over
several windows. Injury status matters most for whether he plays; his average minutes over his
last 5 games matter most for how long.

### Stage 2: the stat ranges

There is one model per stat, each trained on the same 185,106 player-games. Each predicts seven
points on the range: the 5th, 10th, 25th, 50th, 75th, 90th and 95th percentiles. The 50th is the
**median** on the page, and the 10th to 90th is the **range**.

| Inputs | Count | Used by |
|---|---|---|
| Expected minutes, from stage 1 | 1 | all four stats |
| Home or away, games so far, days since last game | 3 | all four stats |
| Recent averages: 14 stats x 4 windows | 56 | all four stats |
| Opponent's defence: 7 measures x 4 windows | 28 | **points only** |

- **The 14 stats:** minutes, starts, points, rebounds, assists, steals, blocks, turnovers, and
  field goals, threes and free throws made and attempted.
- **The 4 windows:** his last 5, 10 and 20 games, and a long-run average. For players the long run
  goes back to 2019-20, not just this season. For team defence it covers this season only.
- **The 7 defence measures:** defensive rating, pace, and points, rebounds, assists, threes made
  and threes attempted allowed.

What each model leans on most is his recent record in that stat. For threes, attempts matter more
than makes, because makes are partly luck.

### From a range to a chance

The seven points are joined with straight lines, and the chance at your line is read off. For a
line of 24.5, that is the share of the range above 24.5. Beyond the outer points the model has
little evidence, so very extreme lines are rough estimates.

On a whole number like 20, the app also shows the chance of landing exactly on it (a void).

## The technical details

| | |
|---|---|
| Algorithm | CatBoost 1.2.8, gradient-boosted decision trees |
| Play / don't play | Classifier, log loss, 500 trees, depth 4, learning rate 0.05 |
| Minutes | Regressor, squared error, 500 trees, depth 4, learning rate 0.05 |
| Stats | `MultiQuantile` loss, 500 trees, depth 6, learning rate 0.05, one model per stat |
| Missing values | Left empty; CatBoost handles them itself |
| Trained on | 2019-20 to 2025-26 |
| Saved as | One versioned file with all six models and their input lists |

**Why trees?** They train in seconds on this much data, cope with missing values, and pick up
effects such as "minutes matter more when he starts" without being told.

## Avoiding cheating

The easiest way to build a model that looks great and fails in real life is to let it see the
future. These rules prevent that:

- Every input uses only games **before** the date being predicted.
- It uses **predicted** minutes, never the minutes he really played.
- Only injury reports published **before tip-off** count.
- Training minutes come from a model that had only seen **earlier** seasons.
- Tests always train on the past and check on later games, never a random mix.
- One piece of code builds both the training data and tonight's data, and a test checks they match.

## How well it does

Trained through 2023-24, then tested on 55,605 player-games from the next two seasons:

| Stat | Typical miss of the median | Calibration error at typical lines |
|---|---|---|
| Points | 4.5 | 0.7 percentage points |
| Rebounds | 1.9 | 0.6 |
| Assists | 1.3 | 0.8 |
| Threes | 0.8 | 1.1 |

It is right about whether a player plays 87% of the time.

A typical miss of 4.5 points sounds large, but single games really are that unpredictable. That
is why the app gives a chance and a range rather than one number.

## The opponent

Three ideas were tested. Each had to improve both the forecasts and the calibration:

| Idea | Result |
|---|---|
| Opponent's team defence | Kept for **points**; made the other stats' chances less reliable |
| His past games against this team | Dropped |
| Last season's tracked matchups with these defenders | Dropped |

So the matchup panel is **context for you**. Apart from team defence for points, nothing in it
changes the numbers.

## Parlays

Multiplying legs together assumes they are unrelated. For one player that is wrong: more minutes
lift his points, rebounds and assists together.

The app links legs in the same game using relationships measured on past games the model had not
trained on. It then simulates the parlay 200,000 times and counts how often every leg hits. The
technical name is a Gaussian copula.

- **Same player:** strongly linked, less so for stars than for role players.
- **Different players in one game:** almost unrelated.
- **Different games:** treated as unrelated.

---

# Part 2: the app

Start it with `.venv/bin/python -m app.main` and open http://127.0.0.1:8000. It runs only on your
Mac.

## Tonight

- Every game with its players, expected minutes, projected medians and injury status.
- A search box to find a player.
- With no games today, it shows the next date that has some.

## A player's page

- **Check a line:** pick a stat and type a line to see the chance of over and under.
- **Projections:** the median and 10–90% range for all four stats.
- **Expected minutes:** split into the chance he plays and his minutes if he does.
- **His games against this team:** recent meetings and career averages, beside this season.
- **Who has guarded him:** tracked results against tonight's opponents, season by season.
- **A likely defender**, marked "Inferred" because it is only a guess from position.
- **The opponent's defence** this season, with its rank out of 30.

## Parlay

- Combine 2 to 12 legs from one game or several.
- Shows the chance they all hit, and the fair odds as a fraction (22/10).
- Type the odds you are offered to see the value and the chance needed to break even.
- A stress test: what is left if every leg is 3 percentage points less likely.
- Also shows the chance of missing by one leg, the least likely leg, and the chance everyone plays.
- Refuses combinations that cannot happen, such as under 10.5 points with over 3.5 threes.

## My record

- Every line you check before tip-off is saved automatically. Parlays are saved when you choose.
- Results are filled in once the box score arrives.
- Compares predicted chances with what happened. Below about 30 lines per group, that is mostly luck.
- Entries **cannot be edited or deleted**, so the record stays honest.

## Automatic updates

While the app is running, it catches up when it starts, then checks every 15 minutes for:

- finished games, box scores and starting lineups,
- new injury reports before tonight's games,
- schedule, roster and trade changes.

New games change the projections right away. The model itself is **not retrained** automatically:
adding two extra months of games made no clear difference. The bottom of each page shows when it
last checked, and any problem.

---

# Part 3: limits to keep in mind

- **Chances assume he plays.** Check the injury status and expected minutes as well.
- **It only knows the numbers.** Not a coach's comment, a minutes limit, or a player resting, unless
  it is in the injury report.
- **It does not directly know who else is out.** If a star is injured, his teammates' numbers only
  rise once that shows in their own games.
- **Rebounds, assists and threes ignore the opponent.**
- **Overs on top scorers run about 1 percentage point high**, and three-leg parlays on one star are
  still too generous.
- **Early season and new players are weaker**, because there is little recent form to use.
- **"Value" depends on the model being right.** A small gap between its chance and the
  bookmaker's price is more likely to be model error than a real opportunity.

---

# Where things are

| | |
|---|---|
| `ml/data/` | Downloads and data checks |
| `ml/features/` | Turns past games into model inputs |
| `ml/models/` | The models, the saved versions and the parlay maths |
| `ml/evaluation/` | The tests behind every result quoted here |
| `ml/slate.py` | Tonight's projections |
| `ml/auto.py`, `app/updater.py` | Automatic updates |
| `app/` | The web page |
| [results.md](results.md) | Full test results, and the commands to repeat them |
