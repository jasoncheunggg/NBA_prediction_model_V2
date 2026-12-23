# Model results

The ongoing test on new games, with its rules, is in [test-plan.md](test-plan.md); live results
are on the app's Model test page.

## Against bookmakers, season so far (23 December 2026)

Closing prices from six US bookmakers (margin removed, averaged), 59 nights up to 22 December,
18,924 lines. Rules in [test-plan.md](test-plan.md). **The bookmakers were clearly closer.**

| Same lines | Model | Bookmakers |
|---|---|---|
| Average squared error (Brier), lower is better | 0.2528 | 0.2462 |
| Points | 0.2572 | 0.2494 |
| Rebounds | 0.2512 | 0.2465 |
| Assists | 0.2562 | 0.2462 |
| Threes | 0.2463 | 0.2421 |

- The gap is 0.0066 (95% interval 0.0052 to 0.0082). Saying 50% every time scores 0.2500, so on
  these lines the model did worse than a coin flip's forecast.
- **Betting wherever the model saw value lost money:** 7,527 one-unit bets, -376 units, -5.0% a bet
  (95% interval -7.3% to -2.8%).
- **Disagreeing with the bookmakers carried no information.** Where the model was at least 15 points
  higher than them (397 lines), it said 67%, they said 48%, and 48% happened. Where it was at
  least 15 lower (1,183 lines), it said 30%, they said 50%, and 51% happened.
- Mixing 10 to 20% of the model into their chance did not improve it; 30% or more made it worse.
  (This and the previous point were looked at afterwards, not fixed in the rules.)
- This does not contradict the calibration result. There the line is his own average; here it is
  the bookmakers' line, which already holds that and more.
- The comparison is somewhat hard on the model: its newest stored injury report is typically 2.5
  hours old at the start, while a closing price reflects all news.
- Herbert Jones is missing (another name in the feed; fixed for later games).

## This season, served model, 2026-12-23

`v2-points-defence` on 2026-27 games up to 22 December: 5,447 player-games with 18+ expected
minutes, 426 games. Never trained on; looked at once before, to confirm v2.

| Stat | Predicted over | Actual over | Calibration error (luck limit) | Pinball vs last 20 games | vs a smoothed average | Result |
|---|---|---|---|---|---|---|
| Points | 46.7% | 45.8% | 0.9 (1.8) | −5.9% (−6.7, −5.1) | −2.6% | Pass |
| Rebounds | 46.6% | 45.7% | 1.7 (1.9) | −5.1% (−5.8, −4.4) | −1.8% | Pass |
| Assists | 46.3% | 47.0% | 0.9 (1.9) | −4.5% (−5.3, −3.7) | −1.7% | Pass |
| Threes | 40.6% | 40.8% | 2.0 (1.8) | −3.9% (−4.8, −3.0) | −0.8% | **Fail: calibration** |

- **Threes:** partly because the model says exactly 0% for some players: 279 cases, of which 8
  hit. To be fixed in a new version, not in this one.
- **The benchmark in the rules is soft.** The smoothed average, added in review, is a fairer
  opponent; the model still beats it, by less.
- **Rebounds overs on top scorers** came out 3.6 percentage points too high, more than luck
  explains (p about 0.05 allowing for the eight groups checked).
- An exactly right model fails at least one of four stats about 17% of the time.
- None of this says anything about beating a bookmaker.

Lower is better for pinball loss, MAE, log loss and calibration error (ECE). Line ECE is
measured at a half-point line near each player's 20-game average: 0.01 means a stated 60%
happens about 59–61% of the time.

## Baseline (v1-baseline), 2026-12-23

Trained through 2023-24, tested on 2024-25 and 2025-26 (55,605 appearances).

| Stat | Pinball | Old project | Median MAE | Old project | Line ECE |
|---|---|---|---|---|---|
| Points | 1.294 | 1.294 | 4.55 | 4.55 | 0.007 |
| Rebounds | 0.535 | 0.534 | 1.88 | 1.88 | 0.006 |
| Assists | 0.371 | 0.371 | 1.31 | 1.31 | 0.008 |
| Threes | 0.239 | 0.239 | 0.85 | 0.85 | 0.011 |

Availability model, same split (92,149 candidates): accuracy 87.4% (old 87.3%), ROC-AUC
0.950 (0.950), log loss 0.266 (0.267), expected-minutes MAE 4.41 (4.41).

## Do opponent features help? 2026-12-23

Same games, each variant against the baseline. Pinball change in %, with a 95% interval from
resampling whole games; negative is better. The rule: keep only what beats the baseline on
pinball AND line ECE.

| Stat | Features | Pinball change | Line ECE (baseline) | Verdict |
|---|---|---|---|---|
| Points | team defence | −0.23 (−0.32, −0.15) | 0.0065 (0.0074) | **adopted** |
| Points | versus opponent | −0.02 (−0.08, +0.04) | 0.0048 (0.0074) | no pinball gain |
| Points | tracked defenders | +0.02 (−0.04, +0.08) | 0.0078 (0.0074) | no |
| Points | all three | −0.29 (−0.38, −0.20) | 0.0068 (0.0074) | passes, no clear gain over team defence |
| Rebounds | team defence | −0.10 (−0.19, −0.02) | 0.0083 (0.0061) | worse calibration |
| Rebounds | versus opponent | +0.01 (−0.05, +0.07) | 0.0055 (0.0061) | no pinball gain |
| Rebounds | tracked defenders | −0.02 (−0.07, +0.05) | 0.0072 (0.0061) | no |
| Rebounds | all three | −0.17 (−0.27, −0.08) | 0.0098 (0.0061) | worse calibration |
| Assists | team defence | −0.17 (−0.26, −0.09) | 0.0120 (0.0079) | worse calibration |
| Assists | versus opponent | +0.04 (−0.02, +0.10) | 0.0085 (0.0079) | no |
| Assists | tracked defenders | −0.01 (−0.08, +0.05) | 0.0088 (0.0079) | no |
| Assists | all three | −0.23 (−0.32, −0.13) | 0.0092 (0.0079) | worse calibration |
| Threes | team defence | −0.08 (−0.16, −0.01) | 0.0143 (0.0111) | worse calibration |
| Threes | versus opponent | −0.07 (−0.12, −0.01) | 0.0150 (0.0111) | worse calibration |
| Threes | tracked defenders | −0.06 (−0.11, −0.01) | 0.0130 (0.0111) | worse calibration |
| Threes | all three | −0.03 (−0.12, +0.05) | 0.0150 (0.0111) | no |

**Adopted: v2-points-defence.** Points uses team defence; the other stats stay on the
baseline. A three-member review council agreed unanimously, without seeing 2026-27.

Checked afterwards on 2026-27 to 22 December (9,119 appearances): points pinball −0.29%
(−0.51, −0.06), line ECE 0.0102 against 0.0149.

### Read this honestly

- The gain is real but tiny. It is not evidence of an edge over a sportsbook.
- For points, calibration is "no worse", not proven better: the ECE difference is −0.0009
  with an interval of −0.0055 to +0.0035, and 2024-25 alone was slightly worse.
- Team defence nudges P(over) up, by about 0.5 points of probability for points. A likely
  cause, not proven: the features are raw values, so league-wide drift can look like weak
  defence. Versions relative to the league average are the next thing to try. They need
  judging on new games, because these seasons have now been used for choosing.
- Head-to-head history and tracked matchups did not earn a place in the model. Treat them on
  the page as context, not as a signal.

## Parlays: linked legs or simple multiplication? 2026-12-23

Same-game slips drawn from games after 2024-25, with correlations fitted on 2024-25 only.
Overs near each player's recent average; 6,000 slips per row, standard error 0.3 to 0.6 points.

| Slip | Really hit | Linked (used) | Multiplied |
|---|---|---|---|
| One player, 2 legs | 25.8% | 24.5% | 20.3% |
| One player, 3 legs | 15.3% | 14.9% | 9.2% |
| One top scorer, 2 legs | 24.4% | 25.1% | 22.0% |
| One top scorer, 3 legs | 13.1% | 14.7% | 10.3% |
| Different players, 2 legs | 20.4% | 20.2% | 20.0% |
| Different players, 3 legs | 8.9% | 9.4% | 9.2% |
| Different players, 4 legs | 4.4% | 4.3% | 4.1% |

- For one player, multiplying is badly wrong. For different players it hardly matters.
- A star's stats move together less than a role player's (points and assists: 0.05 against
  0.25), so the correlation depends on projected points. A single average overpriced stars.
- **Three-leg parlays on a top scorer still come out somewhat too high.** Be sceptical of value
  there. Part of the cause is the single lines: overs on top scorers run 0.7 to 1.6 percentage
  points high in these games, and a parlay multiplies that.
- Not tested: value against real sportsbook prices, and links between different games.

## Is it worth retraining as the season goes on? 2026-12-23

Tested on 2,834 appearances from 1 to 22 December 2026, against the served setup (trained
through 2025-26).

| Trained through | Points pinball | Assists pinball |
|---|---|---|
| 2024-25 (a season older) | +0.06% (−0.18, +0.31) | +0.05% (−0.15, +0.27) |
| November 2026 (two months newer) | −0.13% (−0.34, +0.05) | −0.13% (−0.30, +0.06) |

No difference is clear of zero, so new games feed the features automatically but the model is
not refitted automatically. Newer data may help slightly: repeat this around the All-Star
break, with rebounds and threes included.

## Reproduce

The served models are trained through 2025-26, so 2026-27 stays a fair test.

```bash
.venv/bin/python -m ml.models.bundle --version NAME                     # baseline
.venv/bin/python -m ml.models.bundle --version NAME --groups points=team_defence
.venv/bin/python -m ml.evaluation.compare_features                      # ~8 min
.venv/bin/python -m ml.evaluation.compare_features --report             # add --confirm after choosing
.venv/bin/python -m ml.evaluation.calibration_noise
```
