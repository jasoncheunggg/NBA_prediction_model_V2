# Model results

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
