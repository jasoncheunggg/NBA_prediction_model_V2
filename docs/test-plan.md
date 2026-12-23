# How the model is being tested

Fixed on 23 December 2026, before that night's first game and before any result below was
looked at. The rules are not changed afterwards; a change starts a new test with a new date.

**Frozen model:** `v2-points-defence`, trained through 2025-26. SHA-256 of the saved file:
`a9d4e870de6d4a58266fd3209bb93ae61b25ebe362a4d7bc577e062506fceca4`. A new model restarts the
count.

## The three tests

| Test | Games | Question |
|---|---|---|
| 1. Season so far | 2026-27 up to 22 December 2026 | Are the chances accurate, and better than simple averages? |
| 2. New games | From 23 December 2026 | Does that hold on games nobody had seen? |
| 3. Bookmakers | Games with closing prices (changed, see the end) | Does it know anything they don't? |

Test 1 is not perfectly clean: these games were looked at once, on 23 December, to confirm the
choice of v2. No part of the model was fitted on them. Test 2 is clean.

## Rules

- **Players:** at least 18 expected minutes, and he played.
- **Line (tests 1 and 2):** the half-point line at his 20-game average, rounded down plus 0.5.
- **Simple benchmark:** the spread of his own previous 20 games (at least 5), before that date.
- **Luck band:** 1,000 simulated sets of the same games, drawn from the model's own chances with
  same-game links. The middle 95% is what luck alone explains if the model is exactly right.
- **Pass, for each stat, needs both:**
  1. lower pinball loss than the simple benchmark, with a 95% interval clear of zero (resampling
     whole games);
  2. a calibration error no higher than the top of the luck band.
- **Bookmakers:** average the books' chances for the same line, with their margin removed. Main
  score: Brier, on the same lines. Second: one-unit bets at the best price wherever the model
  still shows value with its chance cut by 3 percentage points.
- **Too early to say:** below 20 nights for test 2, and below 500 graded lines over 10 nights
  for test 3. One night never counts as a pass or a fail.

Forecasts are rebuilt after the games from what was known before tip-off: earlier games only, and
injury reports published before the start.

*Clarified 23 December 2026, before any odds were collected:* against bookmakers, the forecast
uses only injury reports published by the time the prices were taken, and all prices for a game
come from the same look. Otherwise later news would pass for value.

## Test 3 changed on 23 December 2026, before any odds were stored or compared

Odds were going to be collected in the hours before tip-off. The provider turned out to keep each
bookmaker's closing price (its price "at event start time"), so they are now fetched after the
games. This replaces the two rules above about when prices are taken. For test 3:

- **Two groups, never mixed:** the season so far (up to 22 December) and new games (from
  23 December). Each needs 500 lines over 10 nights. Only the new games are a clean test.
- **Injury news:** only reports published at least 30 minutes before the start. The exact moment
  of a closing price is not documented, so this errs against the model.
- **Prices used:** both sides at the same line, together adding up to between 100% and 125%, and
  at least two bookmakers on that line. The line most bookmakers offer is used.
- **Bets are made at the average price, not the best one.** A finished game does not show whether
  a bookmaker had withdrawn its price, and one stale price would look like value.
