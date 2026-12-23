"""Joint probabilities, checked against cases with a known answer."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

from ml.models.parlay import (
    Leg, as_fraction, correlation_matrix, decimal_odds, evaluate, hit_distribution, key,
    impossible, load_correlations, offered_fraction, pair_correlation,
)
from ml.models.player_statlines import STATLINE_TARGETS


def leg(p=0.5, *, game="g", team=1, player=1, stat="points", over=True,
        line=20.5, scoring=15.0) -> Leg:
    return Leg(game, team, player, stat, over, p, line, scoring)


def test_different_games_simply_multiply() -> None:
    out = evaluate([leg(0.6, game="a"), leg(0.5, game="b", player=2), leg(0.4, game="c", player=3)])
    assert out["p"] == pytest.approx(0.12, abs=0.003)
    assert out["independent"] == pytest.approx(0.12) and not out["same_game"]
    assert sum(out["counts"]) == pytest.approx(1)


def test_matches_the_exact_two_leg_answer() -> None:
    rho = pair_correlation(leg(), leg(stat="rebounds"), load_correlations())
    exact = multivariate_normal.cdf(norm.ppf([0.55, 0.45]), cov=[[1, rho], [rho, 1]])
    assert evaluate([leg(0.55), leg(0.45, stat="rebounds")])["p"] == pytest.approx(exact, abs=0.004)


def test_direction_matters() -> None:
    """Points and threes rise together: both overs beat multiplying, one of each does not."""
    both = evaluate([leg(), leg(stat="three_pointers_made", line=2.5)])
    split = evaluate([leg(), leg(stat="three_pointers_made", line=2.5, over=False)])
    assert both["p"] > both["independent"] > split["p"]
    # Two unders are exactly as linked as two overs.
    unders = evaluate([leg(over=False), leg(stat="three_pointers_made", line=2.5, over=False)])
    assert unders["p"] == pytest.approx(both["p"])


def test_single_leg_chances_are_kept() -> None:
    legs = [leg(0.3), leg(0.7, stat="three_pointers_made"), leg(0.6, stat="assists")]
    counts = hit_distribution(np.array([0.3, 0.7, 0.6]), correlation_matrix(legs, load_correlations()))
    assert counts @ np.arange(4) == pytest.approx(1.6, abs=0.01)  # expected hits: the sum


def test_every_same_game_pair_has_a_measured_value() -> None:
    rho = load_correlations()
    for relation in ("same_player", "teammates", "opponents"):
        for a in STATLINE_TARGETS:
            for b in STATLINE_TARGETS:
                if relation != "same_player" or a != b:
                    assert key(relation, a, b) in rho


def test_a_big_same_game_slip_still_gives_a_valid_matrix() -> None:
    legs = [leg(player=i, team=i % 2, stat=s, over=i % 3 > 0, line=2.5) for i in range(3) for s in STATLINE_TARGETS]
    matrix = correlation_matrix(legs, load_correlations())
    assert np.linalg.eigvalsh(matrix).min() > 0 and np.allclose(np.diag(matrix), 1)
    assert 0 < evaluate(legs)["p"] < 0.5


def test_same_stat_twice_and_single_legs_are_refused() -> None:
    with pytest.raises(ValueError):
        evaluate([leg(0.5), leg(0.4)])
    with pytest.raises(ValueError):
        evaluate([leg()])


def test_value_against_offered_odds() -> None:
    out = evaluate([leg(0.5, game="a"), leg(0.5, game="b")], odds=5.0)
    assert out["break_even"] == pytest.approx(0.2)
    assert out["value"] == pytest.approx(0.25, abs=0.02)
    assert out["stressed_value"] < out["value"]


@pytest.mark.parametrize(("text", "expected"), [("+450", 5.5), ("-120", 1 + 100 / 120), ("5.5", 5.5), (" 22/10 ", 3.2), ("3/1", 4.0), ("1 / 2", 1.5), ("evens", 2.0)])
def test_odds_formats(text, expected) -> None:
    assert decimal_odds(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["", "abc", "450", "1", "+50", "0.5", "nan", "+nan", "inf", "+inf", "3", "3/0", "0/5", "-3/1", "3/1/2", "nan/1"])
def test_unclear_odds_are_refused(text) -> None:
    """"450" is probably a forgotten plus sign; guessing would flip the value."""
    with pytest.raises(ValueError):
        decimal_odds(text)


@pytest.mark.parametrize(
    ("profit", "text"),
    [(3.0, "3/1"), (1.9, "19/10"), (2.21, "22/10"), (1.0, "1/1"), (0.98, "1/1"), (0.45, "45/100"),
     (9.98, "10/1"), (14.3, "14/1"), (0.001, "1/100")],
)
def test_fair_odds_as_a_fraction(profit, text) -> None:
    assert as_fraction(profit) == text


@pytest.mark.parametrize("text", ["22/10", "3/1", "11/4", "1/1", "8/11", "100/30"])
def test_typed_fractions_survive_saving(text) -> None:
    top, bottom = map(int, text.split("/"))
    shown = offered_fraction(decimal_odds(text))
    assert eval(shown) == pytest.approx(top / bottom)
    assert text == "100/30" or eval(text) == eval(shown)


def test_a_stars_stats_are_less_linked_than_a_role_players() -> None:
    def rho(scoring):
        return pair_correlation(
            leg(scoring=scoring), leg(stat="assists", scoring=scoring), load_correlations())

    assert rho(6.0) > rho(12.0) > rho(25.0)
    assert rho(25.0) == rho(40.0)  # held flat beyond the data, never extrapolated


def test_contradicting_legs_are_refused() -> None:
    under = leg(over=False, line=10.5)
    assert "12 points" in impossible([under, leg(stat="three_pointers_made", line=3.5)])
    assert impossible([under, leg(stat="three_pointers_made", line=2.5)]) is None  # 9 points
    assert impossible([under, leg(stat="three_pointers_made", line=3.5, player=2)]) is None
    with pytest.raises(ValueError):
        evaluate([under, leg(stat="three_pointers_made", line=3.5)])


def test_whole_number_lines_are_refused() -> None:
    with pytest.raises(ValueError, match="end in .5"):
        evaluate([leg(line=20.0), leg(stat="assists")])
