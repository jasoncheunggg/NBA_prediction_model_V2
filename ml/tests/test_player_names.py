"""Tests for feed-name -> player_id resolution.

The collisions pinned here are real pairs in the ingested table, not invented ones.
"""

from __future__ import annotations

import pytest

from ml.data.utils.player_names import (
    feed_name_to_full_name,
    normalise,
    normalise_variants,
    resolve_player_id,
)

# Both Thunder players in 2024-25, one character apart.
JALEN_WILLIAMS = (1631114, "Jalen Williams")
JAYLIN_WILLIAMS = (1631119, "Jaylin Williams")
KENRICH_WILLIAMS = (1629026, "Kenrich Williams")

# Father and son, both in the table because the range starts 2004-05.
GARY_PAYTON = (764, "Gary Payton")
GARY_PAYTON_II = (203901, "Gary Payton II")


@pytest.mark.parametrize(
    ("feed", "expected"),
    [
        ("Brown, Jaylen", "Jaylen Brown"),
        ("Tatum, Jayson", "Jayson Tatum"),
        # The suffix sits on the surname side of the comma, so it needs no special
        # casing -- this is why no suffix list exists anywhere in the module.
        ("Payton II, Gary", "Gary Payton II"),
        ("Porter Jr., Kevin", "Kevin Porter Jr."),
        ("Butler III, Jimmy", "Jimmy Butler III"),
        # Multi-token given names survive for the same reason.
        ("Navarro, Juan Carlos", "Juan Carlos Navarro"),
        # Whitespace noise from a PDF parse.
        ("  Holiday ,  Jrue  ", "Jrue Holiday"),
        # No comma: assumed already in given-surname order rather than mangled.
        ("Jaylen Brown", "Jaylen Brown"),
    ],
)
def test_feed_name_to_full_name(feed: str, expected: str) -> None:
    assert feed_name_to_full_name(feed) == expected


def test_exact_match_separates_the_williamses() -> None:
    """The collision the strictness exists for: same team, same season, one letter."""
    pool = [JALEN_WILLIAMS, JAYLIN_WILLIAMS, KENRICH_WILLIAMS]

    assert resolve_player_id("Williams, Jalen", pool) == (1631114, "exact")
    assert resolve_player_id("Williams, Jaylin", pool) == (1631119, "exact")


def test_suffix_is_identifying_not_noise() -> None:
    """Father and son must never collapse. Stripping suffixes would merge 12 such
    pairs, all with both men in the table."""
    pool = [GARY_PAYTON, GARY_PAYTON_II]

    assert resolve_player_id("Payton, Gary", pool) == (764, "exact")
    assert resolve_player_id("Payton II, Gary", pool) == (203901, "exact")


def test_accents_resolve_through_normalisation() -> None:
    pool = [(1630163, "Bogdan Bogdanović"), (203992, "Bojan Bogdanović")]

    # An ASCII feed spelling still lands on the right player, because the two
    # differ in the given name rather than only in accents.
    assert resolve_player_id("Bogdanovic, Bogdan", pool) == (1630163, "normalised")


def test_unambiguous_accents_normalise() -> None:
    """Of the 16 non-ASCII characters in `players`, all but one decompose to a
    single sensible ASCII form under NFKD."""
    assert normalise("Bogdanović") == "bogdanovic"
    assert normalise("Quiñones") == "quinones"
    assert normalise("Anžejs Pasečņiks") == "anzejs pasecniks"
    assert normalise("Pacôme Dadiet") == "pacome dadiet"


def test_ambiguous_folds_produce_both_spellings() -> None:
    """`Đ` is the only character in the table NFKD cannot decompose, and it is
    written both ways in the wild. Generating both beats guessing one and finding
    out through unmatched rows."""
    assert normalise_variants("Nikola Đurišić") == {"nikola durisic", "nikola djurisic"}
    assert normalise_variants("Müller") == {"muller", "mueller"}

    # Names with no ambiguous character cost nothing: exactly one key.
    assert normalise_variants("Jaylen Brown") == {"jaylen brown"}


def test_either_transliteration_resolves() -> None:
    """The point of the variants: the feed may spell it either way, and both land
    on the same player without a hand-declared alias."""
    pool = [(1642273, "Nikola Đurišić"), JALEN_WILLIAMS]

    assert resolve_player_id("Durisic, Nikola", pool) == (1642273, "normalised")
    assert resolve_player_id("Djurisic, Nikola", pool) == (1642273, "normalised")


def test_variants_never_override_an_exact_match() -> None:
    """Expansion must not let a loose spelling outrank an exact one."""
    pool = [(1, "Jalen Williams"), (2, "Jaylin Williams")]
    assert resolve_player_id("Williams, Jalen", pool) == (1, "exact")


def test_feed_omitting_a_suffix_still_resolves() -> None:
    """Real miss from 2025-01-11: the report writes "Butler, Jimmy" where this schema
    has "Jimmy Butler III", and no plain "Jimmy Butler" exists -- so ignoring the
    suffix leaves exactly one candidate."""
    pool = [(202710, "Jimmy Butler III"), (1630215, "Jared Butler")]

    assert resolve_player_id("Butler, Jimmy", pool) == (202710, "suffix-insensitive")


def test_suffix_insensitive_pass_still_refuses_father_and_son() -> None:
    """The pass above must not undo the father/son rule. With both men present,
    ignoring the suffix is ambiguous and therefore refused -- and the exact pass has
    already matched each of them correctly, so it is never reached for them."""
    pool = [GARY_PAYTON, GARY_PAYTON_II]

    # Exact still wins for both.
    assert resolve_player_id("Payton, Gary", pool) == (764, "exact")
    assert resolve_player_id("Payton II, Gary", pool) == (203901, "exact")

    # And a spelling that reaches the suffix-insensitive pass is refused.
    player_id, reason = resolve_player_id("Payton Jr., Gary", pool)
    assert player_id is None
    assert "ambiguous ignoring suffixes" in reason


def test_ambiguity_is_refused_not_guessed() -> None:
    """Two players with the same name is a refusal. Picking one by ordering would be
    a coin flip that nothing downstream could detect."""
    pool = [(1, "Brandon Williams"), (2, "Brandon Williams")]

    player_id, reason = resolve_player_id("Williams, Brandon", pool)
    assert player_id is None
    assert "ambiguous" in reason


def test_unmatched_name_returns_a_usable_reason() -> None:
    player_id, reason = resolve_player_id("Nonexistent, Player", [JALEN_WILLIAMS])
    assert player_id is None
    assert "no match" in reason
    # The reason carries the reassembled name, so a log line is actionable.
    assert "Player Nonexistent" in reason


def test_normalise_does_not_strip_suffixes() -> None:
    assert normalise("Gary Payton II") != normalise("Gary Payton")
    assert normalise("Tim Hardaway Jr.") != normalise("Tim Hardaway")
    # But punctuation drift inside a suffix is tolerated.
    assert normalise("Tim Hardaway Jr.") == normalise("Tim Hardaway Jr")


def test_suffix_set_off_by_its_own_comma() -> None:
    assert feed_name_to_full_name("Udeh, Jr., Ernest") == "Ernest Udeh Jr."
