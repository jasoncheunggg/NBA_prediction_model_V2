"""Resolves player names from external feeds to this schema's `player_id`.

The NBA's injury report feed identifies players by name only -- `"Brown, Jaylen"` --
so every row has to be matched to a `players.player_id` before it is worth anything.
That match is the one place an injury feed can silently corrupt the dataset, so the
rules here are deliberately strict and the failure mode is "refuse", never "guess".

Why strict: `Jalen Williams` (1631114) and `Jaylin Williams` (1631119) were both
Thunder players in 2024-25. One character apart, same team, same season -- no
scoping by team or date separates them, and any fuzzy or edit-distance matcher
merges them. Exact matching is what keeps them apart, so nothing here is allowed to
be clever.

Three passes, each narrower than the last:

  1. Exact match on the reassembled name. The feed writes `"Surname[+suffix],
     Given"`; splitting on the first comma and swapping halves produces this
     schema's `"Given Surname"` directly. The suffix needs no special handling
     because it sits on the surname side of the comma -- verified round-trip exact
     for all 80 suffixed players in the table.
  2. Normalised match (case, accents, punctuation). Accepted **only** when exactly
     one candidate normalises to the same key.
  3. `NAME_ALIASES`, hand-declared, for the residue.

Anything unresolved returns None and is expected to be stored with the raw name and
a NULL `player_id`, not dropped -- so it can be resolved later without re-fetching.

**Suffixes are never stripped**, and that is a correctness rule rather than a style
choice. Stripping them collapses 12 father/son pairs that are *both* in this table,
because the ingested range starts in 2004-05 and the fathers were still playing:
Gary Payton / Gary Payton II, Tim Hardaway / Tim Hardaway Jr., Jaren Jackson /
Jaren Jackson Jr., Kevin Porter / Kevin Porter Jr., Larry Nance / Larry Nance Jr.,
and seven more. The suffix is identifying information.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping

#: Characters with **two** legitimate transliterations, where picking one would be a
#: coin flip on how the feed spells it. Both are generated and either may match.
#:
#: Surveyed against the real table rather than copied from a general list: of the 16
#: distinct non-ASCII characters in `players`, only `Đ` survives NFKD at all, and
#: only these four are genuinely ambiguous. The rest (`ć` `č` `ņ` `ñ` `í` `š` `ž`
#: `ô` `é` `ë` `á` `ģ` `ü`...) decompose to exactly one sensible ASCII form.
AMBIGUOUS_FOLDS: Mapping[str, tuple[str, ...]] = {
    # Serbo-Croatian D-with-stroke: `Đurišić` is written both `Durisic` and
    # `Djurisic`. The only character in the table that NFKD cannot decompose.
    "Đ": ("d", "dj"),
    "đ": ("d", "dj"),
    # Germanic umlauts carry a standard two-letter fallback spelling.
    "ö": ("o", "oe"),
    "ü": ("u", "ue"),
    "ä": ("a", "ae"),
    "Ö": ("o", "oe"),
    "Ü": ("u", "ue"),
    "Ä": ("a", "ae"),
    # Present in neither table today, but same class of ambiguity if either turns up.
    "ø": ("o", "oe"),
    "Ø": ("o", "oe"),
    "ß": ("ss", "s"),
}

#: Name suffixes, used **only** by the last-resort pass in `resolve_player_id`, which
#: refuses whenever ignoring them leaves more than one candidate. They are never
#: stripped for ordinary matching; see the module docstring.
SUFFIXES: frozenset[str] = frozenset({"jr", "sr", "ii", "iii", "iv", "v"})

#: Hand-declared last resort, the `ml/data/neutral_sites.py` pattern: accurate in
#: what it asserts, explicitly incomplete, and extended by hand as real unmatched
#: names turn up. Maps a normalised feed name to a `player_id`.
#:
#: Only for differences no rule can derive -- a *different given name*, not a
#: spelling or suffix variant, both of which the passes above handle.
NAME_ALIASES: Mapping[str, int] = {
    # Full given name in the report, short form in this schema (which takes its names
    # from nba_api). None of these is derivable by rule, and each surname has other
    # players behind it, so matching on the surname alone would be ambiguous:
    # `Olivier Sarr`, `Charles`/`Speedy Claxton`, `Chaundee`/`Troy Brown Jr.`,
    # several Reynoldses.
    "alexandre sarr": 1642259,  # Alex Sarr
    "nicolas claxton": 1629651,  # Nic Claxton
    "charles brown jr": 1629718,  # Charlie Brown Jr.
    "cameron reynolds": 1629244,  # Cam Reynolds
    # Mononym in this schema, full name in the report.
    "nene hilario": 2403,  # Nene
    "nathan mensah": 1641877,  # Nate Mensah
    "carlton carrington": 1642267,  # Bub Carrington -- Carlton is the given name
    # A different name *order*, not a different name: the report follows the Chinese
    # convention with the family name first, so "Yongxi, Cui" reassembles to
    # "Cui Yongxi" while this schema (from nba_api) carries "Yongxi Cui". Reversing
    # names generally would be far too blunt a rule -- it would wreck every other
    # entry -- so it is declared for the one player it applies to.
    "cui yongxi": 1642385,  # Yongxi Cui
    # A legal name change, not a spelling variant: he became Enes Freedom in 2021,
    # so reports published before then name him Kanter while this schema carries the
    # current name. Both refer to one player_id, and the older reports are not wrong.
    "enes kanter": 202683,  # Enes Freedom
    # Verified 2026-12-23 by team and date overlap (Boston, Portland).
    "christopher cenac jr": 1643416,  # Chris Cenac Jr.
    "hansen yang": 1642905,  # Yang Hansen, family name first in this schema
    # The odds feed's name. Its own record says Herbert, New Orleans.
    "herb jones": 1630529,  # Herbert Jones
}

#: Every alias above was confirmed against the table by **team and date overlap**,
#: not by the names looking similar: Nate Mensah and "Nathan Mensah" are both
#: Charlotte in the same weeks, Bub and "Carlton" Carrington both Washington from
#: October 2024, Yongxi Cui and "Cui Yongxi" both Brooklyn in the same window. That
#: check is what separates a real alias from two different people who happen to share
#: a surname -- `Malik`/`Pervis Ellison`, `Justin`/`Xavier Tillman` and
#: `Taevion`/`Tarence Kinsey` all look equally plausible on the name alone and are
#: all different people, so none of them is here.


def feed_name_to_full_name(feed_name: str) -> str:
    """Convert the feed's `"Surname[+suffix], Given"` to `"Given Surname"`.

    Splitting on the *last* comma handles `"Udeh, Jr., Ernest"` (seen 2026-10) and keeps other suffixes whole: `"Payton II, Gary"`
    puts `"Payton II"` on the surname side, so reassembly yields `"Gary Payton II"`.
    Multi-token given names survive for the same reason (`"Navarro, Juan Carlos"` ->
    `"Juan Carlos Navarro"`). No `players.full_name` contains a comma, so the
    delimiter is unambiguous.

    A name with no comma is returned stripped, on the assumption it is already in
    `"Given Surname"` order rather than silently mangled.
    """
    surname, comma, given = feed_name.rpartition(",")
    if not comma:
        return " ".join(feed_name.split())
    return " ".join(f"{given.strip()} {surname.replace(',', ' ').strip()}".split())


def _tidy(text: str) -> str:
    """Case, accents and punctuation. Never suffixes."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.casefold()
    text = text.replace(".", "").replace("'", "").replace("’", "")
    text = re.sub(r"[-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalise(name: str) -> str:
    """The single canonical comparison key, using the first fold of any ambiguity.

    Use `normalise_variants` for matching. This exists for logging and for callers
    that need one stable string per name.
    """
    return _tidy("".join(AMBIGUOUS_FOLDS.get(c, (c,))[0] for c in name))


def normalise_variants(name: str) -> frozenset[str]:
    """Every spelling this name could plausibly appear as, as comparison keys.

    A name with no ambiguous character yields exactly one key, so this costs nothing
    in the normal case. `Đurišić` yields both `durisic` and `djurisic`, so the match
    succeeds whichever spelling the feed chose -- which is strictly better than
    guessing one and discovering the answer through unmatched rows.

    Generating both sides is safe because a match still requires exactly one *player*
    to match; a variant that collides with another player is refused, not resolved.
    """
    variants = [""]
    for char in name:
        folds = AMBIGUOUS_FOLDS.get(char, (char,))
        variants = [prefix + fold for prefix in variants for fold in folds]
    return frozenset(_tidy(variant) for variant in variants)


def _without_suffix(key: str) -> str:
    """A normalised key with a trailing generational suffix removed."""
    parts = key.split()
    if len(parts) > 2 and parts[-1] in SUFFIXES:
        return " ".join(parts[:-1])
    return key


def resolve_player_id(
    feed_name: str, candidates: Iterable[tuple[int, str]]
) -> tuple[int | None, str]:
    """Resolve one feed name against `(player_id, full_name)` candidates.

    Returns `(player_id, reason)`, where `player_id` is None if the name could not
    be resolved **unambiguously**. `reason` names which pass succeeded, or why the
    match was refused, so callers can log something a human can act on.

    Ambiguity is always a refusal. Two players matching is not a coin flip to be
    resolved by ordering -- it is a signal that the candidate set is too wide or
    that the feed name is genuinely insufficient.
    """
    pool = list(candidates)
    target = feed_name_to_full_name(feed_name)

    exact = {pid for pid, full_name in pool if full_name == target}
    if len(exact) == 1:
        return exact.pop(), "exact"
    if len(exact) > 1:
        return None, f"ambiguous: {len(exact)} players named {target!r}"

    # Variants on both sides: the feed may carry either spelling and so may this
    # schema, so comparing one canonical form against the other would still miss.
    keys = normalise_variants(target)
    loose = {pid for pid, full_name in pool if normalise_variants(full_name) & keys}
    if len(loose) == 1:
        return loose.pop(), "normalised"
    if len(loose) > 1:
        return None, f"ambiguous after normalising: {len(loose)} candidates for {target!r}"

    # Last resort before the alias list: ignore suffixes, but only accept a single
    # candidate. The feed sometimes omits a suffix this schema carries -- it writes
    # "Butler, Jimmy" where the table has "Jimmy Butler III", and no plain "Jimmy
    # Butler" exists, so exactly one candidate remains.
    #
    # This is safe *because* ambiguity is refused, which is what keeps it from
    # undoing the father/son rule: "Gary Payton" leaves both Gary Payton and Gary
    # Payton II, so it is refused here -- and the exact pass has already matched the
    # father correctly, so this pass is never reached for him.
    bare = {_without_suffix(variant) for variant in keys}
    suffixless = {
        pid
        for pid, full_name in pool
        if _without_suffix(normalise(full_name)) in bare
    }
    if len(suffixless) == 1:
        return suffixless.pop(), "suffix-insensitive"
    if len(suffixless) > 1:
        return None, (
            f"ambiguous ignoring suffixes: {len(suffixless)} candidates for {target!r}"
        )

    for key in keys:
        if key in NAME_ALIASES:
            return NAME_ALIASES[key], "alias"

    return None, f"no match for {target!r}"
