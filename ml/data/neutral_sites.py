"""Neutral-site games declared by rule, rather than inferred from the feed.

`ingest_games.py` detects neutral sites by spotting games where `LeagueGameLog` gives
*neither* team a home designation. That works, but it detects a property of the feed
rather than a property of the game, and the feed only began behaving that way in
2024-25. Every earlier neutral-site game -- the whole 2020 bubble, every Global Game
since 2004 -- arrives with a nominal home team and is invisible to that heuristic.

The failure mode is the dangerous kind: the column exists, is populated, is `NOT NULL`,
and is wrong in a direction that looks exactly like ordinary data. So known neutral
sites are *declared* here and applied on top of detection. When this file is wrong it
is wrong in a specific, greppable row that can be corrected, instead of being wrong via
a heuristic that quietly stops matching reality.

Three sources of truth, combined by `is_declared_neutral`:

  - **The 2020 bubble.** Every game of the 2019-20 restart was played at the ESPN Wide
    World of Sports Complex in Orlando: 88 seeding games and 83 playoff games, from
    30 July to 11 October 2020. No crowd, no travel, no home arena for anyone. A date
    rule covers all 171 exactly, with no per-game data needed.
  - **Global Games** -- regular-season games played outside the US and Canada. See
    `GLOBAL_GAME_IDS`.
  - **NBA Cup semifinals** in Las Vegas, for seasons the detector does not cover.

## Provenance of GLOBAL_GAME_IDS, and how far to trust it

Every id below was checked against the database: the date, the two teams and the season
all match the fixture named in the comment, and each is a real row. So the entries are
individually verified.

What is *not* verified is completeness. The list was assembled from knowledge of NBA
international scheduling, not from a venue field, because the raw data has no arena
column to derive it from. A game played abroad that nobody remembered is
indistinguishable from an ordinary one in this dataset. Treat the list as accurate in
what it asserts and unproven in what it omits.

The durable fix is an `arena` column -- a game whose arena is not the home team's is
neutral by definition, no list required. That work pays for itself when travel-distance
features arrive in Phase 2, and this list should be replaced by it rather than extended
by hand indefinitely.

## Deliberately treated as ordinary home games

Two relocated *seasons*, which are a different thing from a neutral site:

  - **New Orleans Hornets, 2005-06 and 2006-07** (now the Pelicans, franchise id
    1610612740). After Hurricane Katrina they played nearly all "home" games in
    Oklahoma City, a few in Baton Rouge. Oklahoma City was a real home crowd, so home
    advantage existed -- it simply was not in New Orleans. Calling these neutral would
    understate it as badly as the schedule overstates it.
  - **Toronto Raptors, 2020-21.** Border restrictions moved the whole home season to
    Amalie Arena in Tampa. Same reasoning.

Also not neutral: **2020-21 generally.** Those games were played in teams' own arenas
with no or reduced crowds, so travel and familiarity were intact. Reduced-crowd effects
want their own column if they are ever worth modelling.
"""

from __future__ import annotations

from datetime import date

#: The 2019-20 restart. Every game from this date was played in the Orlando bubble.
BUBBLE_SEASON = "2019-20"
BUBBLE_FIRST_DATE = date(2020, 7, 30)
BUBBLE_GAME_COUNT = 171

#: Regular-season games played at a venue belonging to neither team. Verified against
#: the database by date and matchup; see the provenance note above on completeness.
#:
#: The NBA played no regular-season games outside North America between 2004-05 and
#: 2009-10 -- the first was London in March 2011 -- so the list starts there.
GLOBAL_GAME_IDS: frozenset[str] = frozenset(
    {
        # -- London, O2 Arena ------------------------------------------------
        "0021000914",  # 2011-03-04  NJN v TOR   (first NBA regular-season game in Europe)
        "0021000925",  # 2011-03-05  NJN v TOR
        "0021200580",  # 2013-01-17  DET v NYK
        "0021300579",  # 2014-01-16  ATL v BKN
        "0021400585",  # 2015-01-15  MIL v NYK
        "0021500588",  # 2016-01-14  ORL v TOR
        "0021600589",  # 2017-01-12  DEN v IND
        "0021700614",  # 2018-01-11  PHI v BOS
        "0021800665",  # 2019-01-17  WAS v NYK
        # -- Paris, Bercy Arena ----------------------------------------------
        "0021900669",  # 2020-01-24  CHA v MIL
        "0022200678",  # 2023-01-19  DET v CHI
        "0022300527",  # 2024-01-11  CLE v BKN
        # -- Mexico City, Arena Ciudad de Mexico -----------------------------
        "0021700365",  # 2017-12-07  BKN v OKC
        "0021700376",  # 2017-12-09  BKN v MIA
        "0021800418",  # 2018-12-13  ORL v CHI
        "0021800429",  # 2018-12-15  ORL v UTA
        "0021900369",  # 2019-12-12  DET v DAL
        "0021900380",  # 2019-12-14  PHX v SAS
        "0022200439",  # 2022-12-17  SAS v MIA
        "0022300172",  # 2023-11-09  ORL v ATL
        # -- NBA Cup semifinals, Las Vegas -----------------------------------
        # 2024-25 onward are caught by the detector in ingest_games.py and need no
        # entry here. The 2023-24 semifinals predate that behaviour. The Cup *final*
        # does not appear: it is excluded from regular-season records, so it is not in
        # `games` at all.
        "0022301229",  # 2023-12-07  MIL v IND
        "0022301230",  # 2023-12-07  LAL v NOP
    }
)

#: Seasons swept for Global Games. Everything here has been gone through explicitly;
#: seasons outside it would be unexamined. Currently the full ingested range, since
#: 2004-05 to 2009-10 contain no international regular-season games by inspection.
CURATED_SEASONS: frozenset[str] = frozenset(
    {
        "2004-05", "2005-06", "2006-07", "2007-08", "2008-09", "2009-10",
        "2010-11", "2011-12", "2012-13", "2013-14", "2014-15", "2015-16",
        "2016-17", "2017-18", "2018-19", "2019-20", "2020-21", "2021-22",
        "2022-23", "2023-24", "2024-25", "2025-26",
        # Covered by the feed itself (detector in ingest_games.py), like 2024-25 onward.
        "2026-27",
    }
)


def is_declared_neutral(game_id: str, season: str, game_date: date) -> bool:
    """Whether this game is known to have been played at a neutral site.

    Combines with, rather than replaces, the feed-based detection in `ingest_games.py`:
    a game is neutral if either source says so. Declaring a game that the detector also
    catches is harmless.
    """
    if season == BUBBLE_SEASON and game_date >= BUBBLE_FIRST_DATE:
        return True
    return game_id in GLOBAL_GAME_IDS
