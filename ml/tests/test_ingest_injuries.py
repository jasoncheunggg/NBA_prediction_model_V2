"""Tests for injury report row building.

The fixture rows are copied from the real 2025-04-25 05PM report, including its
NOT YET SUBMITTED lines and the "LA Clippers" spelling.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml.data.ingest_injuries import (
    DEFAULT_REPORT_HOURS,
    EARLIEST_TIPOFF_HOUR,
    FIRST_REPORT_DATE,
    TEAM_NAME_ALIASES,
    build_injury_rows,
    ingest_injuries,
    parse_matchup,
    report_datetime,
)

TIMESTAMP = datetime(2025, 4, 25, 11, 30)
CELTICS, MAGIC, CLIPPERS = 1610612738, 1610612753, 1610612746

TEAM_IDS = {
    "Boston Celtics": CELTICS,
    "Orlando Magic": MAGIC,
    "Los Angeles Clippers": CLIPPERS,
}
TATUM = (1628369, "Jayson Tatum")
SUGGS = (1630591, "Jalen Suggs")
POOL = {CELTICS: [TATUM], MAGIC: [SUGGS]}
ALL_PLAYERS = [TATUM, SUGGS]


def report_row(**overrides: Any) -> dict[str, Any]:
    row = {
        "Game Date": "04/25/2025",
        "Game Time": "07:00 (ET)",
        "Matchup": "BOS@ORL",
        "Team": "Boston Celtics",
        "Player Name": "Tatum, Jayson",
        "Current Status": "Questionable",
        "Reason": "Injury/Illness - Right Distal Radius; Bone Bruise",
    }
    row.update(overrides)
    return row


def build(records: list[dict[str, Any]]):
    return build_injury_rows(
        pd.DataFrame(records), TIMESTAMP, TEAM_IDS, POOL, ALL_PLAYERS
    )


def test_resolves_a_normal_entry() -> None:
    rows, warnings = build([report_row()])

    assert warnings == []
    assert len(rows) == 1
    row = rows[0]
    assert row["report_timestamp"] == TIMESTAMP
    assert row["game_date"] == date(2025, 4, 25)
    assert row["team_id"] == CELTICS
    assert row["player_id"] == 1628369
    assert row["player_name_raw"] == "Tatum, Jayson"
    assert row["status"] == "Questionable"
    assert row["team_submitted"] is True
    assert row["game_time_et"] == "07:00 (ET)"


def test_not_yet_submitted_is_a_distinct_state() -> None:
    """"Has not filed" and "filed an empty list" must never collapse: treating the
    former as "no injuries" invents a clean bill of health for a whole roster."""
    rows, warnings = build(
        [report_row(**{"Player Name": np.nan, "Current Status": np.nan,
                       "Reason": "NOT YET SUBMITTED"})]
    )

    assert warnings == []
    row = rows[0]
    assert row["team_submitted"] is False
    assert row["player_name_raw"] == ""
    assert row["player_id"] is None
    assert row["status"] is None
    assert row["reason"] == "NOT YET SUBMITTED"


def test_both_teams_can_be_unsubmitted_in_one_matchup() -> None:
    """Why team_id is in the primary key. Seen in the real report: DEN@LAC had two
    unsubmitted rows, one per team, identical except for the team."""
    rows, _ = build([
        report_row(**{"Team": "Boston Celtics", "Player Name": np.nan,
                      "Current Status": np.nan, "Reason": "NOT YET SUBMITTED"}),
        report_row(**{"Team": "Orlando Magic", "Player Name": np.nan,
                      "Current Status": np.nan, "Reason": "NOT YET SUBMITTED"}),
    ])

    keys = {
        (r["report_timestamp"], r["game_date"], r["matchup"], r["team_id"],
         r["player_name_raw"])
        for r in rows
    }
    assert len(keys) == 2, "the two rows must not collide on the primary key"


def test_la_clippers_alias() -> None:
    """The report writes "LA Clippers"; the schema has "Los Angeles Clippers". The
    Lakers match verbatim, so this is a single declared alias, not fuzzy matching."""
    assert TEAM_NAME_ALIASES["LA Clippers"] == "Los Angeles Clippers"

    rows, warnings = build([
        report_row(**{"Team": "LA Clippers", "Player Name": np.nan,
                      "Current Status": np.nan, "Reason": "NOT YET SUBMITTED"})
    ])
    assert warnings == []
    assert rows[0]["team_id"] == CLIPPERS


def test_unresolved_name_is_kept_not_dropped() -> None:
    """An unresolvable name is stored with a NULL player_id so it can be fixed later
    without re-fetching. Dropping it would lose the fact that the player was listed
    at all."""
    rows, warnings = build([report_row(**{"Player Name": "Nobody, Absolutely"})])

    assert len(rows) == 1
    assert rows[0]["player_id"] is None
    # Stored exactly as the feed wrote it, so a later fix has the original to work
    # from rather than something this module reformatted.
    assert rows[0]["player_name_raw"] == "Nobody, Absolutely"
    assert rows[0]["team_submitted"] is True
    assert any("Absolutely Nobody" in warning for warning in warnings)


def test_unknown_team_is_reported_and_skipped() -> None:
    rows, warnings = build([report_row(**{"Team": "Springfield Isotopes"})])

    assert rows == []
    assert any("Springfield Isotopes" in w for w in warnings)


def test_first_edition_precedes_every_tipoff() -> None:
    """At least one edition per date must precede the earliest NBA start, or an
    early game would have no entry that is safely pre-game."""
    first = min(DEFAULT_REPORT_HOURS)
    assert first < EARLIEST_TIPOFF_HOUR

    ts = report_datetime(date(2025, 4, 25), first)
    assert (ts.hour, ts.minute) == (11, 30)


def test_more_than_one_edition_is_fetched() -> None:
    """One edition is not enough, and this is measured rather than assumed: on
    2025-04-25 the 11:30 report had 8 of 17 rows NOT YET SUBMITTED against 3 of 28
    at 17:30, and Tatum moved from Doubtful to Questionable between them."""
    assert len(DEFAULT_REPORT_HOURS) >= 2
    assert max(DEFAULT_REPORT_HOURS) >= EARLIEST_TIPOFF_HOUR


@pytest.mark.parametrize(
    ("matchup", "expected"),
    [
        ("BOS@ORL", ("BOS", "ORL")),   # away @ home
        (" DEN@LAC ", ("DEN", "LAC")),
        ("BOS", None),                  # no separator
        ("", None),
        ("@ORL", None),                 # missing a side
    ],
)
def test_parse_matchup(matchup: str, expected: tuple[str, str] | None) -> None:
    """All 30 abbreviations the report uses match `teams.abbreviation` exactly, which
    makes the matchup a cleaner join key than the team names -- those need an alias
    for "LA Clippers"."""
    assert parse_matchup(matchup) == expected


def test_a_403_is_settled_not_retried_forever(monkeypatch) -> None:
    """An edition the league never published cannot succeed on a later run.

    Every one of the 142 `403`s in the 2026-08-06 backfill was an 11AM request in
    2019-2021, when that edition did not exist. Recording those `failed` would
    re-request them on every run forever; recording them `success` would repeat the
    zero-row bug. They get their own status and are skipped like a success.
    """
    from ml.data import ingest_injuries as module

    logged: list[tuple[str, str]] = []

    def boom(_ts):
        raise RuntimeError("Failed to access src data: 403 Client Error: Forbidden")

    monkeypatch.setattr(module, "settled_keys", lambda session: set())
    monkeypatch.setattr(module, "fetch_report", boom)
    monkeypatch.setattr(module, "_load_lookups", lambda s: ({}, []))
    monkeypatch.setattr(module, "_roster_pool", lambda s: {})
    monkeypatch.setattr(
        module, "log_ingestion",
        lambda session, source, key, status, **kw: logged.append((key, status)),
    )

    class FakeSession:
        def commit(self) -> None: pass

    module.ingest_injuries(FakeSession(), [date(2020, 1, 15)], hours=[11])  # type: ignore[arg-type]

    assert logged == [("2020-01-15T11", module.STATUS_ABSENT)]
    assert module.STATUS_ABSENT != module.STATUS_SUCCESS, "must not read as ingested"


def test_a_non_403_error_stays_retryable(monkeypatch) -> None:
    """Only a 403 is permanent. A timeout must remain a failure so it is retried."""
    from ml.data import ingest_injuries as module

    logged: list[tuple[str, str]] = []
    monkeypatch.setattr(module, "settled_keys", lambda session: set())
    monkeypatch.setattr(module, "fetch_report",
                        lambda _ts: (_ for _ in ()).throw(TimeoutError("read timed out")))
    monkeypatch.setattr(module, "_load_lookups", lambda s: ({}, []))
    monkeypatch.setattr(module, "_roster_pool", lambda s: {})
    monkeypatch.setattr(
        module, "log_ingestion",
        lambda session, source, key, status, **kw: logged.append((key, status)),
    )

    class FakeSession:
        def commit(self) -> None: pass

    module.ingest_injuries(FakeSession(), [date(2020, 1, 15)], hours=[11])  # type: ignore[arg-type]

    assert logged == [("2020-01-15T11", module.STATUS_FAILED)]


def test_dates_before_parseable_coverage_are_refused() -> None:
    """2019-12-10 fails on the old column layout, 2019-12-20 parses. Earlier dates
    are refused loudly rather than producing a run of empty fetches."""
    with pytest.raises(ValueError, match=str(FIRST_REPORT_DATE)):
        ingest_injuries(session=None, dates=[date(2019, 3, 15)])  # type: ignore[arg-type]
