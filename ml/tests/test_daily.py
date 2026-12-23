"""The daily command: a VPN mistake must not cost the injury refresh, nor look like success."""

from __future__ import annotations

from datetime import date

import pytest

from ml import daily


def test_resumes_from_the_last_report() -> None:
    today = date(2027, 1, 20)
    assert daily.injury_start(date(2027, 1, 3), today) == date(2026, 12, 27)
    assert daily.injury_start(None, today) == daily.ingest_injuries.FIRST_REPORT_DATE


@pytest.fixture
def calls(monkeypatch, postgres):
    seen = []
    monkeypatch.setattr(daily.ingest_injuries, "main", lambda argv: seen.append("injuries"))
    monkeypatch.setattr(daily.update, "main", lambda: seen.append("games") or 0)
    return seen


def test_games_come_before_injuries(calls) -> None:
    assert daily.main([]) == 0
    assert calls == ["games", "injuries"]


def test_injuries_only(calls) -> None:
    assert daily.main(["--injuries"]) == 0
    assert calls == ["injuries"]


def test_vpn_on_still_refreshes_injuries_and_reports_failure(calls, monkeypatch, capsys) -> None:
    def unreachable():
        raise SystemExit("stats.nba.com unreachable: is the VPN on?")

    monkeypatch.setattr(daily.update, "main", unreachable)
    assert daily.main([]) == 1
    assert calls == ["injuries"]
    assert "is the VPN on?" in capsys.readouterr().out
