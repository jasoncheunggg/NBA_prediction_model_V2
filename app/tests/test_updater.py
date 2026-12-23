"""The updater must survive anything, and never hide a failure."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app import updater


@pytest.mark.parametrize(
    ("code", "output", "expected"),
    [(0, "ok", ""), (1, "x is the VPN on? y", "VPN"), (1, "boom", "auto_update.log")],
)
def test_reports_the_outcome(monkeypatch, tmp_path, code, output, expected) -> None:
    monkeypatch.setattr(updater, "LOG", tmp_path / "auto_update.log")
    monkeypatch.setattr(
        updater.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=code, stdout=output)
    )
    updater.run_once()
    assert expected in updater.status.problem and bool(updater.status.problem) == bool(code)
    assert updater.status.checked and not updater.status.running


def test_an_unexpected_error_does_not_escape(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(updater, "LOG", tmp_path / "auto_update.log")

    def boom(*a, **k):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(updater.subprocess, "run", boom)
    updater.run_once()
    assert "RuntimeError" in updater.status.problem and not updater.status.running
