"""Keeps the data current while the page is running, by starting `ml.auto` regularly."""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ml.data.utils.seasons import nba_now

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "data" / "auto_update.log"
EVERY_SECONDS = 15 * 60
#: Far longer than a full update. Without it a hung download would stop updates for good.
TIMEOUT_SECONDS = 20 * 60

logger = logging.getLogger("uvicorn.error")


@dataclass
class Status:
    running: bool = False
    checked: datetime | None = None
    problem: str = ""


status = Status()
_stop = threading.Event()


def run_once() -> None:
    status.running = True
    try:
        LOG.parent.mkdir(exist_ok=True)
        result = subprocess.run(
            [sys.executable, "-m", "ml.auto"], cwd=ROOT, timeout=TIMEOUT_SECONDS,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
        )
        LOG.write_text(result.stdout)  # the latest run only, so it never grows
        failed = "is the VPN on?" if "is the VPN on?" in result.stdout else f"details are in data/{LOG.name}"
        status.problem = f"The last update was incomplete and will be retried: {failed}." if result.returncode else ""
    except Exception as exc:  # anything uncaught would end automatic updates silently
        status.problem = f"The last update failed: {type(exc).__name__}"
    finally:
        status.checked, status.running = nba_now(), False
    if status.problem:
        logger.warning(status.problem)


def score_model() -> None:
    """Updates the model test when there are new games. Kept apart from `run_once`, so that a
    problem here is not reported as a problem with the data."""
    try:
        subprocess.run(
            [sys.executable, "-m", "ml.evaluation.season_test", "--if-stale"], cwd=ROOT,
            timeout=TIMEOUT_SECONDS, check=True, capture_output=True,
        )
    except Exception as exc:
        logger.warning("the model test was not updated: %s", type(exc).__name__)


def _loop(after: Callable[[], None]) -> None:
    while not _stop.is_set():
        run_once()
        try:
            after()  # recompute tonight now, so that the next page view does not wait
        except Exception:  # the updater must outlive one bad slate
            logger.exception("could not refresh tonight's projections")
        score_model()
        _stop.wait(EVERY_SECONDS)


def start(after: Callable[[], None]) -> None:
    _stop.clear()
    threading.Thread(target=_loop, args=(after,), daemon=True, name="updater").start()


def stop() -> None:
    _stop.set()
