"""Rate-limited, retrying wrapper around `nba_api` endpoint classes.

`nba_api` talks to the real stats.nba.com endpoints, which throttle aggressively,
time out under load, and occasionally answer a JSON request with an HTML error page.
Every call in this pipeline goes through `call_endpoint()` so that pacing and
retry/backoff are applied uniformly instead of being reinvented per script.

Two behaviours worth knowing about:

  - The delay is applied *before* every request, including the first. Pacing the
    whole pipeline matters more than shaving a second off a single call, and it
    keeps a tight retry loop from becoming a burst.
  - Failures are logged at WARNING on every attempt and re-raised as `NBAApiError`
    once attempts are exhausted. Nothing here swallows an error silently -- callers
    decide whether a given unit of work is skippable.

Tunable without code changes, via environment variables:
    NBA_API_DELAY_SECONDS    (default 1.0)   pause before each request
    NBA_API_TIMEOUT_SECONDS  (default 60)    per-request socket timeout
    NBA_API_MAX_ATTEMPTS     (default 5)     total tries before giving up
"""

from __future__ import annotations

import logging
import os
import random
import time
from typing import Any

import pandas as pd
import requests
from nba_api.stats.endpoints._base import Endpoint

logger = logging.getLogger(__name__)

REQUEST_DELAY_SECONDS = float(os.environ.get("NBA_API_DELAY_SECONDS", "1.0"))
REQUEST_TIMEOUT_SECONDS = float(os.environ.get("NBA_API_TIMEOUT_SECONDS", "30"))
MAX_ATTEMPTS = int(os.environ.get("NBA_API_MAX_ATTEMPTS", "3"))

BACKOFF_BASE_SECONDS = 2.0
BACKOFF_CAP_SECONDS = 120.0

# stats.nba.com returns an HTML error page instead of JSON when it is unhappy, which
# surfaces as a JSONDecodeError (a ValueError). Both are transient and worth retrying.
# A box score the league has not filled in yet is a JSON null, which nba_api trips over
# with the last three. Uncaught, one bad game would abort the whole batch.
RETRYABLE_ERRORS: tuple[type[Exception], ...] = (
    requests.RequestException, ValueError, AttributeError, KeyError, TypeError,
)


class NBAApiError(RuntimeError):
    """An endpoint still failed after `MAX_ATTEMPTS` tries."""


UNREACHABLE_MESSAGE = "stats.nba.com unreachable: is the VPN on?"
CONNECTIVITY_TIMEOUT_SECONDS = 10.0


def check_connectivity() -> None:
    """One quick call before any batch; exits with a readable message if it fails.

    Behind the owner's VPN every call hangs and then times out. That says nothing about
    whether the data exists, so stop at once instead of burning through retries.
    """
    from nba_api.stats.endpoints.leaguestandings import LeagueStandings

    try:
        LeagueStandings(timeout=CONNECTIVITY_TIMEOUT_SECONDS)
    except RETRYABLE_ERRORS as exc:
        raise SystemExit(f"{UNREACHABLE_MESSAGE} ({type(exc).__name__})") from exc


def _backoff_seconds(attempt: int) -> float:
    """Exponential backoff with jitter, capped.

    Jitter matters because a backfill retries in a tight loop over thousands of
    games; without it, failures re-synchronise and hammer the API in lockstep.
    """
    delay = min(BACKOFF_BASE_SECONDS**attempt, BACKOFF_CAP_SECONDS)
    return delay + random.uniform(0.0, 1.0)


def call_endpoint(
    endpoint_cls: type[Endpoint],
    *,
    delay_seconds: float | None = None,
    timeout_seconds: float | None = None,
    max_attempts: int | None = None,
    **params: Any,
) -> list[pd.DataFrame]:
    """Call an `nba_api` endpoint and return its data frames.

    Args:
        endpoint_cls: The endpoint class, e.g. `LeagueGameLog`. Constructing it is
            what performs the HTTP request, so the retry has to re-construct it.
        delay_seconds: Override the pause taken before each attempt.
        timeout_seconds: Override the per-request socket timeout.
        max_attempts: Override the number of tries before raising.
        **params: Endpoint-specific keyword arguments, passed straight through.

    Raises:
        NBAApiError: Every attempt failed. The last underlying error is chained.
    """
    delay = REQUEST_DELAY_SECONDS if delay_seconds is None else delay_seconds
    timeout = REQUEST_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
    attempts = MAX_ATTEMPTS if max_attempts is None else max_attempts

    name = endpoint_cls.__name__
    last_error: Exception | None = None

    for attempt in range(1, attempts + 1):
        time.sleep(delay)
        try:
            endpoint = endpoint_cls(timeout=timeout, **params)
            return endpoint.get_data_frames()
        except RETRYABLE_ERRORS as exc:
            last_error = exc
            if attempt == attempts:
                break
            wait = _backoff_seconds(attempt)
            logger.warning(
                "%s(%s) failed on attempt %d/%d (%s: %s); retrying in %.1fs",
                name,
                _format_params(params),
                attempt,
                attempts,
                type(exc).__name__,
                exc,
                wait,
            )
            time.sleep(wait)

    raise NBAApiError(
        f"{name}({_format_params(params)}) failed after {attempts} attempts: "
        f"{type(last_error).__name__}: {last_error}"
    ) from last_error


def _format_params(params: dict[str, Any]) -> str:
    return ", ".join(f"{key}={value!r}" for key, value in sorted(params.items()))
