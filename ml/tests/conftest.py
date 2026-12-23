"""Shared pytest fixtures for the ml/ test suite.

The repo root goes on `sys.path` so `import ml.data...` works when pytest is run
from anywhere in the repo.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.data.utils import db  # noqa: E402


def _postgres_available() -> bool:
    try:
        with db.get_engine().connect():
            return True
    except Exception:  # pragma: no cover - depends on local environment
        return False


@pytest.fixture(scope="session")
def postgres() -> None:
    """Skip the test unless the local Postgres from docker-compose is reachable."""
    if not _postgres_available():
        pytest.skip(
            "Postgres is not reachable at DATABASE_URL "
            "(start it with `docker-compose up -d postgres`)"
        )
    db.ensure_tables()


@pytest.fixture
def session(postgres: None):
    """A transactional session that always rolls back, so tests never leave rows
    behind in the developer's local database."""
    engine = db.get_engine()
    connection = engine.connect()
    transaction = connection.begin()
    from sqlalchemy.orm import Session

    test_session = Session(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield test_session
    finally:
        test_session.close()
        transaction.rollback()
        connection.close()
