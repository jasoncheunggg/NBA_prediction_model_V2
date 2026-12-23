"""Database engine, session and upsert helpers for the ingestion scripts.

The ORM models are imported from `app/models` rather than redefined here: the pipeline
writes the same tables the web page reads, and two copies of a schema drift apart.
Run everything from the repo root (`python -m ml.data.update`).

On idempotency: every write goes through `upsert()`, which issues
`INSERT ... ON CONFLICT DO UPDATE` keyed on the table's primary key. "Raw data is
append-only" describes the end state of the data, not a ban on re-running the
scripts that produce it -- a backfill that dies at season 14 of 22 has to be safe
to restart.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Engine, create_engine, func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, sessionmaker

from app.core.db import Base
from app.models import IngestionLog  # also populates Base.metadata

logger = logging.getLogger(__name__)

# Matches the docker-compose default. Override with DATABASE_URL to point the
# pipeline at a deployed Postgres instead of the local container.
DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://nba:nba@localhost:5433/nba_props"
)

UPSERT_BATCH_SIZE = 1000

STATUS_SUCCESS = "success"
STATUS_FAILED = "failed"
#: Pulled fine, but the season is still being played, so it must be pulled again.
#: `completed_keys` only counts "success", so a partial unit is never skipped.
STATUS_PARTIAL = "partial"


def pulled_status(season: str) -> str:
    """The status a successful pull of `season` earns: in-progress seasons are never
    "done". The old one-off backfill logged them as success, which would make a daily
    re-run skip the current season forever."""
    from ml.data.utils.seasons import current_season

    return STATUS_PARTIAL if season >= current_season() else STATUS_SUCCESS

_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    """Return the process-wide engine, creating it on first use."""
    global _engine, _SessionLocal
    if _engine is None:
        _engine = create_engine(DATABASE_URL, future=True)
        _SessionLocal = sessionmaker(bind=_engine, autocommit=False, autoflush=False)
    return _engine


_APPEND_ONLY_SQL = """
CREATE OR REPLACE FUNCTION refuse_change() RETURNS trigger AS $$
BEGIN RAISE EXCEPTION '% is append-only', TG_TABLE_NAME; END $$ LANGUAGE plpgsql;
CREATE OR REPLACE TRIGGER line_checks_append_only BEFORE UPDATE OR DELETE ON line_checks
    FOR EACH STATEMENT EXECUTE FUNCTION refuse_change();
CREATE OR REPLACE TRIGGER prop_odds_no_edits BEFORE UPDATE ON prop_odds
    FOR EACH STATEMENT EXECUTE FUNCTION refuse_change();
CREATE OR REPLACE TRIGGER parlay_checks_append_only BEFORE UPDATE OR DELETE ON parlay_checks
    FOR EACH STATEMENT EXECUTE FUNCTION refuse_change();
"""


def ensure_tables() -> None:
    """Create any raw tables that don't exist yet.

    `create_all` is enough while the schema is still additive and there is no
    production data to migrate. The moment a column needs changing rather than
    adding, this should become a real migration tool (Alembic) -- pulling that in
    now would be complexity ahead of need.
    """
    Base.metadata.create_all(get_engine())
    # The track record (single lines and parlays) is append-only in the database itself, not just by convention.
    with get_engine().begin() as connection:
        connection.execute(text(_APPEND_ONLY_SQL))


@contextmanager
def session_scope() -> Iterator[Session]:
    """Session context manager that commits on success and rolls back on error."""
    get_engine()
    assert _SessionLocal is not None
    session = _SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@contextmanager
def update_lock(*, wait: bool = True) -> Iterator[bool]:
    """One update at a time: the app's automatic one and a manual `ml.daily` may overlap.

    Yields whether the lock was obtained (always True when waiting for it).
    A Postgres advisory lock, so it is released even if the process is killed.
    """
    with get_engine().connect() as connection:
        got = connection.scalar(text("SELECT pg_try_advisory_lock(20261223)"))
        if not got and wait:
            logger.info("another update is running; waiting for it")
            connection.execute(text("SELECT pg_advisory_lock(20261223)"))
            got = True
        connection.commit()
        try:
            yield got
        finally:
            if got:
                connection.execute(text("SELECT pg_advisory_unlock(20261223)"))
                connection.commit()


def _dedupe_by_primary_key(
    rows: Sequence[Mapping[str, Any]], pk_columns: Sequence[str]
) -> list[dict[str, Any]]:
    """Keep the last row for each primary key.

    Postgres rejects an `ON CONFLICT DO UPDATE` statement that would touch the same
    row twice, so a single batch must not contain duplicate keys. Last-wins matches
    how the callers iterate: later seasons carry fresher reference data.
    """
    deduped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        deduped[tuple(row[column] for column in pk_columns)] = dict(row)
    return list(deduped.values())


def upsert(
    session: Session,
    model: type[Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = UPSERT_BATCH_SIZE,
) -> int:
    """Insert rows, updating existing ones on primary-key conflict.

    Non-key columns are written as `COALESCE(excluded.col, existing.col)`: a fresh
    value always wins, but a NULL never overwrites something already known. That
    matters because the reference data arrives from several sources of differing
    completeness -- the static player list has no positions, and it must not wipe
    the positions a later `PlayerIndex` pull filled in.

    Returns the number of rows sent (Postgres does not distinguish inserts from
    updates here, and for an idempotent pipeline the distinction isn't meaningful).
    """
    if not rows:
        return 0

    table = model.__table__
    pk_columns = [column.name for column in table.primary_key.columns]

    columns = list(rows[0].keys())
    for row in rows:
        if set(row.keys()) != set(columns):
            raise ValueError(
                f"upsert() requires uniform keys across rows; got {sorted(row.keys())} "
                f"and {sorted(columns)} for {table.name}"
            )
    missing_keys = set(pk_columns) - set(columns)
    if missing_keys:
        raise ValueError(
            f"upsert() into {table.name} is missing primary key column(s): "
            f"{sorted(missing_keys)}"
        )

    payload = _dedupe_by_primary_key(rows, pk_columns)
    updatable = [name for name in columns if name not in pk_columns]

    total = 0
    for start in range(0, len(payload), batch_size):
        batch = payload[start : start + batch_size]
        statement = pg_insert(table).values(batch)
        if updatable:
            statement = statement.on_conflict_do_update(
                index_elements=pk_columns,
                set_={
                    name: func.coalesce(statement.excluded[name], table.c[name])
                    for name in updatable
                },
            )
        else:
            statement = statement.on_conflict_do_nothing(index_elements=pk_columns)
        session.execute(statement)
        total += len(batch)

    return total


def log_ingestion(
    session: Session,
    source: str,
    key: str,
    status: str,
    *,
    rows_ingested: int | None = None,
    detail: str | None = None,
) -> None:
    """Record the outcome of one unit of ingestion work.

    `source` names the script ("games", "players"), `key` names the resumable unit
    (a season, later a game_id).
    """
    upsert(
        session,
        IngestionLog,
        [
            {
                "source": source,
                "key": key,
                "status": status,
                "rows_ingested": rows_ingested,
                "detail": detail,
                "updated_at": datetime.now(timezone.utc),
            }
        ],
    )


def completed_keys(session: Session, source: str) -> set[str]:
    """Keys already ingested successfully for `source` -- i.e. safe to skip."""
    statement = select(IngestionLog.key).where(
        IngestionLog.source == source, IngestionLog.status == STATUS_SUCCESS
    )
    return set(session.scalars(statement))
