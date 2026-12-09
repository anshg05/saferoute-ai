"""Migration runner: unit tests with a fake connection, plus real-Postgres tests.

The real tests run only when TEST_DATABASE_URL is set (a user allowed to create
databases). Each one makes a throwaway database and drops it afterwards.
"""

import asyncio
import os
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import asyncpg
import pytest

from saferoute.db.migrate import migrate, migration_files


class FakeConnection:
    """Records SQL; schema_migrations is a set."""

    def __init__(self, applied: set[str] | None = None) -> None:
        self.applied = applied or set()
        self.executed: list[str] = []

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        yield

    async def execute(
        self, query: str, *args: Any, timeout: float | None = None
    ) -> str:
        if query.startswith("INSERT INTO schema_migrations"):
            self.applied.add(args[0])
        else:
            self.executed.append(query)
        return "OK"

    async def fetch(self, query: str) -> list[dict[str, str]]:
        return [{"version": v} for v in self.applied]


def write(directory: Path, *names: str) -> None:
    for name in names:
        (directory / name).write_text(f"-- {name}", encoding="utf-8")


def test_fresh_database_applies_every_file_in_order(tmp_path: Path) -> None:
    write(tmp_path, "002_b.sql", "001_a.sql", "010_c.sql")
    conn = FakeConnection()

    applied = asyncio.run(migrate(conn, tmp_path))  # type: ignore[arg-type]

    assert applied == ["001_a", "002_b", "010_c"]
    assert [q for q in conn.executed if q.startswith("--")] == [
        "-- 001_a.sql",
        "-- 002_b.sql",
        "-- 010_c.sql",
    ]
    assert conn.applied == {"001_a", "002_b", "010_c"}


def test_already_applied_files_are_skipped(tmp_path: Path) -> None:
    write(tmp_path, "001_a.sql", "002_b.sql")
    conn = FakeConnection(applied={"001_a"})

    applied = asyncio.run(migrate(conn, tmp_path))  # type: ignore[arg-type]

    assert applied == ["002_b"]
    assert "-- 001_a.sql" not in conn.executed
    assert asyncio.run(migrate(conn, tmp_path)) == []  # type: ignore[arg-type]


def test_badly_named_file_is_refused(tmp_path: Path) -> None:
    write(tmp_path, "001_a.sql", "fix.sql")
    with pytest.raises(ValueError, match="NNN_name.sql"):
        migration_files(tmp_path)


def test_real_migrations_are_numbered_and_named() -> None:
    assert [p.stem for p in migration_files()][:2] == [
        "001_semantic_cache",
        "002_request_logs",
    ]


# --- real Postgres -------------------------------------------------------------

ADMIN_URL = os.environ.get("TEST_DATABASE_URL")
needs_postgres = pytest.mark.skipif(
    not ADMIN_URL, reason="set TEST_DATABASE_URL to run against real Postgres"
)

# The semantic_cache table as the app created it before migrations existed
# (no question column yet), so 001 must upgrade it without losing rows.
OLD_SEMANTIC_CACHE = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE semantic_cache (
    id bigserial PRIMARY KEY,
    model text NOT NULL,
    context_hash text NOT NULL,
    embedding vector(384) NOT NULL,
    response jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
INSERT INTO semantic_cache (model, context_hash, embedding, response)
VALUES ('groq/m', 'ctx', array_fill(0.1, ARRAY[384])::vector, '{"id": "old"}');
"""


@pytest.fixture
def database_url() -> Iterator[str]:
    """A brand-new empty database, dropped after the test."""
    assert ADMIN_URL
    name = f"saferoute_test_{uuid.uuid4().hex[:8]}"

    async def admin(sql: str) -> None:
        conn = await asyncpg.connect(ADMIN_URL)
        try:
            await conn.execute(sql)
        finally:
            await conn.close()

    asyncio.run(admin(f'CREATE DATABASE "{name}"'))
    parts = urlsplit(ADMIN_URL)
    try:
        yield urlunsplit(parts._replace(path=f"/{name}"))
    finally:
        asyncio.run(admin(f'DROP DATABASE "{name}" WITH (FORCE)'))


async def run_migrations(url: str, before: str = "") -> dict[str, Any]:
    conn = await asyncpg.connect(url)
    try:
        if before:
            await conn.execute(before)
        first = await migrate(conn)
        second = await migrate(conn)
        tables = {
            r["tablename"]
            for r in await conn.fetch(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
            )
        }
        columns = {
            r["column_name"]
            for r in await conn.fetch(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'semantic_cache'"
            )
        }
        rows = await conn.fetch("SELECT question, response FROM semantic_cache")
        return {
            "first": first,
            "second": second,
            "tables": tables,
            "columns": columns,
            "rows": rows,
        }
    finally:
        await conn.close()


@needs_postgres
def test_real_fresh_database(database_url: str) -> None:
    result = asyncio.run(run_migrations(database_url))

    assert result["first"] == ["001_semantic_cache", "002_request_logs"]
    assert result["second"] == []
    assert {"semantic_cache", "request_logs", "schema_migrations"} <= result["tables"]
    assert "question" in result["columns"]


@needs_postgres
def test_real_existing_database_keeps_its_semantic_cache_rows(
    database_url: str,
) -> None:
    result = asyncio.run(run_migrations(database_url, before=OLD_SEMANTIC_CACHE))

    assert result["first"] == ["001_semantic_cache", "002_request_logs"]
    assert "question" in result["columns"]  # added by 001's ALTER TABLE
    assert len(result["rows"]) == 1  # the old row survived
    assert result["rows"][0]["question"] == ""  # and never matches the guard
