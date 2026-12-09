"""A tiny migration runner: apply db/migrations/NNN_name.sql files once, in order.

Each applied file is recorded in schema_migrations, so a restart applies only new ones.
"""

import re
from pathlib import Path

import asyncpg

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
FILE_NAME = re.compile(r"^\d{3}_[a-z0-9_]+\.sql$")
# Any fixed number: two servers starting at once take turns instead of racing.
LOCK_ID = 7_310_501
STATEMENT_TIMEOUT_SECONDS = 60.0

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version text PRIMARY KEY,
    applied_at timestamptz NOT NULL DEFAULT now()
)
"""


def migration_files(directory: Path = MIGRATIONS_DIR) -> list[Path]:
    files = sorted(directory.glob("*.sql"))
    for path in files:
        if not FILE_NAME.match(path.name):
            raise ValueError(f"bad migration file name {path.name!r}: use NNN_name.sql")
    return files


async def migrate(
    conn: asyncpg.Connection, directory: Path = MIGRATIONS_DIR
) -> list[str]:
    """Apply pending migrations in one transaction; returns the versions applied."""
    applied: list[str] = []
    async with conn.transaction():  # all or nothing: a failed file leaves no trace
        await conn.execute("SELECT pg_advisory_xact_lock($1)", LOCK_ID)
        await conn.execute(CREATE_TABLE)
        rows = await conn.fetch("SELECT version FROM schema_migrations")
        done = {row["version"] for row in rows}
        for path in migration_files(directory):
            if path.stem in done:
                continue
            sql = path.read_text(encoding="utf-8")
            await conn.execute(sql, timeout=STATEMENT_TIMEOUT_SECONDS)
            await conn.execute(
                "INSERT INTO schema_migrations (version) VALUES ($1)", path.stem
            )
            applied.append(path.stem)
    return applied
