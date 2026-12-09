"""One shared Postgres connection pool per URL; migrations run before it is first used."""

import asyncio
import logging

import asyncpg

from saferoute.db.migrate import migrate

logger = logging.getLogger(__name__)

# Requests must never wait long on the database (cache and logging both fail open).
DB_TIMEOUT_SECONDS = 1.0

_pools: dict[str, asyncpg.Pool] = {}
_lock = asyncio.Lock()


async def get_pool(url: str) -> asyncpg.Pool:
    """The pool for `url`, created (after applying migrations) on first success.

    Raises if Postgres can't be reached; the next call tries again.
    """
    pool = _pools.get(url)
    if pool is not None:
        return pool
    async with _lock:
        if url not in _pools:
            conn = await asyncpg.connect(url, timeout=DB_TIMEOUT_SECONDS)
            try:
                applied = await migrate(conn)
            finally:
                await conn.close()
            if applied:
                logger.info("applied database migrations: %s", ", ".join(applied))
            _pools[url] = await asyncpg.create_pool(
                url,
                min_size=1,
                max_size=5,
                timeout=DB_TIMEOUT_SECONDS,
                command_timeout=DB_TIMEOUT_SECONDS,
            )
    return _pools[url]


async def close_pools() -> None:
    """Close every pool (server shutdown, tests). The next get_pool opens a new one."""
    while _pools:
        _, pool = _pools.popitem()
        await pool.close()
