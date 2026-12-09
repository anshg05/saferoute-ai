"""Exact-match response cache in Redis: identical request -> stored answer.

Fails open: any Redis problem is logged and treated as a miss, never as an error.
"""

import hashlib
import json
import logging
from functools import lru_cache
from typing import Annotated, Any

from fastapi import Depends
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff

from saferoute.config import Settings, get_settings

logger = logging.getLogger(__name__)

KEY_PREFIX = "saferoute:exact:v2:"  # bump the version if the key recipe changes
# Fields that never change the answer, so they must not split the cache.
IGNORED_FIELDS = frozenset({"stream", "stream_options", "user"})
# A cache that makes requests wait is worse than no cache.
REDIS_TIMEOUT_SECONDS = 0.5


def output_fields(extra: dict[str, Any]) -> dict[str, Any]:
    """The request fields that can change the answer."""
    return {k: v for k, v in extra.items() if k not in IGNORED_FIELDS}


def fingerprint(data: Any) -> str:
    """SHA-256 of canonical JSON: equal data, equal hash, whatever the key order."""
    canonical = json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def cache_key(
    model: str, messages: list[dict[str, Any]], extra: dict[str, Any], *, tenant: int
) -> str:
    """Hash of everything that affects the output, scoped to one API key (`tenant`).

    `model` is the resolved provider model (after routing), not the alias.
    """
    data = {
        "tenant": tenant,
        "model": model,
        "messages": messages,
        "fields": output_fields(extra),
    }
    return KEY_PREFIX + fingerprint(data)


class ExactCache:
    def __init__(self, redis: Redis | None, ttl_seconds: int) -> None:
        self.redis = redis  # None: caching is off (REDIS_URL not set)
        self.ttl_seconds = ttl_seconds

    @property
    def enabled(self) -> bool:
        return self.redis is not None

    async def get(self, key: str) -> dict[str, Any] | None:
        if self.redis is None:
            return None
        try:
            raw = await self.redis.get(key)
            return json.loads(raw) if raw is not None else None
        # Fail open: Redis down, slow or bad data is a miss, never a failed request.
        except Exception as error:  # noqa: BLE001
            logger.warning("cache get failed, calling provider: %r", error)
            return None

    async def set(self, key: str, response: dict[str, Any]) -> None:
        if self.redis is None:
            return
        try:
            await self.redis.set(key, json.dumps(response), ex=self.ttl_seconds)
        # Fail open: the answer is still returned, just not stored.
        except Exception as error:  # noqa: BLE001
            logger.warning("cache set failed: %r", error)


@lru_cache  # one client (and connection pool) per URL
def _redis(url: str) -> Redis:
    return Redis.from_url(
        url,
        socket_timeout=REDIS_TIMEOUT_SECONDS,
        socket_connect_timeout=REDIS_TIMEOUT_SECONDS,
        # redis-py retries by default; we fail open instead.
        retry=Retry(NoBackoff(), 0),
    )


def get_cache(settings: Annotated[Settings, Depends(get_settings)]) -> ExactCache:
    """Dependency, so tests can swap in a fake Redis."""
    redis = _redis(settings.redis_url) if settings.redis_url else None
    return ExactCache(redis, settings.cache_ttl_seconds)
