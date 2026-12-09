"""Requests-per-minute limit per API key: a fixed one-minute window counted in Redis.

Fails open: Redis down (or not configured) means the request is allowed, with a
warning. The limit protects cost and capacity, not access.
"""

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends
from redis.asyncio import Redis

from saferoute.cache.exact import _redis
from saferoute.config import Settings, get_settings

logger = logging.getLogger(__name__)

WINDOW_SECONDS = 60
KEY_PREFIX = "saferoute:rl:v1:"


@dataclass(frozen=True)
class Decision:
    allowed: bool
    limit: int
    remaining: int | None  # None: unknown (Redis unavailable)
    retry_after: int | None = None  # seconds until the window resets, when refused

    def headers(self) -> dict[str, str]:
        headers = {"x-ratelimit-limit": str(self.limit)}
        if self.remaining is not None:
            headers["x-ratelimit-remaining"] = str(self.remaining)
        if self.retry_after is not None:
            headers["retry-after"] = str(self.retry_after)
        return headers


class RateLimiter:
    def __init__(
        self, redis: Redis | None, clock: Callable[[], float] = time.time
    ) -> None:
        self.redis = redis  # None: limiting is off (REDIS_URL not set)
        self.clock = clock

    async def check(self, key_id: int, limit: int) -> Decision:
        if self.redis is None:
            return Decision(True, limit, None)
        now = self.clock()
        window = int(now // WINDOW_SECONDS)
        counter = f"{KEY_PREFIX}{key_id}:{window}"
        try:
            count = await self.redis.incr(counter)
            if count == 1:
                # The window number is in the name, so a counter left without a TTL
                # (crash between the two calls) is never read again.
                await self.redis.expire(counter, WINDOW_SECONDS * 2)
        # Fail open: never block a valid key because Redis is down or slow.
        except Exception as error:  # noqa: BLE001
            logger.warning("rate limit check failed, allowing request: %r", error)
            return Decision(True, limit, None)
        if count > limit:
            reset = (window + 1) * WINDOW_SECONDS - now
            return Decision(False, limit, 0, max(1, math.ceil(reset)))
        return Decision(True, limit, limit - count)


def get_rate_limiter(
    settings: Annotated[Settings, Depends(get_settings)],
) -> RateLimiter:
    """Dependency, so tests can swap in a fake Redis."""
    return RateLimiter(_redis(settings.redis_url) if settings.redis_url else None)
