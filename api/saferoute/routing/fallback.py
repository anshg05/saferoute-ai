"""Try a chain of models in order: retry a transient error once, then fall back.

Only provider-side failures move on (see should_fall_back); a bad request (400/422)
stops at once, because every other model would reject it too.
"""

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from saferoute.providers.base import ProviderError, unreachable
from saferoute.providers.registry import ProviderNotAvailable, split_model

# Key, permission or model problems at one provider (another may work), timeout, rate limit.
FALLBACK_STATUSES = frozenset({401, 403, 404, 408, 429})
MAX_RETRIES = 1  # per model, only for transient errors
BACKOFF_BASE_SECONDS = 0.5
RETRY_AFTER_CAP_SECONDS = 5.0

# Looked up at call time, so tests can swap them for fakes and never really wait.
_sleep = asyncio.sleep
_clock = time.monotonic


def should_fall_back(status: int) -> bool:
    return status in FALLBACK_STATUSES or status >= 500


def should_retry(status: int) -> bool:
    # Timeouts are 504 and connection errors 502 (see unreachable), so both count as 5xx.
    return status == 429 or status >= 500


def backoff_delay(retry: int, retry_after: float | None) -> float | None:
    """Seconds to wait before retry number `retry` (0-based); None means don't retry."""
    if retry_after is not None:
        # Respect the provider's wait up to the cap. Past the cap, retrying early would
        # likely fail again, so moving to the next model is faster.
        return retry_after if retry_after <= RETRY_AFTER_CAP_SECONDS else None
    # Exponential backoff; random jitter so many clients don't retry in lockstep.
    return BACKOFF_BASE_SECONDS * 2**retry * random.uniform(0.5, 1.0)


@dataclass
class ChainResult[T]:
    value: T
    model: str  # the model that actually answered
    attempts: list[str]  # e.g. ["groq/openai/gpt-oss-20b:429", "gemini/...:ok"]


class ChainFailed(Exception):
    """Every model failed, the error can't be fixed by another model, or time ran out."""

    def __init__(
        self, error: ProviderError | ProviderNotAvailable, attempts: list[str]
    ) -> None:
        super().__init__(str(error))
        self.error = error  # the last error, returned to the client
        self.attempts = attempts


async def run_chain[T](
    models: tuple[str, ...],
    call: Callable[[str], Awaitable[T]],
    budget_seconds: float,
) -> ChainResult[T]:
    """Call `call(model)` down the chain until one answers, within `budget_seconds`."""
    if len(models) == 1:  # a direct model: one attempt, no retry, no fallback
        try:
            return ChainResult(await call(models[0]), models[0], [])
        except (ProviderError, ProviderNotAvailable) as error:
            raise ChainFailed(error, []) from error

    deadline = _clock() + budget_seconds
    attempts: list[str] = []
    last: ProviderError | ProviderNotAvailable | None = None
    for model in models:
        for retry in range(MAX_RETRIES + 1):
            remaining = deadline - _clock()
            if remaining <= 0 and last is not None:
                raise ChainFailed(last, attempts)
            scope = asyncio.timeout(max(remaining, 0))
            try:
                async with scope:
                    value = await call(model)
            except TimeoutError:
                if not scope.expired():
                    raise
                attempts.append(f"{model}:budget")
                provider = split_model(model)[0]
                raise ChainFailed(
                    unreachable(provider, 504, "fallback time budget used up"), attempts
                ) from None
            except ProviderNotAvailable as error:  # no key / unknown provider in config
                attempts.append(f"{model}:unavailable")
                last = error
                break
            except ProviderError as error:
                attempts.append(f"{model}:{error.status_code}")
                if not should_fall_back(error.status_code):
                    raise ChainFailed(error, attempts) from error
                last = error
                if retry == MAX_RETRIES or not should_retry(error.status_code):
                    break
                delay = backoff_delay(retry, error.retry_after)
                if delay is None or delay >= deadline - _clock():
                    break
                await _sleep(delay)
                continue
            attempts.append(f"{model}:ok")
            return ChainResult(value, model, attempts)
    assert last is not None  # the loop ran at least once and every attempt failed
    raise ChainFailed(last, attempts)
