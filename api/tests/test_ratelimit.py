import asyncio
import logging
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from saferoute.auth import ApiKey, require_api_key
from saferoute.config import Settings, get_settings
from saferoute.main import app, get_provider_lookup
from saferoute.providers.base import Provider
from saferoute.ratelimit import RateLimiter, get_rate_limiter
from saferoute.telemetry.request_log import RequestLog, RequestRecord, get_request_log

RESPONSE: dict[str, Any] = {"id": "c", "object": "chat.completion", "choices": []}


class FakeRedis:
    """incr/expire only; `down` fails like an unreachable Redis."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.ttls: dict[str, int] = {}
        self.down = False

    async def incr(self, key: str) -> int:
        if self.down:
            raise RedisConnectionError("Error connecting to redis")
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    async def expire(self, key: str, seconds: int) -> None:
        self.ttls[key] = seconds


def check(limiter: RateLimiter, key_id: int = 1, limit: int = 2) -> Any:
    return asyncio.run(limiter.check(key_id, limit))


def test_fixed_window_allows_the_limit_then_refuses_until_the_next_minute() -> None:
    now = [600.0 + 45]  # 45s into a window
    limiter = RateLimiter(FakeRedis(), clock=lambda: now[0])  # type: ignore[arg-type]

    first, second, third = check(limiter), check(limiter), check(limiter)

    assert (first.allowed, first.remaining) == (True, 1)
    assert (second.allowed, second.remaining) == (True, 0)
    assert (third.allowed, third.remaining, third.retry_after) == (False, 0, 15)
    now[0] = 660.0  # next minute: a new counter
    assert check(limiter).allowed


def test_each_key_has_its_own_counter_with_a_ttl() -> None:
    redis = FakeRedis()
    limiter = RateLimiter(redis, clock=lambda: 600.0)  # type: ignore[arg-type]

    check(limiter, key_id=1), check(limiter, key_id=1)
    assert check(limiter, key_id=2).allowed  # key 1 being at its limit doesn't matter
    assert not check(limiter, key_id=1).allowed
    assert set(redis.ttls.values()) == {120}


def test_redis_down_allows_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    redis = FakeRedis()
    redis.down = True

    with caplog.at_level(logging.WARNING):
        decision = check(RateLimiter(redis))  # type: ignore[arg-type]

    assert decision.allowed and decision.remaining is None
    assert "rate limit check failed" in caplog.text


def test_no_redis_configured_means_no_limit() -> None:
    decision = check(RateLimiter(None))
    assert decision.allowed and decision.headers() == {"x-ratelimit-limit": "2"}


# --- endpoint ---------------------------------------------------------------------


class OkProvider(Provider):
    async def chat(self, model: str, messages: Any, extra: Any) -> dict[str, Any]:
        return RESPONSE

    async def stream(self, model: str, messages: Any, extra: Any) -> Any:
        yield RESPONSE


class CapturingLog(RequestLog):
    def __init__(self) -> None:
        super().__init__(None)
        self.records: list[RequestRecord] = []

    async def write(self, record: RequestRecord) -> None:
        self.records.append(record)


@pytest.fixture
def redis() -> FakeRedis:
    return FakeRedis()


@pytest.fixture
def log() -> CapturingLog:
    return CapturingLog()


@pytest.fixture
def client(redis: FakeRedis, log: CapturingLog) -> Iterator[TestClient]:
    app.dependency_overrides[require_api_key] = lambda: ApiKey(9, "small app", 2)
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, rate_limit_rpm=100
    )
    app.dependency_overrides[get_rate_limiter] = lambda: RateLimiter(redis)  # type: ignore[arg-type]
    app.dependency_overrides[get_provider_lookup] = lambda: lambda name: OkProvider()
    app.dependency_overrides[get_request_log] = lambda: log
    yield TestClient(app)
    app.dependency_overrides.clear()


def ask(client: TestClient) -> Any:
    body = {"model": "groq/m", "messages": [{"role": "user", "content": "Hi"}]}
    return client.post("/v1/chat/completions", json=body)


def test_over_the_limit_is_429_with_headers(
    client: TestClient, log: CapturingLog
) -> None:
    first, second, third = ask(client), ask(client), ask(client)

    assert [r.status_code for r in (first, second, third)] == [200, 200, 429]
    # The key's own limit (2) wins over the config default (100).
    assert first.headers["x-ratelimit-limit"] == "2"
    assert first.headers["x-ratelimit-remaining"] == "1"
    assert "retry-after" not in first.headers
    assert third.headers["x-ratelimit-remaining"] == "0"
    assert 1 <= int(third.headers["retry-after"]) <= 60
    error = third.json()["error"]
    assert (error["type"], error["code"]) == ("rate_limit_error", "rate_limit_exceeded")
    refused = log.records[-1]
    assert (refused.status_code, refused.error_type) == (429, "rate_limited")
    assert all(r.api_key_id == 9 for r in log.records)


def test_key_without_its_own_limit_uses_the_config_default(
    client: TestClient,
) -> None:
    app.dependency_overrides[require_api_key] = lambda: ApiKey(10, "default app", None)

    assert ask(client).headers["x-ratelimit-limit"] == "100"


def test_redis_down_still_answers(client: TestClient, redis: FakeRedis) -> None:
    redis.down = True

    responses = [ask(client) for _ in range(3)]

    assert [r.status_code for r in responses] == [200, 200, 200]
    assert "x-ratelimit-remaining" not in responses[0].headers
