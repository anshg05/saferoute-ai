import asyncio
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from saferoute.auth import ApiKey, require_api_key
from saferoute.cache.exact import ExactCache, _redis, cache_key, get_cache
from saferoute.config import Settings, get_settings
from saferoute.main import app, get_provider_lookup
from saferoute.providers.base import Provider, ProviderError

RESPONSE: dict[str, Any] = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1_700_000_000,
    "model": "m",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Paris"},
            "finish_reason": "stop",
            "logprobs": None,
        }
    ],
    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
}


class FakeRedis:
    """In-memory stand-in for redis.asyncio.Redis (only get/set with ex)."""

    def __init__(self, down: bool = False) -> None:
        self.store: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.down = down

    async def get(self, key: str) -> str | None:
        if self.down:
            raise RedisConnectionError("Error connecting to redis")
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int) -> None:
        if self.down:
            raise RedisConnectionError("Error connecting to redis")
        self.store[key] = value
        self.ttls[key] = ex


class CountingProvider(Provider):
    def __init__(self, result: dict[str, Any] | Exception = RESPONSE) -> None:
        self.calls = 0
        self.result = result

    async def chat(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> dict[str, Any]:
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    async def stream(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> AsyncIterator[dict[str, Any]]:
        self.calls += 1
        yield {"id": "c", "object": "chat.completion.chunk", "choices": []}


@pytest.fixture
def redis() -> FakeRedis:
    return FakeRedis()


@pytest.fixture
def provider() -> CountingProvider:
    return CountingProvider()


@pytest.fixture
def client(redis: FakeRedis, provider: CountingProvider) -> Iterator[TestClient]:
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, cheap_chain="groq/cheap", strong_chain="groq/strong"
    )
    app.dependency_overrides[get_cache] = lambda: ExactCache(redis, 60)  # type: ignore[arg-type]
    app.dependency_overrides[get_provider_lookup] = lambda: lambda name: provider
    yield TestClient(app)
    app.dependency_overrides.clear()


def ask(
    client: TestClient,
    content: str = "Capital of France?",
    model: str = "groq/m",
    headers: dict[str, str] | None = None,
    **fields: Any,
) -> Any:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        **fields,
    }
    return client.post("/v1/chat/completions", json=body, headers=headers)


# --- key ------------------------------------------------------------------------

MESSAGES = [{"role": "user", "content": "Hi"}]


def test_key_is_stable_and_ignores_field_order() -> None:
    a = cache_key("groq/m", MESSAGES, {"temperature": 0, "max_tokens": 5}, tenant=1)
    b = cache_key("groq/m", MESSAGES, {"max_tokens": 5, "temperature": 0}, tenant=1)

    assert a == b
    assert (
        a.startswith("saferoute:exact:v2:")
        and len(a) == len("saferoute:exact:v2:") + 64
    )


def test_key_changes_with_anything_that_affects_output() -> None:
    base = cache_key("groq/m", MESSAGES, {"temperature": 0}, tenant=1)

    assert cache_key("groq/other", MESSAGES, {"temperature": 0}, tenant=1) != base
    assert (
        cache_key(
            "groq/m", [{"role": "user", "content": "Hi!"}], {"temperature": 0}, tenant=1
        )
        != base
    )
    assert cache_key("groq/m", MESSAGES, {"temperature": 1}, tenant=1) != base
    assert (
        cache_key("groq/m", MESSAGES, {"temperature": 0, "seed": 1}, tenant=1) != base
    )


def test_key_ignores_fields_that_do_not_affect_output() -> None:
    base = cache_key("groq/m", MESSAGES, {}, tenant=1)
    ignored = {"stream": False, "stream_options": {"include_usage": True}, "user": "u1"}

    assert cache_key("groq/m", MESSAGES, ignored, tenant=1) == base


# --- endpoint -------------------------------------------------------------------


def test_same_request_is_a_hit(
    client: TestClient, provider: CountingProvider, redis: FakeRedis
) -> None:
    first = ask(client)
    second = ask(client)

    assert first.headers["x-saferoute-cache"] == "miss"
    assert second.headers["x-saferoute-cache"] == "hit"
    assert second.json() == first.json() == RESPONSE
    assert provider.calls == 1
    assert list(redis.ttls.values()) == [60]
    # Route headers are still there on a hit.
    assert second.headers["x-saferoute-model"] == "groq/m"


def test_two_api_keys_never_share_cache_entries(
    client: TestClient, provider: CountingProvider, redis: FakeRedis
) -> None:
    assert ask(client).headers["x-saferoute-cache"] == "miss"  # key 1 stores
    app.dependency_overrides[require_api_key] = lambda: ApiKey(2, "other app", None)

    assert ask(client).headers["x-saferoute-cache"] == "miss"  # same request, key 2
    assert ask(client).headers["x-saferoute-cache"] == "hit"  # key 2's own entry
    assert provider.calls == 2
    assert len(redis.store) == 2
    key = cache_key("groq/m", MESSAGES, {}, tenant=1)
    assert key != cache_key("groq/m", MESSAGES, {}, tenant=2)


@pytest.mark.parametrize(
    "change",
    [
        {"content": "Capital of Spain?"},
        {"model": "groq/other"},
        {"temperature": 0.9},
    ],
)
def test_changed_request_is_a_miss(
    client: TestClient, provider: CountingProvider, change: dict[str, Any]
) -> None:
    ask(client, temperature=0.2)
    fields = {"temperature": 0.2, **change}

    response = ask(client, **fields)

    assert response.headers["x-saferoute-cache"] == "miss"
    assert provider.calls == 2


def test_alias_and_resolved_model_share_the_cache(
    client: TestClient, provider: CountingProvider
) -> None:
    # saferoute-fast resolves to groq/cheap: same real model, same key.
    ask(client, model="groq/cheap")

    response = ask(client, model="saferoute-fast")

    assert response.headers["x-saferoute-cache"] == "hit"
    assert provider.calls == 1


def test_streaming_bypasses_the_cache(
    client: TestClient, provider: CountingProvider, redis: FakeRedis
) -> None:
    first = ask(client, stream=True)
    second = ask(client, stream=True)

    assert first.headers["x-saferoute-cache"] == "bypass"
    assert second.headers["x-saferoute-cache"] == "bypass"
    assert provider.calls == 2
    assert redis.store == {}


def test_client_can_opt_out(
    client: TestClient, provider: CountingProvider, redis: FakeRedis
) -> None:
    ask(client)

    response = ask(client, headers={"x-saferoute-cache": "no"})

    assert response.headers["x-saferoute-cache"] == "bypass"
    assert provider.calls == 2


def test_redis_down_still_answers(client: TestClient, redis: FakeRedis) -> None:
    redis.down = True

    response = ask(client)

    assert response.status_code == 200
    assert response.json() == RESPONSE
    assert response.headers["x-saferoute-cache"] == "miss"


def test_errors_are_never_cached(
    client: TestClient, provider: CountingProvider, redis: FakeRedis
) -> None:
    provider.result = ProviderError(429, b'{"error": {"message": "slow down"}}')

    first = ask(client)
    provider.result = RESPONSE
    second = ask(client)

    assert first.status_code == 429
    assert first.headers["x-saferoute-cache"] == "miss"
    assert second.status_code == 200
    assert second.headers["x-saferoute-cache"] == "miss"  # the 429 was not stored
    assert provider.calls == 2


def test_no_redis_url_means_bypass(
    client: TestClient, provider: CountingProvider
) -> None:
    app.dependency_overrides[get_cache] = lambda: ExactCache(None, 60)

    first = ask(client)
    second = ask(client)

    assert (
        first.headers["x-saferoute-cache"]
        == second.headers["x-saferoute-cache"]
        == "bypass"
    )
    assert provider.calls == 2


def test_corrupt_cache_entry_is_a_miss(
    client: TestClient, provider: CountingProvider, redis: FakeRedis
) -> None:
    ask(client)
    for key in redis.store:
        redis.store[key] = "not json"

    response = ask(client)

    assert response.status_code == 200
    assert response.headers["x-saferoute-cache"] == "miss"


def test_real_client_with_nothing_listening_fails_open() -> None:
    # Real redis-py client against a closed port: must return None, not raise.
    cache = ExactCache(_redis("redis://127.0.0.1:1"), 60)

    async def roundtrip() -> dict[str, Any] | None:
        await cache.set("k", RESPONSE)
        return await cache.get("k")

    assert asyncio.run(roundtrip()) is None
