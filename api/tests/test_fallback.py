import asyncio
import json
import logging
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

import saferoute.main as main_module
from saferoute.cache.exact import ExactCache, get_cache
from saferoute.config import Settings, get_settings
from saferoute.main import app, get_provider_lookup
from saferoute.providers.base import Provider, ProviderError, retry_after, unreachable
from saferoute.providers.registry import ProviderNotAvailable
from saferoute.routing import fallback
from saferoute.routing.fallback import (
    RETRY_AFTER_CAP_SECONDS,
    ChainFailed,
    backoff_delay,
    run_chain,
)

Outcome = dict[str, Any] | Exception


def error(status: int, retry: float | None = None) -> ProviderError:
    body = json.dumps({"error": {"message": f"status {status}"}}).encode()
    return ProviderError(status, body, retry)


TIMEOUT = unreachable("groq", 504, "timed out")  # what a provider timeout becomes
CONNECTION = unreachable("groq", 502, "could not connect")


@pytest.fixture(autouse=True)
def no_real_waiting(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Swap the backoff sleep for a recorder: tests never really wait."""
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(fallback, "_sleep", fake_sleep)
    return slept


class Script:
    """A fake `call`: each model returns its outcomes in order, then repeats the last."""

    def __init__(self, **outcomes: list[Outcome]) -> None:
        self.outcomes = outcomes
        self.calls: list[str] = []

    async def __call__(self, model: str) -> dict[str, Any]:
        self.calls.append(model)
        queue = self.outcomes[model.replace("/", "_")]
        outcome = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


OK = {"answer": "ok"}
CHAIN = ("groq/a", "gemini/b", "anthropic/c")


def run(script: Script, models: tuple[str, ...] = CHAIN, budget: float = 45) -> Any:
    return asyncio.run(run_chain(models, script, budget))


# --- run_chain ------------------------------------------------------------------


@pytest.mark.parametrize("failure", [error(429), error(503), TIMEOUT, CONNECTION])
def test_transient_error_retries_once_then_falls_back(failure: Exception) -> None:
    script = Script(groq_a=[failure], gemini_b=[OK], anthropic_c=[OK])

    result = run(script)

    assert result.value == OK
    assert result.model == "gemini/b"
    status = failure.status_code  # type: ignore[attr-defined]
    assert result.attempts == [f"groq/a:{status}", f"groq/a:{status}", "gemini/b:ok"]
    assert script.calls == ["groq/a", "groq/a", "gemini/b"]


def test_retry_can_succeed_on_the_same_model() -> None:
    script = Script(groq_a=[error(503), OK], gemini_b=[OK], anthropic_c=[OK])

    result = run(script)

    assert result.model == "groq/a"
    assert result.attempts == ["groq/a:503", "groq/a:ok"]


@pytest.mark.parametrize("status", [401, 403, 404, 408])
def test_setup_errors_fall_back_without_retrying(status: int) -> None:
    script = Script(groq_a=[error(status)], gemini_b=[OK], anthropic_c=[OK])

    result = run(script)

    assert result.attempts == [f"groq/a:{status}", "gemini/b:ok"]


@pytest.mark.parametrize("status", [400, 422])
def test_bad_request_never_falls_back(status: int) -> None:
    script = Script(groq_a=[error(status)], gemini_b=[OK], anthropic_c=[OK])

    with pytest.raises(ChainFailed) as failed:
        run(script)

    assert failed.value.error.status_code == status  # type: ignore[union-attr]
    assert script.calls == ["groq/a"]


def test_unavailable_provider_is_skipped() -> None:
    script = Script(
        groq_a=[ProviderNotAvailable("no key")], gemini_b=[OK], anthropic_c=[OK]
    )

    result = run(script)

    assert result.attempts == ["groq/a:unavailable", "gemini/b:ok"]


def test_all_failing_returns_the_last_error() -> None:
    script = Script(
        groq_a=[error(503)], gemini_b=[error(404)], anthropic_c=[error(429)]
    )

    with pytest.raises(ChainFailed) as failed:
        run(script)

    assert failed.value.error.status_code == 429  # type: ignore[union-attr]
    assert len(failed.value.attempts) == 5  # 503 twice, 404 once, 429 twice


def test_direct_model_gets_one_attempt_only() -> None:
    script = Script(groq_a=[error(503), OK])

    with pytest.raises(ChainFailed) as failed:
        run(script, models=("groq/a",))

    assert failed.value.error.status_code == 503  # type: ignore[union-attr]
    assert failed.value.attempts == []
    assert script.calls == ["groq/a"]


def test_retry_waits_with_exponential_backoff_and_jitter(
    no_real_waiting: list[float],
) -> None:
    run(Script(groq_a=[error(503)], gemini_b=[OK], anthropic_c=[OK]))

    assert len(no_real_waiting) == 1
    assert 0.25 <= no_real_waiting[0] <= 0.5  # base 0.5s x 2**0, jitter 50-100%
    delays = [backoff_delay(1, None) for _ in range(50)]
    assert all(0.5 <= d <= 1.0 for d in delays)  # doubles for the next retry
    assert len(set(delays)) > 1  # jitter: not all the same


def test_retry_after_is_respected(no_real_waiting: list[float]) -> None:
    run(Script(groq_a=[error(429, retry=2), OK], gemini_b=[OK], anthropic_c=[OK]))

    assert no_real_waiting == [2]


def test_retry_after_above_the_cap_skips_to_the_next_model(
    no_real_waiting: list[float],
) -> None:
    script = Script(
        groq_a=[error(429, retry=RETRY_AFTER_CAP_SECONDS + 1)],
        gemini_b=[OK],
        anthropic_c=[OK],
    )

    result = run(script)

    assert no_real_waiting == []
    assert result.attempts == ["groq/a:429", "gemini/b:ok"]


def test_retry_after_header_is_parsed() -> None:
    assert retry_after({"retry-after": "3"}) == 3
    assert retry_after({"retry-after": "1.5"}) == 1.5
    assert retry_after({"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"}) is None
    assert retry_after({}) is None


def test_budget_used_up_returns_the_last_error(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr(fallback, "_clock", lambda: now[0])

    async def slow_failure(model: str) -> dict[str, Any]:
        now[0] += 30  # every attempt "takes" 30s
        raise error(503) if model == "groq/a" else error(502)

    with pytest.raises(ChainFailed) as failed:
        asyncio.run(run_chain(CHAIN, slow_failure, 45))

    # t=30 groq fails; retry at t=30 fails at t=60: past 45s, so stop there.
    assert failed.value.attempts == ["groq/a:503", "groq/a:503"]
    assert failed.value.error.status_code == 503  # type: ignore[union-attr]


def test_budget_cuts_off_a_hanging_attempt() -> None:
    async def hangs(model: str) -> dict[str, Any]:
        await asyncio.sleep(5)  # the real sleep, not the patched backoff one
        return OK

    with pytest.raises(ChainFailed) as failed:
        asyncio.run(run_chain(CHAIN, hangs, 0.05))

    assert failed.value.attempts == ["groq/a:budget"]
    assert failed.value.error.status_code == 504  # type: ignore[union-attr]


# --- endpoint ---------------------------------------------------------------------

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
        }
    ],
}


def chunk(content: str) -> dict[str, Any]:
    return {
        "id": "c",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": content}}],
    }


class FakeProvider(Provider):
    def __init__(
        self,
        result: Outcome = RESPONSE,
        chunks: list[dict[str, Any] | Exception] | None = None,
    ) -> None:
        self.result = result
        self.chunks = chunks or [chunk("Hi")]
        self.calls = 0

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
        for item in self.chunks:
            if isinstance(item, Exception):
                raise item
            yield item


class FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int) -> None:
        self.store[key] = value


@pytest.fixture
def redis() -> FakeRedis:
    return FakeRedis()


def gateway(
    providers: dict[str, FakeProvider], redis: FakeRedis, **settings: Any
) -> TestClient:
    config = {"cheap_chain": "groq/a,gemini/b", "strong_chain": "groq/a,gemini/b"}
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, **{**config, **settings}
    )
    app.dependency_overrides[get_cache] = lambda: ExactCache(redis, 60)  # type: ignore[arg-type]
    app.dependency_overrides[get_provider_lookup] = lambda: providers.__getitem__
    return TestClient(app)


@pytest.fixture(autouse=True)
def clear_overrides() -> Iterator[None]:
    yield
    app.dependency_overrides.clear()


def ask(client: TestClient, model: str = "saferoute-fast", **fields: Any) -> Any:
    body = {"model": model, "messages": [{"role": "user", "content": "Hi"}], **fields}
    return client.post("/v1/chat/completions", json=body)


def test_alias_falls_back_and_says_so_in_headers(redis: FakeRedis) -> None:
    providers = {"groq": FakeProvider(error(503)), "gemini": FakeProvider()}

    response = ask(gateway(providers, redis))

    assert response.status_code == 200
    assert response.json() == RESPONSE
    assert response.headers["x-saferoute-model"] == "gemini/b"
    assert (
        response.headers["x-saferoute-fallback"] == "groq/a:503>groq/a:503>gemini/b:ok"
    )


def test_no_fallback_header_when_the_first_model_answers(redis: FakeRedis) -> None:
    providers = {"groq": FakeProvider(), "gemini": FakeProvider()}

    response = ask(gateway(providers, redis))

    assert response.headers["x-saferoute-model"] == "groq/a"
    assert "x-saferoute-fallback" not in response.headers
    assert providers["gemini"].calls == 0


def test_direct_model_gets_no_fallback(redis: FakeRedis) -> None:
    providers = {"groq": FakeProvider(error(503)), "gemini": FakeProvider()}

    response = ask(gateway(providers, redis), model="groq/a")

    assert response.status_code == 503
    assert providers["groq"].calls == 1  # no retry either
    assert providers["gemini"].calls == 0
    assert "x-saferoute-fallback" not in response.headers


def test_bad_request_on_an_alias_is_returned_without_fallback(
    redis: FakeRedis,
) -> None:
    providers = {"groq": FakeProvider(error(400)), "gemini": FakeProvider()}

    response = ask(gateway(providers, redis))

    assert response.status_code == 400
    assert response.json() == {"error": {"message": "status 400"}}
    assert providers["gemini"].calls == 0


def test_whole_chain_failing_returns_the_last_error(redis: FakeRedis) -> None:
    providers = {"groq": FakeProvider(error(503)), "gemini": FakeProvider(error(429))}

    response = ask(gateway(providers, redis))

    assert response.status_code == 429
    assert response.headers["x-saferoute-fallback"] == (
        "groq/a:503>groq/a:503>gemini/b:429>gemini/b:429"
    )


def test_fallback_answers_are_not_cached(redis: FakeRedis) -> None:
    providers = {"groq": FakeProvider(error(503)), "gemini": FakeProvider()}
    client = gateway(providers, redis, redis_url="redis://unused")

    assert ask(client).headers["x-saferoute-cache"] == "miss"
    assert redis.store == {}  # gemini's answer was not stored

    providers["groq"].result = RESPONSE  # groq recovers
    assert ask(client).headers["x-saferoute-model"] == "groq/a"
    assert len(redis.store) == 1  # the first choice's answer is cached
    assert ask(client).headers["x-saferoute-cache"] == "hit"


def test_stream_falls_back_before_the_first_chunk(redis: FakeRedis) -> None:
    providers = {
        "groq": FakeProvider(chunks=[error(503)]),
        "gemini": FakeProvider(chunks=[chunk("from gemini")]),
    }

    response = ask(gateway(providers, redis), stream=True)

    assert response.status_code == 200
    assert response.headers["x-saferoute-model"] == "gemini/b"
    assert "from gemini" in response.text
    assert response.text.endswith("data: [DONE]\n\n")


def test_stream_failing_after_the_first_chunk_does_not_fall_back(
    redis: FakeRedis,
) -> None:
    providers = {
        "groq": FakeProvider(chunks=[chunk("Hel"), error(503)]),
        "gemini": FakeProvider(),
    }

    response = ask(gateway(providers, redis), stream=True)

    assert response.status_code == 200  # already sent with the first chunk
    assert "Hel" in response.text
    assert '"error"' in response.text  # reported in-band
    assert providers["gemini"].calls == 0
    assert "x-saferoute-fallback" not in response.headers


def test_fault_inject_fails_the_provider_without_calling_it(
    redis: FakeRedis,
) -> None:
    providers = {"groq": FakeProvider(), "gemini": FakeProvider()}

    response = ask(gateway(providers, redis, fault_inject="groq"))

    assert response.headers["x-saferoute-model"] == "gemini/b"
    assert response.headers["x-saferoute-fallback"].startswith("groq/a:503>")
    assert providers["groq"].calls == 0  # never reached the real provider


def test_fault_inject_cannot_be_turned_on_by_a_request(redis: FakeRedis) -> None:
    providers = {"groq": FakeProvider(), "gemini": FakeProvider()}
    client = gateway(providers, redis)
    body = {
        "model": "saferoute-fast",
        "messages": [{"role": "user", "content": "Hi"}],
        "fault_inject": "groq",
    }

    response = client.post(
        "/v1/chat/completions",
        json=body,
        headers={"x-saferoute-fault-inject": "groq", "fault-inject": "groq"},
    )

    assert response.headers["x-saferoute-model"] == "groq/a"
    assert "x-saferoute-fallback" not in response.headers


def test_fault_inject_logs_a_loud_warning_at_startup(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(
        main_module,
        "get_settings",
        lambda: Settings(_env_file=None, fault_inject="groq"),
    )

    with caplog.at_level(logging.WARNING), TestClient(app):
        pass

    assert any("FAULT_INJECT is ON: groq" in r.message for r in caplog.records)


def test_chain_config_rejects_an_empty_chain() -> None:
    with pytest.raises(ValueError, match="at least one"):
        Settings(_env_file=None, cheap_chain=" , ")
