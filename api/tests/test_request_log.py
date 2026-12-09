import json
import logging
import uuid
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from saferoute.cache.exact import ExactCache, get_cache
from saferoute.config import Settings, get_settings
from saferoute.main import app, get_provider_lookup
from saferoute.providers.base import Provider, ProviderError
from saferoute.routing import fallback
from saferoute.telemetry.request_log import RequestLog, RequestRecord, get_request_log

USAGE = {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}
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
    "usage": USAGE,
}
# gpt-oss-20b on Groq: $0.17 in, $0.36 out per 1M tokens.
COST = (1000 * 0.17 + 500 * 0.36) / 1_000_000
RATE = 90.0


def chunk(content: str) -> dict[str, Any]:
    return {
        "id": "c",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": content}}],
    }


USAGE_CHUNK = {
    "id": "c",
    "object": "chat.completion.chunk",
    "choices": [],
    "usage": USAGE,
}


class FakeProvider(Provider):
    def __init__(
        self,
        result: dict[str, Any] | Exception = RESPONSE,
        chunks: list[dict[str, Any] | Exception] | None = None,
    ) -> None:
        self.result = result
        self.chunks = (
            chunks if chunks is not None else [chunk("Pa"), chunk("ris"), USAGE_CHUNK]
        )
        self.sent_extra: dict[str, Any] | None = None

    async def chat(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> dict[str, Any]:
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    async def stream(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> AsyncIterator[dict[str, Any]]:
        self.sent_extra = extra
        for item in self.chunks:
            if isinstance(item, Exception):
                raise item
            yield item


class CapturingLog(RequestLog):
    def __init__(self) -> None:
        super().__init__(None)
        self.records: list[RequestRecord] = []

    async def write(self, record: RequestRecord) -> None:
        self.records.append(record)


class FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int) -> None:
        self.store[key] = value


@pytest.fixture
def log() -> CapturingLog:
    return CapturingLog()


@pytest.fixture(autouse=True)
def setup(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    async def no_sleep(seconds: float) -> None:
        pass

    monkeypatch.setattr(fallback, "_sleep", no_sleep)
    yield
    app.dependency_overrides.clear()


def gateway(
    providers: dict[str, FakeProvider],
    log: RequestLog,
    redis: FakeRedis | None = None,
) -> TestClient:
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        cheap_chain="groq/openai/gpt-oss-20b,gemini/gemini-3.5-flash-lite",
        strong_chain="groq/openai/gpt-oss-120b",
        usd_inr_rate=RATE,
    )
    app.dependency_overrides[get_cache] = lambda: ExactCache(redis, 60)  # type: ignore[arg-type]
    app.dependency_overrides[get_provider_lookup] = lambda: providers.__getitem__
    app.dependency_overrides[get_request_log] = lambda: log
    return TestClient(app)


def ask(client: TestClient, model: str = "saferoute-fast", **fields: Any) -> Any:
    body = {"model": model, "messages": [{"role": "user", "content": "Hi"}], **fields}
    return client.post("/v1/chat/completions", json=body)


def test_success_writes_one_row_with_tokens_and_cost(log: CapturingLog) -> None:
    response = ask(gateway({"groq": FakeProvider()}, log))

    assert response.status_code == 200
    [row] = log.records
    assert str(row.request_id) == response.headers["x-saferoute-request-id"]
    assert row.requested_model == "saferoute-fast"
    assert row.route == "cheap:alias"
    assert row.final_model == "groq/openai/gpt-oss-20b"
    assert row.cache_status == "bypass"
    assert (row.status_code, row.error_type, row.streamed) == (200, None, False)
    assert (row.prompt_tokens, row.completion_tokens) == (1000, 500)
    assert row.cost_usd == pytest.approx(COST)
    assert row.cost_inr == pytest.approx(COST * RATE)
    assert row.usd_inr_rate == RATE
    assert row.cost_saved_usd is None
    values = row.values()
    assert values[4] == "groq"  # provider column
    assert isinstance(values[17], int) and values[17] >= 0  # latency_ms
    assert row.api_key_id == values[19] == 1  # the test key from conftest.py


def test_row_never_contains_prompt_or_answer_text(log: CapturingLog) -> None:
    ask(gateway({"groq": FakeProvider()}, log))

    assert not any(
        isinstance(v, str) and ("Hi" == v or "Paris" in v)
        for v in log.records[0].values()
    )


def test_cache_hit_costs_nothing_and_records_the_saving(log: CapturingLog) -> None:
    client = gateway({"groq": FakeProvider()}, log, FakeRedis())

    ask(client)
    response = ask(client)

    assert response.headers["x-saferoute-cache"] == "hit"
    miss, hit = log.records
    assert miss.cache_status == "miss" and miss.cost_usd == pytest.approx(COST)
    assert hit.cache_status == "hit"
    assert (hit.cost_usd, hit.cost_inr) == (0.0, 0.0)
    assert (hit.prompt_tokens, hit.completion_tokens) == (0, 0)
    assert hit.cost_saved_usd == pytest.approx(COST)
    assert hit.request_id != miss.request_id


def test_fallback_row_has_the_path_and_the_answering_model(log: CapturingLog) -> None:
    providers = {
        "groq": FakeProvider(ProviderError(503, b"{}")),
        "gemini": FakeProvider(),
    }

    ask(gateway(providers, log))

    [row] = log.records
    assert row.final_model == "gemini/gemini-3.5-flash-lite"
    assert row.fallback_path is not None
    assert row.fallback_path.endswith("gemini/gemini-3.5-flash-lite:ok")
    # Priced at the answering model: $0.30 in, $2.50 out.
    assert row.cost_usd == pytest.approx((1000 * 0.30 + 500 * 2.50) / 1e6)


def test_error_row_has_status_and_error_type(log: CapturingLog) -> None:
    body = json.dumps(
        {"error": {"message": "slow down", "type": "rate_limit"}}
    ).encode()
    response = ask(
        gateway({"groq": FakeProvider(ProviderError(429, body))}, log), "groq/x"
    )

    assert response.status_code == 429
    [row] = log.records
    assert (row.status_code, row.error_type) == (429, "rate_limit")
    assert row.cost_usd is None and row.prompt_tokens is None
    assert response.headers["x-saferoute-request-id"] == str(row.request_id)


def test_unknown_alias_is_logged_too(log: CapturingLog) -> None:
    response = ask(gateway({}, log), "saferoute-turbo")

    assert response.status_code == 400
    assert "saferoute-fast" in response.json()["detail"]
    [row] = log.records
    assert (row.status_code, row.error_type, row.route) == (400, "unknown_alias", None)


def test_stream_logs_tokens_ttft_and_hides_usage_the_client_did_not_ask_for(
    log: CapturingLog,
) -> None:
    provider = FakeProvider()

    response = ask(gateway({"groq": provider}, log), stream=True)

    assert provider.sent_extra is not None
    assert provider.sent_extra["stream_options"] == {"include_usage": True}
    assert '"usage"' not in response.text  # stripped: the client didn't ask
    assert response.text.endswith("data: [DONE]\n\n")
    [row] = log.records
    assert row.streamed is True
    assert (row.prompt_tokens, row.completion_tokens) == (1000, 500)
    assert row.cost_usd == pytest.approx(COST)
    assert row.ttft_ms is not None and row.latency_ms is not None
    assert row.ttft_ms <= row.latency_ms


def test_stream_keeps_usage_when_the_client_asked(log: CapturingLog) -> None:
    response = ask(
        gateway({"groq": FakeProvider()}, log),
        stream=True,
        stream_options={"include_usage": True},
    )

    assert '"usage"' in response.text
    assert log.records[0].completion_tokens == 500


def test_stream_failing_midway_is_logged_as_a_stream_error(log: CapturingLog) -> None:
    provider = FakeProvider(chunks=[chunk("Pa"), ProviderError(503, b"{}")])

    ask(gateway({"groq": provider}, log), stream=True)

    [row] = log.records
    assert (row.status_code, row.error_type) == (200, "stream_error")


def test_database_down_does_not_affect_the_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Nothing listens on port 1: the write fails, the request must not.
    down = RequestLog("postgresql://user:pass@127.0.0.1:1/none")

    with caplog.at_level(logging.WARNING):
        response = ask(gateway({"groq": FakeProvider()}, down))

    assert response.status_code == 200
    assert response.json() == RESPONSE
    uuid.UUID(response.headers["x-saferoute-request-id"])
    assert any("request log write failed" in r.message for r in caplog.records)
