import json
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import httpx
import numpy as np
import openai
import pytest
from fastapi.testclient import TestClient

from saferoute.cache.semantic import Embedder
from saferoute.config import Settings, get_settings
from saferoute.main import app, get_provider_lookup
from saferoute.providers.base import Provider, ProviderError
from saferoute.providers.openai_compat import OpenAICompatProvider
from saferoute.providers.registry import ProviderNotAvailable
from saferoute.routing.classifier import (
    Classifier,
    ClassifierRouter,
    get_classifier_router,
)

GROQ_RESPONSE: dict[str, Any] = {
    "id": "chatcmpl-123",
    "object": "chat.completion",
    "created": 1_700_000_000,
    "model": "openai/gpt-oss-20b",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello!"},
            "finish_reason": "stop",
            "logprobs": None,
        }
    ],
    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    "x_groq": {"id": "req_abc"},  # provider-specific extra field must survive
}


class FakeProvider(Provider):
    """Records what the endpoint sends; returns a canned reply or raises."""

    def __init__(
        self,
        result: dict[str, Any] | Exception,
        chunks: list[dict[str, Any] | Exception] | None = None,
    ) -> None:
        self.sent: tuple[str, list[dict[str, Any]], dict[str, Any]] | None = None
        self.result = result
        self.chunks = chunks or []

    async def chat(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> dict[str, Any]:
        self.sent = (model, messages, extra)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    async def stream(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> AsyncIterator[dict[str, Any]]:
        self.sent = (model, messages, extra)
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk


@pytest.fixture
def client() -> Iterator[TestClient]:
    # Never read the developer's real .env in tests.
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        cheap_chain="groq/cheap",
        strong_chain="anthropic/strong",
        router="rules",  # classifier tests swap in a fake embedder themselves
    )
    yield TestClient(app)
    app.dependency_overrides.clear()


def use_providers(lookup: Callable[[str], Provider]) -> list[str]:
    """Route every provider name through `lookup`; returns the names asked for."""
    asked: list[str] = []

    def record(name: str) -> Provider:
        asked.append(name)
        return lookup(name)

    app.dependency_overrides[get_provider_lookup] = lambda: record
    return asked


def real_groq_sdk(handler: Callable[[httpx.Request], httpx.Response]) -> Provider:
    # Real SDK client with a fake network layer: catches SDK-level errors
    # (like rejected kwargs) that a fake provider would hide.
    sdk = openai.AsyncOpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key="test",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return OpenAICompatProvider("groq", sdk)


def test_forwards_to_groq_and_returns_response_unchanged(client: TestClient) -> None:
    sent: dict[str, Any] = {}

    def groq(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return httpx.Response(200, json=GROQ_RESPONSE)

    asked = use_providers(lambda name: real_groq_sdk(groq))
    body = {
        "model": "groq/openai/gpt-oss-20b",
        "messages": [{"role": "user", "content": "Hi"}],
        "temperature": 0.2,
    }

    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 200
    assert response.json() == GROQ_RESPONSE
    assert asked == ["groq"]
    assert sent == {**body, "model": "openai/gpt-oss-20b"}  # prefix stripped


def test_unknown_field_reaches_provider_and_its_4xx_is_returned(
    client: TestClient,
) -> None:
    sent: dict[str, Any] = {}
    error_body = {
        "error": {"message": "unknown field", "type": "invalid_request_error"}
    }

    def groq(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return httpx.Response(400, json=error_body)

    use_providers(lambda name: real_groq_sdk(groq))
    body = {
        "model": "groq/openai/gpt-oss-20b",
        "messages": [{"role": "user", "content": "Hi"}],
        "additionalProp1": {},
    }

    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 400
    assert response.json() == error_body
    assert sent == {**body, "model": "openai/gpt-oss-20b"}


@pytest.mark.parametrize(
    ("model", "provider", "provider_model"),
    [
        ("llama-3.1-8b-instant", "groq", "llama-3.1-8b-instant"),  # no prefix -> groq
        ("gemini/gemini-flash-latest", "gemini", "gemini-flash-latest"),
        ("openrouter/meta-llama/llama-3-8b", "openrouter", "meta-llama/llama-3-8b"),
        ("anthropic/claude-haiku-5-5", "anthropic", "claude-haiku-5-5"),
    ],
)
def test_model_prefix_picks_the_provider(
    client: TestClient, model: str, provider: str, provider_model: str
) -> None:
    fake = FakeProvider(GROQ_RESPONSE)
    asked = use_providers(lambda name: fake)

    client.post("/v1/chat/completions", json={"model": model, "messages": []})

    assert asked == [provider]
    assert fake.sent is not None and fake.sent[0] == provider_model


def test_unavailable_provider_is_a_clear_400(client: TestClient) -> None:
    def lookup(name: str) -> Provider:
        raise ProviderNotAvailable(f"Unknown provider '{name}'.")

    use_providers(lookup)

    response = client.post(
        "/v1/chat/completions", json={"model": "nope/model", "messages": []}
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "Unknown provider 'nope'."}


@pytest.mark.parametrize(
    ("network_error", "status", "message"),
    [
        (httpx.ReadTimeout("slow"), 504, "Provider 'groq': timed out"),
        (httpx.ConnectError("refused"), 502, "Provider 'groq': could not connect"),
    ],
)
def test_timeout_and_connection_errors_are_not_500(
    client: TestClient, network_error: Exception, status: int, message: str
) -> None:
    def groq(request: httpx.Request) -> httpx.Response:
        raise network_error

    use_providers(lambda name: real_groq_sdk(groq))

    response = client.post(
        "/v1/chat/completions", json={"model": "groq/m", "messages": []}
    )

    assert response.status_code == status
    assert response.json() == {"error": {"message": message, "type": "provider_error"}}


def test_provider_error_is_passed_through(client: TestClient) -> None:
    error_body = b'{"error": {"message": "Invalid API Key"}}'
    use_providers(lambda name: FakeProvider(ProviderError(401, error_body)))

    response = client.post("/v1/chat/completions", json={"model": "m", "messages": []})

    assert response.status_code == 401
    assert response.content == error_body


# --- streaming ---------------------------------------------------------------

STREAM_BODY = {"model": "groq/m", "messages": [], "stream": True}


def chunk(content: str | None = None, finish: str | None = None) -> dict[str, Any]:
    delta = {} if content is None else {"content": content}
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1_700_000_000,
        "model": "m",
        "choices": [
            {"index": 0, "delta": delta, "finish_reason": finish, "logprobs": None}
        ],
    }


def sse(*events: dict[str, Any] | str) -> bytes:
    lines = (e if isinstance(e, str) else json.dumps(e) for e in events)
    return "".join(f"data: {line}\n\n" for line in lines).encode()


def events(text: str) -> list[Any]:
    """Parse our SSE output back into a list of JSON objects and '[DONE]'."""
    out: list[Any] = []
    for block in text.split("\n\n"):
        if block:
            assert block.startswith("data: ")
            data = block.removeprefix("data: ")
            out.append(data if data == "[DONE]" else json.loads(data))
    return out


def test_stream_relays_provider_chunks_in_openai_format(client: TestClient) -> None:
    sent: dict[str, Any] = {}
    usage_chunk = {**chunk(), "choices": [], "usage": {"total_tokens": 3}}
    provider_chunks = [chunk("Hel"), chunk("lo"), chunk(finish="stop"), usage_chunk]

    def groq(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return httpx.Response(
            200,
            content=sse(*provider_chunks, "[DONE]"),
            headers={"content-type": "text/event-stream"},
        )

    use_providers(lambda name: real_groq_sdk(groq))
    body = {**STREAM_BODY, "stream_options": {"include_usage": True}}

    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert events(response.text) == [*provider_chunks, "[DONE]"]
    assert sent["stream"] is True
    assert sent["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize(
    ("network_error", "status"),
    [(httpx.ReadTimeout("slow"), 504), (httpx.ConnectError("refused"), 502)],
)
def test_stream_failure_before_first_chunk_is_a_json_error(
    client: TestClient, network_error: Exception, status: int
) -> None:
    def groq(request: httpx.Request) -> httpx.Response:
        raise network_error

    use_providers(lambda name: real_groq_sdk(groq))

    response = client.post("/v1/chat/completions", json=STREAM_BODY)

    assert response.status_code == status
    assert response.headers["content-type"] == "application/json"
    assert response.json()["error"]["type"] == "provider_error"


def test_stream_provider_4xx_is_passed_through(client: TestClient) -> None:
    error_body = {"error": {"message": "rate limited", "type": "rate_limit"}}
    use_providers(
        lambda name: real_groq_sdk(lambda r: httpx.Response(429, json=error_body))
    )

    response = client.post("/v1/chat/completions", json=STREAM_BODY)

    assert response.status_code == 429
    assert response.json() == error_body


def test_provider_error_event_mid_stream_ends_with_error_event(
    client: TestClient,
) -> None:
    # The provider sends an error *inside* the stream (status is already 200).
    provider_error = {"error": {"message": "overloaded", "type": "server_error"}}

    def groq(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=sse(chunk("Hel"), provider_error),
            headers={"content-type": "text/event-stream"},
        )

    use_providers(lambda name: real_groq_sdk(groq))

    response = client.post("/v1/chat/completions", json=STREAM_BODY)

    assert response.status_code == 200
    assert events(response.text) == [
        chunk("Hel"),
        {
            "error": {
                "message": "Provider 'groq': stream failed",
                "type": "provider_error",
            }
        },
    ]  # no [DONE]: the stream did not finish


def test_connection_drop_mid_stream_ends_with_error_event(client: TestClient) -> None:
    async def body() -> AsyncIterator[bytes]:
        yield sse(chunk("Hel"))
        raise httpx.ReadError("connection reset")

    def groq(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=body(), headers={"content-type": "text/event-stream"}
        )

    use_providers(lambda name: real_groq_sdk(groq))

    response = client.post("/v1/chat/completions", json=STREAM_BODY)

    assert events(response.text)[0] == chunk("Hel")
    assert events(response.text)[-1]["error"]["type"] == "provider_error"
    assert "[DONE]" not in events(response.text)


def test_provider_error_mid_stream_keeps_its_message(client: TestClient) -> None:
    error_body = (
        b'{"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}'
    )
    fake = FakeProvider(GROQ_RESPONSE, [chunk("Hi"), ProviderError(200, error_body)])
    use_providers(lambda name: fake)

    response = client.post("/v1/chat/completions", json=STREAM_BODY)

    assert events(response.text) == [chunk("Hi"), json.loads(error_body)]


def test_non_streaming_request_is_not_streamed(client: TestClient) -> None:
    fake = FakeProvider(GROQ_RESPONSE, [chunk("never")])
    use_providers(lambda name: fake)

    response = client.post("/v1/chat/completions", json={"model": "m", "messages": []})

    assert response.json() == GROQ_RESPONSE


# --- routing headers ----------------------------------------------------------


def test_non_streaming_response_has_route_headers(client: TestClient) -> None:
    fake = FakeProvider(GROQ_RESPONSE)
    asked = use_providers(lambda name: fake)
    body = {"model": "saferoute-auto", "messages": [{"role": "user", "content": "Hi"}]}

    response = client.post("/v1/chat/completions", json=body)

    assert response.headers["x-saferoute-model"] == "groq/cheap"
    assert response.headers["x-saferoute-route"] == "cheap:simple"
    assert response.json() == GROQ_RESPONSE  # body untouched
    assert asked == ["groq"]
    assert fake.sent is not None and fake.sent[0] == "cheap"


def test_streaming_response_has_route_headers(client: TestClient) -> None:
    fake = FakeProvider(GROQ_RESPONSE, [chunk("Hi")])
    asked = use_providers(lambda name: fake)
    body = {
        "model": "saferoute-auto",
        "messages": [{"role": "user", "content": "Compare A and B"}],
        "stream": True,
    }

    response = client.post("/v1/chat/completions", json=body)

    assert response.headers["x-saferoute-model"] == "anthropic/strong"
    assert response.headers["x-saferoute-route"] == "strong:reasoning_keywords"
    assert events(response.text) == [chunk("Hi"), "[DONE]"]
    assert asked == ["anthropic"]


class FakeEmbedder(Embedder):
    def __init__(self, vector: list[float] | Exception) -> None:
        self.vector = vector

    async def embed(self, text: str) -> list[float]:
        if isinstance(self.vector, Exception):
            raise self.vector
        return self.vector


def use_classifier(vector: list[float] | Exception) -> None:
    # p(hard) = sigmoid(2*x0); threshold 0.5.
    model = Classifier(np.array([2.0, 0.0]), 0.0, 0.5)
    router = ClassifierRouter(model, FakeEmbedder(vector))
    app.dependency_overrides[get_classifier_router] = lambda: router


def test_classifier_router_picks_the_chain_and_labels_it(client: TestClient) -> None:
    use_providers(lambda name: FakeProvider(GROQ_RESPONSE))
    use_classifier([1.0, 0.0])  # sigmoid(2) = 0.88
    body = {"model": "saferoute-auto", "messages": [{"role": "user", "content": "Hi"}]}

    response = client.post("/v1/chat/completions", json=body)

    assert response.headers["x-saferoute-model"] == "anthropic/strong"
    assert response.headers["x-saferoute-route"] == "strong:classifier:0.88"


def test_classifier_router_falls_back_to_rules_when_embedding_fails(
    client: TestClient,
) -> None:
    use_providers(lambda name: FakeProvider(GROQ_RESPONSE))
    use_classifier(RuntimeError("model not downloaded"))
    body = {"model": "saferoute-auto", "messages": [{"role": "user", "content": "Hi"}]}

    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 200
    assert response.headers["x-saferoute-route"] == "cheap:simple"


def test_classifier_router_leaves_aliases_alone(client: TestClient) -> None:
    use_providers(lambda name: FakeProvider(GROQ_RESPONSE))
    use_classifier([1.0, 0.0])
    body = {"model": "saferoute-fast", "messages": [{"role": "user", "content": "Hi"}]}

    response = client.post("/v1/chat/completions", json=body)

    assert response.headers["x-saferoute-route"] == "cheap:alias"


def test_direct_model_and_provider_error_have_route_headers(client: TestClient) -> None:
    use_providers(lambda name: FakeProvider(ProviderError(429, b'{"error": {}}')))

    response = client.post(
        "/v1/chat/completions", json={"model": "groq/llama", "messages": []}
    )

    assert response.status_code == 429
    assert response.headers["x-saferoute-model"] == "groq/llama"
    assert response.headers["x-saferoute-route"] == "direct"


def test_alias_models_come_from_config(client: TestClient) -> None:
    asked = use_providers(lambda name: FakeProvider(GROQ_RESPONSE))

    fast = client.post(
        "/v1/chat/completions", json={"model": "saferoute-fast", "messages": []}
    )
    smart = client.post(
        "/v1/chat/completions", json={"model": "saferoute-smart", "messages": []}
    )

    assert fast.headers["x-saferoute-route"] == "cheap:alias"
    assert smart.headers["x-saferoute-model"] == "anthropic/strong"
    assert asked == ["groq", "anthropic"]


def test_unknown_alias_is_a_clear_400(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions", json={"model": "saferoute-turbo", "messages": []}
    )

    assert response.status_code == 400
    assert "saferoute-auto" in response.json()["detail"]
