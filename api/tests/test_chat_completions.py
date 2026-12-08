import json
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from saferoute.main import app, get_provider_lookup
from saferoute.providers.base import Provider, ProviderError
from saferoute.providers.openai_compat import OpenAICompatProvider
from saferoute.providers.registry import ProviderNotAvailable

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

    def __init__(self, result: dict[str, Any] | Exception) -> None:
        self.sent: tuple[str, list[dict[str, Any]], dict[str, Any]] | None = None
        self.result = result

    async def chat(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> dict[str, Any]:
        self.sent = (model, messages, extra)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@pytest.fixture
def client() -> Iterator[TestClient]:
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


def test_streaming_is_rejected_for_now(client: TestClient) -> None:
    use_providers(lambda name: FakeProvider(GROQ_RESPONSE))
    body = {"model": "m", "messages": [], "stream": True}

    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 400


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
