import json
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletion

from saferoute.main import app, get_groq_client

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


class FakeGroqClient:
    """Stands in for AsyncOpenAI: records what we send, returns a canned reply."""

    def __init__(self, result: ChatCompletion | Exception) -> None:
        self.sent: dict[str, Any] | None = None
        self.result = result
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs: Any) -> ChatCompletion:
        self.sent = kwargs
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@pytest.fixture
def client() -> Iterator[TestClient]:
    yield TestClient(app)
    app.dependency_overrides.clear()


def use_fake(result: ChatCompletion | Exception) -> FakeGroqClient:
    fake = FakeGroqClient(result)
    app.dependency_overrides[get_groq_client] = lambda: fake
    return fake


def test_forwards_request_and_returns_groq_response_unchanged(
    client: TestClient,
) -> None:
    fake = use_fake(ChatCompletion.model_validate(GROQ_RESPONSE))
    body = {
        "model": "openai/gpt-oss-20b",
        "messages": [{"role": "user", "content": "Hi"}],
        "temperature": 0.2,
    }

    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 200
    assert response.json() == GROQ_RESPONSE
    assert fake.sent == {
        "model": body["model"],
        "messages": body["messages"],
        "extra_body": {"temperature": 0.2},
    }


def test_unknown_field_reaches_groq_and_its_4xx_is_returned(
    client: TestClient,
) -> None:
    # Real SDK client with a fake network layer: catches SDK-level errors
    # (like rejected kwargs) that the FakeGroqClient above would hide.
    sent: dict[str, Any] = {}
    error_body = {
        "error": {"message": "unknown field", "type": "invalid_request_error"}
    }

    def groq(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return httpx.Response(400, json=error_body)

    real_sdk = openai.AsyncOpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key="test",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(groq)),
    )
    app.dependency_overrides[get_groq_client] = lambda: real_sdk
    body = {
        "model": "openai/gpt-oss-20b",
        "messages": [{"role": "user", "content": "Hi"}],
        "additionalProp1": {},
    }

    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 400
    assert response.json() == error_body
    assert sent == body


def test_streaming_is_rejected_for_now(client: TestClient) -> None:
    use_fake(ChatCompletion.model_validate(GROQ_RESPONSE))
    body = {"model": "m", "messages": [], "stream": True}

    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 400


def test_provider_error_is_passed_through(client: TestClient) -> None:
    error_body = {
        "error": {"message": "Invalid API Key", "type": "invalid_request_error"}
    }
    groq_response = httpx.Response(
        401,
        json=error_body,
        request=httpx.Request(
            "POST", "https://api.groq.com/openai/v1/chat/completions"
        ),
    )
    use_fake(
        openai.AuthenticationError(
            "Invalid API Key", response=groq_response, body=error_body
        )
    )

    response = client.post("/v1/chat/completions", json={"model": "m", "messages": []})

    assert response.status_code == 401
    assert response.json() == error_body
