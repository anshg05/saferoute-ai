import asyncio
import json
from typing import Any

import httpx2  # the Anthropic SDK uses httpx2 (installed with it), not httpx
import pytest
from anthropic import AsyncAnthropic

from saferoute.providers.anthropic import DEFAULT_MAX_TOKENS, AnthropicProvider
from saferoute.providers.base import ProviderError

ANTHROPIC_RESPONSE: dict[str, Any] = {
    "id": "msg_123",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [
        {"type": "text", "text": "Hello"},
        {"type": "text", "text": " there!"},
    ],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 10, "output_tokens": 3},
}


def call(
    messages: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
    status: int = 200,
    reply: dict[str, Any] = ANTHROPIC_RESPONSE,
    network_error: Exception | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the adapter against a fake Anthropic API; return (sent JSON, result)."""
    sent: dict[str, Any] = {}

    def anthropic_api(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/messages"
        if network_error:
            raise network_error
        sent.update(json.loads(request.content))
        return httpx2.Response(status, json=reply)

    sdk = AsyncAnthropic(
        api_key="test",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(anthropic_api)),
    )
    result = asyncio.run(
        AnthropicProvider(sdk).chat("claude-haiku-5-5", messages, extra or {})
    )
    return sent, result


def test_system_messages_become_top_level_system() -> None:
    sent, _ = call(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "developer", "content": [{"type": "text", "text": "No emoji."}]},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Bye"},
        ]
    )

    assert sent["system"] == "Be brief.\n\nNo emoji."
    assert sent["messages"] == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Bye"},
    ]
    assert sent["model"] == "claude-haiku-5-5"


def test_no_system_message_sends_no_system() -> None:
    sent, _ = call([{"role": "user", "content": "Hi"}])

    assert "system" not in sent


@pytest.mark.parametrize(
    ("extra", "max_tokens"),
    [
        ({}, DEFAULT_MAX_TOKENS),  # Anthropic requires it; OpenAI does not
        ({"max_tokens": 50}, 50),
        ({"max_completion_tokens": 70, "max_tokens": 50}, 70),  # newer name wins
    ],
)
def test_max_tokens(extra: dict[str, Any], max_tokens: int) -> None:
    sent, _ = call([{"role": "user", "content": "Hi"}], extra)

    assert sent["max_tokens"] == max_tokens
    assert "max_completion_tokens" not in sent


def test_stop_becomes_stop_sequences_and_other_fields_pass_through() -> None:
    sent, _ = call(
        [{"role": "user", "content": "Hi"}],
        {"stop": "END", "temperature": 0.3, "top_k": 5},
    )

    assert sent["stop_sequences"] == ["END"]
    assert "stop" not in sent
    assert sent["temperature"] == 0.3
    assert sent["top_k"] == 5


def test_response_is_translated_to_openai_format() -> None:
    _, result = call([{"role": "user", "content": "Hi"}])

    assert isinstance(result.pop("created"), int)
    assert result == {
        "id": "msg_123",
        "object": "chat.completion",
        "model": "claude-haiku-5-5",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello there!"},
                "finish_reason": "stop",
                "logprobs": None,
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
    }


@pytest.mark.parametrize(
    ("stop_reason", "finish_reason"),
    [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("tool_use", "tool_calls"),
        ("refusal", "content_filter"),
    ],
)
def test_finish_reason(stop_reason: str, finish_reason: str) -> None:
    _, result = call(
        [{"role": "user", "content": "Hi"}],
        reply={**ANTHROPIC_RESPONSE, "stop_reason": stop_reason},
    )

    assert result["choices"][0]["finish_reason"] == finish_reason


def test_anthropic_error_is_passed_through() -> None:
    error_body = {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "bad model"},
    }

    with pytest.raises(ProviderError) as caught:
        call([{"role": "user", "content": "Hi"}], status=400, reply=error_body)

    assert caught.value.status_code == 400
    assert json.loads(caught.value.body) == error_body


@pytest.mark.parametrize(
    ("network_error", "status", "message"),
    [
        (httpx2.ReadTimeout("slow"), 504, "Provider 'anthropic': timed out"),
        (
            httpx2.ConnectError("refused"),
            502,
            "Provider 'anthropic': could not connect",
        ),
    ],
)
def test_timeout_and_connection_errors(
    network_error: Exception, status: int, message: str
) -> None:
    with pytest.raises(ProviderError) as caught:
        call([{"role": "user", "content": "Hi"}], network_error=network_error)

    assert caught.value.status_code == status
    assert json.loads(caught.value.body) == {
        "error": {"message": message, "type": "provider_error"}
    }


# --- streaming ---------------------------------------------------------------


def anthropic_sse(*events: dict[str, Any]) -> bytes:
    return "".join(
        f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events
    ).encode()


STREAM_EVENTS: list[dict[str, Any]] = [
    {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 12, "output_tokens": 1},
        },
    },
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    },
    {"type": "ping"},
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "Hel"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "lo"},
    },
    {"type": "content_block_stop", "index": 0},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 5},
    },
    {"type": "message_stop"},
]


def stream(
    events: list[dict[str, Any]], extra: dict[str, Any] | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Stream from a fake Anthropic API; return (sent JSON, collected chunks)."""
    sent: dict[str, Any] = {}

    def anthropic_api(request: httpx2.Request) -> httpx2.Response:
        sent.update(json.loads(request.content))
        return httpx2.Response(
            200,
            content=anthropic_sse(*events),
            headers={"content-type": "text/event-stream"},
        )

    sdk = AsyncAnthropic(
        api_key="test",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(anthropic_api)),
    )

    async def collect() -> list[dict[str, Any]]:
        provider = AnthropicProvider(sdk)
        return [
            c
            async for c in provider.stream(
                "claude-haiku-5-5", [{"role": "user", "content": "Hi"}], extra or {}
            )
        ]

    return sent, asyncio.run(collect())


def test_stream_events_become_openai_chunks() -> None:
    sent, chunks = stream(STREAM_EVENTS, {"stream": True})

    assert sent["stream"] is True
    assert {c["id"] for c in chunks} == {"msg_1"}
    assert {c["object"] for c in chunks} == {"chat.completion.chunk"}
    assert {c["model"] for c in chunks} == {"claude-haiku-5-5"}
    assert [c["choices"][0]["delta"] for c in chunks] == [
        {"role": "assistant", "content": ""},
        {"content": "Hel"},
        {"content": "lo"},
        {},
    ]
    assert [c["choices"][0]["finish_reason"] for c in chunks] == [
        None,
        None,
        None,
        "stop",
    ]
    assert all("usage" not in c for c in chunks)  # only sent when asked for


def test_stream_include_usage_adds_final_usage_chunk() -> None:
    sent, chunks = stream(
        STREAM_EVENTS, {"stream": True, "stream_options": {"include_usage": True}}
    )

    assert "stream_options" not in sent  # OpenAI-only; Anthropic would reject it
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"] == {
        "prompt_tokens": 12,
        "completion_tokens": 5,
        "total_tokens": 17,
    }


def test_stream_max_tokens_finish_reason() -> None:
    events = [
        *STREAM_EVENTS[:6],
        {
            **STREAM_EVENTS[6],
            "delta": {"stop_reason": "max_tokens", "stop_sequence": None},
        },
    ]
    _, chunks = stream(events)

    assert chunks[-1]["choices"][0]["finish_reason"] == "length"


def test_error_event_mid_stream_raises_provider_error_with_body() -> None:
    error = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}

    with pytest.raises(ProviderError) as caught:
        stream([*STREAM_EVENTS[:4], error])

    assert json.loads(caught.value.body) == error


def test_stream_4xx_before_start_raises_provider_error() -> None:
    error_body = {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "bad"},
    }

    def anthropic_api(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(400, json=error_body)

    sdk = AsyncAnthropic(
        api_key="test",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(anthropic_api)),
    )

    async def first() -> dict[str, Any]:
        return await anext(AnthropicProvider(sdk).stream("m", [], {}))

    with pytest.raises(ProviderError) as caught:
        asyncio.run(first())

    assert caught.value.status_code == 400
    assert json.loads(caught.value.body) == error_body


@pytest.mark.parametrize(
    ("network_error", "status"),
    [(httpx2.ReadTimeout("slow"), 504), (httpx2.ConnectError("refused"), 502)],
)
def test_stream_timeout_and_connection_errors(
    network_error: Exception, status: int
) -> None:
    def anthropic_api(request: httpx2.Request) -> httpx2.Response:
        raise network_error

    sdk = AsyncAnthropic(
        api_key="test",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(anthropic_api)),
    )

    async def first() -> dict[str, Any]:
        return await anext(AnthropicProvider(sdk).stream("m", [], {}))

    with pytest.raises(ProviderError) as caught:
        asyncio.run(first())

    assert caught.value.status_code == status
