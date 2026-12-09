import json
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from typing import Any

from anthropic import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncAnthropic,
)

from saferoute.providers.base import Provider, ProviderError, retry_after, unreachable

# Anthropic requires max_tokens; OpenAI does not, so we need a default.
DEFAULT_MAX_TOKENS = 4096

# Anthropic stop_reason -> OpenAI finish_reason; anything else (end_turn, ...) is "stop".
FINISH_REASONS = {
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}


def _text(content: str | list[dict[str, Any]]) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(part["text"] for part in content if part.get("type") == "text")


def to_anthropic(
    model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
) -> dict[str, Any]:
    """OpenAI request -> keyword arguments for anthropic messages.create."""
    extra = dict(extra)
    # OpenAI puts system prompts in the message list; Anthropic takes one top-level string.
    system = "\n\n".join(
        _text(m["content"]) for m in messages if m["role"] in ("system", "developer")
    )
    # shortcut: text and image parts pass through as-is, so Anthropic rejects OpenAI-only
    # shapes (tool messages, image_url); translate them when we add tool calling.
    chat = [m for m in messages if m["role"] not in ("system", "developer")]
    # max_completion_tokens is OpenAI's newer name for max_tokens; it wins if both are sent.
    max_completion_tokens = extra.pop("max_completion_tokens", None)
    max_tokens = extra.pop("max_tokens", None)
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": chat,
        "max_tokens": max_completion_tokens or max_tokens or DEFAULT_MAX_TOKENS,
    }
    if system:
        kwargs["system"] = system
    stop = extra.pop("stop", None)
    if stop:
        kwargs["stop_sequences"] = [stop] if isinstance(stop, str) else stop
    # Everything else (temperature, top_p, top_k, ...) reaches Anthropic unchanged,
    # so it accepts what it supports and returns its own 400 for the rest.
    kwargs["extra_body"] = extra
    return kwargs


def to_openai(message: dict[str, Any]) -> dict[str, Any]:
    """Anthropic Message (as a dict) -> OpenAI chat.completion response."""
    usage = message["usage"]
    return {
        "id": message["id"],
        "object": "chat.completion",
        "created": int(time.time()),  # Anthropic does not send a timestamp
        "model": message["model"],
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "".join(
                        b["text"] for b in message["content"] if b["type"] == "text"
                    ),
                },
                "finish_reason": FINISH_REASONS.get(message["stop_reason"], "stop"),
                "logprobs": None,
            }
        ],
        "usage": _usage(usage["input_tokens"], usage["output_tokens"]),
    }


def _usage(input_tokens: int, output_tokens: int) -> dict[str, int]:
    return {
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def _chunk(
    base: dict[str, Any], delta: dict[str, Any], finish_reason: str | None = None
) -> dict[str, Any]:
    choice = {
        "index": 0,
        "delta": delta,
        "finish_reason": finish_reason,
        "logprobs": None,
    }
    return {**base, "choices": [choice]}


@contextmanager
def _provider_errors() -> Iterator[None]:
    """Turn the SDK's errors into ProviderError (passed through, 504 or 502)."""
    try:
        yield
    except APIStatusError as error:
        # Anthropic's error body is {"type": "error", "error": {"type", "message"}}:
        # OpenAI SDKs read error.message from it, so it passes through unchanged.
        # A mid-stream error event comes on the 200 event-stream response, whose raw
        # bytes are the whole stream: use the error the SDK already parsed instead.
        mid_stream = error.response.headers.get("content-type", "").startswith(
            "text/event-stream"
        )
        body = json.dumps(error.body).encode() if mid_stream else error.response.content
        raise ProviderError(
            error.status_code, body, retry_after(error.response.headers)
        ) from error
    # APITimeoutError is a subclass of APIConnectionError: catch it first.
    except APITimeoutError as error:
        raise unreachable("anthropic", 504, "timed out") from error
    except APIConnectionError as error:
        raise unreachable("anthropic", 502, "could not connect") from error


class AnthropicProvider(Provider):
    def __init__(self, client: AsyncAnthropic) -> None:
        self.client = client

    async def chat(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> dict[str, Any]:
        with _provider_errors():
            message = await self.client.messages.create(
                **to_anthropic(model, messages, extra)
            )
        return to_openai(message.model_dump())

    async def stream(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> AsyncIterator[dict[str, Any]]:
        """Translate Anthropic stream events into OpenAI chunks."""
        extra = dict(extra)
        # OpenAI-only option: we build the usage chunk ourselves, Anthropic must not see it.
        options = extra.pop("stream_options", None) or {}
        base: dict[str, Any] = {}
        input_tokens = output_tokens = 0
        with _provider_errors():
            events = await self.client.messages.create(
                **to_anthropic(model, messages, extra), stream=True
            )
            async with events:  # closes the provider connection if our client leaves
                async for event in events:
                    if event.type == "message_start":
                        base = {
                            "id": event.message.id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": event.message.model,
                        }
                        input_tokens = event.message.usage.input_tokens
                        yield _chunk(base, {"role": "assistant", "content": ""})
                    elif (
                        event.type == "content_block_delta"
                        and event.delta.type == "text_delta"
                    ):
                        yield _chunk(base, {"content": event.delta.text})
                    elif event.type == "message_delta":
                        output_tokens = event.usage.output_tokens  # running total
                        reason = FINISH_REASONS.get(
                            event.delta.stop_reason or "", "stop"
                        )
                        yield _chunk(base, {}, reason)
                    # Other events (ping, block start/stop, thinking) have no OpenAI chunk.
        if options.get("include_usage"):
            yield {**base, "choices": [], "usage": _usage(input_tokens, output_tokens)}
