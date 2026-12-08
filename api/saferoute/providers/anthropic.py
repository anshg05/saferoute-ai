import time
from typing import Any

from anthropic import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncAnthropic,
)

from saferoute.providers.base import Provider, ProviderError, unreachable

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
        "usage": {
            "prompt_tokens": usage["input_tokens"],
            "completion_tokens": usage["output_tokens"],
            "total_tokens": usage["input_tokens"] + usage["output_tokens"],
        },
    }


class AnthropicProvider(Provider):
    def __init__(self, client: AsyncAnthropic) -> None:
        self.client = client

    async def chat(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            message = await self.client.messages.create(
                **to_anthropic(model, messages, extra)
            )
        except APIStatusError as error:
            # Anthropic's error body is {"type": "error", "error": {"type", "message"}}:
            # OpenAI SDKs read error.message from it, so it passes through unchanged.
            raise ProviderError(error.status_code, error.response.content) from error
        except (
            APITimeoutError
        ) as error:  # subclass of APIConnectionError: catch it first
            raise unreachable("anthropic", 504, "timed out") from error
        except APIConnectionError as error:
            raise unreachable("anthropic", 502, "could not connect") from error
        return to_openai(message.model_dump())
