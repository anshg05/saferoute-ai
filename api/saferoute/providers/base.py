import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping
from typing import Any


class ProviderError(Exception):
    """A provider answered with an HTTP error; the gateway returns it unchanged."""

    def __init__(
        self, status_code: int, body: bytes, retry_after: float | None = None
    ) -> None:
        super().__init__(f"provider returned {status_code}")
        self.status_code = status_code
        self.body = body
        # Seconds the provider asked us to wait (Retry-After header), if it said.
        self.retry_after = retry_after


def retry_after(headers: Mapping[str, str]) -> float | None:
    """Retry-After in seconds. shortcut: the HTTP-date form is ignored (rare from LLM APIs)."""
    try:
        seconds = float(headers.get("retry-after", ""))
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


def unreachable(provider: str, status_code: int, message: str) -> ProviderError:
    """Our own OpenAI-style error for a provider that timed out or could not be reached."""
    error = {"message": f"Provider '{provider}': {message}", "type": "provider_error"}
    return ProviderError(status_code, json.dumps({"error": error}).encode())


class Provider(ABC):
    """One LLM provider behind the OpenAI chat completions format."""

    @abstractmethod
    async def chat(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> dict[str, Any]:
        """Send an OpenAI-format request; return an OpenAI-format response.

        `extra` holds every other request field (temperature, max_tokens, ...).
        Raises ProviderError when the provider returns an HTTP error.
        """

    @abstractmethod
    def stream(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> AsyncIterator[dict[str, Any]]:
        """Like chat, but yields OpenAI `chat.completion.chunk` dicts as they arrive.

        Raises ProviderError on the first iteration if the provider fails before
        streaming starts, so the caller can still answer with a normal HTTP error.
        """
