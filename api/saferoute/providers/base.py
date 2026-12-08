import json
from abc import ABC, abstractmethod
from typing import Any


class ProviderError(Exception):
    """A provider answered with an HTTP error; the gateway returns it unchanged."""

    def __init__(self, status_code: int, body: bytes) -> None:
        super().__init__(f"provider returned {status_code}")
        self.status_code = status_code
        self.body = body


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
