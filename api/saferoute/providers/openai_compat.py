from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

from saferoute.providers.base import Provider, ProviderError, retry_after, unreachable

# OpenAI-compatible endpoints, from each provider's docs (checked 2026-12-08).
BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "openrouter": "https://openrouter.ai/api/v1",
}


class OpenAICompatProvider(Provider):
    """Any provider that speaks the OpenAI API; only the client's base URL and key differ."""

    def __init__(self, name: str, client: AsyncOpenAI) -> None:
        self.name = name
        self.client = client

    @contextmanager
    def _provider_errors(self) -> Iterator[None]:
        """Turn the SDK's errors into ProviderError (passed through, 504 or 502)."""
        try:
            yield
        except APIStatusError as error:
            raise ProviderError(
                error.status_code,
                error.response.content,
                retry_after(error.response.headers),
            ) from error
        # APITimeoutError is a subclass of APIConnectionError: catch it first.
        except APITimeoutError as error:
            raise unreachable(self.name, 504, "timed out") from error
        except APIConnectionError as error:
            raise unreachable(self.name, 502, "could not connect") from error

    async def chat(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> dict[str, Any]:
        with self._provider_errors():
            # Other fields go in extra_body: the SDK rejects unknown kwargs, but extra_body
            # is merged into the JSON as-is, so the provider sees them and decides.
            completion = await self.client.chat.completions.create(
                model=model, messages=messages, extra_body=extra
            )
        # exclude_unset keeps exactly the fields the provider sent (e.g. x_groq).
        return completion.model_dump(exclude_unset=True)

    async def stream(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> AsyncIterator[dict[str, Any]]:
        # The provider already speaks OpenAI chunks (stream_options included): relay them.
        with self._provider_errors():
            chunks = await self.client.chat.completions.create(
                model=model, messages=messages, stream=True, extra_body=extra
            )
            async with chunks:  # closes the provider connection if our client leaves
                async for chunk in chunks:
                    yield chunk.model_dump(exclude_unset=True)
