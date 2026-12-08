from typing import Any

from openai import APIStatusError, AsyncOpenAI

from saferoute.providers.base import Provider, ProviderError

# OpenAI-compatible endpoints, from each provider's docs (checked 2026-12-08).
BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "openrouter": "https://openrouter.ai/api/v1",
}


class OpenAICompatProvider(Provider):
    """Any provider that speaks the OpenAI API; only the client's base URL and key differ."""

    def __init__(self, client: AsyncOpenAI) -> None:
        self.client = client

    async def chat(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            # Other fields go in extra_body: the SDK rejects unknown kwargs, but extra_body
            # is merged into the JSON as-is, so the provider sees them and decides.
            completion = await self.client.chat.completions.create(
                model=model, messages=messages, extra_body=extra
            )
        except APIStatusError as error:
            raise ProviderError(error.status_code, error.response.content) from error
        # exclude_unset keeps exactly the fields the provider sent (e.g. x_groq).
        return completion.model_dump(exclude_unset=True)
