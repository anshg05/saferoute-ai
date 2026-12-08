from functools import lru_cache

from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from saferoute.config import get_settings
from saferoute.providers.anthropic import AnthropicProvider
from saferoute.providers.base import Provider
from saferoute.providers.openai_compat import BASE_URLS, OpenAICompatProvider

DEFAULT_PROVIDER = "groq"
PROVIDER_NAMES = (*BASE_URLS, "ollama", "anthropic")


class ProviderNotAvailable(Exception):
    """The requested provider is unknown or has no API key; the message says which."""


def split_model(model: str) -> tuple[str, str]:
    """'groq/openai/gpt-oss-20b' -> ('groq', 'openai/gpt-oss-20b'); no '/' -> groq."""
    provider, slash, name = model.partition("/")
    return (provider, name) if slash else (DEFAULT_PROVIDER, model)


def _require_key(key: str | None, provider: str) -> str:
    if not key:
        raise ProviderNotAvailable(
            f"Provider '{provider}' is not configured: set {provider.upper()}_API_KEY."
        )
    return key


@lru_cache  # one client (and connection pool) per provider
def get_provider(name: str) -> Provider:
    settings = get_settings()
    # No SDK retries: retrying (or falling back to another provider) is the gateway's job.
    limits = {"timeout": settings.provider_timeout_seconds, "max_retries": 0}
    if name in BASE_URLS:
        key = _require_key(getattr(settings, f"{name}_api_key"), name)
        return OpenAICompatProvider(
            name, AsyncOpenAI(base_url=BASE_URLS[name], api_key=key, **limits)
        )
    if name == "ollama":
        # Local Ollama needs no key, but the SDK refuses an empty one.
        return OpenAICompatProvider(
            name,
            AsyncOpenAI(base_url=settings.ollama_base_url, api_key="ollama", **limits),
        )
    if name == "anthropic":
        key = _require_key(settings.anthropic_api_key, name)
        return AnthropicProvider(AsyncAnthropic(api_key=key, **limits))
    raise ProviderNotAvailable(
        f"Unknown provider '{name}'. Use one of {', '.join(PROVIDER_NAMES)} as the "
        "model prefix, e.g. 'groq/openai/gpt-oss-20b'."
    )
