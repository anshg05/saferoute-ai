from collections.abc import Iterator

import pytest

from saferoute.config import Settings
from saferoute.providers import registry
from saferoute.providers.anthropic import AnthropicProvider
from saferoute.providers.openai_compat import OpenAICompatProvider
from saferoute.providers.registry import (
    ProviderNotAvailable,
    get_provider,
    split_model,
)


@pytest.fixture(autouse=True)
def settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[Settings]:
    # Never read the developer's real .env in tests.
    fake = Settings(
        _env_file=None,
        groq_api_key="groq-test",
        gemini_api_key=None,
        openrouter_api_key="",
        anthropic_api_key="anthropic-test",
        ollama_base_url="http://ollama.test/v1",
        provider_timeout_seconds=7,
    )
    monkeypatch.setattr(registry, "get_settings", lambda: fake)
    get_provider.cache_clear()
    yield fake
    get_provider.cache_clear()


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("groq/openai/gpt-oss-20b", ("groq", "openai/gpt-oss-20b")),
        ("gemini/gemini-flash-latest", ("gemini", "gemini-flash-latest")),
        ("llama-3.1-8b-instant", ("groq", "llama-3.1-8b-instant")),
        ("openai/gpt-oss-20b", ("openai", "gpt-oss-20b")),  # 'openai' is not a provider
    ],
)
def test_split_model(model: str, expected: tuple[str, str]) -> None:
    assert split_model(model) == expected


def test_openai_compatible_provider_uses_its_base_url() -> None:
    provider = get_provider("groq")

    assert isinstance(provider, OpenAICompatProvider)
    assert str(provider.client.base_url) == "https://api.groq.com/openai/v1/"


def test_ollama_needs_no_key_and_uses_configured_url() -> None:
    provider = get_provider("ollama")

    assert isinstance(provider, OpenAICompatProvider)
    assert str(provider.client.base_url) == "http://ollama.test/v1/"


def test_anthropic_provider() -> None:
    assert isinstance(get_provider("anthropic"), AnthropicProvider)


@pytest.mark.parametrize(
    ("name", "variable"),
    [("gemini", "GEMINI_API_KEY"), ("openrouter", "OPENROUTER_API_KEY")],
)
def test_missing_key_names_the_variable(name: str, variable: str) -> None:
    with pytest.raises(ProviderNotAvailable, match=variable):
        get_provider(name)


def test_unknown_provider_lists_valid_ones() -> None:
    with pytest.raises(ProviderNotAvailable, match="Unknown provider 'openai'.*groq"):
        get_provider("openai")


@pytest.mark.parametrize("name", ["groq", "ollama", "anthropic"])
def test_clients_use_configured_timeout_and_no_retries(name: str) -> None:
    client = get_provider(name).client  # type: ignore[attr-defined]

    assert client.timeout == 7
    assert client.max_retries == 0
