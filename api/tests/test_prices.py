import pytest

from saferoute.config import Settings
from saferoute.telemetry.prices import PRICES, Tokens, cost_usd, price_for, tokens_from


def test_cost_is_prompt_and_completion_at_their_prices() -> None:
    # gpt-oss-20b on Groq: $0.17 in, $0.36 out per 1M tokens.
    cost = cost_usd("groq/openai/gpt-oss-20b", Tokens(1_000_000, 500_000, None))
    assert cost == pytest.approx(0.17 + 0.18)


def test_reasoning_counted_inside_completion_is_not_counted_twice() -> None:
    # Groq/OpenAI style: completion 358 already includes 347 reasoning tokens.
    usage = {
        "prompt_tokens": 99,
        "completion_tokens": 358,
        "total_tokens": 457,
        "completion_tokens_details": {"reasoning_tokens": 347},
    }
    tokens = tokens_from(usage)
    assert tokens == Tokens(99, 358, 347)
    assert cost_usd("groq/openai/gpt-oss-20b", tokens) == pytest.approx(
        (99 * 0.17 + 358 * 0.36) / 1e6
    )


def test_reasoning_left_out_of_completion_is_added_from_the_total() -> None:
    # A provider that counts thinking only in total_tokens: it is still billed output.
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 115}
    assert tokens_from(usage) == Tokens(10, 105, 100)


def test_unknown_price_gives_no_cost_never_zero() -> None:
    tokens = Tokens(100, 100, None)
    assert cost_usd("openrouter/google/gemma-4-31b-it:free", tokens) is None
    assert cost_usd("groq/some-new-model", tokens) is None


def test_missing_usage_gives_no_cost() -> None:
    assert tokens_from(None) is None
    assert tokens_from({"prompt_tokens": 5}) is None
    assert cost_usd("groq/openai/gpt-oss-20b", None) is None


def test_long_prompt_price_tier() -> None:
    # Haiku 5.5: $0.10/$0.50 up to 100k prompt tokens, $0.50/$2.50 above.
    short = cost_usd("anthropic/claude-haiku-5-5", Tokens(100_000, 1_000, None))
    long = cost_usd("anthropic/claude-haiku-5-5", Tokens(100_001, 1_000, None))
    assert short == pytest.approx((100_000 * 0.10 + 1_000 * 0.50) / 1e6)
    assert long == pytest.approx((100_001 * 0.50 + 1_000 * 2.50) / 1e6)


def test_model_without_provider_prefix_is_priced_as_groq(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Same rule as routing: no "/" means groq.
    price = PRICES["groq/openai/gpt-oss-20b"]
    monkeypatch.setitem(PRICES, "groq/plain-model", price)
    assert price_for("plain-model") is price


def test_every_model_in_the_default_chains_has_a_checked_price() -> None:
    settings = Settings(_env_file=None)
    for model in (*settings.cheap_models, *settings.strong_models):
        price = PRICES.get(model)
        assert price is not None, model
        assert price.source.startswith("https://") and price.checked
