import pytest

from saferoute.routing.router import Route, UnknownAlias, route

CHEAP = ("groq/cheap-model", "gemini/cheap-backup")
STRONG = ("anthropic/strong-model",)


def resolve(model: str, text: str = "Hi") -> Route:
    return route(model, [{"role": "user", "content": text}], CHEAP, STRONG)


def test_fast_alias_is_the_cheap_chain() -> None:
    chosen = resolve("saferoute-fast", "Prove it step by step")
    assert chosen == Route(CHEAP, "cheap:alias")
    assert chosen.model == "groq/cheap-model"


def test_smart_alias_is_the_strong_chain() -> None:
    assert resolve("saferoute-smart") == Route(STRONG, "strong:alias")


def test_auto_alias_uses_the_rules() -> None:
    assert resolve("saferoute-auto", "Hi") == Route(CHEAP, "cheap:simple")
    assert resolve("saferoute-auto", "```x```") == Route(STRONG, "strong:code_detected")


def test_normal_models_pass_through_as_a_chain_of_one() -> None:
    assert resolve("gemini/gemini-3.5-flash-lite") == Route(
        ("gemini/gemini-3.5-flash-lite",), "direct"
    )
    assert resolve("llama-3.1-8b-instant") == Route(("llama-3.1-8b-instant",), "direct")


def test_unknown_alias_is_rejected() -> None:
    with pytest.raises(UnknownAlias, match="saferoute-fast, saferoute-smart"):
        resolve("saferoute-turbo")
