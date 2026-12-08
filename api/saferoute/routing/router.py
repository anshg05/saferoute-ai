"""Turn the request's `model` into a real provider model, plus a route label for headers."""

from dataclasses import dataclass
from typing import Any

from saferoute.routing.rules import decide

ALIAS_PREFIX = "saferoute-"
ALIASES = ("saferoute-fast", "saferoute-smart", "saferoute-auto")


class UnknownAlias(ValueError):
    pass


@dataclass(frozen=True)
class Route:
    model: str  # e.g. "groq/openai/gpt-oss-20b"
    label: str  # e.g. "strong:code_detected", "cheap:alias", "direct"


def route(
    model: str, messages: list[dict[str, Any]], cheap_model: str, strong_model: str
) -> Route:
    if model == "saferoute-fast":
        return Route(cheap_model, "cheap:alias")
    if model == "saferoute-smart":
        return Route(strong_model, "strong:alias")
    if model == "saferoute-auto":
        decision = decide(messages)
        chosen = cheap_model if decision.tier == "cheap" else strong_model
        return Route(chosen, f"{decision.tier}:{decision.reason}")
    if model.startswith(ALIAS_PREFIX):
        raise UnknownAlias(
            f"Unknown model alias '{model}'. Use one of {', '.join(ALIASES)}."
        )
    return Route(model, "direct")
