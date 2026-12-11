"""Turn the request's `model` into real provider models, plus a route label for headers."""

from dataclasses import dataclass
from typing import Any

from saferoute.routing.rules import RouteDecision, decide

ALIAS_PREFIX = "saferoute-"
ALIASES = ("saferoute-fast", "saferoute-smart", "saferoute-auto")


class UnknownAlias(ValueError):
    pass


@dataclass(frozen=True)
class Route:
    # The fallback chain, tried in order. A direct model is a chain of one (no fallback).
    models: tuple[str, ...]  # e.g. ("groq/openai/gpt-oss-20b", "gemini/...")
    label: str  # e.g. "strong:code_detected", "cheap:alias", "direct"

    @property
    def model(self) -> str:
        """The first choice: what answers when nothing fails."""
        return self.models[0]


def route(
    model: str,
    messages: list[dict[str, Any]],
    cheap_models: tuple[str, ...],
    strong_models: tuple[str, ...],
    decision: RouteDecision | None = None,  # saferoute-auto only; None -> rules
) -> Route:
    if model == "saferoute-fast":
        return Route(cheap_models, "cheap:alias")
    if model == "saferoute-smart":
        return Route(strong_models, "strong:alias")
    if model == "saferoute-auto":
        decision = decision or decide(messages)
        chosen = cheap_models if decision.tier == "cheap" else strong_models
        return Route(chosen, f"{decision.tier}:{decision.reason}")
    if model.startswith(ALIAS_PREFIX):
        raise UnknownAlias(
            f"Unknown model alias '{model}'. Use one of {', '.join(ALIASES)}."
        )
    return Route((model,), "direct")
