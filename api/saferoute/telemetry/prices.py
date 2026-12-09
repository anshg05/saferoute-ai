"""List prices per model and the cost of one request.

Prices are the providers' paid list prices (standard tier, USD per 1M tokens), taken
from their official pages. A free-tier key may really pay $0: these costs say what
the traffic is worth at list price, not what the bill was.
"""

from dataclasses import dataclass
from typing import Any

from saferoute.providers.registry import split_model

PER_MILLION = 1_000_000


@dataclass(frozen=True)
class Price:
    input: float  # USD per 1M prompt tokens
    output: float  # USD per 1M completion tokens (reasoning included)
    source: str
    checked: str  # date the source page was read
    # Some models cost more for long prompts: above this many prompt tokens, use these.
    long_prompt_over: int | None = None
    long_input: float | None = None
    long_output: float | None = None


GROQ_20B = "https://console.groq.com/docs/model/openai/gpt-oss-20b"
GROQ_120B = "https://console.groq.com/docs/model/openai/gpt-oss-120b"
GEMINI = "https://ai.google.dev/gemini-api/docs/pricing"  # Standard, paid tier
ANTHROPIC = "https://platform.claude.com/docs/en/about-claude/pricing"

# Every model in the default chains. Not listed (or None) = unknown: cost is NULL, never 0.
PRICES: dict[str, Price | None] = {
    "groq/openai/gpt-oss-20b": Price(0.17, 0.36, GROQ_20B, "2026-12-09"),
    "groq/openai/gpt-oss-120b": Price(0.33, 0.71, GROQ_120B, "2026-12-09"),
    # The page says the output price includes thinking tokens.
    "gemini/gemini-3.5-flash-lite": Price(0.30, 2.50, GEMINI, "2026-12-09"),
    "anthropic/claude-haiku-5-5": Price(
        0.10,
        0.50,
        ANTHROPIC,
        "2026-12-09",
        long_prompt_over=100_000,
        long_input=0.50,
        long_output=2.50,
    ),
    "anthropic/claude-sonnet-5-5": Price(2.00, 10.00, ANTHROPIC, "2026-12-09"),
}


@dataclass(frozen=True)
class Tokens:
    prompt: int
    completion: int  # everything billed as output, reasoning included
    reasoning: int | None


def tokens_from(usage: dict[str, Any] | None) -> Tokens | None:
    """Read an OpenAI-format `usage` object; None if the provider sent none."""
    if not usage:
        return None
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    if not isinstance(prompt, int) or not isinstance(completion, int):
        return None
    details = usage.get("completion_tokens_details") or {}
    reasoning = details.get("reasoning_tokens")
    # OpenAI and Groq count reasoning inside completion_tokens (total = prompt +
    # completion). If a provider leaves it out but counts it in total_tokens, the
    # gap is unbilled-so-far output: add it, so we never undercount or count twice.
    total = usage.get("total_tokens")
    hidden = total - prompt - completion if isinstance(total, int) else 0
    if hidden > 0:
        completion += hidden
        reasoning = reasoning if isinstance(reasoning, int) else hidden
    return Tokens(prompt, completion, reasoning if isinstance(reasoning, int) else None)


def price_for(model: str) -> Price | None:
    provider, name = split_model(model)  # "openai/gpt-oss-20b" alone means groq
    return PRICES.get(f"{provider}/{name}")


def cost_usd(model: str, tokens: Tokens | None) -> float | None:
    """USD cost of one call, or None when the price or the usage is unknown."""
    price = price_for(model)
    if price is None or tokens is None:
        return None
    input_price, output_price = price.input, price.output
    if price.long_prompt_over is not None and tokens.prompt > price.long_prompt_over:
        input_price = price.long_input if price.long_input is not None else input_price
        output_price = (
            price.long_output if price.long_output is not None else output_price
        )
    return (
        tokens.prompt * input_price + tokens.completion * output_price
    ) / PER_MILLION
