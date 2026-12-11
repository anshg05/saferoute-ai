"""Rule-based routing: decide whether a request needs the cheap or the strong model.

Pure function, no I/O: same messages in, same decision out.
"""

import re
from dataclasses import dataclass
from typing import Any, Literal

# --- Thresholds: tune here. ----------------------------------------------------
CHARS_PER_TOKEN = 4  # rough average for English text; good enough for a threshold
LONG_PROMPT_TOKENS = 2000  # estimated tokens across all messages
LONG_CONVERSATION_MESSAGES = 12  # user + assistant turns, system messages excluded

REASONING_KEYWORDS = (
    "step by step",
    "step-by-step",
    "prove",
    "proof",
    "analyze",
    "analyse",
    "compare",
    "contrast",
    "trade-off",
    "tradeoff",
    "pros and cons",
    "evaluate",
    "explain why",
    "reason about",
    "derive",
)

CODE_PATTERNS = (
    r"```",  # markdown code fence
    r"\bdef \w+\s*\(",  # Python function
    r"\bclass \w+\s*[:(\{]",  # class definition
    r"\bfunction\s+\w*\s*\(",  # JavaScript function
    r"=>\s*[{(]",  # arrow function
    r"^\s*import\s+[\w.]+",  # import line
    r"^\s*from\s+[\w.]+\s+import\b",  # from x import y (not "from Paris to London")
    r"#include\s*<",  # C/C++
    r"\bpublic\s+(static\s+)?\w+\s+\w+\s*\(",  # Java/C#
    r"\b(SELECT|INSERT|UPDATE|DELETE)\b.+\b(FROM|INTO|SET|WHERE)\b",  # SQL
    r"\w+\([^()]*\)\s*\{",  # call/definition followed by a block
    r"Traceback \(most recent call last\)",  # Python error
)

MATH_PATTERNS = (
    r"\\(frac|int|sum|sqrt|lim|partial)\b",  # LaTeX
    r"\$[^$\n]+\$",  # inline LaTeX $...$
    r"\b\d*[a-z]\s*[-+*/^]\s*\d+\s*=",  # equation with a variable: 3x + 2 = 11
    r"\d\s*[+*/^]\s*\d+\s*[-+*/^]\s*\d",  # arithmetic chain: 12 * 7 - 3 (dates have no +*/^)
    r"\b[a-z]\s*\^\s*\d",  # power: x^2
    (
        r"\b(integral|derivative|differentiate|integrate|equation|matrix|eigen\w*"
        r"|probability|theorem|polynomial|logarithm)\b"
    ),
    r"\bsolve for\b",
)
# --------------------------------------------------------------------------------

_CODE = re.compile("|".join(CODE_PATTERNS), re.MULTILINE)
_MATH = re.compile("|".join(MATH_PATTERNS), re.IGNORECASE)
_REASONING = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in REASONING_KEYWORDS) + r")\b", re.IGNORECASE
)

Tier = Literal["cheap", "strong"]


@dataclass(frozen=True)
class RouteDecision:
    tier: Tier
    reason: str


def _text(content: Any) -> str:
    """Message content is a string or a list of parts; keep only the text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            p.get("text", "")
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    return ""


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN


def user_text(messages: list[dict[str, Any]]) -> str:
    """Everything the user wrote. System prompts often mention code or analysis
    without the request itself being hard, so routing looks only at this."""
    return "\n".join(
        _text(m.get("content")) for m in messages if m.get("role") == "user"
    )


def decide(messages: list[dict[str, Any]]) -> RouteDecision:
    """First matching rule wins; nothing matched -> cheap."""
    all_text = "\n".join(_text(m.get("content")) for m in messages)
    asked = user_text(messages)
    turns = sum(1 for m in messages if m.get("role") in ("user", "assistant"))

    if estimate_tokens(all_text) >= LONG_PROMPT_TOKENS:
        return RouteDecision("strong", "long_prompt")
    if _CODE.search(asked):
        return RouteDecision("strong", "code_detected")
    if _MATH.search(asked):
        return RouteDecision("strong", "math_detected")
    if _REASONING.search(asked):
        return RouteDecision("strong", "reasoning_keywords")
    if turns >= LONG_CONVERSATION_MESSAGES:
        return RouteDecision("strong", "long_conversation")
    return RouteDecision("cheap", "simple")
