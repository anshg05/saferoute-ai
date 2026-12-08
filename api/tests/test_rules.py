from typing import Any

import pytest

from saferoute.routing.rules import (
    CHARS_PER_TOKEN,
    LONG_CONVERSATION_MESSAGES,
    LONG_PROMPT_TOKENS,
    decide,
)


def user(text: str) -> list[dict[str, Any]]:
    return [{"role": "user", "content": text}]


# (prompt, expected tier, expected reason)
PROMPTS = [
    # cheap: everyday questions
    ("Hi!", "cheap", "simple"),
    ("What is the capital of France?", "cheap", "simple"),
    ("Translate 'good morning' into Spanish.", "cheap", "simple"),
    ("Write a short poem about autumn.", "cheap", "simple"),
    (
        "How do I get from Paris to London by train?",
        "cheap",
        "simple",
    ),  # 'from' != import
    ("What happened on 2024-12-08?", "cheap", "simple"),  # a date is not arithmetic
    ("Give me three names for a cat.", "cheap", "simple"),
    # code
    ("Why does this fail?\n```python\nprint(x)\n```", "strong", "code_detected"),
    ("def add(a, b): return a + b  -- is this right?", "strong", "code_detected"),
    ("What does const f = (x) => { return x } do?", "strong", "code_detected"),
    ("import numpy as np\nwhy is it slow", "strong", "code_detected"),
    ("SELECT name FROM users WHERE age > 30 is slow", "strong", "code_detected"),
    ("Traceback (most recent call last):\n  File 'a.py'", "strong", "code_detected"),
    ("public static void main(String[] args) won't compile", "strong", "code_detected"),
    # math
    ("Solve 3x + 2 = 11", "strong", "math_detected"),
    ("What is 12 * 7 - 3?", "strong", "math_detected"),
    ("Find the derivative of x^2 + 3x", "strong", "math_detected"),
    (r"Simplify $\frac{a}{b}$", "strong", "math_detected"),
    ("What is the probability of two heads in a row?", "strong", "math_detected"),
    # reasoning
    ("Explain step by step how vaccines work.", "strong", "reasoning_keywords"),
    ("Prove that there are infinitely many primes.", "strong", "reasoning_keywords"),
    ("Prove that the sky is blue.", "strong", "reasoning_keywords"),
    ("Compare Python and Go for web servers.", "strong", "reasoning_keywords"),
    (
        "Analyze the causes of the 2008 financial crisis.",
        "strong",
        "reasoning_keywords",
    ),
    ("What are the pros and cons of remote work?", "strong", "reasoning_keywords"),
]


@pytest.mark.parametrize(("prompt", "tier", "reason"), PROMPTS)
def test_prompt_table(prompt: str, tier: str, reason: str) -> None:
    decision = decide(user(prompt))

    assert (decision.tier, decision.reason) == (tier, reason)


def test_long_prompt() -> None:
    text = "word " * (LONG_PROMPT_TOKENS * CHARS_PER_TOKEN // 5 + 1)

    assert decide(user(text)).reason == "long_prompt"


def test_long_conversation() -> None:
    turns = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": "ok"}
        for i in range(LONG_CONVERSATION_MESSAGES)
    ]

    assert decide(turns).reason == "long_conversation"
    assert decide(turns[:-1]).tier == "cheap"


def test_system_prompt_does_not_trigger_content_rules() -> None:
    messages = [
        {
            "role": "system",
            "content": "You can analyze code: ```python``` step by step.",
        },
        {"role": "user", "content": "Hello!"},
    ]

    assert decide(messages).tier == "cheap"


def test_content_parts_are_read() -> None:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare these two images."},
                {"type": "image_url", "image_url": {"url": "https://x.test/a.png"}},
            ],
        }
    ]

    assert decide(messages).reason == "reasoning_keywords"


def test_odd_messages_do_not_crash() -> None:
    assert decide([]).tier == "cheap"
    assert decide([{"role": "user", "content": None}]).tier == "cheap"
