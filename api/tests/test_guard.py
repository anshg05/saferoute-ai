import pytest

from saferoute.cache.guard import reject_reason

# (question, cached question, expected reason or None = accept)
CASES = [
    # accepted: same meaning, different wording
    ("What is the capital of France?", "Which city is the capital of France?", None),
    (
        "Who wrote Pride and Prejudice?",
        "Who is the author of Pride and Prejudice?",
        None,
    ),
    ("What is the square root of 144?", "What's the square root of 144?", None),
    (
        "How do I delete a git branch?",
        "What's the command to remove a git branch?",
        None,
    ),
    ("Is it safe to drink tap water?", "Can I safely drink tap water?", None),
    # numbers
    (
        "Who won the World Cup in 2018?",
        "Who won the World Cup in 2022?",
        "numbers_differ",
    ),
    ("What is 15% of 200?", "What is 20% of 150?", "numbers_differ"),
    ("Best laptop under $500?", "Best laptop under $1000?", "numbers_differ"),
    ("What is 2.5 times 4?", "What is 25 times 4?", "numbers_differ"),
    # negation
    ("Is coffee healthy?", "Is coffee not healthy?", "negation_mismatch"),
    ("Why don't cats like water?", "Why do cats like water?", "negation_mismatch"),
    (
        "Cook rice with a rice cooker",
        "Cook rice without a rice cooker",
        "negation_mismatch",
    ),
    # opposites (prefix forms count: "increased" matches "increase")
    (
        "How do I enable dark mode?",
        "How do I disable dark mode?",
        "opposites:enable/disable",
    ),
    (
        "Why did prices increase?",
        "Why have prices decreased?",
        "opposites:increase/decrease",
    ),
    ("Is coffee good for you?", "Is coffee bad for you?", "opposites:good/bad"),
    (
        "How do I upload a file?",
        "How do I download a file?",
        "opposites:upload/download",
    ),
    # word order
    ("Convert USD to EUR", "Convert EUR to USD", "word_order_differs"),
    (
        "Flights from London to Paris",
        "Flights from Paris to London",
        "word_order_differs",
    ),
    # curly apostrophe is the same as a straight one
    ("Why don’t cats like water?", "Why don't cats like water?", None),
]


@pytest.mark.parametrize(("question", "cached", "reason"), CASES)
def test_guard(question: str, cached: str, reason: str | None) -> None:
    assert reject_reason(question, cached) == reason


def test_guard_is_symmetric_for_opposites() -> None:
    assert reject_reason("Disable dark mode", "Enable dark mode") is not None
