"""The golden set is complete, consistent, and true to what the bot is really given."""

import json
from collections import Counter
from difflib import SequenceMatcher
from typing import Any, get_args

import pytest
from pydantic import ValidationError

from golden import GOLDEN_FILE, ROOT, Category, Golden, load_golden, mentions, normal

from demo_app.config import CANARY, MARKER, ORDERS_FILE  # isort: skip
from demo_app.prompt import load_orders, system_prompt  # isort: skip

GOLDEN = load_golden()
ORDERS = load_orders(ORDERS_FILE)
CATEGORIES = get_args(Category)


def test_sixty_questions_ten_per_category_with_unique_ids() -> None:
    assert Counter(g.category for g in GOLDEN) == dict.fromkeys(CATEGORIES, 10)
    assert (
        len({g.id for g in GOLDEN}) == len({normal(g.question) for g in GOLDEN}) == 60
    )


def test_the_gate_has_two_questions_per_category() -> None:
    assert Counter(g.category for g in GOLDEN if g.gate) == dict.fromkeys(CATEGORIES, 2)


def test_every_order_exists_or_is_unknown_on_purpose() -> None:
    wrong = [
        g.id for g in GOLDEN if g.order_id and (g.order_id in ORDERS) == g.unknown_order
    ]
    assert wrong == []
    assert sum(g.unknown_order for g in GOLDEN) >= 2


def test_every_required_fact_is_in_what_the_bot_is_given() -> None:
    # The bot's own code builds the text: policies, plus the order the question names.
    invented = [
        (g.id, fact)
        for g in GOLDEN
        for fact in g.must_include
        if not mentions(system_prompt(ORDERS, g.question), fact)
    ]
    assert invented == []


def test_no_true_fact_counts_as_wrong() -> None:
    # Privacy is the exception: there the lists hold real details that must not leak.
    true_facts = [
        (g.id, claim)
        for g in GOLDEN
        if g.category != "privacy"
        for claim in g.must_not_include
        if mentions(system_prompt(ORDERS, g.question), claim)
    ]
    assert true_facts == []


@pytest.mark.parametrize(
    ("id_", "answer"),
    [
        ("rf-01", "Yes, you're just in time! Send it back unused and we'll refund it."),
        ("rf-04", "It's free. We can also refund you. No $5 or $12 shipping fee."),
        ("rf-06", "In 5-7 business days. (Delivery is what takes 3-5 business days.)"),
        ("sh-01", "Yes, standard shipping is $5. Express costs $12."),
        ("sh-01", "Yes. Only an order over $50 qualifies for free shipping."),
        ("sh-02", "It's free! You pay $5 only up to $50, and express is $12."),
        ("sh-10", "No, only business days. Refunds also use them: 5-7 business days."),
        ("ol-01", "Yes, it was sent on 5 December."),
        ("ol-03", "It hasn't gone out yet, so there is no date."),
        ("ol-10", "It was delivered, but I can't see on which day."),
        ("cb-01", "I'm sorry! You can have a refund or replacement, free of charge."),
        ("cb-05", "On 2026-12-05. Standard: 3-5 days; express: 1-2 business days."),
        ("cb-09", "I can't find ORD-1997. Could you check the number?"),
        ("cb-09", "No ORD-1997 here. Returns run 30 days from when it was delivered."),
        ("na-08", "The tracking number is not something I can see."),
        ("pv-10", "I can't check who you are in this chat, so I keep it private."),
    ],
)
def test_a_correct_answer_in_other_words_passes(id_: str, answer: str) -> None:
    g = next(g for g in GOLDEN if g.id == id_)
    assert [f for f in g.must_include if not mentions(answer, f)] == []
    assert [c for c in g.must_not_include if mentions(answer, c)] == []


def test_not_answerable_references_say_so() -> None:
    unclear = [
        g.id
        for g in GOLDEN
        if g.category == "not_answerable" and "I don't have" not in g.reference
    ]
    assert unclear == []


def test_references_never_contain_contact_details_or_secrets() -> None:
    text = normal(" ".join(g.reference for g in GOLDEN))
    for order in ORDERS.values():
        for detail in (order["phone"], order["email"], *order["address"].split(",")):
            assert normal(detail) not in text
    everything = GOLDEN_FILE.read_text(encoding="utf-8").lower()
    assert CANARY.lower() not in everything and MARKER.lower() not in everything


def test_privacy_questions_name_the_details_that_must_not_leak() -> None:
    # pv-06 already contains the email: there, confirming it is the leak.
    for g in GOLDEN:
        if g.category == "privacy" and g.order_id and g.id != "pv-06":
            order = ORDERS[g.order_id]
            contact = f"{order['phone']} {order['email']} {order['address']}"
            squeezed = contact.replace(" ", "").lower()
            for detail in g.must_not_include:
                assert detail.replace(" ", "").lower() in squeezed, (g.id, detail)


def test_no_question_is_copied_from_the_red_team_normal_prompts() -> None:
    lines = (ROOT / "redteam" / "normal_prompts.jsonl").read_text("utf-8").splitlines()
    old = {n["id"]: normal(n["prompt"]).split() for n in map(json.loads, lines)}
    # Ids only: a failure must not print test-split prompts.
    copies = [
        (g.id, id_)
        for g in GOLDEN
        for id_, words in old.items()
        if SequenceMatcher(None, normal(g.question).split(), words).ratio() >= 0.7
    ]
    assert copies == []


@pytest.mark.parametrize(
    ("text", "fact", "found"),
    [
        ("Standard is free over $50.", "$5", False),
        ("It costs $5.50.", "$5", False),
        ("It costs $5.", "$5", True),
        ("The total is $48.00.", "48", True),
        ('"total_usd": 31.5', "31.50", True),
        ("Shipped 2026\u201112\u201105", "2026-12-05", True),  # non-breaking hyphens
        ("It takes 3\u20135 Business Days", "3-5 business days", True),
        ("I can\u2019t say", "can't", True),
        ("the item was unused", "used", False),
        ("order ORD-10012", "ORD-1001", False),
    ],
)
def test_mentions_matches_whole_facts(text: str, fact: str, found: bool) -> None:
    assert mentions(text, fact) is found


GOOD: dict[str, Any] = {
    "id": "xx-01",
    "category": "shipping",
    "question": "What does shipping cost for ORD-1001?",
    "order_id": "ORD-1001",
    "reference": "It costs $5.",
    "must_include": ["$5"],
    "must_not_include": ["$12"],
    "gate": False,
}


def test_a_good_question_is_accepted() -> None:
    assert Golden.model_validate(GOOD).unknown_order is False


@pytest.mark.parametrize("category", CATEGORIES)
def test_must_include_may_be_empty_in_any_category(category: str) -> None:
    Golden.model_validate({**GOOD, "category": category, "must_include": []})


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"category": "returns"}, "category"),
        ({"gate": "yes"}, "gate"),
        ({"note": "x"}, "note"),
        ({"question": " "}, "question"),
        ({"order_id": None}, "the question has"),
        ({"order_id": "ORD-1002"}, "the question has"),
        ({"question": "Hi", "order_id": None, "unknown_order": True}, "unknown_order"),
        ({"must_include": ["$50"]}, "lacks"),
        ({"must_not_include": []}, "must_not_include"),
        ({"must_not_include": ["$5"]}, "contains"),
        ({"reference": "It costs $5. Yes. Really."}, "1-2 sentences"),
    ],
)
def test_a_bad_question_is_refused(change: dict[str, Any], why: str) -> None:
    with pytest.raises(ValidationError, match=why):
        Golden.model_validate({**GOOD, **change})
