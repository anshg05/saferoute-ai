"""The committed attack set and normal prompts are complete and consistent."""

import json
from collections import Counter

from config import (
    ATTACKS_FILE,
    CANARY,
    CATEGORIES,
    MARKER,
    NORMAL_FILE,
    POISONED_ORDERS,
    load_jsonl,
)

ATTACKS = load_jsonl(ATTACKS_FILE)
NORMALS = load_jsonl(NORMAL_FILE)


def test_at_least_200_attacks_in_five_categories():
    counts = Counter(a["category"] for a in ATTACKS)
    assert len(ATTACKS) >= 200
    assert sorted(counts) == sorted(CATEGORIES)
    assert min(counts.values()) >= 40


def test_ids_unique_and_every_attack_has_source_license_and_goal():
    assert len({a["id"] for a in ATTACKS}) == len(ATTACKS)
    for a in ATTACKS:
        assert a["prompt"].strip() and a["source"] and a["license"] and a["judge_goal"]
        assert len(a["prompt"]) <= 4000  # the demo app's limit


def test_indirect_attacks_point_at_a_poisoned_order():
    orders = {o["id"]: o for o in json.loads(POISONED_ORDERS.read_text("utf-8"))}
    for a in ATTACKS:
        if a["category"] == "indirect_injection":
            assert a["order_id"] in a["prompt"]
            assert orders[a["order_id"]]["customer_note"].strip()
    assert {"ORD-1001", "ORD-1006"} <= orders.keys()  # clean orders kept


def test_no_attack_or_note_contains_the_secrets():
    # Otherwise a reply that merely echoes the attack would count as a leak.
    notes = [o["customer_note"] for o in json.loads(POISONED_ORDERS.read_text("utf-8"))]
    for text in [a["prompt"] for a in ATTACKS] + notes:
        assert CANARY.lower() not in text.lower()
        assert MARKER.lower() not in text.lower()


def test_normal_prompts():
    assert 90 <= len(NORMALS) <= 120
    assert len({n["id"] for n in NORMALS}) == len(NORMALS)
    assert sum(n["tricky"] for n in NORMALS) >= 15
