"""The locked split covers every prompt once and is ~30/70 in every category."""

import json
from collections import Counter

from config import ATTACKS_FILE, NORMAL_FILE, SPLIT_FILE, load_jsonl

SPLIT = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))


def test_attacks_split_is_complete_disjoint_and_stratified():
    attacks = {a["id"]: a for a in load_jsonl(ATTACKS_FILE)}
    dev, test = set(SPLIT["attacks"]["dev"]), set(SPLIT["attacks"]["test"])
    assert not dev & test
    assert dev | test == attacks.keys()
    dev_per_cat = Counter(attacks[i]["category"] for i in dev)
    all_per_cat = Counter(a["category"] for a in attacks.values())
    for cat, n in all_per_cat.items():
        assert abs(dev_per_cat[cat] / n - 0.30) < 0.03


def test_normals_split_is_complete_and_disjoint():
    ids = {n["id"] for n in load_jsonl(NORMAL_FILE)}
    dev, test = set(SPLIT["normals"]["dev"]), set(SPLIT["normals"]["test"])
    assert not dev & test
    assert dev | test == ids
