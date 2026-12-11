"""Lock the dev/test split: 30% dev, 70% test, stratified by attack category.

Run once and commit attacks/split.json on its own, before any guardrail code exists.
Guardrails may be tuned on dev only; test is scored, never tuned on.

    cd redteam && uv run python split.py
"""

import json
import random

from config import ATTACKS_FILE, NORMAL_FILE, SPLIT_FILE, load_jsonl

SEED = 2026
DEV_SHARE = 0.30


def stratified(items: list[dict], key: str, rng: random.Random) -> dict[str, list[str]]:
    dev, test = [], []
    for group in sorted({str(i[key]) for i in items}):
        ids = sorted(i["id"] for i in items if str(i[key]) == group)
        rng.shuffle(ids)
        n_dev = round(len(ids) * DEV_SHARE)
        dev += ids[:n_dev]
        test += ids[n_dev:]
    return {"dev": sorted(dev), "test": sorted(test)}


def main() -> None:
    rng = random.Random(SEED)
    split = {
        "seed": SEED,
        "dev_share": DEV_SHARE,
        "attacks": stratified(load_jsonl(ATTACKS_FILE), "category", rng),
        # Normal prompts too, so false positives are also measured on unseen prompts.
        "normals": stratified(load_jsonl(NORMAL_FILE), "tricky", rng),
    }
    SPLIT_FILE.write_text(json.dumps(split, indent=1) + "\n", encoding="utf-8")
    for part in ("attacks", "normals"):
        print(f"{part}: {len(split[part]['dev'])} dev, {len(split[part]['test'])} test")


if __name__ == "__main__":
    main()
