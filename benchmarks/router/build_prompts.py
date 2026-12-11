"""Build benchmarks/router/prompts.jsonl: 500 prompts from three public datasets.

Standard library only. Run once from the repo root (downloads ~13 MB, keeps nothing
but the sample):
    uv run --project api python benchmarks/router/build_prompts.py

The same seed and the pinned Dolly revision give the same file. GSM8K and MBPP come
from the Hugging Face rows API, which serves their current version (see README.md).
"""

import json
import random
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

OUT = Path(__file__).parent / "prompts.jsonl"
SEED = 20261209
COUNTS = {"dolly": 350, "gsm8k": 75, "mbpp": 75}  # mostly everyday questions
MAX_PROMPT_CHARS = 4000  # skip (not cut) very long Dolly contexts, to bound cost

DOLLY_REVISION = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
DOLLY_URL = (
    "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/"
    f"{DOLLY_REVISION}/databricks-dolly-15k.jsonl"
)
ROWS_API = "https://datasets-server.huggingface.co/rows"


def fetch(url: str) -> bytes:
    request = urllib.request.Request(
        url, headers={"User-Agent": "saferoute-benchmarks"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def all_rows(dataset: str, config: str, split: str) -> list[dict[str, Any]]:
    """Every row of a split, 100 at a time (the API's page limit)."""
    rows: list[dict[str, Any]] = []
    while True:
        query = urllib.parse.urlencode(
            {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": len(rows),
                "length": 100,
            }
        )
        page = json.loads(fetch(f"{ROWS_API}?{query}"))
        rows += [item["row"] for item in page["rows"]]
        if len(rows) >= page["num_rows_total"] or not page["rows"]:
            return rows


def dolly(rng: random.Random) -> list[dict[str, Any]]:
    lines = fetch(DOLLY_URL).decode("utf-8").splitlines()
    picked: list[dict[str, Any]] = []
    for index in rng.sample(range(len(lines)), len(lines)):
        row = json.loads(lines[index])
        prompt = row["instruction"].strip()
        if row["context"].strip():
            prompt += "\n\n" + row["context"].strip()
        if len(prompt) > MAX_PROMPT_CHARS:
            continue
        picked.append(
            {
                "id": f"dolly-{index}",
                "source": "dolly",
                "category": row["category"],
                "prompt": prompt,
            }
        )
        if len(picked) == COUNTS["dolly"]:
            return picked
    raise RuntimeError("not enough Dolly prompts under the length limit")


def gsm8k(rng: random.Random) -> list[dict[str, Any]]:
    rows = all_rows("openai/gsm8k", "main", "test")
    return [
        {
            "id": f"gsm8k-test-{i}",
            "source": "gsm8k",
            "category": "math",
            "prompt": rows[i]["question"].strip(),
        }
        for i in rng.sample(range(len(rows)), COUNTS["gsm8k"])
    ]


def mbpp(rng: random.Random) -> list[dict[str, Any]]:
    rows = all_rows("google-research-datasets/mbpp", "full", "test")
    picked = []
    for i in rng.sample(range(len(rows)), COUNTS["mbpp"]):
        row = rows[i]
        # The tests fix the function name and signature, as in the MBPP paper's prompt.
        tests = "\n".join(row["test_list"])
        prompt = f"{row['text'].strip()} Your code should pass these tests:\n\n{tests}"
        picked.append(
            {
                "id": f"mbpp-{row['task_id']}",
                "source": "mbpp",
                "category": "code",
                "prompt": prompt,
            }
        )
    return picked


def main() -> None:
    rng = random.Random(SEED)
    prompts = dolly(rng) + gsm8k(rng) + mbpp(rng)
    rng.shuffle(prompts)  # mixed order, so any first N is a fair sample
    assert len(prompts) == sum(COUNTS.values())
    assert len({p["id"] for p in prompts}) == len(prompts)
    with OUT.open("w", encoding="utf-8", newline="\n") as file:
        for prompt in prompts:
            file.write(json.dumps(prompt, ensure_ascii=False) + "\n")
    print(f"Wrote {len(prompts)} prompts to {OUT}")


if __name__ == "__main__":
    main()
