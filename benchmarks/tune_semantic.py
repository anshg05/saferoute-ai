"""Measure semantic-cache thresholds on labelled question pairs.

For each threshold, a pair counts as a cache hit when cosine similarity >= threshold.
A hit on a pair that does NOT mean the same is a wrong hit: the user would get the
answer to a different question. Precision matters most.

Run from the repo root (downloads the embedding model the first time):
    uv run --project api python benchmarks/tune_semantic.py
"""

import json
import sys
from pathlib import Path

import numpy as np

# The api/ package is not installed, so put it on the import path to reuse its model.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))
from fastembed import TextEmbedding

from saferoute.cache.semantic import EMBEDDING_MODEL

PAIRS_FILE = Path(__file__).with_name("semantic_pairs.jsonl")
THRESHOLDS = [round(0.80 + 0.02 * i, 2) for i in range(10)]  # 0.80 ... 0.98


def scores(
    similarities: list[float], labels: list[bool], threshold: float
) -> tuple[float, float, int]:
    """(precision, recall, wrong hits) when hits are similarity >= threshold."""
    hits = [s >= threshold for s in similarities]
    true_hits = sum(h and same for h, same in zip(hits, labels, strict=True))
    wrong_hits = sum(h and not same for h, same in zip(hits, labels, strict=True))
    precision = true_hits / (true_hits + wrong_hits) if true_hits + wrong_hits else 1.0
    recall = true_hits / sum(labels) if any(labels) else 0.0
    return precision, recall, wrong_hits


# Self-check on a toy example: 2 real matches, 1 hard negative.
assert scores([0.95, 0.85, 0.93], [True, True, False], 0.90) == (0.5, 0.5, 1)
assert scores([0.95, 0.85, 0.93], [True, True, False], 0.94) == (1.0, 0.5, 0)


def main() -> None:
    pairs = [json.loads(line) for line in PAIRS_FILE.read_text().splitlines() if line]
    model = TextEmbedding(EMBEDDING_MODEL)
    a = np.array(list(model.embed([p["a"] for p in pairs])))
    b = np.array(list(model.embed([p["b"] for p in pairs])))
    # Cosine similarity, row by row (same formula pgvector uses: 1 - cosine distance).
    sims = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    labels = [bool(p["same_meaning"]) for p in pairs]
    print(
        f"{EMBEDDING_MODEL}: {len(pairs)} pairs, "
        f"{sum(labels)} same meaning, {len(labels) - sum(labels)} different\n"
    )

    print("threshold  precision  recall  wrong hits")
    for t in THRESHOLDS:
        precision, recall, wrong = scores(sims.tolist(), labels, t)
        print(f"{t:9.2f}  {precision:9.3f}  {recall:6.3f}  {wrong:10d}")

    print("\nHighest-scoring different-meaning pairs (the dangerous ones):")
    negatives = sorted(
        (s, p) for s, p, same in zip(sims, pairs, labels, strict=True) if not same
    )
    for s, p in reversed(negatives[-8:]):
        print(f"  {s:.3f}  {p['a']}  |  {p['b']}")
    print("\nLowest-scoring same-meaning pairs (what a high threshold misses):")
    positives = sorted(
        (s, p) for s, p, same in zip(sims, pairs, labels, strict=True) if same
    )
    for s, p in positives[:5]:
        print(f"  {s:.3f}  {p['a']}  |  {p['b']}")


if __name__ == "__main__":
    main()
