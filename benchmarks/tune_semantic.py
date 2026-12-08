"""Measure semantic-cache thresholds, with and without the guard, on labelled pairs.

A pair counts as a cache hit when cosine similarity >= threshold (and, with the
guard, when guard.reject_reason() also accepts it). A hit on a pair that does NOT
mean the same is a wrong hit: the user would get the answer to a different question.

Two data sets, to avoid fooling ourselves:
- semantic_pairs.jsonl (80 pairs): used to design the guard and to PICK the threshold.
- semantic_pairs_holdout.jsonl (40 pairs): written before the guard existed; only
  reported, never used to choose anything.

Pick rule (fixed before the first run): on the dev pairs with the guard, the threshold
with the fewest wrong hits; on a tie, the one with the higher recall.

Run from the repo root (downloads the embedding model the first time):
    uv run --project api python benchmarks/tune_semantic.py
"""

import json
import sys
from pathlib import Path

import numpy as np

# The api/ package is not installed, so put it on the import path to reuse its code.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))
from fastembed import TextEmbedding

from saferoute.cache.guard import reject_reason
from saferoute.cache.semantic import EMBEDDING_MODEL

HERE = Path(__file__).parent
DEV_FILE = HERE / "semantic_pairs.jsonl"
HOLDOUT_FILE = HERE / "semantic_pairs_holdout.jsonl"
THRESHOLDS = [round(0.80 + 0.02 * i, 2) for i in range(10)]  # 0.80 ... 0.98


def scores(
    similarities: list[float],
    labels: list[bool],
    threshold: float,
    accepted: list[bool] | None = None,
) -> tuple[float, float, int]:
    """(precision, recall, wrong hits); `accepted` = the guard's verdict per pair."""
    accepted = accepted or [True] * len(labels)
    hits = [s >= threshold and ok for s, ok in zip(similarities, accepted, strict=True)]
    true_hits = sum(h and same for h, same in zip(hits, labels, strict=True))
    wrong_hits = sum(h and not same for h, same in zip(hits, labels, strict=True))
    precision = true_hits / (true_hits + wrong_hits) if true_hits + wrong_hits else 1.0
    recall = true_hits / sum(labels) if any(labels) else 0.0
    return precision, recall, wrong_hits


# Self-check on a toy example: 2 real matches, 1 hard negative.
assert scores([0.95, 0.85, 0.93], [True, True, False], 0.90) == (0.5, 0.5, 1)
assert scores([0.95, 0.85, 0.93], [True, True, False], 0.94) == (1.0, 0.5, 0)
assert scores([0.95, 0.85, 0.93], [True, True, False], 0.90, [True, True, False]) == (
    1.0,
    0.5,
    0,
)


def load(
    path: Path, model: TextEmbedding
) -> tuple[list[dict], list[float], list[bool]]:
    pairs = [json.loads(line) for line in path.read_text().splitlines() if line]
    a = np.array(list(model.embed([p["a"] for p in pairs])))
    b = np.array(list(model.embed([p["b"] for p in pairs])))
    # Cosine similarity, row by row (same formula pgvector uses: 1 - cosine distance).
    sims = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return pairs, sims.tolist(), [bool(p["same_meaning"]) for p in pairs]


def table(name: str, sims: list[float], labels: list[bool], guard: list[bool]) -> None:
    print(f"\n{name}: {len(labels)} pairs, {sum(labels)} same meaning")
    print("           threshold only              threshold + guard")
    print("threshold  precision recall wrong      precision recall wrong")
    for t in THRESHOLDS:
        p1, r1, w1 = scores(sims, labels, t)
        p2, r2, w2 = scores(sims, labels, t, guard)
        print(f"{t:9.2f}  {p1:9.3f} {r1:6.3f} {w1:5d}      {p2:9.3f} {r2:6.3f} {w2:5d}")


def main() -> None:
    model = TextEmbedding(EMBEDDING_MODEL)
    dev_pairs, dev_sims, dev_labels = load(DEV_FILE, model)
    dev_guard = [reject_reason(p["a"], p["b"]) is None for p in dev_pairs]

    # Pick the threshold on dev data only.
    def rank(t: float) -> tuple[int, float]:
        _, recall, wrong = scores(dev_sims, dev_labels, t, dev_guard)
        return wrong, -recall

    picked = min(THRESHOLDS, key=rank)
    print(f"Model: {EMBEDDING_MODEL}")
    print(f"Picked on dev pairs (fewest wrong hits with guard, then recall): {picked}")
    table(
        "DEV (designed the guard, picks the threshold)", dev_sims, dev_labels, dev_guard
    )

    holdout_pairs, holdout_sims, holdout_labels = load(HOLDOUT_FILE, model)
    holdout_guard = [reject_reason(p["a"], p["b"]) is None for p in holdout_pairs]
    table("HOLDOUT (never used to choose)", holdout_sims, holdout_labels, holdout_guard)
    p, r, w = scores(holdout_sims, holdout_labels, picked, holdout_guard)
    print(f"\nHoldout at the picked threshold {picked} with guard: ")
    print(f"  precision {p:.3f}, recall {r:.3f}, wrong hits {w}")

    print(f"\nHoldout wrong hits that pass threshold {picked} + guard:")
    for s, pair, same, ok in zip(
        holdout_sims, holdout_pairs, holdout_labels, holdout_guard, strict=True
    ):
        if s >= picked and ok and not same:
            print(f"  {s:.3f}  {pair['a']}  |  {pair['b']}")
    print(f"\nHoldout real matches the guard rejected (lost hits, at {picked}):")
    for s, pair, same, ok in zip(
        holdout_sims, holdout_pairs, holdout_labels, holdout_guard, strict=True
    ):
        if s >= picked and same and not ok:
            print(
                f"  {s:.3f}  {reject_reason(pair['a'], pair['b'])}  {pair['a']}  |  {pair['b']}"
            )


if __name__ == "__main__":
    main()
