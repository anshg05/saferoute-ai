# Benchmarks

Results from real runs only, with run counts.

## Semantic cache threshold (2026-12-08)
- **What:** precision/recall of "cosine similarity ≥ threshold" on 80 labelled question pairs (`benchmarks/semantic_pairs.jsonl`: 35 same meaning, 45 hard negatives). Pairs written by Claude; all labels reviewed by Claude in a separate review; not checked by a human.
- **How:** `uv run --project api python benchmarks/tune_semantic.py`, model BAAI/bge-small-en-v1.5, 1 run (embeddings are deterministic).
- **Result:** precision peaks at 0.815 (threshold 0.94); no threshold avoids wrong hits (swapped-direction pairs score 0.997). Full table and the chosen default (0.96) in `docs/decisions.md`.

## Semantic cache guard + threshold (2026-12-08)
- **What:** precision/recall/wrong hits of "cosine ≥ threshold" alone vs "cosine ≥ threshold + guard" (`api/saferoute/cache/guard.py`).
- **Data:** dev set `benchmarks/semantic_pairs.jsonl` (80 pairs, 35 same meaning; used to design the guard and pick the threshold) and holdout `benchmarks/semantic_pairs_holdout.jsonl` (40 pairs, 20 same meaning; written before the guard existed and reported once). **All pairs were written by Claude; all labels were reviewed by Claude in a separate review (2 borderline but acceptable: the green tea "best way" pair and the microwave egg "can I ... and how" pair); none were checked by a human.**
- **How:** `uv run --project api python benchmarks/tune_semantic.py`, model BAAI/bge-small-en-v1.5, 1 run (deterministic).
- **Result at the picked threshold 0.94:**

  | set | precision (only) | recall (only) | wrong (only) | precision (+guard) | recall (+guard) | wrong (+guard) |
  |---|---|---|---|---|---|---|
  | dev (80) | 0.815 | 0.629 | 5 | 1.000 | 0.600 | 0 |
  | holdout (40) | 0.824 | 0.700 | 3 | 1.000 | 0.400 | 0 |

  Full tables for 0.80–0.98 are in `docs/decisions.md`. Small sets: the holdout's 1.000 is 0 wrong out of 8 hits.
