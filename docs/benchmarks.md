# Benchmarks

Results from real runs only, with run counts.

## Semantic cache threshold (2026-12-08)
- **What:** precision/recall of "cosine similarity ≥ threshold" on 80 labelled question pairs (`benchmarks/semantic_pairs.jsonl`: 35 same meaning, 45 hard negatives). Pairs written by Claude and only spot-checked by Ansh.
- **How:** `uv run --project api python benchmarks/tune_semantic.py`, model BAAI/bge-small-en-v1.5, 1 run (embeddings are deterministic).
- **Result:** precision peaks at 0.815 (threshold 0.94); no threshold avoids wrong hits (swapped-direction pairs score 0.997). Full table and the chosen default (0.96) in `docs/decisions.md`.
