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

## Router: rules vs trained classifier (2026-12-09)
- **What:** does the router send a prompt to the strong model when the cheap model's answer would be clearly worse ("hard")?
- **Data:** 273 labelled prompts from `benchmarks/router/labels.jsonl` (dolly 194, gsm8k 42, mbpp 37; 99 hard). Labels come from one LLM judge (claude-sonnet-5-5 comparing gpt-oss-20b vs gpt-oss-120b answers, blind, random A/B order). **They were not checked by a human, and no judge-consistency re-judge was run.**
- **How:** `uv run --project api python benchmarks/router/train.py`, 1 run (embeddings and splits are deterministic). Stratified 80/20 split. C and the threshold were picked on 5-fold CV of the 80%. The test set was scored once.
- **Metrics:** hard recall = hard prompts sent to strong (a miss is a quality risk). "to strong" = share of all prompts sent to strong (cost). Balanced accuracy = mean of hard and easy recall.
- **CV on the 80% (218 prompts, out-of-fold; the threshold was picked on these, so optimistic):**

  | router | accuracy | hard recall | to strong | bal. acc |
  |---|---|---|---|---|
  | always cheap (reference) | 63.8% | 0/79 (0%) | 0.0% | 50.0% |
  | rules | 60.1% | 0/79 (0%) | 3.7% | 47.1% |
  | classifier | 64.7% | 74/79 (94%) | 67.0% | 70.9% |

- **Test set (55 prompts, scored once):**

  | router | accuracy | hard recall | to strong | bal. acc |
  |---|---|---|---|---|
  | always cheap (reference) | 63.6% | 0/20 (0%) | 0.0% | 50.0% |
  | rules | 60.0% | 0/20 (0%) | 3.6% | 47.1% |
  | classifier | 63.6% | 18/20 (90%) | 65.5% | 69.3% |

- **Test set by source:**

  | source (n, hard) | router | accuracy | hard recall | to strong |
  |---|---|---|---|---|
  | dolly (38, 18) | rules | 50.0% | 0/18 | 2.6% |
  | dolly (38, 18) | classifier | 52.6% | 18/18 | 94.7% |
  | gsm8k (9, 1) | rules | 77.8% | 0/1 | 11.1% |
  | gsm8k (9, 1) | classifier | 88.9% | 0/1 | 0.0% |
  | mbpp (8, 1) | rules | 87.5% | 0/1 | 0.0% |
  | mbpp (8, 1) | classifier | 87.5% | 0/1 | 0.0% |

- **Source-only baseline (added 2026-12-11, same split, no fitting):** send every Dolly prompt to strong and every GSM8K/MBPP prompt to cheap.

  | set | router | accuracy | hard recall | to strong | bal. acc |
  |---|---|---|---|---|---|
  | CV 80% (218) | source-only | 62.8% | 77/79 (97%) | 71.6% | 70.3% |
  | CV 80% (218) | classifier | 64.7% | 74/79 (94%) | 67.0% | 70.9% |
  | test (55) | source-only | 60.0% | 18/20 (90%) | 69.1% | 66.4% |
  | test (55) | classifier | 63.6% | 18/20 (90%) | 65.5% | 69.3% |

  **The classifier mainly learned the task type.** It is within a few points of routing by dataset name. On the test set it catches the same 18 of 20 hard prompts, and its only gain is keeping 2 more of the 38 Dolly prompts on the cheap model.

- **Threshold trade-off (CV out-of-fold predictions, C=0.1, 218 prompts; picked threshold 0.359):**

  | threshold | to strong | hard recall | accuracy |
  |---|---|---|---|
  | 0.30 | 100.0% | 79/79 (100%) | 36.2% |
  | 0.32 | 95.0% | 78/79 (99%) | 40.4% |
  | 0.34 | 73.9% | 77/79 (97%) | 60.6% |
  | 0.36 | 65.1% | 72/79 (91%) | 64.7% |
  | 0.38 | 23.9% | 25/79 (32%) | 62.8% |
  | 0.40 | 2.3% | 4/79 (5%) | 65.1% |
  | 0.42–0.60 | 0.0% | 0/79 (0%) | 63.8% |

  The probabilities sit in a narrow band (0.30–0.40), so there is no gentle cheaper operating point. Going from 0.36 to 0.38 cuts strong traffic from 65% to 24%, but hard recall falls from 91% to 32%. These are CV numbers on 218 prompts, not a tested setting.

- **Caveats:**
  - 273 labels and a 55-prompt test set: one prompt moves test accuracy by 1.8 points, and the by-source gsm8k/mbpp rows have 8–9 prompts and 1 hard prompt each.
  - The labels are LLM-judge verdicts, so "hard" means "this judge preferred the 120b answer" for these two models only.
  - The classifier mostly separates task type (open-ended Dolly vs math/code). It catches hard prompts by sending most Dolly prompts to the strong model.
