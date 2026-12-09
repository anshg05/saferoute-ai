# Router dataset

Data for training SafeRoute's router: which prompts can go to the cheap model, and which need
the strong one.

| File | What it is |
|---|---|
| `prompts.jsonl` | 500 prompts: `id`, `source`, `category`, `prompt`. Built by `build_prompts.py` (seed 20261209). |
| `labels.jsonl` | One row per labelled prompt: `label` (`hard`/`easy`), the judge's verdict and reason, which letter the cheap answer was shown as, both raw answers, and the SafeRoute request ids. Written by `label.py`. |

## Sources and licenses

| Source | Taken | License | Link |
|---|---|---|---|
| databricks-dolly-15k (revision `bdd27f4d94`) | 350 prompts (instruction + context), any category, skipping any over 4000 characters | CC BY-SA 3.0 | https://huggingface.co/datasets/databricks/databricks-dolly-15k |
| GSM8K (`main`, test split) | 75 questions | MIT | https://huggingface.co/datasets/openai/gsm8k |
| MBPP (`full`, test split) | 75 tasks; the prompt is the task text plus its three test asserts, as in the MBPP paper | CC BY 4.0 | https://huggingface.co/datasets/google-research-datasets/mbpp |

Mostly everyday requests (70% Dolly), with math and code at 15% each.

- **Dolly:** written by Databricks employees. Some contexts are Wikipedia excerpts, which are also under CC BY-SA. Because of the share-alike terms, `prompts.jsonl` and `labels.jsonl` are shared under CC BY-SA 3.0.
- **GSM8K and MBPP:** downloaded through the Hugging Face rows API, which serves each dataset's current version. Rebuilding the file could therefore differ if either dataset is changed upstream. Dolly is pinned to a revision.

## How labels are made

See `docs/decisions.md` (2026-12-09, router labels). In short:

1. Each prompt goes to `groq/openai/gpt-oss-20b` (cheap) and `groq/openai/gpt-oss-120b` (strong) through SafeRoute, with the cache off.
2. `anthropic/claude-sonnet-5-5` sees both answers in random A/B order and says which is clearly better, or "equal".
3. `hard` means the cheap answer was clearly worse.

```
uv run --project api python benchmarks/router/build_prompts.py   # only to rebuild prompts.jsonl
uv run --project api python benchmarks/router/label.py --limit 20 --max-usd 4.50  # labels 20 MORE; stops at $4.50 spent
uv run --project api python benchmarks/router/label.py --max-usd 4.50             # labels all remaining prompts
uv run --project api python benchmarks/router/label.py --rejudge 50              # same judge, A/B swapped, on 50 random labels
uv run --project api python benchmarks/router/label.py --report            # split, rules agreement, consistency, spend
uv run --project api python benchmarks/router/train.py   # CV + test comparison; writes api/saferoute/routing/router_weights.json
```

The labelling run was stopped by choice at 273 of 500 prompts (dolly 194, gsm8k 42, mbpp 37); that is the training set. No re-judge consistency check was run.
