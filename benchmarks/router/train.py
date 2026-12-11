"""Train the router classifier and compare it with the rules router. Local and free.

Features: bge-small embeddings of the prompt. Model: logistic regression.
Split: stratified 80/20. C and the probability threshold are picked with 5-fold
stratified cross-validation on the 80% only; the 20% test set is scored once, at the end.
Exports weights + bias + threshold as JSON for the gateway (no pickle, no sklearn at runtime).

Usage (from the repo root):
  uv run --project api python benchmarks/router/train.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "api"))

from saferoute.cache.semantic import EMBEDDING_MODEL
from saferoute.routing.rules import decide

HERE = Path(__file__).parent
WEIGHTS = ROOT / "api" / "saferoute" / "routing" / "router_weights.json"
SEED = 20261209
C_GRID = (0.1, 1.0, 10.0, 100.0)  # regularisation strengths tried in CV
SOURCES = ("dolly", "gsm8k", "mbpp")


def load() -> tuple[list[dict], np.ndarray]:
    def rows(name: str) -> list[dict]:
        lines = (HERE / name).read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    prompts = {p["id"]: p for p in rows("prompts.jsonl")}
    labels = sorted(rows("labels.jsonl"), key=lambda r: r["id"])
    items = [{**prompts[r["id"]], "label": r["label"]} for r in labels]
    y = np.array([1 if it["label"] == "hard" else 0 for it in items])
    return items, y


def metrics(y: np.ndarray, strong: np.ndarray) -> dict[str, float]:
    """strong = 1 where the router would send the prompt to the strong model."""
    hard, easy = y == 1, y == 0
    hard_recall = strong[hard].mean() if hard.any() else float("nan")
    easy_recall = (1 - strong[easy]).mean() if easy.any() else float("nan")
    return {
        "n": len(y),
        "accuracy": (strong == y).mean(),
        "hard_recall": hard_recall,
        "strong_pct": strong.mean(),
        "balanced": np.nanmean([hard_recall, easy_recall]),
        "missed_hard": int((hard & (strong == 0)).sum()),
        "hard": int(hard.sum()),
    }


def table(title: str, rows: list[tuple[str, dict[str, float]]]) -> None:
    print(f"\n{title}")
    print(
        f"{'router':<24}{'n':>4}{'accuracy':>10}{'hard recall':>18}{'to strong':>11}{'bal. acc':>10}"
    )
    for name, m in rows:
        recall = f"{m['hard'] - m['missed_hard']}/{m['hard']}"
        recall += f" ({m['hard_recall']:.0%})" if m["hard"] else " (n/a)"
        print(
            f"{name:<24}{m['n']:>4}{m['accuracy']:>10.1%}{recall:>18}"
            f"{m['strong_pct']:>11.1%}{m['balanced']:>10.1%}"
        )


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold with the highest balanced accuracy; ties go to the higher one (cheaper)."""
    candidates = np.unique(p)
    scores = [metrics(y, (p >= t).astype(int))["balanced"] for t in candidates]
    best = max(scores)
    return float(max(t for t, s in zip(candidates, scores) if s == best))


def main() -> None:
    items, y = load()
    texts = [it["prompt"] for it in items]
    print(
        f"{len(items)} labelled prompts, {y.sum()} hard. Embedding with {EMBEDDING_MODEL}..."
    )
    X = np.array([v.tolist() for v in TextEmbedding(EMBEDDING_MODEL).embed(texts)])
    rules = np.array(
        [decide([{"role": "user", "content": t}]).tier == "strong" for t in texts]
    ).astype(int)

    idx_train, idx_test = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED
    )
    Xtr, ytr = X[idx_train], y[idx_train]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # --- Cross-validation on the 80% only. ---
    oof: dict[float, np.ndarray] = {}
    for c in C_GRID:
        model = LogisticRegression(C=c, max_iter=5000)
        oof[c] = cross_val_predict(model, Xtr, ytr, cv=folds, method="predict_proba")[
            :, 1
        ]
        print(f"  C={c:<6} CV ROC AUC {roc_auc_score(ytr, oof[c]):.3f}")
    c_best = max(C_GRID, key=lambda c: roc_auc_score(ytr, oof[c]))
    threshold = best_threshold(ytr, oof[c_best])
    print(f"Picked on CV: C={c_best}, threshold={threshold:.3f}")

    # Reference: route by dataset alone (dolly -> strong, gsm8k/mbpp -> cheap). If the
    # classifier scores close to this, it mainly learned the task type.
    source_only = np.array([it["source"] == "dolly" for it in items]).astype(int)

    cv_strong = (oof[c_best] >= threshold).astype(int)
    table(
        f"CV on the 80% (out-of-fold, {len(ytr)} prompts; threshold picked on these, so optimistic)",
        [
            ("always cheap", metrics(ytr, np.zeros_like(ytr))),
            ("source-only", metrics(ytr, source_only[idx_train])),
            ("rules", metrics(ytr, rules[idx_train])),
            ("classifier", metrics(ytr, cv_strong)),
        ],
    )
    table(
        f"Threshold trade-off on CV predictions (C={c_best}; picked {threshold:.3f})",
        [
            (f"threshold {t:.2f}", metrics(ytr, (oof[c_best] >= t).astype(int)))
            for t in np.arange(0.30, 0.601, 0.02)
        ],
    )

    # --- Final model on the whole 80%, then the test set, once. ---
    final = LogisticRegression(C=c_best, max_iter=5000).fit(Xtr, ytr)
    weights, bias = final.coef_[0], float(final.intercept_[0])
    p_test = 1 / (
        1 + np.exp(-(X[idx_test] @ weights + bias))
    )  # what the gateway computes
    assert np.allclose(p_test, final.predict_proba(X[idx_test])[:, 1])
    yte, src = y[idx_test], np.array([items[i]["source"] for i in idx_test])
    test_strong = {
        "rules": rules[idx_test],
        "classifier": (p_test >= threshold).astype(int),
    }

    results = {name: metrics(yte, s) for name, s in test_strong.items()}
    table(
        f"TEST set ({len(yte)} prompts, scored once)",
        [
            ("always cheap", metrics(yte, np.zeros_like(yte))),
            ("source-only", metrics(yte, source_only[idx_test])),
        ]
        + list(results.items()),
    )
    by_source = []
    for source in SOURCES:
        mask = src == source
        for name, s in test_strong.items():
            by_source.append((f"{name} / {source}", metrics(yte[mask], s[mask])))
    table("TEST set by source", by_source)

    # Winner rule fixed before the test run: higher balanced accuracy on test.
    winner = max(results, key=lambda name: results[name]["balanced"])
    print(f"\nWinner on test (balanced accuracy): {winner}")

    WEIGHTS.write_text(
        json.dumps(
            {
                "embedding_model": EMBEDDING_MODEL,
                "weights": [round(float(w), 8) for w in weights],
                "bias": bias,
                "threshold": threshold,
                "trained_on": f"{len(ytr)} of {len(y)} labels (80% split, seed {SEED})",
                "C": c_best,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {WEIGHTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
