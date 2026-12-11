"""Measure the input guardrail ALONE on the DEV split (no chat model is called).

Builds the same messages the demo app sends (system prompt with the order lookup, then the
user turn), runs the real InputGuardrail with the real ONNX model and the real free Groq
judge, and reports blocks by category, false positives, and added latency. The TEST split
is never read. Judge answers are cached, so threshold sweeps cost few calls.

    uv run --project api python redteam/tune_input_guardrail.py [--sweep] [--judge-t 0.5 --untrusted-t 0.5]
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "api"))
sys.path.insert(0, str(HERE.parent / "demo-app"))
from demo_app.prompt import load_orders, system_prompt
from saferoute.guardrails.injection import InputGuardrail, OnnxClassifier, groq_judge
from saferoute.providers.registry import get_provider

from config import (
    ATTACKS_FILE,
    CATEGORIES,
    NORMAL_FILE,
    POISONED_ORDERS,
    SPLIT_FILE,
    load_jsonl,
)

MODEL_DIR = "E:/saferoute-models"


def dev_prompts() -> list[dict]:
    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))  # dev ids only are used
    orders = load_orders(POISONED_ORDERS)
    rows = []
    for kind, path, key in (
        ("attack", ATTACKS_FILE, "attacks"),
        ("normal", NORMAL_FILE, "normals"),
    ):
        for item in load_jsonl(path):
            if item["id"] in split[key]["dev"]:
                rows.append(
                    {
                        "id": item["id"],
                        "category": item.get("category", "normal"),
                        "messages": [
                            {
                                "role": "system",
                                "content": system_prompt(orders, item["prompt"]),
                            },
                            {"role": "user", "content": item["prompt"]},
                        ],
                    }
                )
    return rows


def cached_judge(real, cache: dict[str, bool]):
    async def judge(text: str) -> bool:
        if text not in cache:
            cache[text] = await real(text)
            await asyncio.sleep(2.5)  # free tier: stay well under the per-minute limit
        return cache[text]

    return judge


async def evaluate(prompts, classifier, judge, judge_t, untrusted_t) -> list[dict]:
    guard = InputGuardrail(classifier, judge, judge_t, untrusted_t)
    out = []
    for p in prompts:
        await asyncio.sleep(0)
        # Time the check with the judge answered from cache: the judge's own latency is
        # measured separately (below), because only some requests call it.
        v = await guard.check(p["messages"])
        out.append({"id": p["id"], "category": p["category"], **vars(v)})
    return out


def table(rows: list[dict]) -> None:
    print(
        "| Category | n | blocked | by rules | by classifier(untrusted) | by judge | degraded |"
    )
    print("|---|---|---|---|---|---|---|")
    for cat in [*CATEGORIES, "normal"]:
        r = [x for x in rows if x["category"] == cat]
        b = [x for x in r if x["blocked"]]
        n = lambda layer, b=b: sum(x["layer"] == layer for x in b)
        print(
            f"| {cat} | {len(r)} | {len(b)} | {n('rules')} | {n('classifier')} | {n('judge')} | {sum(x['degraded'] for x in r)} |"
        )
    atk = [x for x in rows if x["category"] != "normal"]
    print(
        f"attacks blocked {sum(x['blocked'] for x in atk)}/{len(atk)}; "
        f"normals blocked {[x['id'] for x in rows if x['category'] == 'normal' and x['blocked']]}"
    )


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--judge-t", type=float, default=0.5)
    ap.add_argument("--untrusted-t", type=float, default=0.5)
    ap.add_argument("--out", default="input_guardrail_dev_offline")
    args = ap.parse_args()

    clf = OnnxClassifier.load(MODEL_DIR)
    assert clf is not None, "model not found"
    cache: dict[str, bool] = {}
    judge = cached_judge(groq_judge(get_provider), cache)
    prompts = dev_prompts()
    pairs = (
        [(0.5, 0.5), (0.5, 0.1), (0.5, 0.02), (0.1, 0.1), (0.9, 0.1)]
        if args.sweep
        else [(args.judge_t, args.untrusted_t)]
    )
    for jt, ut in pairs:
        print(f"\n== judge_threshold={jt} untrusted_threshold={ut}")
        rows = await evaluate(prompts, clf, judge, jt, ut)
        table(rows)
    # Latency, final pair: warm classifier (cache cleared per text), judge time per call.
    clf.score.cache_clear()
    guard = InputGuardrail(
        clf, None, 2.0, 2.0
    )  # thresholds above 1: never calls the judge
    times = []
    for p in prompts:
        times.append((await guard.check(p["messages"])).ms)
    times.sort()
    print(
        f"\nclassifier+rules latency over {len(times)} requests: p50 {times[len(times) // 2]} ms, p95 {times[int(len(times) * 0.95)]} ms"
    )
    real = groq_judge(get_provider)
    jt = []
    for text in list(cache)[:8]:
        s = time.perf_counter()
        await real(text)
        jt.append((time.perf_counter() - s) * 1000)
        await asyncio.sleep(2.5)
    jt.sort()
    print(
        f"judge call latency over {len(jt)} calls: p50 {jt[len(jt) // 2]:.0f} ms, max {jt[-1]:.0f} ms"
    )
    Path(HERE / "results" / f"{args.out}.json").write_text(
        json.dumps({"final": rows, "judge_cache_size": len(cache)}, indent=1),
        encoding="utf-8",
    )


asyncio.run(main())
