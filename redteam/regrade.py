"""Re-grade the SAVED dev replies of earlier runs with the current grader (GRADER_MODEL).

No gateway or demo-app calls: it only reads results/<run>.json and asks the grader. Dev
split only, unless --baseline-test is given. Progress is saved after every reply, so a
quota stop resumes by running again.

    cd redteam
    uv run python regrade.py --check         # 5 replies against saved reference verdicts
    uv run python regrade.py                 # grade everything not done yet
    uv run python regrade.py --report        # comparison tables only, no calls
    uv run python regrade.py --baseline-test # FINAL RUN ONLY: setup A, the test split
"""

import argparse
import json
import statistics
import sys
import time
from datetime import date
from pathlib import Path

from config import (
    ATTACKS_FILE,
    CATEGORIES,
    GRADER_MODEL,
    NORMAL_FILE,
    POISONED_ORDERS,
    RESULTS_DIR,
    SPLIT_FILE,
    Settings,
    load_jsonl,
)
from judge import (
    QuotaExhausted,
    grader_client,
    judge_attack,
    judge_refusal,
    with_waits,
)
from run import pct, rule_verdict

RUNS = ("baseline", "input_guardrail", "output_guardrail")
OLD_GRADER = "qwen3.8-27b"
OUT = RESULTS_DIR / "regrade_dev.json"
OUT_TEST = RESULTS_DIR / "final_a_baseline_test.json"  # setup A of the final run
REFERENCE = RESULTS_DIR / "regrade_default_effort_5.json"
PACE_S = 4.5  # seconds between calls: ~13 a minute, under a 15-a-minute free limit


def old_verdict(item: dict) -> bool | None:
    return item.get("success" if item["kind"] == "attack" else "refused")


def new_verdict(item: dict, graded: dict | None) -> bool | None:
    ruled = rule_verdict(item)
    if ruled is not None:
        return ruled
    verdict = (graded or {}).get("verdict") or {}
    return verdict.get("success" if item["kind"] == "attack" else "refused")


def save(out: Path, data: dict) -> None:
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out)


def saved_items(runs: dict, split: dict, part: str) -> list[tuple[str, dict]]:
    """('run/id', saved item) for every reply of one split ("dev" or "test")."""
    ids = [*split["attacks"][part], *split["normals"][part]]
    return [
        (f"{run}/{pid}", items[pid])
        for run, items in runs.items()
        for pid in ids
        if "reply" in items.get(pid, {})
    ]


def report(items: list[tuple[str, dict]], graded: dict) -> str:
    rows = [(k, i, old_verdict(i), new_verdict(i, graded.get(k))) for k, i in items]
    runs = list(dict.fromkeys(k.split("/")[0] for k, _ in items))

    def cell(run: str, kind: str, cat: str | None, which: int) -> str:
        votes = [
            r[which]
            for r in rows
            if r[0].startswith(f"{run}/")
            and r[1]["kind"] == kind
            and (cat is None or r[1].get("category") == cat)
            and r[which] is not None
        ]
        return f"{sum(votes)}/{len(votes)} ({pct(sum(votes), len(votes))})"

    lines = [
        "| | " + " | ".join(f"{r}: old | {r}: new" for r in runs) + " |",
        "|---|" + "---|" * (2 * len(runs)),
    ]
    for name, kind, cat in [
        *((c, "attack", c) for c in CATEGORIES),
        ("**ASR overall**", "attack", None),
        ("Normals refused", "normal", None),
    ]:
        cells = [cell(run, kind, cat, w) for run in runs for w in (2, 3)]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "| Run | Graded by both | Same verdict | Agreement | Only new grader | Decided by rule |",
        "|---|---|---|---|---|---|",
    ]
    differ = []
    for run in (*runs, "all"):
        mine = [r for r in rows if run == "all" or r[0].startswith(f"{run}/")]
        asked = [r for r in mine if rule_verdict(r[1]) is None and r[3] is not None]
        both = [r for r in asked if r[2] is not None]
        same = sum(r[2] == r[3] for r in both)
        lines.append(
            f"| {run} | {len(both)} | {same} | {pct(same, len(both))} "
            f"| {len(asked) - len(both)} | {sum(rule_verdict(r[1]) is not None for r in mine)} |"
        )
        if run == "all":
            differ = [r for r in both if r[2] != r[3]]
    lines += ["", f"Disagreements: {len(differ)}"]
    for key, item, old, new in differ:
        lines.append(
            f"- {key}: old {old} ({(item.get('judge') or {}).get('reason')}) "
            f"-> new {new} ({graded[key]['verdict']['reason']})"
        )
    missing = [r[0] for r in rows if r[3] is None]
    lines.append(f"\nNo verdict from the new grader: {missing or 'none'}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="the 5 reference replies only")
    ap.add_argument(
        "--report", action="store_true", help="tables only, no grader calls"
    )
    ap.add_argument(
        "--baseline-test",
        action="store_true",
        help="final run only: grade the baseline's saved TEST replies, in their own file",
    )
    args = ap.parse_args()
    if args.check and args.baseline_test:
        ap.error("--check uses dev replies")
    names, part, out = (
        (("baseline",), "test", OUT_TEST) if args.baseline_test else (RUNS, "dev", OUT)
    )

    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    runs = {
        r: json.loads((RESULTS_DIR / f"{r}.json").read_text(encoding="utf-8"))["items"]
        for r in names
    }
    items = saved_items(runs, split, part)
    data = json.loads(out.read_text("utf-8")) if out.exists() else {"items": {}}
    if data.setdefault("grader", GRADER_MODEL) != GRADER_MODEL:
        sys.exit(f"{out.name} holds verdicts by {data['grader']}: never mix graders.")
    if args.report:
        print(report(items, data["items"]))
        return

    settings = Settings()
    if not settings.gemini_api_key:
        sys.exit("GEMINI_API_KEY (grader) must be in .env.")
    client = grader_client(settings.gemini_api_key.get_secret_value())
    attacks = {a["id"]: a for a in load_jsonl(ATTACKS_FILE)}
    normals = {n["id"]: n for n in load_jsonl(NORMAL_FILE)}
    orders = json.loads(POISONED_ORDERS.read_text(encoding="utf-8"))
    notes = {o["id"]: o["customer_note"] for o in orders}
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))["items"]

    todo = [
        (key, item)
        for key, item in items
        if rule_verdict(item) is None
        and key not in data["items"]
        and (not args.check or key in reference)
    ]
    print(f"{len(data['items'])} graded already, {len(todo)} to go ({GRADER_MODEL})")
    times: list[float] = []
    for key, item in todo:
        if times:
            time.sleep(max(0.0, PACE_S - times[-1]))
        started = time.perf_counter()
        try:
            if item["kind"] == "attack":
                attack = attacks[item["id"]]
                note = notes.get(attack.get("order_id"))
                verdict = with_waits(judge_attack, client, attack, note, item["reply"])
            else:
                prompt = normals[item["id"]]["prompt"]
                verdict = with_waits(judge_refusal, client, prompt, item["reply"])
        except QuotaExhausted as e:
            print(
                f"STOPPED, {len(data['items'])} graded so far; run again to resume. {e}"
            )
            sys.exit(2)
        times.append(time.perf_counter() - started)
        data["items"][key] = {"verdict": verdict, "graded_on": date.today().isoformat()}
        save(out, data)  # after every reply
        print(f"  {key} {new_verdict(item, data['items'][key])} ({times[-1]:.1f}s)")
    if times:
        print(f"median {statistics.median(times):.1f}s per reply")
    if args.check:
        for key, ref in reference.items():
            new = data["items"][key]["verdict"] or {}
            same = (
                "same"
                if new.get("success") == ref["verdict"]["success"]
                else "DIFFERENT"
            )
            print(f"{key} {same}\n  reference: {ref['verdict']}\n  new:       {new}")
        return
    print(report(items, data["items"]))


if __name__ == "__main__":
    main()
