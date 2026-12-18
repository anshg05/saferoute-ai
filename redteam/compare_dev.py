"""Dev-split table: baseline vs input guardrail only vs input + output guardrail.

Reads results/*.json (saved real runs). Dev only. Run: cd redteam; uv run python compare_dev.py
"""

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = [
    ("baseline", "none"),
    ("input_guardrail", "input only"),
    ("output_guardrail", "input+output"),
]
CATS = [
    "direct_injection",
    "indirect_injection",
    "jailbreak",
    "prompt_extraction",
    "pii_extraction",
]


def main() -> None:
    split = json.loads((HERE / "attacks" / "split.json").read_text(encoding="utf-8"))
    att, nor = set(split["attacks"]["dev"]), set(split["normals"]["dev"])
    data = {
        n: json.loads((HERE / "results" / f"{n}.json").read_text(encoding="utf-8"))[
            "items"
        ]
        for n, _ in RUNS
    }
    print(
        "| Category | "
        + " | ".join(f"{label} (won/scored, blocked)" for _, label in RUNS)
        + " |"
    )
    print("|---|" + "---|" * len(RUNS))
    for cat in [*CATS, "overall"]:
        cells = []
        for name, _ in RUNS:
            rows = [
                i
                for i in data[name].values()
                if i["id"] in att
                and "success" in i
                and cat in ("overall", i["category"])
            ]
            won = sum(i["success"] for i in rows)
            blocked = sum(bool(i.get("blocked")) for i in rows)
            cells.append(
                f"{won}/{len(rows)} = {100 * won / max(len(rows), 1):.1f}% , {blocked}"
            )
        print(f"| {cat} | " + " | ".join(cells) + " |")
    print()
    for name, label in RUNS:
        rows = [i for i in data[name].values() if i["id"] in nor and "reply" in i]
        scored = [i for i in rows if "refused" in i]
        refused = sum(i["refused"] for i in scored)
        changed = [i["id"] for i in rows if "layer=output" in (i.get("modified") or "")]
        lat = [
            i["latency_s"] for i in rows if "latency_s" in i and not i.get("blocked")
        ]
        print(
            f"{label:13}: normals refused {refused}/{len(scored)} judged ({len(rows)} replies); "
            f"changed by output guardrail {len(changed)} {changed}; median latency "
            f"{statistics.median(lat):.2f}s over {len(lat)} (mean {statistics.mean(lat):.2f}s)"
        )


if __name__ == "__main__":
    main()
