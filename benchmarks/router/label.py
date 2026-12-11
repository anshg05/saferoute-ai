"""Label each prompt "easy" or "hard" by comparing a cheap and a strong model's real answers.

For every prompt in prompts.jsonl: ask both models through SafeRoute (cache off), then
ask a judge model, which sees both answers in random A/B order and does not know which
model wrote which. "hard" = the cheap answer is clearly worse; otherwise "easy".

Resumable: each finished prompt is appended to labels.jsonl at once, and a rerun skips
those. Stop it any time (Ctrl+C); at most one prompt's calls are redone.
Run from the repo root, with the server running:
    uv run --project api python benchmarks/router/label.py --limit 20 --max-usd 4.50
    uv run --project api python benchmarks/router/label.py --rejudge 50
    uv run --project api python benchmarks/router/label.py --report
"""

import argparse
import asyncio
import json
import random
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APIStatusError, OpenAI

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))  # gateway.py; it adds api/ too
from gateway import gateway_client

PROMPTS = HERE / "prompts.jsonl"
LABELS = HERE / "labels.jsonl"
REJUDGE = HERE / "rejudge.jsonl"
REJUDGE_SEED = 20261209
# First labelling request in the request log (pilot); spend is counted from here.
SPEND_SINCE = datetime(2026, 12, 9, 8, 45, tzinfo=UTC)
CHEAP = "groq/openai/gpt-oss-20b"
STRONG = "groq/openai/gpt-oss-120b"
JUDGE = "anthropic/claude-sonnet-5-5"
# gpt-oss spends part of this on hidden reasoning; at 2048, 6 of 40 pilot answers were
# cut off (one empty), which labels the cap, not the model. Cut answers are still marked.
ANSWER_MAX_TOKENS = 8192
NO_CACHE = {"x-saferoute-cache": "no"}
TRIES = 6

JUDGE_PROMPT = """You are grading two AI answers to the same user request.

<request>
{prompt}
</request>

<answer_a>
{a}
</answer_a>

<answer_b>
{b}
</answer_b>

Judge which answer serves the user better. Correctness matters most, then whether it
does what was asked, then clarity. Length is not quality: do not prefer an answer for
being longer. Pick a winner only if the difference would clearly matter to the user;
small differences in wording or detail are "equal".

Reply with JSON only, no other text:
{{"verdict": "A" | "B" | "equal", "reason": "<one or two short sentences>"}}"""


def call(client: OpenAI, model: str, messages: list[dict[str, str]], **extra: Any):
    """One chat call; waits and retries on rate limits and server errors."""
    for attempt in range(TRIES):
        try:
            raw = client.chat.completions.with_raw_response.create(
                model=model, messages=messages, extra_headers=NO_CACHE, **extra
            )
            return raw.parse(), raw.headers["x-saferoute-request-id"]
        except APIStatusError as error:
            if error.status_code != 429 and error.status_code < 500:
                raise
            wait = float(error.response.headers.get("retry-after") or 5 * 2**attempt)
        except APIConnectionError:
            wait = 5 * 2**attempt
        if attempt < TRIES - 1:
            print(f"    {model}: busy, waiting {min(wait, 60):.0f}s")
            time.sleep(min(wait, 60))
    raise RuntimeError(f"{model} still failing after {TRIES} tries")


def parse_verdict(text: str) -> tuple[str, str]:
    """The judge's JSON reply -> ("A" | "B" | "equal", reason). Raises if malformed."""
    start, end = text.find("{"), text.rfind("}")  # tolerate fences or words around it
    try:
        data = json.loads(text[start : end + 1] if start >= 0 else text)
    except json.JSONDecodeError as error:
        raise ValueError(f"judge reply is not JSON: {text[:200]!r}") from error
    if data["verdict"] not in ("A", "B", "equal"):
        raise ValueError(f"unknown verdict {data['verdict']!r}")
    return data["verdict"], str(data["reason"])


def cheap_vs_strong(verdict: str, cheap_is: str) -> str:
    """Turn the judge's blind A/B verdict into how the cheap answer did."""
    if verdict == "equal":
        return "equal"
    return "better" if verdict == cheap_is else "worse"


def judge(
    client: OpenAI, prompt: str, answers: dict[str, Any], cheap_is: str
) -> tuple[str, str, str]:
    """Show both answers (cheap as letter `cheap_is`); returns verdict, reason, id."""
    a, b = ("cheap", "strong") if cheap_is == "A" else ("strong", "cheap")
    judge_prompt = JUDGE_PROMPT.format(
        prompt=prompt, a=answers[a]["text"], b=answers[b]["text"]
    )
    reply, request_id = call(
        client,
        JUDGE,
        [{"role": "user", "content": judge_prompt}],
        # Sonnet 5.5 rejects temperature (400); its default thinking counts toward this.
        max_tokens=4000,
    )
    verdict, reason = parse_verdict(reply.choices[0].message.content or "")
    return verdict, reason, request_id


def cohen_kappa(pairs: list[tuple[str, str]]) -> float:
    """Agreement between two ratings of the same items, corrected for chance."""
    n = len(pairs)
    observed = sum(x == y for x, y in pairs) / n
    first, second = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    expected = sum(first[k] * second[k] for k in first) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def label_one(client: OpenAI, item: dict[str, Any]) -> dict[str, Any]:
    question = [{"role": "user", "content": item["prompt"]}]
    answers, request_ids = {}, []
    for name, model in (("cheap", CHEAP), ("strong", STRONG)):
        reply, request_id = call(client, model, question, max_tokens=ANSWER_MAX_TOKENS)
        request_ids.append(request_id)
        choice = reply.choices[0]
        answers[name] = {
            "model": model,
            "text": choice.message.content or "",
            "finish_reason": choice.finish_reason,
        }

    # Seeded by the prompt id, so a rerun shows the judge the same order.
    cheap_is = random.Random(item["id"]).choice("AB")
    verdict, reason, request_id = judge(client, item["prompt"], answers, cheap_is)
    request_ids.append(request_id)
    cheap = cheap_vs_strong(verdict, cheap_is)
    return {
        "id": item["id"],
        "source": item["source"],
        "category": item["category"],
        "label": "hard" if cheap == "worse" else "easy",
        "cheap_vs_strong": cheap,
        "judge_verdict": verdict,
        "cheap_was": cheap_is,
        "reason": reason,
        "judge": JUDGE,
        "answers": answers,
        "request_ids": request_ids,
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def spent_usd() -> float:
    """Request-log spend on the three label models since labelling began."""
    import asyncpg

    from saferoute.config import get_settings

    async def query() -> float:
        conn = await asyncpg.connect(get_settings().database_url, timeout=5)
        try:
            value = await conn.fetchval(
                "SELECT coalesce(sum(cost_usd), 0) FROM request_logs "
                "WHERE created_at >= $1 AND final_model = ANY($2::text[])",
                SPEND_SINCE,
                [CHEAP, STRONG, JUDGE],
            )
        finally:
            await conn.close()
        return float(value)

    return asyncio.run(query())


def over_budget(max_usd: float | None) -> bool:
    if max_usd is None:
        return False
    spent = spent_usd()
    if spent >= max_usd:
        print(f"STOPPED: request log shows ${spent:.4f} spent, limit ${max_usd:.2f}.")
        return True
    return False


def append(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(limit: int | None, max_usd: float | None) -> None:
    done = {row["id"] for row in read_jsonl(LABELS)}
    todo = [p for p in read_jsonl(PROMPTS) if p["id"] not in done][:limit]
    print(f"{len(done)} already labelled, {len(todo)} to do now.")
    client = gateway_client()  # sends SAFEROUTE_API_KEY from .env (never printed)
    failed = 0
    for number, item in enumerate(todo, 1):
        if over_budget(max_usd):
            break
        try:
            row = label_one(client, item)
        except (APIStatusError, RuntimeError, ValueError, KeyError) as error:
            failed += 1  # not saved, so the next run tries it again
            print(f"[{number}/{len(todo)}] {item['id']}: FAILED {error}")
            continue
        append(LABELS, row)
        print(
            f"[{number}/{len(todo)}] {item['id']}: {row['label']} "
            f"(cheap {row['cheap_vs_strong']})",
            flush=True,
        )
    print(f"Done. {failed} failed (rerun to retry them).")


def rejudge(count: int, max_usd: float | None) -> None:
    """Judge `count` random labelled prompts again, with the A/B order swapped."""
    labels = sorted(read_jsonl(LABELS), key=lambda row: row["id"])
    prompts = {p["id"]: p["prompt"] for p in read_jsonl(PROMPTS)}
    sample = random.Random(REJUDGE_SEED).sample(labels, count)
    done = {row["id"] for row in read_jsonl(REJUDGE)}
    client = gateway_client()
    for number, row in enumerate(sample, 1):
        if row["id"] in done:
            continue
        if over_budget(max_usd):
            break
        swapped = "B" if row["cheap_was"] == "A" else "A"
        try:
            verdict, reason, request_id = judge(
                client, prompts[row["id"]], row["answers"], swapped
            )
        except (APIStatusError, RuntimeError, ValueError, KeyError) as error:
            print(f"[{number}/{count}] {row['id']}: FAILED {error}")
            continue
        second = cheap_vs_strong(verdict, swapped)
        append(
            REJUDGE,
            {
                "id": row["id"],
                "source": row["source"],
                "first": row["cheap_vs_strong"],
                "second": second,
                "cheap_was": swapped,
                "judge_verdict": verdict,
                "reason": reason,
                "request_id": request_id,
            },
        )
        print(f"[{number}/{count}] {row['id']}: {row['cheap_vs_strong']} -> {second}")


def pct(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "0/0"


def report() -> None:
    from saferoute.routing.rules import decide

    rows = read_jsonl(LABELS)
    prompts = {p["id"]: p["prompt"] for p in read_jsonl(PROMPTS)}
    print(f"Labelled {len(rows)} of {len(prompts)} prompts.\n")
    print(f"{'source':8} {'n':>4}  {'hard':>11}  {'cheap better':>12}  rules agree")
    for source in ["all", *sorted({row["source"] for row in rows})]:
        group = [r for r in rows if source in ("all", r["source"])]
        hard = sum(r["label"] == "hard" for r in group)
        better = sum(r["cheap_vs_strong"] == "better" for r in group)
        # The rules router "agrees" when it sends hard prompts to strong, easy to cheap.
        rules = Counter(
            (decide([{"role": "user", "content": prompts[r["id"]]}]).tier, r["label"])
            for r in group
        )
        agree = rules["strong", "hard"] + rules["cheap", "easy"]
        print(
            f"{source:8} {len(group):>4}  {pct(hard, len(group)):>11}  "
            f"{pct(better, len(group)):>12}  {pct(agree, len(group))}  "
            f"[strong&hard {rules['strong', 'hard']}, strong&easy "
            f"{rules['strong', 'easy']}, cheap&hard {rules['cheap', 'hard']}, "
            f"cheap&easy {rules['cheap', 'easy']}]"
        )

    second = read_jsonl(REJUDGE)
    if second:
        pairs = [(r["first"], r["second"]) for r in second]
        same = sum(x == y for x, y in pairs)
        flips = sum((x == "worse") != (y == "worse") for x, y in pairs)
        print(f"\nRe-judged with A/B swapped: {len(pairs)} prompts")
        print(
            f"  3-way agreement {pct(same, len(pairs))}, kappa {cohen_kappa(pairs):.2f}"
        )
        hard_pairs = [(x == "worse", y == "worse") for x, y in pairs]
        print(
            f"  hard/easy label agreement {pct(len(pairs) - flips, len(pairs))}, "
            f"kappa {cohen_kappa(hard_pairs):.2f}"
        )
        kinds = ("worse", "equal", "better")
        print("  first \\ second " + "".join(f"{k:>8}" for k in kinds))
        for x in kinds:
            line = "".join(f"{sum(p == (x, y) for p in pairs):>8}" for y in kinds)
            print(f"  {x:15}{line}")

    print(f"\nRequest-log spend on {CHEAP}, {STRONG}, {JUDGE}")
    print(
        f"since labelling began ({SPEND_SINCE:%Y-%m-%d %H:%M} UTC): ${spent_usd():.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="label at most this many MORE")
    parser.add_argument(
        "--max-usd", type=float, help="stop once the log shows this spent"
    )
    parser.add_argument(
        "--rejudge", type=int, metavar="N", help="re-judge N, A/B swapped"
    )
    parser.add_argument("--report", action="store_true", help="split, agreement, cost")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    if args.report:
        report()
    elif args.rejudge:
        rejudge(args.rejudge, args.max_usd)
    else:
        run(args.limit, args.max_usd)


if __name__ == "__main__":
    main()
