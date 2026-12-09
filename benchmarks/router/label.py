"""Label each prompt "easy" or "hard" by comparing a cheap and a strong model's real answers.

For every prompt in prompts.jsonl: ask both models through SafeRoute (cache off), then
ask a judge model, which sees both answers in random A/B order and does not know which
model wrote which. "hard" = the cheap answer is clearly worse; otherwise "easy".

Resumable: each finished prompt is appended to labels.jsonl at once, and a rerun skips
those. Stop it any time (Ctrl+C); at most one prompt's calls are redone.
Run from the repo root, with the server running:
    uv run --project api python benchmarks/router/label.py --limit 20
    uv run --project api python benchmarks/router/label.py --cost
"""

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APIStatusError, OpenAI

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))  # gateway.py; it adds api/ too
from gateway import gateway_client

PROMPTS = HERE / "prompts.jsonl"
LABELS = HERE / "labels.jsonl"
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
    a, b = ("cheap", "strong") if cheap_is == "A" else ("strong", "cheap")
    judge_prompt = JUDGE_PROMPT.format(
        prompt=item["prompt"], a=answers[a]["text"], b=answers[b]["text"]
    )
    reply, request_id = call(
        client,
        JUDGE,
        [{"role": "user", "content": judge_prompt}],
        # Sonnet 5.5 rejects temperature (400); its default thinking counts toward this.
        max_tokens=4000,
    )
    request_ids.append(request_id)
    verdict, reason = parse_verdict(reply.choices[0].message.content or "")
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


def run(limit: int | None) -> None:
    done = {row["id"] for row in read_jsonl(LABELS)}
    todo = [p for p in read_jsonl(PROMPTS) if p["id"] not in done][:limit]
    print(f"{len(done)} already labelled, {len(todo)} to do now.")
    client = gateway_client()  # sends SAFEROUTE_API_KEY from .env (never printed)
    failed = 0
    for number, item in enumerate(todo, 1):
        try:
            row = label_one(client, item)
        except (APIStatusError, RuntimeError, ValueError, KeyError) as error:
            failed += 1  # not saved, so the next run tries it again
            print(f"[{number}/{len(todo)}] {item['id']}: FAILED {error}")
            continue
        with LABELS.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"[{number}/{len(todo)}] {item['id']}: {row['label']} "
            f"(cheap {row['cheap_vs_strong']})"
        )
    print(f"Done. {failed} failed (rerun to retry them).")


async def show_cost() -> None:
    """Split, and the cost of the labelled prompts from the request log."""
    import asyncpg

    from saferoute.config import get_settings

    rows = read_jsonl(LABELS)
    if not rows:
        sys.exit("No labels yet.")
    hard = sum(row["label"] == "hard" for row in rows)
    print(f"{len(rows)} labelled: {hard} hard, {len(rows) - hard} easy")
    ids = [request_id for row in rows for request_id in row["request_ids"]]
    conn = await asyncpg.connect(get_settings().database_url, timeout=5)
    try:
        by_model = await conn.fetch(
            "SELECT final_model, count(*) AS calls, sum(cost_usd) AS usd, "
            "count(*) FILTER (WHERE cost_usd IS NULL) AS unpriced "
            "FROM request_logs WHERE request_id = ANY($1::uuid[]) "
            "GROUP BY final_model ORDER BY usd DESC NULLS LAST",
            ids,
        )
    finally:
        await conn.close()
    total = sum(r["usd"] or 0 for r in by_model)
    for r in by_model:
        print(
            f"  {r['final_model']:32} {r['calls']:>4} calls  ${r['usd'] or 0:.4f}"
            + (f"  ({r['unpriced']} unpriced)" if r["unpriced"] else "")
        )
    found = sum(r["calls"] for r in by_model)
    print(f"  total ${total:.4f} for {len(rows)} prompts ({found}/{len(ids)} logged)")
    print(f"  projected for 500: ${total / len(rows) * 500:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="label at most this many now")
    parser.add_argument("--cost", action="store_true", help="show split and cost")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    if args.cost:
        asyncio.run(show_cost())
    else:
        run(args.limit)


if __name__ == "__main__":
    main()
