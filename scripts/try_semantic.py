"""Live check of the semantic cache: a question, a reworded version, a different one.

Expected: miss, semantic_hit, miss. Needs SafeRoute with DATABASE_URL set and
SEMANTIC_CACHE_ENABLED=true (it is off by default), e.g. set it in .env and run
docker compose up -d --build api. Run from the repo root:
    uv run --project api python scripts/try_semantic.py
"""

import sys
import time
from datetime import datetime

from openai import APIConnectionError, APIStatusError, OpenAI

QUESTIONS = [
    ("original", "What is the capital city of Australia?"),
    ("reworded", "What's the capital city of Australia?"),
    ("different", "What is the largest city in Australia?"),
]

# 127.0.0.1, not localhost: on Windows localhost tries IPv6 first (~2.6s lost per request).
client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="not-needed-yet",
    timeout=60,
    max_retries=0,
)
# Windows consoles default to cp1252, which crashes on characters models often use.
sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]

# The system prompt is part of the cache context, so the run time gives each run a
# fresh cache group and the first question is a real miss.
system = f"Answer in one short sentence. (run {datetime.now():%H:%M:%S})"
print(f"System: {system}\n")

for label, question in QUESTIONS:
    start = time.perf_counter()
    try:
        raw = client.chat.completions.with_raw_response.create(
            model="groq/openai/gpt-oss-20b",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": question},
            ],
        )
    except APIStatusError as error:
        print(f"{label}: error {error.status_code}: {error.message}")
        continue
    except APIConnectionError as error:  # includes timeouts; is the server running?
        print(f"{label}: error {type(error).__name__}")
        continue
    elapsed = time.perf_counter() - start
    reply = (raw.parse().choices[0].message.content or "").strip()
    print(f"{label:9} {question}")
    print(
        f"  x-saferoute-cache: {raw.headers.get('x-saferoute-cache')}"
        f"  x-saferoute-similarity: {raw.headers.get('x-saferoute-similarity', '-')}"
        f"  time: {elapsed:.2f}s"
    )
    print(f"  reply: {reply.splitlines()[0] if reply else '(empty)'}")
