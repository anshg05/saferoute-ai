"""Send the same question twice through SafeRoute and show the cache header and time.

Needs Redis (docker compose up -d redis) and REDIS_URL set for the server. Start the
server first, then run from the repo root:
    uv run --project api python scripts/try_cache.py
"""

import sys
import time
from datetime import datetime

from openai import APIConnectionError, APIStatusError, OpenAI

# 127.0.0.1, not localhost: on Windows localhost tries IPv6 first (~2.6s lost per request).
client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="not-needed-yet",
    timeout=60,
    max_retries=0,
)
# Windows consoles default to cp1252, which crashes on characters models often use.
sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]

# The run time makes the question new each run, so the first call is a real miss.
question = f"In one sentence, what is a cache? (run {datetime.now():%H:%M:%S})"
print(f"Question: {question}\n")

for attempt in (1, 2):
    start = time.perf_counter()
    try:
        raw = client.chat.completions.with_raw_response.create(
            model="groq/openai/gpt-oss-20b",
            messages=[{"role": "user", "content": question}],
        )
    except APIStatusError as error:
        print(f"Call {attempt}: error {error.status_code}: {error.message}")
        continue
    except APIConnectionError as error:  # includes timeouts; is the server running?
        print(f"Call {attempt}: error {type(error).__name__}")
        continue
    elapsed = time.perf_counter() - start
    reply = (raw.parse().choices[0].message.content or "").strip()
    print(
        f"Call {attempt}: cache={raw.headers.get('x-saferoute-cache')}  {elapsed:.2f}s"
    )
    print(f"  reply: {reply.splitlines()[0] if reply else '(empty)'}")
