"""Send 3 saferoute-auto requests and show which model answered after fallback.

Start the server with a provider faked as down, then run from the repo root:
    $env:FAULT_INJECT = "groq"; uv run --project api uvicorn saferoute.main:app --app-dir api
    uv run --project api python scripts/try_fallback.py
"""

import sys
import time

from openai import APIConnectionError, APIStatusError, OpenAI

PROMPTS = [
    "What is the capital of Japan?",
    "Name three primary colors.",
    "How many legs does a spider have?",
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

for prompt in PROMPTS:
    print(f"\n> {prompt}")
    start = time.perf_counter()
    try:
        # with_raw_response gives us the HTTP headers as well as the parsed body.
        raw = client.chat.completions.with_raw_response.create(
            model="saferoute-auto",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=100,
        )
    except APIStatusError as error:
        headers = error.response.headers
        print(f"  error {error.status_code}: {error.message}")
        print(f"  fallback: {headers.get('x-saferoute-fallback')}")
        continue
    except APIConnectionError as error:  # includes timeouts; is the server running?
        print(f"  error: {type(error).__name__}")
        continue
    seconds = time.perf_counter() - start
    reply = (raw.parse().choices[0].message.content or "").strip()
    print(f"  model:    {raw.headers.get('x-saferoute-model')}")
    print(f"  fallback: {raw.headers.get('x-saferoute-fallback')}")
    print(f"  time:     {seconds:.2f}s")
    print(f"  reply:    {reply.splitlines()[0] if reply else '(empty)'}")
