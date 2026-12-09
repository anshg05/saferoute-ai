"""Send requests quickly with your key and show where the per-minute limit refuses them.

Start the server with a small limit (only keys without their own limit use it), then
run from the repo root:
    $env:RATE_LIMIT_RPM = "3"; uv run --project api uvicorn saferoute.main:app --app-dir api
    uv run --project api python scripts/try_ratelimit.py
"""

import sys
import time

from gateway import gateway_client
from openai import APIConnectionError, APIStatusError

REQUESTS = 5

client = gateway_client()  # sends SAFEROUTE_API_KEY from .env
sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]

# The limit counts per clock minute: start at the top of a fresh minute so requests
# from earlier runs don't count, and all of these land in the same window.
wait = 60 - time.time() % 60
print(f"Waiting {wait:.0f}s for a fresh minute...\n")
time.sleep(wait + 0.2)

for number in range(1, REQUESTS + 1):
    start = time.perf_counter()
    try:
        # The same question each time: after the first, the cache answers, so this
        # costs almost nothing. Cache hits still count toward the limit.
        raw = client.chat.completions.with_raw_response.create(
            model="saferoute-fast",
            messages=[{"role": "user", "content": "Reply with the word OK."}],
            max_tokens=20,
        )
        status, headers, note = 200, raw.headers, raw.headers.get("x-saferoute-cache")
    except APIStatusError as error:
        status, headers, note = error.status_code, error.response.headers, error.message
    except APIConnectionError as error:  # includes timeouts; is the server running?
        print(f"#{number}: error {type(error).__name__}")
        continue
    print(
        f"#{number}: {status}  limit={headers.get('x-ratelimit-limit')}  "
        f"remaining={headers.get('x-ratelimit-remaining')}  "
        f"retry-after={headers.get('retry-after')}  "
        f"{time.perf_counter() - start:.2f}s  {note}"
    )
