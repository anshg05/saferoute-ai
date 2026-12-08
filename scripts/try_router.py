"""Send six varied prompts with model "saferoute-auto" and show where each was routed.

Start the server first, then run from the repo root:
    uv run --project api python scripts/try_router.py
"""

import sys

from openai import APIConnectionError, APIStatusError, OpenAI

PROMPTS = [
    "What is the capital of Japan?",
    "Write a haiku about the sea.",
    "Why does this crash?\n```python\nnums = [1, 2]\nprint(nums[2])\n```",
    "Solve for x: 3x + 7 = 22",
    "Compare REST and GraphQL for a mobile app backend.",
    "Explain step by step how a TCP handshake works.",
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
    print(f"\n> {prompt.splitlines()[0]}")
    try:
        # with_raw_response gives us the HTTP headers as well as the parsed body.
        raw = client.chat.completions.with_raw_response.create(
            model="saferoute-auto",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
        )
    except APIStatusError as error:
        route = error.response.headers.get("x-saferoute-route")
        print(f"  route: {route}  error {error.status_code}: {error.message}")
        continue
    except APIConnectionError as error:  # includes timeouts; is the server running?
        print(f"  error: {type(error).__name__}")
        continue
    completion = raw.parse()
    reply = (completion.choices[0].message.content or "").strip()
    print(f"  route: {raw.headers.get('x-saferoute-route')}")
    print(f"  model: {raw.headers.get('x-saferoute-model')}")
    print(f"  reply: {reply.splitlines()[0] if reply else '(empty)'}")
