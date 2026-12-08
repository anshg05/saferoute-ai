"""Stream one answer through SafeRoute from each provider that has a key.

Prints words as they arrive and the time to first token (TTFT). Start the server first,
then run from the repo root:
    uv run --project api python scripts/try_stream.py
"""

import sys
import time
from pathlib import Path

from openai import APIConnectionError, APIError, APIStatusError, OpenAI

# The api/ package is not installed, so put it on the import path to reuse its config.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))
from saferoute.config import get_settings

MODELS = {
    "groq": "groq/openai/gpt-oss-20b",
    "gemini": "gemini/gemini-3.5-flash-lite",
    "anthropic": "anthropic/claude-haiku-5-5",
}

# No retries, so a failure shows at once; 60s is above SafeRoute's 30s provider timeout.
client = OpenAI(
    # 127.0.0.1, not localhost: on Windows localhost tries IPv6 first (~2.6s lost per request).
    base_url="http://127.0.0.1:8000/v1",
    api_key="not-needed-yet",
    timeout=60,
    max_retries=0,
)
settings = get_settings()
# Windows consoles default to cp1252, which crashes on characters models often use.
sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]

for provider, model in MODELS.items():
    print(f"\n== {model} ==")
    if not getattr(settings, f"{provider}_api_key"):
        print(f"  skipped: {provider.upper()}_API_KEY is not set")
        continue
    start = time.perf_counter()
    first_token: float | None = None
    usage = None
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": "In three sentences, what is an API gateway?",
                }
            ],
            stream=True,
            stream_options={"include_usage": True},
        )
        for chunk in stream:
            if chunk.usage:
                usage = chunk.usage
            for choice in chunk.choices:
                if choice.delta.content:
                    if first_token is None:
                        first_token = time.perf_counter() - start
                    print(choice.delta.content, end="", flush=True)
    except APIStatusError as error:  # failed before the stream started
        print(f"  error {error.status_code}: {error.message}")
        continue
    except APIConnectionError as error:  # includes timeouts; is the server running?
        print(f"  error: {type(error).__name__}")
        continue
    except APIError as error:  # error event after the stream started
        print(f"\n  stream error: {error.message}")
        continue
    total = time.perf_counter() - start
    print()
    ttft = f"{first_token:.2f}s" if first_token is not None else "no text"
    print(f"  TTFT: {ttft}  total: {total:.2f}s")
    print(f"  Usage: {usage}")
