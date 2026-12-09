"""Send one chat message through SafeRoute to each provider that has a key.

Start the server first, then run from the repo root:
    uv run --project api python scripts/try_saferoute.py

Model names go stale when providers retire them: check them with scripts/list_models.py
and edit MODELS below.
"""

import sys

from gateway import gateway_client  # also puts api/ on the import path
from openai import APIConnectionError, APIStatusError

from saferoute.config import get_settings

MODELS = {
    "groq": "groq/openai/gpt-oss-20b",
    "gemini": "gemini/gemini-3.5-flash-lite",
    "openrouter": "openrouter/google/gemma-4-31b-it:free",
    "anthropic": "anthropic/claude-haiku-5-5",
}

# SafeRoute holds the real provider keys; the app only needs its SafeRoute key.
client = gateway_client()  # sends SAFEROUTE_API_KEY from .env
settings = get_settings()
# Windows consoles default to cp1252, which crashes on characters models often use.
sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]

for provider, model in MODELS.items():
    print(f"\n== {model} ==")
    if not getattr(settings, f"{provider}_api_key"):
        print(f"  skipped: {provider.upper()}_API_KEY is not set")
        continue
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Answer in one sentence."},
                {"role": "user", "content": "What is an API gateway?"},
            ],
        )
    except APIStatusError as error:
        print(f"  error {error.status_code}: {error.message}")
        continue
    except APIConnectionError as error:  # includes timeouts; is the server running?
        print(f"  error: {type(error).__name__}")
        continue
    print("  Model:", completion.model)
    print("  Reply:", completion.choices[0].message.content)
    print("  Tokens:", completion.usage)
