"""Send one chat message through SafeRoute to each provider that has a key.

Start the server first, then run from the repo root:
    uv run --project api python scripts/try_saferoute.py

Model names go stale when providers retire them: check them with scripts/list_models.py
and edit MODELS below.
"""

import sys
from pathlib import Path

from openai import APIStatusError, OpenAI

# The api/ package is not installed, so put it on the import path to reuse its config.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))
from saferoute.config import get_settings

MODELS = {
    "groq": "groq/openai/gpt-oss-20b",
    "gemini": "gemini/gemini-flash-latest",
    "openrouter": "openrouter/openrouter/auto",
    "anthropic": "anthropic/claude-haiku-5-5",
}

# SafeRoute holds the real provider keys; apps don't need one yet (per-app keys come later).
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed-yet")
settings = get_settings()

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
    print("  Model:", completion.model)
    print("  Reply:", completion.choices[0].message.content)
    print("  Tokens:", completion.usage)
