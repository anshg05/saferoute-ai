"""List the models your keys can use on Groq, Gemini and OpenRouter. Keys are never printed.

Run from the repo root (reads keys from .env, like the server):
    uv run --project api python scripts/list_models.py
"""

import sys
from pathlib import Path

from openai import APIError, OpenAI

# The api/ package is not installed, so put it on the import path to reuse its config.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))
from saferoute.config import get_settings
from saferoute.providers.openai_compat import BASE_URLS

settings = get_settings()
for provider, base_url in BASE_URLS.items():
    key = getattr(settings, f"{provider}_api_key")
    print(f"\n== {provider} ==")
    if not key:
        print(f"  skipped: {provider.upper()}_API_KEY is not set")
        continue
    try:
        models = OpenAI(base_url=base_url, api_key=key).models.list()
    except APIError as error:
        # Only the error type and status: some providers echo part of the key in messages.
        print(f"  failed: {type(error).__name__} {getattr(error, 'status_code', '')}")
        continue
    # Gemini lists ids as "models/<name>"; chat completions take the bare name.
    for model_id in sorted(m.id.removeprefix("models/") for m in models):
        print(f"  {provider}/{model_id}")
