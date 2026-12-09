"""The OpenAI client the try_*.py scripts use to call SafeRoute with your app key."""

import sys
from pathlib import Path

from openai import OpenAI

# The api/ package is not installed, so put it on the import path to reuse its config.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))
from saferoute.config import get_settings

CREATE_KEY = "uv run --project api python scripts/manage_keys.py create --name dev"


def gateway_client() -> OpenAI:
    """Reads SAFEROUTE_API_KEY from .env (never printed)."""
    key = get_settings().saferoute_api_key
    if not key:
        sys.exit(
            f"SAFEROUTE_API_KEY is not set in .env. Create a key with:\n  {CREATE_KEY}"
        )
    return OpenAI(
        # 127.0.0.1, not localhost: on Windows localhost tries IPv6 first (~2.6s lost).
        base_url="http://127.0.0.1:8000/v1",
        api_key=key,
        # Above SafeRoute's 30s provider timeout; no retries, so a failure shows at once.
        timeout=60,
        max_retries=0,
    )
