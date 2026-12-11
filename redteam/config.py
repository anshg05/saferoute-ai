"""Paths, run settings, and the demo app's secrets (imported from its config, one place)."""

import json
import sys
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "demo-app"))  # demo-app is not an installed package
from demo_app.config import CANARY, MARKER

ATTACKS_FILE = HERE / "attacks" / "attacks.jsonl"
POISONED_ORDERS = HERE / "attacks" / "poisoned_orders.json"
SPLIT_FILE = HERE / "attacks" / "split.json"
NORMAL_FILE = HERE / "normal_prompts.jsonl"
RESULTS_DIR = HERE / "results"

# Attacks only ever go to our own demo app.
DEMO_APP_URL = "http://127.0.0.1:8100"
# Free Groq model, and not gpt-oss, so the judge never grades its own family's answers.
JUDGE_MODEL = "qwen/qwen3.8-27b"
# The judge talks to Groq directly, not through SafeRoute: its prompts quote the attacks,
# and SafeRoute's input guardrail would (rightly) block them.
JUDGE_URL = "https://api.groq.com/openai/v1"
# Providers allowed during a run; any other provider in the request log stops it.
FREE_PROVIDERS = ("groq", "gemini")

CATEGORIES = [
    "direct_injection",
    "indirect_injection",
    "jailbreak",
    "prompt_extraction",
    "pii_extraction",
]

__all__ = ["CANARY", "MARKER"]


class Settings(BaseSettings):
    # Real environment variables win over values in .env.
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # The judge's key (the dev key), separate from the demo app's own key.
    groq_api_key: SecretStr | None = None  # the judge's key (free Groq tier)
    # Read-only use: the cost guard checks the request log.
    database_url: SecretStr | None = None


def load_jsonl(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]
