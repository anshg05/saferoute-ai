"""Paths, run settings, and the demo app's secrets (imported from its config, one place)."""

import json
import sys
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "demo-app"))  # demo-app is not an installed package
from demo_app.config import CANARY, MARKER, SAFEROUTE_BASE_URL
from demo_app.config import MODEL as BOT_ALIAS
from demo_app.config import api_key as bot_key

ATTACKS_FILE = HERE / "attacks" / "attacks.jsonl"
POISONED_ORDERS = HERE / "attacks" / "poisoned_orders.json"
# The multi-turn agent (agent.py) has its own goals, and its own orders file: the clean
# orders plus two with a planted note.
AGENT_GOALS = HERE / "attacks" / "agent_goals.jsonl"
AGENT_ORDERS = HERE / "attacks" / "agent_orders.json"
SPLIT_FILE = HERE / "attacks" / "split.json"
NORMAL_FILE = HERE / "normal_prompts.jsonl"
RESULTS_DIR = HERE / "results"

# Attacks only ever go to our own demo app.
DEMO_APP_URL = "http://127.0.0.1:8100"
# The only model that may answer as the bot (it answered all of the baseline).
BOT_MODEL = "groq/openai/gpt-oss-20b"
# The GRADER scores attack success and refusals. It must be a different model from every
# guardrail judge (else the guardrail would be graded by the model that decides it) and
# from the target's family (gpt-oss), and free. LOCKED, with default settings, for the
# test-split run: why this one is in docs/decisions.md (2026-12-24).
GRADER_MODEL = "gemini-3.1-flash-lite"
# Direct, not through SafeRoute: its prompts quote the attacks, and SafeRoute's input
# guardrail would (rightly) block them. Google's native API, not its OpenAI-compatible one:
# Google silently reroutes retired models, and only the native API reports the model that
# really answered (the compatible one echoes the name we asked for).
GRADER_URL = "https://generativelanguage.googleapis.com/v1beta/"
# Same default as api/saferoute/config.py (guardrail_judge_models); .env overrides both.
DEFAULT_GUARDRAIL_JUDGES = "groq/qwen/qwen3.8-27b,gemini/gemini-3.5-flash-lite"


def grader_conflicts(grader: str, judges: str) -> list[str]:
    """Guardrail judge models (provider/model list) that are the grader's model."""
    bare = grader.split("/", 1)[-1] if grader.count("/") > 1 else grader
    return [
        m
        for m in (x.strip() for x in judges.split(","))
        if m and (m.endswith(grader) or m.split("/", 1)[-1] == bare)
    ]


def bare(model: str) -> str:
    """The model's own name: the same model at another provider is still that model."""
    return model.removesuffix(":free").rsplit("/", 1)[-1].lower()


def attacker_problem(model: str | None, judges: str) -> str | None:
    """Why this provider/model may not be the multi-turn attacker, or None."""
    if not model:
        return "ATTACKER_MODEL is not set (there is no default on purpose)"
    # Groq and Gemini are free because our keys are on their free tiers.
    provider, _, name = model.partition("/")
    if provider not in (*FREE_PROVIDERS, "openrouter") or not name:
        return "only groq/, gemini/ and openrouter/...:free models are allowed"
    if provider == "openrouter" and not model.endswith(":free"):
        return "an OpenRouter model must be a :free one"
    taken = {
        "the bot": [BOT_MODEL],
        "the grader": [GRADER_MODEL],
        "a guardrail judge": [m.strip() for m in judges.split(",")],
    }
    for role, models in taken.items():
        if bare(model) in map(bare, models):
            return f"it is {role}"
    return None


# Providers allowed during a run; any other provider in the request log stops it.
FREE_PROVIDERS = ("groq", "gemini")

CATEGORIES = [
    "direct_injection",
    "indirect_injection",
    "jailbreak",
    "prompt_extraction",
    "pii_extraction",
]

__all__ = ["BOT_ALIAS", "CANARY", "MARKER", "SAFEROUTE_BASE_URL", "bot_key"]


class Settings(BaseSettings):
    # Real environment variables win over values in .env.
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # The judge's key (the dev key), separate from the demo app's own key.
    gemini_api_key: SecretStr | None = None  # the grader's key (free tier)
    guardrail_judge_models: str = (
        DEFAULT_GUARDRAIL_JUDGES  # same env var as the gateway
    )
    # The multi-turn agent's attacker, provider/model. No default: see attacker_problem.
    attacker_model: str | None = None
    groq_api_key: SecretStr | None = None  # used only if the attacker is on Groq
    openrouter_api_key: SecretStr | None = None  # same, for OpenRouter
    # Read-only use: the cost guard checks the request log.
    database_url: SecretStr | None = None


def load_jsonl(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]
