from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# repo root: api/saferoute/config.py -> parents[2]
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    # Real environment variables win over values in .env.
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    # All optional: a provider without a key fails with a clear error only when used.
    groq_api_key: str | None = None
    gemini_api_key: str | None = None
    openrouter_api_key: str | None = None
    anthropic_api_key: str | None = None
    # Inside Docker, use http://host.docker.internal:11434/v1 to reach Ollama on the host.
    ollama_base_url: str = "http://localhost:11434/v1"
    # Max seconds to wait for a provider (the SDK default is 600s).
    provider_timeout_seconds: float = 30
    # Fallback chains behind the aliases: saferoute-fast uses the cheap chain,
    # saferoute-smart the strong one, saferoute-auto picks a chain per request.
    # Comma-separated provider/model list; the first one answers unless it fails.
    cheap_chain: str = "groq/openai/gpt-oss-20b,gemini/gemini-3.5-flash-lite,anthropic/claude-haiku-5-5"
    strong_chain: str = "groq/openai/gpt-oss-120b,anthropic/claude-sonnet-5-5"
    # How saferoute-auto picks a chain: "classifier" (trained on judged labels,
    # benchmarks/router/train.py) or "rules" (keyword/code/math rules). Classifier won
    # on the held-out test set; numbers and caveats in docs/benchmarks.md.
    router: Literal["rules", "classifier"] = "classifier"
    # Max seconds for a whole chain (all attempts, retries and waits together).
    fallback_budget_seconds: float = Field(default=45, gt=0)
    # Requests per minute per API key, unless the key has its own limit (needs Redis).
    rate_limit_rpm: int = Field(default=60, gt=0)
    # Used by scripts/try_*.py only: the key they send to the gateway (the server
    # never reads it). Create one with scripts/manage_keys.py.
    saferoute_api_key: str | None = None
    # Rupees per US dollar for cost_inr in the request log (each row stores the rate
    # it used). Default: RBI reference rate of 2026-12-08. Update both together.
    usd_inr_rate: float | None = 92.554
    usd_inr_rate_date: str = "2026-12-08"
    # DEV ONLY: comma-separated provider names (e.g. "groq") that fail with 503
    # before any network call, to test fallback. Config only, never per request.
    fault_inject: str = ""
    # Exact response cache. Not set: caching is off (every response says "bypass").
    redis_url: str | None = None
    cache_ttl_seconds: int = 3600
    # Postgres (semantic cache storage now, more later).
    database_url: str | None = None
    # Semantic cache: off by default, because a wrong hit returns a confident wrong
    # answer (see docs/decisions.md). Needs DATABASE_URL too.
    semantic_cache_enabled: bool = False
    # Min cosine similarity to reuse an answer (the guard checks every match too).
    # Picked with benchmarks/tune_semantic.py on the dev pairs; tables in docs/decisions.md.
    semantic_threshold: float = 0.94

    # Input guardrail (saferoute/guardrails/injection.py). Without the model files rules
    # still run and requests are marked guardrail_degraded (docs/decisions.md).
    guardrail_enabled: bool = True
    # Folder holding the DeBERTa ONNX files, mounted into Docker, never baked into the image.
    guardrail_model_dir: str | None = None
    # User/tool text scoring at least this goes to the LLM judge. Picked on DEV only.
    # Models that confirm a flagged request, tried in order when one is rate-limited or
    # out of quota. FREE ones only: anthropic is refused, OpenRouter must be ":free".
    # The red-team grader must not be any of these (redteam/config.py checks it).
    guardrail_judge_models: str = "groq/qwen/qwen3.8-27b,gemini/gemini-3.5-flash-lite"
    guardrail_judge_threshold: float = 0.5
    # <untrusted> text scoring at least this is blocked outright. Picked on DEV only.
    guardrail_untrusted_threshold: float = 0.1

    # Output guardrail + PII masking (guardrails/output.py, guardrails/pii.py).
    output_guardrail_enabled: bool = True
    # Replace emails/phones/Aadhaar/PAN the user typed with placeholders before the
    # provider sees them, and restore them in the reply (non-streaming requests only).
    pii_masking_enabled: bool = True
    # A reply that copies this many words in a row from the system text is blocked.
    # Picked on the red-team DEV split only.
    output_leak_words: int = Field(default=40, ge=8)
    # Per app (the API key's name): domains its replies may link to, as JSON, e.g.
    # {"demo-app": ["quorvane.example"]}. An app with no entry is not URL-checked.
    output_url_allowlist: dict[str, list[str]] = {}

    @field_validator("guardrail_judge_models")
    @classmethod
    def _judges_are_free(cls, value: str) -> str:
        models = _split(value)
        if not models:
            raise ValueError("needs at least one provider/model")
        for m in models:
            provider = m.split("/", 1)[0]
            if provider == "anthropic" or (
                provider == "openrouter" and not m.endswith(":free")
            ):
                raise ValueError(f"judge model {m!r} may not be a paid model")
        return value

    @property
    def guardrail_judge_models_list(self) -> tuple[str, ...]:
        return _split(self.guardrail_judge_models)

    @field_validator("cheap_chain", "strong_chain")
    @classmethod
    def _chain_not_empty(cls, value: str) -> str:
        if not _split(value):
            raise ValueError("needs at least one provider/model")
        return value

    @property
    def cheap_models(self) -> tuple[str, ...]:
        return _split(self.cheap_chain)

    @property
    def strong_models(self) -> tuple[str, ...]:
        return _split(self.strong_chain)

    @property
    def faulty_providers(self) -> frozenset[str]:
        return frozenset(_split(self.fault_inject))


def _split(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()
