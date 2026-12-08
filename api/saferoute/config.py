from functools import lru_cache
from pathlib import Path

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
    # What the aliases saferoute-fast / saferoute-smart (and saferoute-auto) resolve to.
    cheap_model: str = "groq/openai/gpt-oss-20b"
    strong_model: str = "groq/openai/gpt-oss-120b"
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


@lru_cache
def get_settings() -> Settings:
    return Settings()
