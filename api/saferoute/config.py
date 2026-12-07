from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# repo root: api/saferoute/config.py -> parents[2]
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    # Real environment variables win over values in .env.
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    groq_api_key: str


@lru_cache
def get_settings() -> Settings:
    return Settings()
