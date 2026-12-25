"""App API keys: "Authorization: Bearer sr_..." on every /v1 request.

Only SHA-256 hashes are stored. Fails closed: if a key can't be checked (no database
configured, or Postgres down), the request gets a 503, never a pass.
"""

import hashlib
import logging
import secrets
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, Any

from fastapi import Depends, Header

from saferoute.config import Settings, get_settings
from saferoute.db.pool import get_pool

logger = logging.getLogger(__name__)

KEY_PREFIX = "sr_"
PREFIX_LENGTH = 10  # "sr_" + 7 characters: enough to tell keys apart, useless to guess
# Valid keys are remembered this long, so a revoked key can keep working for up to
# this many seconds on a server that saw it recently.
CACHE_TTL_SECONDS = 60.0

# What a key's guardrails do when they find something; the first choice is the default.
# Same values as the CHECK constraints in migration 006.
POLICY_CHOICES = {
    "injection": ("block", "log"),
    "pii": ("mask", "block", "log"),
    "leak": ("block", "log"),
}

FIND_SQL = """
SELECT id, name, rate_limit_rpm, injection, pii, leak FROM api_keys
WHERE key_hash = $1 AND revoked_at IS NULL
"""


@dataclass(frozen=True)
class ApiKey:
    id: int
    name: str
    rate_limit_rpm: int | None  # None: the config default
    injection: str = "block"  # see POLICY_CHOICES
    pii: str = "mask"
    leak: str = "block"


def new_key() -> str:
    """A new key: 32 random bytes (256 bits), URL-safe text."""
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_key(key: str) -> str:
    # A fast hash is enough: the key is random, not a guessable password.
    return hashlib.sha256(key.encode()).hexdigest()


class AuthError(Exception):
    """Turned into an OpenAI-style JSON error by the handler in main.py."""

    def __init__(self, status_code: int, message: str, code: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.code = code

    def body(self) -> dict[str, Any]:
        kind = (
            "invalid_request_error"
            if self.status_code == 401
            else "service_unavailable"
        )
        return {
            "error": {
                "message": self.message,
                "type": kind,
                "param": None,
                "code": self.code,
            }
        }


class KeyStore:
    """Looks keys up in Postgres, remembering valid ones for CACHE_TTL_SECONDS."""

    def __init__(self, database_url: str | None) -> None:
        self.database_url = database_url
        # shortcut: unbounded dict of valid keys only (one entry per real key);
        # move to an LRU if there are ever many thousands of keys.
        self._valid: dict[str, tuple[ApiKey, float]] = {}

    async def find(self, key_hash: str) -> ApiKey | None:
        """The active key with this hash, or None. Raises if the database fails."""
        cached = self._valid.get(key_hash)
        if cached is not None and cached[1] > time.monotonic():
            return cached[0]
        if self.database_url is None:
            raise RuntimeError("DATABASE_URL is not set")
        pool = await get_pool(self.database_url)
        row = await pool.fetchrow(FIND_SQL, key_hash)
        if row is None:  # unknown or revoked; not cached, so a new key works at once
            self._valid.pop(key_hash, None)
            return None
        key = ApiKey(**row)
        self._valid[key_hash] = (key, time.monotonic() + CACHE_TTL_SECONDS)
        return key


@lru_cache  # one store (and its memory cache) per database URL
def _store(database_url: str | None) -> KeyStore:
    return KeyStore(database_url)


def get_key_store(settings: Annotated[Settings, Depends(get_settings)]) -> KeyStore:
    """Dependency, so tests can swap in a fake store."""
    return _store(settings.database_url)


async def require_api_key(
    store: Annotated[KeyStore, Depends(get_key_store)],
    authorization: Annotated[str | None, Header()] = None,
) -> ApiKey:
    """FastAPI dependency: the caller's key, or an AuthError (401 or 503)."""
    scheme, _, key = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not key.strip():
        raise AuthError(
            401,
            "Missing API key. Send 'Authorization: Bearer <your SafeRoute key>'.",
            "missing_api_key",
        )
    try:
        found = await store.find(hash_key(key.strip()))
    # Fail closed: a key we can't check is never accepted.
    except Exception as error:
        logger.warning("API key check failed, refusing request: %r", error)
        raise AuthError(
            503,
            "API keys cannot be checked right now. Try again later.",
            "auth_unavailable",
        ) from error
    if found is None:
        raise AuthError(401, "Invalid or revoked API key.", "invalid_api_key")
    return found
