import asyncio
from collections.abc import Iterator
from typing import Any

import asyncpg
import pytest
from fastapi.testclient import TestClient

from saferoute import auth
from saferoute.auth import (
    ApiKey,
    KeyStore,
    get_key_store,
    hash_key,
    new_key,
    require_api_key,
)
from saferoute.config import Settings, get_settings
from saferoute.db.migrate import migrate
from saferoute.db.pool import close_pools
from saferoute.main import app, get_provider_lookup
from saferoute.providers.base import Provider

GOOD = new_key()
KEY = ApiKey(7, "demo app", None)
RESPONSE: dict[str, Any] = {"id": "c", "object": "chat.completion", "choices": []}


class FakeStore(KeyStore):
    """Active keys by hash; `down` makes every lookup fail like Postgres would."""

    def __init__(self) -> None:
        super().__init__(None)
        self.keys: dict[str, ApiKey] = {hash_key(GOOD): KEY}
        self.down = False

    async def find(self, key_hash: str) -> ApiKey | None:
        if self.down:
            raise ConnectionRefusedError("postgres is down")
        return self.keys.get(key_hash)


class OkProvider(Provider):
    async def chat(self, model: str, messages: Any, extra: Any) -> dict[str, Any]:
        return RESPONSE

    async def stream(self, model: str, messages: Any, extra: Any) -> Any:
        yield RESPONSE


@pytest.fixture
def store() -> FakeStore:
    return FakeStore()


@pytest.fixture
def client(store: FakeStore) -> Iterator[TestClient]:
    app.dependency_overrides.pop(require_api_key)  # use the real check here
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None)
    app.dependency_overrides[get_key_store] = lambda: store
    app.dependency_overrides[get_provider_lookup] = lambda: lambda name: OkProvider()
    yield TestClient(app)
    app.dependency_overrides.clear()


def ask(client: TestClient, authorization: str | None) -> Any:
    headers = {"authorization": authorization} if authorization is not None else {}
    body = {"model": "groq/m", "messages": [{"role": "user", "content": "Hi"}]}
    return client.post("/v1/chat/completions", json=body, headers=headers)


def test_valid_key_is_accepted(client: TestClient) -> None:
    response = ask(client, f"Bearer {GOOD}")

    assert response.status_code == 200
    assert response.json() == RESPONSE


@pytest.mark.parametrize(
    ("authorization", "code"),
    [
        (None, "missing_api_key"),
        ("", "missing_api_key"),
        (f"Basic {GOOD}", "missing_api_key"),
        ("Bearer ", "missing_api_key"),
        ("Bearer sr_wrong", "invalid_api_key"),
        (f"Bearer {GOOD}x", "invalid_api_key"),
    ],
)
def test_missing_or_wrong_key_is_401_in_openai_format(
    client: TestClient, authorization: str | None, code: str
) -> None:
    response = ask(client, authorization)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    error = response.json()["error"]
    assert error["code"] == code
    assert error["type"] == "invalid_request_error"
    assert GOOD not in response.text


def test_revoked_key_is_401(client: TestClient, store: FakeStore) -> None:
    store.keys.clear()  # what revoking looks like to the lookup

    response = ask(client, f"Bearer {GOOD}")

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"


def test_database_down_is_503_never_allowed(
    client: TestClient, store: FakeStore
) -> None:
    store.down = True

    response = ask(client, f"Bearer {GOOD}")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "auth_unavailable"


def test_no_database_configured_is_503(client: TestClient) -> None:
    app.dependency_overrides[get_key_store] = lambda: KeyStore(None)

    assert ask(client, f"Bearer {GOOD}").status_code == 503


def test_health_needs_no_key(client: TestClient) -> None:
    assert client.get("/health").status_code == 200


def test_new_keys_are_random_and_only_hashes_are_compared() -> None:
    a, b = new_key(), new_key()
    assert a != b and a.startswith("sr_") and len(a) == 3 + 43  # 32 bytes, base64
    assert hash_key(a) == hash_key(a) != hash_key(b)
    assert len(hash_key(a)) == 64 and a not in hash_key(a)


def test_real_postgres_finds_active_keys_and_not_revoked_ones(
    database_url: str,
) -> None:
    async def run() -> tuple[ApiKey | None, ApiKey | None]:
        conn = await asyncpg.connect(database_url)
        try:
            await migrate(conn)
            await conn.execute(
                "INSERT INTO api_keys (name, key_prefix, key_hash, rate_limit_rpm) "
                "VALUES ('live', $1, $2, 30)",
                GOOD[:10],
                hash_key(GOOD),
            )
            active = await KeyStore(database_url).find(hash_key(GOOD))
            await conn.execute("UPDATE api_keys SET revoked_at = now()")
            # A fresh store: no memory cache, so the revocation shows at once.
            revoked = await KeyStore(database_url).find(hash_key(GOOD))
            return active, revoked
        finally:
            await conn.close()
            await close_pools()

    active, revoked = asyncio.run(run())

    assert active is not None and (active.name, active.rate_limit_rpm) == ("live", 30)
    assert revoked is None


# --- KeyStore memory cache --------------------------------------------------------


class FakePool:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.queries = 0

    async def fetchrow(self, sql: str, key_hash: str) -> dict[str, Any] | None:
        self.queries += 1
        return self.rows.get(key_hash)


def test_valid_keys_are_remembered_for_the_ttl_then_rechecked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = FakePool()
    pool.rows[hash_key(GOOD)] = {
        "id": 7,
        "name": "demo app",
        "rate_limit_rpm": 5,
        "injection": "log",
        "pii": "block",
        "leak": "log",
    }
    now = [1000.0]

    async def get_pool(url: str) -> FakePool:
        return pool

    monkeypatch.setattr(auth, "get_pool", get_pool)
    monkeypatch.setattr(auth.time, "monotonic", lambda: now[0])
    store = KeyStore("postgresql://unused")

    async def find() -> ApiKey | None:
        return await store.find(hash_key(GOOD))

    assert asyncio.run(find()) == ApiKey(7, "demo app", 5, "log", "block", "log")
    pool.rows.clear()  # revoked in the database
    assert asyncio.run(find()) is not None  # still remembered: the revocation delay
    assert pool.queries == 1
    now[0] += auth.CACHE_TTL_SECONDS + 1
    assert asyncio.run(find()) is None  # rechecked after the TTL: now refused
    assert pool.queries == 2
