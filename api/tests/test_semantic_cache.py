import asyncio
import math
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from saferoute.auth import ApiKey, require_api_key
from saferoute.cache.exact import ExactCache, get_cache
from saferoute.cache.semantic import (
    SemanticCache,
    _vector,
    get_semantic_cache,
    single_turn,
)
from saferoute.config import Settings, get_settings
from saferoute.main import app, get_provider_lookup
from saferoute.providers.base import Provider, ProviderError

THRESHOLD = 0.92

# Each question is a direction (angle in degrees); cosine similarity = cos(angle gap).
ANGLES = {
    "What is the capital of France?": 0.0,
    "Which city is the capital of France?": 10.0,  # cos(10°) = 0.985 -> hit
    "Tell me France's capital city.": 23.07,  # cos(23.07°) ≈ 0.92 -> right at threshold
    "What is the capital of Germany?": 30.0,  # cos(30°) = 0.866 -> miss
    # Very close in meaning-space, but the guard must reject them:
    "How do I convert USD to EUR?": 100.0,
    "How do I convert EUR to USD?": 101.0,  # cos(1°) = 0.9998, word order differs
    "What was the capital of France in 1700?": 2.0,  # numbers differ from the original
}


def vector(text: str) -> list[float]:
    a = math.radians(ANGLES[text])
    return [math.cos(a), math.sin(a)]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.hypot(*a) * math.hypot(*b))


class FakeEmbedder:
    def __init__(self) -> None:
        self.broken = False
        self.calls: list[str] = []

    async def embed(self, text: str) -> list[float]:
        self.calls.append(text)
        if self.broken:
            raise RuntimeError("model failed to load")
        return vector(text)


class FakeStore:
    """In-memory stand-in for PgStore: nearest neighbour by cosine, same filters."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.down = False

    async def find(
        self, model: str, context_hash: str, embedding: list[float], ttl_seconds: int
    ) -> tuple[dict[str, Any], float, str] | None:
        if self.down:
            raise ConnectionRefusedError("postgres is down")
        matches = [
            (r["response"], cosine(r["embedding"], embedding), r["question"])
            for r in self.rows
            if r["model"] == model and r["context_hash"] == context_hash
        ]
        return max(matches, key=lambda m: m[1], default=None)

    async def insert(
        self,
        model: str,
        context_hash: str,
        question: str,
        embedding: list[float],
        response: dict[str, Any],
    ) -> None:
        if self.down:
            raise ConnectionRefusedError("postgres is down")
        self.rows.append(
            {
                "model": model,
                "context_hash": context_hash,
                "question": question,
                "embedding": embedding,
                "response": response,
            }
        )


def answer(text: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
                "logprobs": None,
            }
        ],
    }


class CountingProvider(Provider):
    def __init__(self) -> None:
        self.calls = 0
        self.error: ProviderError | None = None

    async def chat(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> dict[str, Any]:
        self.calls += 1
        if self.error:
            raise self.error
        return answer(f"answer {self.calls}")

    async def stream(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> AsyncIterator[dict[str, Any]]:
        self.calls += 1
        yield {"id": "c", "object": "chat.completion.chunk", "choices": []}


@pytest.fixture
def store() -> FakeStore:
    return FakeStore()


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def provider() -> CountingProvider:
    return CountingProvider()


@pytest.fixture
def semantic(store: FakeStore, embedder: FakeEmbedder) -> SemanticCache:
    return SemanticCache(store, embedder, THRESHOLD, 60)  # type: ignore[arg-type]


@pytest.fixture
def client(semantic: SemanticCache, provider: CountingProvider) -> Iterator[TestClient]:
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None)
    app.dependency_overrides[get_cache] = lambda: ExactCache(
        None, 60
    )  # exact cache off
    app.dependency_overrides[get_semantic_cache] = lambda: semantic
    app.dependency_overrides[get_provider_lookup] = lambda: lambda name: provider
    yield TestClient(app)
    app.dependency_overrides.clear()


def ask(
    client: TestClient,
    question: str,
    system: str | None = None,
    model: str = "groq/m",
    **fields: Any,
) -> Any:
    messages = [{"role": "user", "content": question}]
    if system is not None:
        messages.insert(0, {"role": "system", "content": system})
    body = {"model": model, "messages": messages, **fields}
    return client.post("/v1/chat/completions", json=body)


# --- unit -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        ([{"role": "user", "content": "Hi"}], ("", "Hi")),
        (
            [
                {"role": "system", "content": "Be brief"},
                {"role": "user", "content": "Hi"},
            ],
            ("Be brief", "Hi"),
        ),
        ([], None),
        ([{"role": "user", "content": "a"}, {"role": "user", "content": "b"}], None),
        (
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "user", "content": "And?"},
            ],
            None,
        ),
        ([{"role": "user", "content": [{"type": "text", "text": "Hi"}]}], None),
        (
            [{"role": "developer", "content": "x"}, {"role": "user", "content": "Hi"}],
            None,
        ),
    ],
)
def test_single_turn(
    messages: list[dict[str, Any]], expected: tuple[str, str] | None
) -> None:
    assert single_turn(messages) == expected


def test_vector_text_form() -> None:
    assert _vector([0.5, -1.0, 2e-05]) == "[0.5,-1.0,2e-05]"


def test_threshold_is_inclusive_and_below_is_a_miss(
    semantic: SemanticCache, store: FakeStore
) -> None:
    async def run() -> tuple[Any, Any]:
        query, _ = await semantic.lookup(
            "groq/m",
            [{"role": "user", "content": "What is the capital of France?"}],
            {},
            tenant=1,
        )
        assert query is not None
        await semantic.store_answer(query, answer("Paris"))
        _, at = await semantic.lookup(
            "groq/m",
            [{"role": "user", "content": "Tell me France's capital city."}],
            {},
            tenant=1,
        )
        _, below = await semantic.lookup(
            "groq/m",
            [{"role": "user", "content": "What is the capital of Germany?"}],
            {},
            tenant=1,
        )
        return at, below

    at, below = asyncio.run(run())

    assert at is not None and at.similarity >= THRESHOLD
    assert below is None


# --- endpoint -----------------------------------------------------------------------


def test_reworded_question_is_a_semantic_hit(
    client: TestClient, provider: CountingProvider
) -> None:
    first = ask(client, "What is the capital of France?")
    second = ask(client, "Which city is the capital of France?")

    assert first.headers["x-saferoute-cache"] == "miss"
    assert second.headers["x-saferoute-cache"] == "semantic_hit"
    assert float(second.headers["x-saferoute-similarity"]) == pytest.approx(
        0.9848, abs=1e-4
    )
    assert second.json() == first.json() == answer("answer 1")
    assert second.headers["x-saferoute-model"] == "groq/m"
    assert provider.calls == 1


def test_two_api_keys_never_share_semantic_answers(
    client: TestClient, provider: CountingProvider
) -> None:
    ask(client, "What is the capital of France?")  # key 1 stores an answer
    app.dependency_overrides[require_api_key] = lambda: ApiKey(2, "other app", None)

    other = ask(client, "Which city is the capital of France?")

    assert other.headers["x-saferoute-cache"] == "miss"
    assert provider.calls == 2


def test_different_question_is_a_miss(
    client: TestClient, provider: CountingProvider
) -> None:
    ask(client, "What is the capital of France?")

    response = ask(client, "What is the capital of Germany?")

    assert response.headers["x-saferoute-cache"] == "miss"
    assert "x-saferoute-similarity" not in response.headers
    assert response.json() == answer("answer 2")


@pytest.mark.parametrize(
    "change",
    [
        {"model": "groq/other"},
        {"system": "Answer in French."},
        {"temperature": 0.9},
    ],
)
def test_context_must_match_exactly(
    client: TestClient, provider: CountingProvider, change: dict[str, Any]
) -> None:
    ask(client, "What is the capital of France?", system="Be brief.", temperature=0)
    fields: dict[str, Any] = {"system": "Be brief.", "temperature": 0, **change}

    response = ask(client, "Which city is the capital of France?", **fields)

    assert response.headers["x-saferoute-cache"] == "miss"
    assert provider.calls == 2


def test_exact_cache_is_checked_first(
    semantic: SemanticCache, provider: CountingProvider, embedder: FakeEmbedder
) -> None:
    from test_cache import FakeRedis

    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None)
    exact = ExactCache(FakeRedis(), 60)  # type: ignore[arg-type]
    app.dependency_overrides[get_cache] = lambda: exact
    app.dependency_overrides[get_semantic_cache] = lambda: semantic
    app.dependency_overrides[get_provider_lookup] = lambda: lambda name: provider
    try:
        client = TestClient(app)
        ask(client, "What is the capital of France?")
        response = ask(client, "What is the capital of France?")
    finally:
        app.dependency_overrides.clear()

    assert response.headers["x-saferoute-cache"] == "hit"
    assert len(embedder.calls) == 1  # the exact hit needed no embedding
    assert provider.calls == 1


def test_multi_turn_is_not_cached_semantically(
    client: TestClient, provider: CountingProvider, store: FakeStore
) -> None:
    body = {
        "model": "groq/m",
        "messages": [
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": "Paris."},
            {"role": "user", "content": "What is the capital of France?"},
        ],
    }

    response = client.post("/v1/chat/completions", json=body)

    assert response.headers["x-saferoute-cache"] == "bypass"
    assert store.rows == []


def test_streaming_bypasses_semantic_cache(
    client: TestClient, store: FakeStore, embedder: FakeEmbedder
) -> None:
    response = ask(client, "What is the capital of France?", stream=True)

    assert response.headers["x-saferoute-cache"] == "bypass"
    assert store.rows == [] and embedder.calls == []


def test_errors_are_never_cached(
    client: TestClient, provider: CountingProvider, store: FakeStore
) -> None:
    provider.error = ProviderError(503, b'{"error": {"message": "overloaded"}}')

    response = ask(client, "What is the capital of France?")

    assert response.status_code == 503
    assert store.rows == []


def test_postgres_down_still_answers(client: TestClient, store: FakeStore) -> None:
    store.down = True

    response = ask(client, "What is the capital of France?")

    assert response.status_code == 200
    assert response.headers["x-saferoute-cache"] == "miss"


def test_embedding_failure_still_answers(
    client: TestClient, embedder: FakeEmbedder, store: FakeStore
) -> None:
    embedder.broken = True

    response = ask(client, "What is the capital of France?")

    assert response.status_code == 200
    assert store.rows == []


def test_no_database_url_means_off(
    provider: CountingProvider, embedder: FakeEmbedder
) -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None)
    app.dependency_overrides[get_cache] = lambda: ExactCache(None, 60)
    app.dependency_overrides[get_semantic_cache] = lambda: SemanticCache(
        None,
        embedder,  # type: ignore[arg-type]
        THRESHOLD,
        60,
    )
    app.dependency_overrides[get_provider_lookup] = lambda: lambda name: provider
    try:
        response = ask(TestClient(app), "What is the capital of France?")
    finally:
        app.dependency_overrides.clear()

    assert response.headers["x-saferoute-cache"] == "bypass"
    assert embedder.calls == []


# --- guard and on/off switch --------------------------------------------------


@pytest.mark.parametrize(
    ("original", "reworded"),
    [
        ("How do I convert USD to EUR?", "How do I convert EUR to USD?"),
        ("What is the capital of France?", "What was the capital of France in 1700?"),
    ],
)
def test_guard_rejects_close_but_different_questions(
    client: TestClient, provider: CountingProvider, original: str, reworded: str
) -> None:
    ask(client, original)

    response = ask(client, reworded)

    assert response.headers["x-saferoute-cache"] == "miss"
    assert provider.calls == 2


@pytest.mark.parametrize(
    ("enabled", "database_url", "on"),
    [
        (False, "postgresql://u:p@127.0.0.1:5432/db", False),  # off by default
        (True, None, False),  # no database to use
        (True, "postgresql://u:p@127.0.0.1:5432/db", True),
    ],
)
def test_semantic_cache_needs_flag_and_database(
    enabled: bool, database_url: str | None, on: bool
) -> None:
    settings = Settings(
        _env_file=None, semantic_cache_enabled=enabled, database_url=database_url
    )

    assert (get_semantic_cache(settings).store is not None) == on


def test_semantic_cache_is_off_by_default() -> None:
    assert Settings(_env_file=None).semantic_cache_enabled is False
