"""Semantic cache: answer a reworded single-turn question with a stored answer.

Only [system?, user] requests. A stored answer is reused when the routed model and
the context (system prompt + output-affecting fields) are identical and the user
questions' embeddings are close enough (cosine similarity >= threshold).
Fails open: embedding or Postgres problems are logged and treated as a miss.
"""

import asyncio
import json
import logging
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, Any

import asyncpg
from fastapi import Depends
from fastembed import TextEmbedding

from saferoute.cache.exact import fingerprint, output_fields
from saferoute.cache.guard import reject_reason
from saferoute.config import Settings, get_settings

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384  # output size of bge-small-en-v1.5
# A cache that makes requests wait is worse than no cache.
DB_TIMEOUT_SECONDS = 1.0

# Created on startup if missing (no migration tool yet).
SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS semantic_cache (
    id bigserial PRIMARY KEY,
    model text NOT NULL,
    context_hash text NOT NULL,
    embedding vector({EMBEDDING_DIM}) NOT NULL,
    response jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS semantic_cache_lookup
    ON semantic_cache (model, context_hash, created_at);
-- The guard compares questions. Rows from before this column have '' and never match.
ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS question text NOT NULL DEFAULT '';
"""

# shortcut: exact nearest-neighbour scan within one (model, context) group, no vector
# index (HNSW), and expired rows are never deleted; add both when the table grows large.
FIND_SQL = """
SELECT response, question, 1 - (embedding <=> $1::vector) AS similarity
FROM semantic_cache
WHERE model = $2 AND context_hash = $3 AND question <> ''
  AND created_at > now() - make_interval(secs => $4)
ORDER BY embedding <=> $1::vector
LIMIT 1
"""

INSERT_SQL = """
INSERT INTO semantic_cache (model, context_hash, question, embedding, response)
VALUES ($1, $2, $3, $4::vector, $5::jsonb)
"""


def single_turn(messages: list[dict[str, Any]]) -> tuple[str, str] | None:
    """(system prompt, user question) for [system?, user] text messages, else None."""
    roles = [m.get("role") for m in messages]
    if roles == ["user"]:
        system, question = "", messages[0].get("content")
    elif roles == ["system", "user"]:
        system, question = messages[0].get("content"), messages[1].get("content")
    else:
        return None
    if not isinstance(system, str) or not isinstance(question, str):
        return None  # shortcut: content-part lists are not cached semantically yet
    return system, question


def _vector(embedding: list[float]) -> str:
    """pgvector's text form, e.g. '[0.1,0.2]' (cast with ::vector in SQL)."""
    return "[" + ",".join(map(str, embedding)) + "]"


class Embedder:
    """fastembed model, loaded on first use (downloads ~130 MB the first time)."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model: TextEmbedding | None = None
        self._load_lock = threading.Lock()

    def _embed_sync(self, text: str) -> list[float]:
        with self._load_lock:
            if self._model is None:
                self._model = TextEmbedding(self.model_name)
        return next(iter(self._model.embed([text]))).tolist()

    async def embed(self, text: str) -> list[float]:
        # CPU work: run in a thread so other requests are not blocked meanwhile.
        return await asyncio.to_thread(self._embed_sync, text)


class PgStore:
    """Postgres + pgvector storage. Creates the schema on first connect."""

    def __init__(self, url: str) -> None:
        self.url = url
        self._pool: asyncpg.Pool | None = None
        self._lock = asyncio.Lock()

    async def _get_pool(self) -> asyncpg.Pool:
        if self._pool is None:
            async with self._lock:
                if self._pool is None:
                    conn = await asyncpg.connect(self.url, timeout=DB_TIMEOUT_SECONDS)
                    try:
                        await conn.execute(SCHEMA)
                    finally:
                        await conn.close()
                    self._pool = await asyncpg.create_pool(
                        self.url,
                        min_size=1,
                        max_size=5,
                        timeout=DB_TIMEOUT_SECONDS,
                        command_timeout=DB_TIMEOUT_SECONDS,
                    )
        return self._pool

    async def setup(self) -> None:
        await self._get_pool()

    async def find(
        self, model: str, context_hash: str, embedding: list[float], ttl_seconds: int
    ) -> tuple[dict[str, Any], float, str] | None:
        """Nearest stored (response, similarity, question), or None."""
        pool = await self._get_pool()
        row = await pool.fetchrow(
            FIND_SQL, _vector(embedding), model, context_hash, float(ttl_seconds)
        )
        if row is None:
            return None
        return json.loads(row["response"]), float(row["similarity"]), row["question"]

    async def insert(
        self,
        model: str,
        context_hash: str,
        question: str,
        embedding: list[float],
        response: dict[str, Any],
    ) -> None:
        pool = await self._get_pool()
        await pool.execute(
            INSERT_SQL,
            model,
            context_hash,
            question,
            _vector(embedding),
            json.dumps(response),
        )


@dataclass(frozen=True)
class SemanticQuery:
    """A cacheable request, embedded once and used for both lookup and store."""

    model: str
    context_hash: str
    question: str
    embedding: list[float]


@dataclass(frozen=True)
class SemanticHit:
    response: dict[str, Any]
    similarity: float


class SemanticCache:
    def __init__(
        self,
        store: PgStore | None,  # None: semantic caching is off (DATABASE_URL not set)
        embedder: Embedder,
        threshold: float,
        ttl_seconds: int,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds

    async def lookup(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> tuple[SemanticQuery | None, SemanticHit | None]:
        """Returns (query to store later or None if not cacheable, hit or None)."""
        turn = single_turn(messages)
        if self.store is None or turn is None:
            return None, None
        system, question = turn
        try:
            embedding = await self.embedder.embed(question)
        # Fail open: an embedding problem is a miss, never a failed request.
        except Exception as error:  # noqa: BLE001
            logger.warning("embedding failed, skipping semantic cache: %r", error)
            return None, None
        # Everything except the user's wording must match exactly.
        context = fingerprint({"system": system, "fields": output_fields(extra)})
        query = SemanticQuery(model, context, question, embedding)
        try:
            found = await self.store.find(model, context, embedding, self.ttl_seconds)
        # Fail open: Postgres down or slow is a miss.
        except Exception as error:  # noqa: BLE001
            logger.warning("semantic cache lookup failed: %r", error)
            return query, None
        if found is None or found[1] < self.threshold:
            return query, None
        response, similarity, cached_question = found
        # Close in meaning is not enough: numbers, negation and word order must agree.
        # shortcut: only the nearest match is checked; a rejected one is a miss.
        reason = reject_reason(question, cached_question)
        if reason is not None:
            # Warning level so it shows before logging is configured (telemetry task).
            logger.warning(
                "semantic match rejected (%s, similarity %.4f): %r vs cached %r",
                reason,
                similarity,
                question,
                cached_question,
            )
            return query, None
        return query, SemanticHit(response, similarity)

    async def store_answer(
        self, query: SemanticQuery, response: dict[str, Any]
    ) -> None:
        if self.store is None:
            return
        try:
            await self.store.insert(
                query.model,
                query.context_hash,
                query.question,
                query.embedding,
                response,
            )
        # Fail open: the answer is still returned, just not stored.
        except Exception as error:  # noqa: BLE001
            logger.warning("semantic cache store failed: %r", error)

    async def warm_up(self) -> None:
        """Create the schema and load the model at startup, so requests don't wait."""
        if self.store is None:
            return
        try:
            await self.store.setup()
            await self.embedder.embed("warm up")
        except Exception as error:  # noqa: BLE001
            logger.warning(
                "semantic cache warm-up failed, will retry on use: %r", error
            )


@lru_cache  # one model in memory for the whole process
def _embedder() -> Embedder:
    return Embedder()


@lru_cache  # one connection pool per URL
def _store(url: str) -> PgStore:
    return PgStore(url)


def get_semantic_cache(
    settings: Annotated[Settings, Depends(get_settings)],
) -> SemanticCache:
    """Dependency, so tests can swap in a fake store and embedder."""
    on = settings.semantic_cache_enabled and settings.database_url
    store = _store(settings.database_url) if on else None
    return SemanticCache(
        store, _embedder(), settings.semantic_threshold, settings.cache_ttl_seconds
    )
