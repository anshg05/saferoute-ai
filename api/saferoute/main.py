import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from saferoute.cache.exact import ExactCache, cache_key, get_cache
from saferoute.cache.semantic import SemanticCache, get_semantic_cache
from saferoute.config import Settings, get_settings
from saferoute.providers.base import Provider, ProviderError
from saferoute.providers.fault import FaultyProvider
from saferoute.providers.registry import ProviderNotAvailable, get_provider, split_model
from saferoute.routing.fallback import ChainFailed, run_chain
from saferoute.routing.router import UnknownAlias, route

# A stream after its first chunk is read: (first chunk or None, the rest).
Stream = tuple[dict[str, Any] | None, AsyncIterator[dict[str, Any]]]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    if settings.faulty_providers:
        logger.warning(
            "!!! FAULT_INJECT is ON: %s will fail with 503 on every request. "
            "Dev/testing only; never set it in production. !!!",
            ", ".join(sorted(settings.faulty_providers)),
        )
    # Create the semantic cache table and load the embedding model before serving.
    await get_semantic_cache(settings).warm_up()
    yield


app = FastAPI(title="SafeRoute AI", lifespan=lifespan)
logger = logging.getLogger(__name__)


class ChatCompletionRequest(BaseModel):
    """OpenAI chat completions request. Unknown fields (temperature, etc.) pass through."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[dict[str, Any]]
    stream: bool = False


def get_provider_lookup() -> Callable[[str], Provider]:
    """Dependency, so tests can swap in fake providers."""
    return get_provider


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/chat/completions", response_model=None)
async def chat_completions(
    request: ChatCompletionRequest,
    lookup: Annotated[Callable[[str], Provider], Depends(get_provider_lookup)],
    settings: Annotated[Settings, Depends(get_settings)],
    cache: Annotated[ExactCache, Depends(get_cache)],
    semantic: Annotated[SemanticCache, Depends(get_semantic_cache)],
    response: Response,
    # Clients send "x-saferoute-cache: no" to skip the cache for one request.
    x_saferoute_cache: Annotated[str | None, Header()] = None,
) -> dict[str, Any] | Response:
    try:
        chosen = route(
            request.model,
            request.messages,
            settings.cheap_models,
            settings.strong_models,
        )
    except UnknownAlias as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    # Show what the gateway did without touching the OpenAI-format body.
    headers = {"x-saferoute-model": chosen.model, "x-saferoute-route": chosen.label}
    extra = request.model_dump(exclude_unset=True, exclude={"model", "messages"})

    # shortcut: streaming skips the cache; replaying a cached answer as chunks comes later.
    use_cache = not request.stream and x_saferoute_cache != "no"
    key = None
    if use_cache and cache.enabled:
        # Key on the model after routing: what will actually answer, not the alias.
        key = cache_key(chosen.model, request.messages, extra)
        cached = await cache.get(key)
        if cached is not None:
            response.headers.update({**headers, "x-saferoute-cache": "hit"})
            return cached
    # Exact first (cheap, always right), then semantic (reworded single-turn questions).
    semantic_query = None
    if use_cache:
        semantic_query, hit = await semantic.lookup(
            chosen.model, request.messages, extra
        )
        if hit is not None:
            response.headers.update(
                {
                    **headers,
                    "x-saferoute-cache": "semantic_hit",
                    "x-saferoute-similarity": f"{hit.similarity:.4f}",
                }
            )
            return hit.response
    headers["x-saferoute-cache"] = "miss" if key or semantic_query else "bypass"

    def provider_for(name: str) -> Provider:
        # Fault injection comes from config only; nothing in the request can turn it on.
        if name in settings.faulty_providers:
            return FaultyProvider(name)
        return lookup(name)

    async def chat(full_model: str) -> dict[str, Any]:
        provider_name, model = split_model(full_model)
        return await provider_for(provider_name).chat(model, request.messages, extra)

    async def open_stream(full_model: str) -> Stream:
        provider_name, model = split_model(full_model)
        chunks = provider_for(provider_name).stream(model, request.messages, extra)
        # Wait for the first chunk: until then a failure can still be a normal HTTP
        # error, and the chain can still fall back to the next model.
        return await anext(chunks, None), chunks

    try:
        if not request.stream:
            done = await run_chain(
                chosen.models, chat, settings.fallback_budget_seconds
            )
        else:
            opened = await run_chain(
                chosen.models, open_stream, settings.fallback_budget_seconds
            )
    except ChainFailed as failed:
        headers.update(_fallback_headers(failed.attempts))
        if isinstance(failed.error, ProviderNotAvailable):
            raise HTTPException(
                status_code=400, detail=str(failed.error), headers=headers
            ) from failed
        # Pass the provider's error (e.g. 401 bad key, 429 rate limit) through unchanged.
        return Response(
            content=failed.error.body,
            status_code=failed.error.status_code,
            media_type="application/json",
            headers=headers,
        )

    if not request.stream:
        headers.update(_fallback_headers(done.attempts, done.model))
        # Only successful answers get here; errors raise above and are never cached.
        # A fallback model's answer is not cached either: the key names the first
        # choice, and a hit would keep serving the backup's answer after recovery.
        if done.model == chosen.model:
            if key:
                await cache.set(key, done.value)
            if semantic_query:
                await semantic.store_answer(semantic_query, done.value)
        response.headers.update(headers)  # applies because we return a plain dict
        return done.value
    headers.update(_fallback_headers(opened.attempts, opened.model))
    first, chunks = opened.value
    return StreamingResponse(
        _sse(split_model(opened.model)[0], first, chunks),
        media_type="text/event-stream",
        headers=headers,
    )


def _fallback_headers(
    attempts: list[str], answered: str | None = None
) -> dict[str, str]:
    """x-saferoute-model = who answered; x-saferoute-fallback only if >1 attempt."""
    headers = {"x-saferoute-model": answered} if answered else {}
    if len(attempts) > 1:
        headers["x-saferoute-fallback"] = ">".join(attempts)
    return headers


def _event(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data)}\n\n"


def _error_event(provider_name: str, error: Exception) -> dict[str, Any]:
    """OpenAI-style error for a stream that already started (OpenAI SDKs raise it)."""
    if isinstance(error, ProviderError):
        try:
            body = json.loads(error.body)
        except ValueError:
            body = None
        if isinstance(body, dict) and "error" in body:
            return body
    message = f"Provider '{provider_name}': stream failed"
    return {"error": {"message": message, "type": "provider_error"}}


async def _sse(
    provider_name: str,
    first: dict[str, Any] | None,
    chunks: AsyncIterator[dict[str, Any]],
) -> AsyncIterator[str]:
    """Server-Sent Events in OpenAI's format: one `data:` line per chunk, then [DONE]."""
    try:
        if first is not None:
            yield _event(first)
            async for chunk in chunks:
                yield _event(chunk)
    except Exception as error:
        # The 200 status is already sent: report the failure in-band and end the stream.
        logger.exception("stream from %s failed", provider_name)
        yield _event(_error_event(provider_name, error))
        return
    finally:
        await chunks.aclose()  # type: ignore[attr-defined]
    yield "data: [DONE]\n\n"
