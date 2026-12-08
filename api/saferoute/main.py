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
from saferoute.providers.registry import ProviderNotAvailable, get_provider, split_model
from saferoute.routing.router import UnknownAlias, route


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Create the semantic cache table and load the embedding model before serving.
    await get_semantic_cache(get_settings()).warm_up()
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
            request.model, request.messages, settings.cheap_model, settings.strong_model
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

    provider_name, model = split_model(chosen.model)
    try:
        provider = lookup(provider_name)
    except ProviderNotAvailable as error:
        raise HTTPException(
            status_code=400, detail=str(error), headers=headers
        ) from error
    try:
        if not request.stream:
            result = await provider.chat(model, request.messages, extra)
            # Only successful answers get here; errors raise above and are never cached.
            if key:
                await cache.set(key, result)
            if semantic_query:
                await semantic.store_answer(semantic_query, result)
            response.headers.update(headers)  # applies because we return a plain dict
            return result
        chunks = provider.stream(model, request.messages, extra)
        # Wait for the first chunk: until then a failure can still be a normal HTTP error.
        first = await anext(chunks, None)
    except ProviderError as error:
        # Pass the provider's error (e.g. 401 bad key, 429 rate limit) through unchanged.
        return Response(
            content=error.body,
            status_code=error.status_code,
            media_type="application/json",
            headers=headers,
        )
    return StreamingResponse(
        _sse(provider_name, first, chunks),
        media_type="text/event-stream",
        headers=headers,
    )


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
