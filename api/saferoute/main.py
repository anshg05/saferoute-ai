import json
import logging
from collections.abc import AsyncIterator, Callable
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from saferoute.config import Settings, get_settings
from saferoute.providers.base import Provider, ProviderError
from saferoute.providers.registry import ProviderNotAvailable, get_provider, split_model
from saferoute.routing.router import UnknownAlias, route

app = FastAPI(title="SafeRoute AI")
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
    response: Response,
) -> dict[str, Any] | Response:
    try:
        chosen = route(
            request.model, request.messages, settings.cheap_model, settings.strong_model
        )
    except UnknownAlias as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    # Show what the gateway did without touching the OpenAI-format body.
    headers = {"x-saferoute-model": chosen.model, "x-saferoute-route": chosen.label}
    provider_name, model = split_model(chosen.model)
    try:
        provider = lookup(provider_name)
    except ProviderNotAvailable as error:
        raise HTTPException(
            status_code=400, detail=str(error), headers=headers
        ) from error
    extra = request.model_dump(exclude_unset=True, exclude={"model", "messages"})
    try:
        if not request.stream:
            result = await provider.chat(model, request.messages, extra)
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
