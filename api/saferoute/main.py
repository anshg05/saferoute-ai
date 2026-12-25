import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import BackgroundTasks, Depends, FastAPI, Header, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict

from saferoute.auth import ApiKey, AuthError, require_api_key
from saferoute.cache.exact import ExactCache, cache_key, get_cache
from saferoute.cache.semantic import SemanticCache, get_semantic_cache
from saferoute.config import Settings, get_settings
from saferoute.db.pool import close_pools, get_pool
from saferoute.guardrails import pii
from saferoute.guardrails.injection import (
    InputGuardrail,
    _classifier,
    get_input_guardrail,
)
from saferoute.guardrails.output import OutputGuardrail, get_output_guardrail
from saferoute.providers.base import Provider, ProviderError
from saferoute.providers.fault import FaultyProvider
from saferoute.providers.registry import ProviderNotAvailable, get_provider, split_model
from saferoute.ratelimit import RateLimiter, get_rate_limiter
from saferoute.routing.classifier import ClassifierRouter, get_classifier_router
from saferoute.routing.fallback import ChainFailed, run_chain
from saferoute.routing.router import UnknownAlias, route
from saferoute.telemetry.request_log import RequestLog, RequestRecord, get_request_log

# Our own messages show with level and module, e.g. "WARNING saferoute.cache.semantic: ...".
# Libraries stay at WARNING so their per-request INFO lines don't flood the console.
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("saferoute").setLevel(logging.INFO)
logger = logging.getLogger(__name__)

PII_DEGRADED = "degraded; layer=pii; reason=pii_unavailable"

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
    if settings.database_url:
        # Apply migrations now. Fail open: without Postgres the gateway still serves,
        # and the first request that needs the database tries again.
        try:
            await get_pool(settings.database_url)
        except Exception as error:  # noqa: BLE001
            logger.warning(
                "database not ready at startup, will retry on use: %r", error
            )
    # Load the embedding model before serving.
    await get_semantic_cache(settings).warm_up()
    if settings.guardrail_enabled:
        # Load the guardrail model before serving (None: missing, rules only).
        _classifier(settings.guardrail_model_dir)
    if settings.pii_masking_enabled or settings.output_guardrail_enabled:
        await warm_up_pii()
    classifier = get_classifier_router(settings)
    if classifier is not None:
        await classifier.warm_up()
    yield
    await close_pools()


app = FastAPI(title="SafeRoute AI", lifespan=lifespan)


@app.exception_handler(AuthError)
async def auth_error(request: Request, error: AuthError) -> JSONResponse:
    """401/503 in OpenAI's error format, so OpenAI SDKs raise their usual errors."""
    headers = {"www-authenticate": "Bearer"} if error.status_code == 401 else {}
    return JSONResponse(error.body(), status_code=error.status_code, headers=headers)


class ChatCompletionRequest(BaseModel):
    """OpenAI chat completions request. Unknown fields (temperature, etc.) pass through."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[dict[str, Any]]
    stream: bool = False


def get_provider_lookup() -> Callable[[str], Provider]:
    """Dependency, so tests can swap in fake providers."""
    return get_provider


async def warm_up_pii() -> None:
    """Load Presidio. Failure does not stop the gateway: requests that need PII
    protection get a 503 (fail closed) and /health says degraded."""
    try:
        await asyncio.to_thread(pii.warm_up)  # spaCy + Presidio
        pii.available = True
    except Exception:
        logger.exception("PII protection failed to load: requests will get 503")
        pii.available = False


def pii_unavailable(headers: dict[str, str]) -> JSONResponse:
    """The privacy promise is that PII is masked before a provider sees it. If masking
    can't run we refuse, rather than send the text on unmasked."""
    pii.available = False
    error = {
        "message": "PII protection is unavailable; the request was not sent to a provider.",
        "type": "service_unavailable",
        "param": None,
        "code": "pii_unavailable",
    }
    return JSONResponse(
        {"error": error}, status_code=503, headers={**headers, "retry-after": "5"}
    )


def guardrail_blocked(message: str, why: str, headers: dict[str, str]) -> JSONResponse:
    """400 in OpenAI's error format; `why` is the x-saferoute-guardrail value."""
    error = {
        "message": message,
        "type": "invalid_request_error",
        "param": None,
        "code": "guardrail_blocked",
    }
    headers["x-saferoute-guardrail"] = why
    return JSONResponse({"error": error}, status_code=400, headers=headers)


def note_guardrail(headers: dict[str, str], value: str) -> None:
    """Add to x-saferoute-guardrail: several checks can have something to say."""
    seen = headers.get("x-saferoute-guardrail")
    headers["x-saferoute-guardrail"] = f"{seen}, {value}" if seen else value


@app.get("/health")
def health() -> dict[str, str]:
    if not pii.available:
        return {"status": "degraded", "pii": "unavailable"}
    return {"status": "ok"}


@app.post("/v1/chat/completions", response_model=None)
async def chat_completions(
    request: ChatCompletionRequest,
    lookup: Annotated[Callable[[str], Provider], Depends(get_provider_lookup)],
    settings: Annotated[Settings, Depends(get_settings)],
    cache: Annotated[ExactCache, Depends(get_cache)],
    semantic: Annotated[SemanticCache, Depends(get_semantic_cache)],
    request_log: Annotated[RequestLog, Depends(get_request_log)],
    limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
    classifier: Annotated[ClassifierRouter | None, Depends(get_classifier_router)],
    guard: Annotated[InputGuardrail | None, Depends(get_input_guardrail)],
    output_guard: Annotated[OutputGuardrail | None, Depends(get_output_guardrail)],
    # Every /v1 endpoint must take this: no valid key, no request (401/503 before here).
    api_key: Annotated[ApiKey, Depends(require_api_key)],
    background: BackgroundTasks,
    response: Response,
    # Clients send "x-saferoute-cache: no" to skip the cache for one request.
    x_saferoute_cache: Annotated[str | None, Header()] = None,
) -> dict[str, Any] | Response:
    record = RequestRecord(request.model, request.stream, settings.usd_inr_rate)
    record.api_key_id = api_key.id
    # Runs after the response is sent (for a stream: after its last chunk), so the
    # database write never slows the answer down.
    background.add_task(request_log.write, record)
    headers = {"x-saferoute-request-id": str(record.request_id)}
    limit = await limiter.check(
        api_key.id, api_key.rate_limit_rpm or settings.rate_limit_rpm
    )
    headers.update(limit.headers())
    if not limit.allowed:
        record.failed(429, None, "rate_limited")
        message = (
            f"Rate limit of {limit.limit} requests per minute reached for this key."
        )
        error = {
            "message": message,
            "type": "rate_limit_error",
            "param": None,
            "code": "rate_limit_exceeded",
        }
        return JSONResponse({"error": error}, status_code=429, headers=headers)
    # Streams are not masked, and no streamed reply is checked (docs/decisions.md): a
    # placeholder could be split across chunks, so masking would need a streaming restorer
    # first. Finding PII in a streamed request (block, log) needs no restoring.
    masked = None
    if settings.pii_masking_enabled and not (request.stream and api_key.pii == "mask"):
        try:
            scan = await asyncio.to_thread(pii.mask_messages, request.messages)
        except Exception:
            logger.exception("PII check of the request failed")
            if api_key.pii != "log":
                record.failed(503, None, "pii_unavailable")
                return pii_unavailable(headers)
            pii.available = False
            record.pii_verdict = "degraded"
            note_guardrail(headers, PII_DEGRADED)
        else:
            pii.available = True
            record.pii_verdict = "allow"
            if api_key.pii == "mask":
                masked = scan
                record.pii_masked_in = len(scan.values)
            if scan.values:
                if api_key.pii == "log":
                    record.pii_verdict = (
                        "would_block" if request.stream else "would_mask"
                    )
                else:
                    record.pii_verdict = api_key.pii
            if record.pii_verdict == "block":
                record.failed(400, None, "guardrail_blocked")
                return guardrail_blocked(
                    "Request blocked: it contains personal data.",
                    "blocked; layer=pii; reason=pii",
                    headers,
                )
    # What leaves the gateway (guardrail judge and provider): placeholders, not PII.
    outgoing = masked.messages if masked is not None else request.messages
    if guard is not None:
        verdict = await guard.check(outgoing)
        if verdict.blocked and api_key.injection == "log":
            verdict.blocked, verdict.would_block = False, True
        record.guardrail = verdict
        if verdict.blocked:
            record.failed(400, None, "guardrail_blocked")
            return guardrail_blocked(
                "Request blocked by the input guardrail.", verdict.header(), headers
            )
        if verdict.degraded:
            note_guardrail(headers, verdict.header())
    decision = None
    if classifier is not None and request.model == "saferoute-auto":
        decision = await classifier.decide(request.messages)
    try:
        chosen = route(
            request.model,
            request.messages,
            settings.cheap_models,
            settings.strong_models,
            decision,
        )
    except UnknownAlias as error:
        record.failed(400, None, "unknown_alias")
        return JSONResponse({"detail": str(error)}, status_code=400, headers=headers)
    record.route, record.final_model = chosen.label, chosen.model
    # Show what the gateway did without touching the OpenAI-format body.
    headers.update(
        {"x-saferoute-model": chosen.model, "x-saferoute-route": chosen.label}
    )
    extra = request.model_dump(exclude_unset=True, exclude={"model", "messages"})

    # shortcut: streaming skips the cache; replaying a cached answer as chunks comes later.
    use_cache = not request.stream and x_saferoute_cache != "no"
    key = None
    if use_cache and cache.enabled:
        # Key on the model after routing: what will actually answer, not the alias.
        # The API key is part of it: one app never gets another app's answers.
        key = cache_key(chosen.model, request.messages, extra, tenant=api_key.id)
        cached = await cache.get(key)
        if cached is not None:
            record.cache_hit("hit", cached)
            response.headers.update({**headers, "x-saferoute-cache": "hit"})
            return cached
    # Exact first (cheap, always right), then semantic (reworded single-turn questions).
    semantic_query = None
    if use_cache:
        semantic_query, hit = await semantic.lookup(
            chosen.model, request.messages, extra, tenant=api_key.id
        )
        if hit is not None:
            record.cache_hit("semantic_hit", hit.response)
            response.headers.update(
                {
                    **headers,
                    "x-saferoute-cache": "semantic_hit",
                    "x-saferoute-similarity": f"{hit.similarity:.4f}",
                }
            )
            return hit.response
    headers["x-saferoute-cache"] = "miss" if key or semantic_query else "bypass"
    record.cache_status = headers["x-saferoute-cache"]

    client_wants_usage = bool((extra.get("stream_options") or {}).get("include_usage"))
    if request.stream:
        # Always ask for the final usage chunk so the log has tokens; _sse removes it
        # again if the client did not ask for it.
        options = {**(extra.get("stream_options") or {}), "include_usage": True}
        extra = {**extra, "stream_options": options}

    def provider_for(name: str) -> Provider:
        # Fault injection comes from config only; nothing in the request can turn it on.
        if name in settings.faulty_providers:
            return FaultyProvider(name)
        return lookup(name)

    async def chat(full_model: str) -> dict[str, Any]:
        provider_name, model = split_model(full_model)
        return await provider_for(provider_name).chat(model, outgoing, extra)

    async def open_stream(full_model: str) -> Stream:
        provider_name, model = split_model(full_model)
        chunks = provider_for(provider_name).stream(model, outgoing, extra)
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
        record.fallback_path = headers.get("x-saferoute-fallback")
        if failed.attempts:  # the model that failed last
            record.final_model = failed.attempts[-1].rsplit(":", 1)[0]
        if isinstance(failed.error, ProviderNotAvailable):
            record.failed(400, None, "provider_not_available")
            return JSONResponse(
                {"detail": str(failed.error)}, status_code=400, headers=headers
            )
        record.failed(failed.error.status_code, failed.error.body, "provider_error")
        # Pass the provider's error (e.g. 401 bad key, 429 rate limit) through unchanged.
        return Response(
            content=failed.error.body,
            status_code=failed.error.status_code,
            media_type="application/json",
            headers=headers,
        )

    if not request.stream:
        headers.update(_fallback_headers(done.attempts, done.model))
        record.final_model = done.model
        record.fallback_path = headers.get("x-saferoute-fallback")
        record.add_usage(done.value.get("usage"))
        answer = done.value
        if output_guard is not None:
            try:
                checked = await asyncio.to_thread(
                    output_guard.check,
                    answer,
                    request.messages,
                    masked,
                    api_key.pii,
                    api_key.leak,
                )
            except Exception:  # the reply is dropped: it cannot be checked or restored
                logger.exception("output PII check failed")
                record.failed(503, None, "pii_unavailable")
                return pii_unavailable(headers)
            record.output = checked
            if checked.blocked:
                record.failed(400, None, "guardrail_blocked")
                return guardrail_blocked(
                    "Response blocked by the output guardrail.",
                    checked.header(),
                    headers,
                )
            answer = checked.reply
            if checked.pii_degraded:
                pii.available = False
                if record.pii_verdict != "degraded":
                    note_guardrail(headers, PII_DEGRADED)
                record.pii_verdict = "degraded"
            if checked.changed:
                note_guardrail(headers, checked.header())
        elif (
            masked is not None
        ):  # no output guard: still give the user their values back
            answer = _restore_all(answer, masked)
        # Only successful answers get here; errors raise above and are never cached.
        # A fallback model's answer is not cached either: the key names the first
        # choice, and a hit would keep serving the backup's answer after recovery.
        # A flagged reply is never cached, under log too. One user's PII could reach
        # another user through the semantic cache, and a hit skips the output check: a
        # reply let through under log would still be served after a switch to block.
        if done.model == chosen.model and not record.flagged:
            if key:
                await cache.set(key, answer)
            if semantic_query:
                await semantic.store_answer(semantic_query, answer)
        response.headers.update(headers)  # applies because we return a plain dict
        return answer
    headers.update(_fallback_headers(opened.attempts, opened.model))
    record.final_model = opened.model
    record.fallback_path = headers.get("x-saferoute-fallback")
    record.ttft_ms = record.elapsed_ms()
    first, chunks = opened.value
    return StreamingResponse(
        _sse(split_model(opened.model)[0], first, chunks, record, client_wants_usage),
        media_type="text/event-stream",
        headers=headers,
    )


def _restore_all(reply: dict[str, Any], masked: pii.Masked) -> dict[str, Any]:
    """Undo the masking in every text choice (used when the output guard is off)."""
    choices = []
    for choice in reply.get("choices") or []:
        message = choice.get("message") or {}
        if isinstance(message.get("content"), str):
            message = {**message, "content": masked.restore(message["content"])}
        choices.append({**choice, "message": message})
    return {**reply, "choices": choices}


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


def _relay(
    chunk: dict[str, Any], record: RequestRecord, keep_usage: bool
) -> dict[str, Any] | None:
    """Log the usage chunk's tokens; drop usage the client didn't ask for (None = skip)."""
    usage = chunk.get("usage")
    if not usage:
        return chunk
    record.add_usage(usage)
    if keep_usage:
        return chunk
    if not chunk.get("choices"):
        return None  # the usage-only final chunk
    return {name: value for name, value in chunk.items() if name != "usage"}


async def _sse(
    provider_name: str,
    first: dict[str, Any] | None,
    chunks: AsyncIterator[dict[str, Any]],
    record: RequestRecord,
    keep_usage: bool,
) -> AsyncIterator[str]:
    """Server-Sent Events in OpenAI's format: one `data:` line per chunk, then [DONE]."""
    try:
        if first is not None:
            relayed = _relay(first, record, keep_usage)
            if relayed is not None:
                yield _event(relayed)
            async for chunk in chunks:
                relayed = _relay(chunk, record, keep_usage)
                if relayed is not None:
                    yield _event(relayed)
    except Exception as error:
        # The 200 status is already sent: report the failure in-band and end the stream.
        logger.exception("stream from %s failed", provider_name)
        record.error_type = "stream_error"
        yield _event(_error_event(provider_name, error))
        return
    finally:
        record.latency_ms = record.elapsed_ms()
        await chunks.aclose()  # type: ignore[attr-defined]
    yield "data: [DONE]\n\n"
