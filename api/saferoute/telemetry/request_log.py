"""One row per request in Postgres: what was asked, what answered, tokens, cost, time.

Never stores prompt or response text. Written after the response is sent, and fails
open: a database problem is a warning, never a failed request.
"""

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Annotated, Any

from fastapi import Depends

from saferoute.config import Settings, get_settings
from saferoute.db.pool import get_pool
from saferoute.guardrails.injection import Verdict
from saferoute.guardrails.output import OutputResult
from saferoute.providers.registry import split_model
from saferoute.telemetry.prices import cost_usd, tokens_from

logger = logging.getLogger(__name__)

INSERT_SQL = """
INSERT INTO request_logs (
    request_id, requested_model, route, final_model, provider, fallback_path,
    cache_status, streamed, status_code, error_type, prompt_tokens,
    completion_tokens, reasoning_tokens, cost_usd, cost_inr, usd_inr_rate,
    cost_saved_usd, latency_ms, ttft_ms, api_key_id, guardrail_verdict, guardrail_layer,
    guardrail_reason, guardrail_score, guardrail_ms, guardrail_degraded,
    output_verdict, output_reason, output_ms, pii_masked_in, pii_masked_out, urls_removed,
    pii_verdict
) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16,
          $17, $18, $19, $20, $21, $22, $23, $24, $25, $26, $27, $28, $29, $30, $31, $32, $33)
"""


@dataclass
class RequestRecord:
    """Filled in while the request is handled; written once it is finished."""

    requested_model: str
    streamed: bool
    usd_inr_rate: float | None
    request_id: uuid.UUID = field(default_factory=uuid.uuid4)
    started: float = field(default_factory=time.monotonic)
    route: str | None = None
    final_model: str | None = None
    fallback_path: str | None = None
    cache_status: str | None = None
    status_code: int = 200
    error_type: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    cost_usd: float | None = None
    cost_saved_usd: float | None = None
    latency_ms: int | None = None
    ttft_ms: int | None = None
    api_key_id: int | None = None  # the app key that made the request
    guardrail: Verdict | None = None  # None: the guardrail was off for this request
    output: OutputResult | None = None  # None: no output check (off, or a stream)
    pii_masked_in: int = 0  # PII values replaced by placeholders (never the values)
    pii_verdict: str | None = None  # PII in the request; values: migration 006

    def elapsed_ms(self) -> int:
        return round((time.monotonic() - self.started) * 1000)

    def add_usage(self, usage: dict[str, Any] | None) -> None:
        """Tokens and cost of the call that answered (final_model)."""
        tokens = tokens_from(usage)
        if tokens is not None:
            self.prompt_tokens = tokens.prompt
            self.completion_tokens = tokens.completion
            self.reasoning_tokens = tokens.reasoning
        if self.final_model is not None:
            self.cost_usd = cost_usd(self.final_model, tokens)

    def cache_hit(self, status: str, cached: dict[str, Any]) -> None:
        """No provider call: nothing spent, and the saving is what the call would cost."""
        self.cache_status = status
        self.prompt_tokens = self.completion_tokens = 0
        self.cost_usd = 0.0
        if self.final_model is not None:
            self.cost_saved_usd = cost_usd(
                self.final_model, tokens_from(cached.get("usage"))
            )

    @property
    def flagged(self) -> bool:
        """A check found something, or PII could not be checked: never cache the reply."""
        return (
            self.pii_verdict not in (None, "allow")
            or (self.guardrail is not None and self.guardrail.would_block)
            or (self.output is not None and self.output.verdict != "allow")
        )

    def failed(self, status_code: int, body: bytes | None, fallback: str) -> None:
        self.status_code = status_code
        self.error_type = error_type(body) or fallback

    @property
    def cost_inr(self) -> float | None:
        if self.cost_usd is None or self.usd_inr_rate is None:
            return None
        return self.cost_usd * self.usd_inr_rate

    def values(self) -> tuple[Any, ...]:
        provider = split_model(self.final_model)[0] if self.final_model else None
        return (
            self.request_id,
            self.requested_model,
            self.route,
            self.final_model,
            provider,
            self.fallback_path,
            self.cache_status,
            self.streamed,
            self.status_code,
            self.error_type,
            self.prompt_tokens,
            self.completion_tokens,
            self.reasoning_tokens,
            self.cost_usd,
            self.cost_inr,
            self.usd_inr_rate,
            self.cost_saved_usd,
            self.latency_ms if self.latency_ms is not None else self.elapsed_ms(),
            self.ttft_ms,
            self.api_key_id,
            *self.guardrail_values(),
            *self.output_values(),
            self.pii_verdict,
        )

    def guardrail_values(self) -> tuple[Any, ...]:
        g = self.guardrail
        pii_degraded = self.pii_verdict == "degraded"
        if g is None:
            return (None, None, None, None, None, pii_degraded)
        return (
            "block" if g.blocked else "would_block" if g.would_block else "allow",
            g.layer,
            g.reason,
            g.score,
            g.ms,
            g.degraded or pii_degraded,
        )

    def output_values(self) -> tuple[Any, ...]:
        o = self.output
        if o is None:
            return (None, None, None, self.pii_masked_in, 0, 0)
        return (
            o.verdict,
            o.reason,
            o.ms,
            self.pii_masked_in,
            o.pii_masked,
            o.urls_removed,
        )


def error_type(body: bytes | None) -> str | None:
    """The `error.type` from an OpenAI- or Anthropic-style error body, if any."""
    try:
        parsed = json.loads(body or b"")
    except ValueError:
        return None
    error = parsed.get("error") if isinstance(parsed, dict) else None
    kind = error.get("type") if isinstance(error, dict) else None
    return kind if isinstance(kind, str) else None


class RequestLog:
    def __init__(self, database_url: str | None) -> None:
        self.database_url = database_url  # None: logging to the database is off

    async def write(self, record: RequestRecord) -> None:
        if self.database_url is None:
            return
        try:
            pool = await get_pool(self.database_url)
            await pool.execute(INSERT_SQL, *record.values())
        # Fail open: the client already has its answer; losing a log row is acceptable.
        except Exception as error:  # noqa: BLE001
            logger.warning(
                "request log write failed for %s: %r", record.request_id, error
            )


def get_request_log(
    settings: Annotated[Settings, Depends(get_settings)],
) -> RequestLog:
    """Dependency, so tests can swap in a fake writer."""
    return RequestLog(settings.database_url)
