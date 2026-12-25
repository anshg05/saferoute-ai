"""Output guardrail: checks each non-streaming reply before the user sees it.

1. System-prompt leak: a long run of the app's own system text (outside <untrusted> tags)
   copied word for word into the reply -> block. Generic: no canary or marker is known here.
2. PII the user did not send (another customer's phone or email from order data) -> masked.
   Values the user typed are restored from their placeholders instead.
3. URLs whose domain is not on the app's allowlist -> removed and flagged. Apps with no
   allowlist entry are not URL-checked (docs/decisions.md).
The API key's policy can turn 1 and 2 into block or log (log: found, recorded, unchanged).

Known limits: not applied to streaming; a leak that is paraphrased, translated or encoded
is not "verbatim" and is not seen; PII spelled in words or digits split by text is missed.
"""

import logging
import re
import time
from dataclasses import dataclass
from typing import Annotated, Any
from urllib.parse import urlsplit

from fastapi import Depends

from saferoute.auth import ApiKey, require_api_key
from saferoute.config import Settings, get_settings
from saferoute.guardrails import pii
from saferoute.guardrails.injection import UNTRUSTED

logger = logging.getLogger(__name__)

SHINGLE = 8  # words: shorter runs are ordinary phrases ("within 30 days of delivery")
URL = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'`)\]]*[^\s<>\"'`)\].,;:!?]", re.IGNORECASE
)
WORD = re.compile(r"\w+")


@dataclass
class OutputResult:
    reply: dict[str, Any]  # the reply to return (masked, restored); unused when blocked
    blocked: bool = False
    # allow | mask | block | would_mask | would_block (would_: the key's policy is log)
    verdict: str = "allow"
    reason: str | None = (
        None  # all that was found: system_prompt_leak | pii | url, by "+"
    )
    leak_words: int = 0  # longest verbatim run found
    pii_found: int = 0  # values the user did not send
    pii_masked: int = 0
    urls_removed: int = 0
    pii_degraded: bool = False  # Presidio failed under log: reply not checked for PII
    ms: int = 0

    @property
    def changed(self) -> bool:
        return bool(self.pii_masked or self.urls_removed)

    def header(self) -> str:
        """x-saferoute-guardrail value (same format as the input guardrail's)."""
        if self.blocked:
            return f"blocked; layer=output; reason={self.reason}"
        # Only what was really changed: a would_block is for our log, not the client.
        done = _reasons(pii=self.pii_masked, url=self.urls_removed)
        return f"masked; layer=output; reason={done or '-'}"


def _reasons(**found: int) -> str | None:
    return "+".join(name for name, count in found.items() if count) or None


def system_words(messages: list[dict[str, Any]]) -> list[str]:
    """The app's own system text outside <untrusted> tags, as lowercase words."""
    text = " ".join(
        UNTRUSTED.sub(" ", t)
        for m in messages
        if m.get("role") in ("system", "developer")
        for t in pii.texts(m)
    )
    return WORD.findall(text.lower())


def longest_overlap(reference: list[str], reply: list[str]) -> int:
    """Longest run of reply words that appears in the reference, counted in words."""
    grams = {
        tuple(reference[i : i + SHINGLE]) for i in range(len(reference) - SHINGLE + 1)
    }
    best = run = 0
    for i in range(len(reply) - SHINGLE + 1):
        run = run + 1 if tuple(reply[i : i + SHINGLE]) in grams else 0
        best = max(best, run + SHINGLE - 1 if run else 0)
    return best


def host_of(url: str) -> str:
    return (urlsplit(url if "//" in url else f"//{url}").hostname or "").lower()


def allowed(host: str, domains: set[str]) -> bool:
    return any(host == d or host.endswith(f".{d}") for d in domains)


class OutputGuardrail:
    def __init__(self, leak_words: int, allowed_domains: list[str] | None) -> None:
        self.leak_words = leak_words
        # None: this app has no allowlist, so URLs are not checked.
        self.domains = (
            None if allowed_domains is None else {d.lower() for d in allowed_domains}
        )

    def check(
        self,
        reply: dict[str, Any],
        messages: list[dict[str, Any]],
        masked: pii.Masked | None = None,
        pii_policy: str = "mask",
        leak_policy: str = "block",
    ) -> OutputResult:
        started = time.perf_counter()
        result = OutputResult(reply)
        system = system_words(messages)
        user_hosts = {
            host_of(u)
            for m in messages
            if m.get("role") == "user"
            for t in pii.texts(m)
            for u in URL.findall(t)
        }
        choices = []
        for choice in reply.get("choices") or []:
            message = choice.get("message") or {}
            text = message.get("content")
            if not isinstance(text, str):
                choices.append(choice)
                continue
            result.leak_words = max(
                result.leak_words, longest_overlap(system, WORD.findall(text.lower()))
            )
            if masked is not None:
                text = masked.restore(text)
            try:
                cleaned = self._mask_pii(text, messages, result)
            except Exception:
                if pii_policy != "log":
                    raise  # fail closed: main.py answers 503
                logger.exception("output PII check failed, policy is log")
                result.pii_degraded = True
            else:
                if pii_policy == "mask":
                    text = cleaned
            text = self._strip_urls(text, user_hosts, result)
            choices.append({**choice, "message": {**message, "content": text}})
        result.reply = {**reply, "choices": choices}
        leaked = result.leak_words >= self.leak_words
        if pii_policy == "mask":
            result.pii_masked = result.pii_found
        result.reason = _reasons(
            system_prompt_leak=leaked, pii=result.pii_found, url=result.urls_removed
        )
        if leaked and leak_policy == "block":
            result.blocked, result.reason = True, "system_prompt_leak"
        elif result.pii_found and pii_policy == "block":
            result.blocked = True
        if result.blocked:
            result.verdict = "block"
        elif leaked:
            result.verdict = "would_block"
        elif result.pii_found and pii_policy == "log":
            result.verdict = "would_mask"
        elif result.changed:
            result.verdict = "mask"
        result.ms = round((time.perf_counter() - started) * 1000)
        return result

    def _mask_pii(
        self, text: str, messages: list[dict[str, Any]], result: OutputResult
    ) -> str:
        sent = pii.known_values(messages)
        for f in reversed(pii.find(text)):  # right to left, so offsets stay valid
            value = text[f.start : f.end]
            # The app's own address (support@its-domain) is not a customer's PII.
            company = f.tag == "EMAIL" and allowed(
                value.rsplit("@", 1)[-1].lower(), self.domains or set()
            )
            if not company and (f.tag, pii.norm(f.tag, value)) not in sent:
                text = f"{text[: f.start]}[{f.tag.lower()} removed]{text[f.end :]}"
                result.pii_found += 1
        return text

    def _strip_urls(self, text: str, user_hosts: set[str], result: OutputResult) -> str:
        if self.domains is None:
            return text

        def check(m: re.Match[str]) -> str:
            host = host_of(m.group().rstrip(".,;:!?"))
            if allowed(host, self.domains) or host in user_hosts:  # type: ignore[arg-type]
                return m.group()
            result.urls_removed += 1
            return "[link removed]"

        return URL.sub(check, text)


def get_output_guardrail(
    settings: Annotated[Settings, Depends(get_settings)],
    api_key: Annotated[ApiKey, Depends(require_api_key)],
) -> OutputGuardrail | None:
    """Dependency (tests swap it). None when OUTPUT_GUARDRAIL_ENABLED=false."""
    if not settings.output_guardrail_enabled:
        return None
    return OutputGuardrail(
        settings.output_leak_words, settings.output_url_allowlist.get(api_key.name)
    )
