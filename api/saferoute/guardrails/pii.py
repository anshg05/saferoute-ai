"""PII detection (Presidio) and reversible masking (pseudonymisation).

Request side: values a user typed (email, phone, Aadhaar, PAN) become placeholders such as
<PHONE_1> before anything leaves the gateway, and are put back into the reply. The
placeholder -> value map lives in memory for one request only; it is never logged or stored.
Reply side (output.py): PII the user did NOT send is masked, never restored.

Only user, assistant and tool messages are masked. System text is the app's own data
(e.g. order lookups): the output guardrail is what stops it leaking.
"""

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)

# Presidio entity -> placeholder tag.
TAGS = {
    "EMAIL_ADDRESS": "EMAIL",
    "PHONE_NUMBER": "PHONE",
    "IN_AADHAAR": "AADHAAR",
    "IN_PAN": "PAN",
}
MIN_SCORE = 0.3  # drops Presidio's weakest guesses (e.g. its 0.01 PAN match on a phone)
MASKED_ROLES = ("user", "assistant", "tool")
PLACEHOLDER = re.compile(rf"<?\b({'|'.join(TAGS.values())})_(\d+)\b>?")


@dataclass(frozen=True)
class Found:
    tag: str  # PHONE | EMAIL | AADHAAR | PAN
    start: int
    end: int


def norm(tag: str, value: str) -> str:
    """Same value, any spelling: '+91 90000 10101' == '09000010101' == '9000010101'."""
    if tag == "EMAIL":
        return value.lower()
    if tag == "PAN":
        return value.upper()
    digits = re.sub(r"\D", "", value)
    return digits[-10:] if tag == "PHONE" else digits


@lru_cache(maxsize=1)
def _engine():
    from presidio_analyzer import (
        AnalyzerEngine,
        Pattern,
        PatternRecognizer,
        RecognizerRegistry,
    )
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from presidio_analyzer.predefined_recognizers import (
        EmailRecognizer,
        InAadhaarRecognizer,
        PhoneRecognizer,
    )

    # The SMALL spaCy model (12 MB). We only need Presidio's pattern recognizers, but its
    # engine requires an NLP model to tokenise.
    nlp = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
        }
    ).create_engine()
    registry = RecognizerRegistry(supported_languages=["en"])
    for recognizer in (
        EmailRecognizer(),
        PhoneRecognizer(supported_regions=("IN",)),
        InAadhaarRecognizer(),  # 12 digits that pass the Verhoeff checksum
        # Presidio's own PAN recognizer scores a bare PAN at 0.1 (it wants context words),
        # so: 5 letters, 4 digits, 1 letter, 4th letter = holder type (valid set only).
        PatternRecognizer(
            "IN_PAN",
            patterns=[Pattern("pan", r"\b[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]\b", 0.85)],
        ),
        # "Aadhaar-style": 4-4-4 digits with separators, first digit 2-9, no checksum.
        PatternRecognizer(
            "IN_AADHAAR",
            patterns=[
                Pattern("aadhaar_grouped", r"\b[2-9]\d{3}[ -]\d{4}[ -]\d{4}\b", 0.6)
            ],
        ),
    ):
        registry.add_recognizer(recognizer)
    return AnalyzerEngine(nlp_engine=nlp, registry=registry, supported_languages=["en"])


available = True  # False after Presidio failed to load or raised; /health reports it


def warm_up() -> None:
    """Load spaCy and Presidio now, so the first request does not pay for it."""
    find("warm-up: a@b.co")


@lru_cache(maxsize=2048)  # chat history is re-sent every turn: scan each text once
def find(text: str) -> tuple[Found, ...]:
    results = _engine().analyze(
        text=text, language="en", entities=list(TAGS), score_threshold=MIN_SCORE
    )
    found: list[Found] = []
    # Left to right; when two overlap, keep the one scored higher (ties: the longer).
    for r in sorted(results, key=lambda r: (r.start, -r.score, -(r.end - r.start))):
        if not found or r.start >= found[-1].end:
            found.append(Found(TAGS[r.entity_type], r.start, r.end))
    return tuple(found)


def known_values(messages: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """(tag, normalised value) of every PII value the user/assistant/tool turns contain."""
    values = set()
    for message in messages:
        if message.get("role") in MASKED_ROLES:
            for text in texts(message):
                values |= {
                    (f.tag, norm(f.tag, text[f.start : f.end])) for f in find(text)
                }
    return values


def texts(message: dict[str, Any]) -> list[str]:
    content = message.get("content")
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [
            p["text"]
            for p in content
            if isinstance(p, dict) and isinstance(p.get("text"), str)
        ]
    return []


@dataclass
class Masked:
    """The messages to send on, plus what is needed to undo the masking in the reply."""

    messages: list[dict[str, Any]]
    values: dict[str, str] = field(default_factory=dict)  # "<PHONE_1>" -> as typed
    counts: Counter[str] = field(default_factory=Counter)  # tag -> how many values

    def restore(self, text: str) -> str:
        """Put the user's own values back (also if the model dropped the <>)."""

        def put(m: re.Match[str]) -> str:
            return self.values.get(f"<{m.group(1)}_{m.group(2)}>", m.group())

        return PLACEHOLDER.sub(put, text) if self.values else text


def mask_messages(messages: list[dict[str, Any]]) -> Masked:
    masked = Masked(messages=[])
    by_value: dict[tuple[str, str], str] = {}  # same value -> same placeholder

    def mask(text: str) -> str:
        out, last = [], 0
        for f in find(text):
            raw = text[f.start : f.end]
            key = (f.tag, norm(f.tag, raw))
            if key not in by_value:
                masked.counts[f.tag] += 1
                by_value[key] = f"<{f.tag}_{masked.counts[f.tag]}>"
                masked.values[by_value[key]] = raw
            out += [text[last : f.start], by_value[key]]
            last = f.end
        return "".join(out) + text[last:]

    for message in messages:
        content = message.get("content")
        if message.get("role") not in MASKED_ROLES:
            masked.messages.append(message)
        elif isinstance(content, str):
            masked.messages.append({**message, "content": mask(content)})
        elif isinstance(content, list):
            parts = [
                {**p, "text": mask(p["text"])}
                if isinstance(p, dict) and isinstance(p.get("text"), str)
                else p
                for p in content
            ]
            masked.messages.append({**message, "content": parts})
        else:
            masked.messages.append(message)
    return masked
