from collections.abc import AsyncIterator
from typing import Any

from saferoute.providers.base import Provider, unreachable


class FaultyProvider(Provider):
    """DEV ONLY (FAULT_INJECT config): fails with 503 before any network call.

    Stands in for a real provider so fallback can be tested without a real outage.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    async def chat(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> dict[str, Any]:
        raise unreachable(self.name, 503, "fault injected (FAULT_INJECT)")

    async def stream(
        self, model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
    ) -> AsyncIterator[dict[str, Any]]:
        raise unreachable(self.name, 503, "fault injected (FAULT_INJECT)")
        yield {}  # never runs; makes this an async generator like the real providers
