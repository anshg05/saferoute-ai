from collections.abc import Callable
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict

from saferoute.providers.base import Provider, ProviderError
from saferoute.providers.registry import ProviderNotAvailable, get_provider, split_model

app = FastAPI(title="SafeRoute AI")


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
) -> dict[str, Any] | Response:
    if request.stream:
        raise HTTPException(status_code=400, detail="Streaming is not supported yet.")
    provider_name, model = split_model(request.model)
    try:
        provider = lookup(provider_name)
    except ProviderNotAvailable as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    extra = request.model_dump(exclude_unset=True, exclude={"model", "messages"})
    try:
        return await provider.chat(model, request.messages, extra)
    except ProviderError as error:
        # Pass the provider's error (e.g. 401 bad key, 429 rate limit) through unchanged.
        return Response(
            content=error.body,
            status_code=error.status_code,
            media_type="application/json",
        )
