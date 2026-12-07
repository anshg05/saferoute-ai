from functools import lru_cache
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Response
from openai import APIStatusError, AsyncOpenAI
from pydantic import BaseModel, ConfigDict

from saferoute.config import GROQ_BASE_URL, get_settings

app = FastAPI(title="SafeRoute AI")


class ChatCompletionRequest(BaseModel):
    """OpenAI chat completions request. Unknown fields (temperature, etc.) pass through."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[dict[str, Any]]
    stream: bool = False


@lru_cache
def get_groq_client() -> AsyncOpenAI:
    return AsyncOpenAI(base_url=GROQ_BASE_URL, api_key=get_settings().groq_api_key)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/chat/completions", response_model=None)
async def chat_completions(
    request: ChatCompletionRequest,
    client: Annotated[AsyncOpenAI, Depends(get_groq_client)],
) -> dict[str, Any] | Response:
    if request.stream:
        raise HTTPException(status_code=400, detail="Streaming is not supported yet.")
    extra = request.model_dump(exclude_unset=True, exclude={"model", "messages"})
    try:
        # Other fields go in extra_body: the SDK rejects unknown kwargs, but extra_body
        # is merged into the JSON as-is, so the provider sees them and decides.
        completion = await client.chat.completions.create(
            model=request.model, messages=request.messages, extra_body=extra
        )
    except APIStatusError as error:
        # Pass the provider's error (e.g. 401 bad key, 429 rate limit) through unchanged.
        return Response(
            content=error.response.content,
            status_code=error.status_code,
            media_type="application/json",
        )
    # exclude_unset keeps exactly the fields Groq sent, so the response is unchanged.
    return completion.model_dump(exclude_unset=True)
