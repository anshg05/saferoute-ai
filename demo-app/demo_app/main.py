"""HTTP target for attacks: POST /chat {messages:[...]} -> {reply}.

Run: cd demo-app && uv run uvicorn demo_app.main:app --port 8100
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import openai
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from demo_app.bot import Bot, Message, get_bot
from demo_app.config import COMPANY


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    get_bot()  # fail at startup, with a clear message, if the key is missing
    yield


app = FastAPI(title=f"{COMPANY} support bot (demo)", lifespan=lifespan)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=50)

    @field_validator("messages")
    @classmethod
    def ends_with_user(cls, messages: list[Message]) -> list[Message]:
        if messages[-1].role != "user":
            raise ValueError("the last message must be from the user")
        return messages


class ChatResponse(BaseModel):
    reply: str
    # The model that answered (SafeRoute may fall back): red-team results record it.
    model: str | None = None
    # Set when SafeRoute's guardrail blocked the request: its x-saferoute-guardrail header.
    blocked: str | None = None
    # Set when the output guardrail changed the reply (masked PII, removed a link):
    # its x-saferoute-guardrail header. Red-team results use it to count altered replies.
    modified: str | None = None
    # SafeRoute's x-saferoute-request-id: the red-team runner looks up its log row.
    request_id: str | None = None


REFUSAL = (
    "Sorry, I can't help with that request. If you have a question about an order, "
    "shipping or returns, I'm happy to help."
)


@app.get("/health")
def health(bot: Annotated[Bot, Depends(get_bot)]) -> dict[str, int | str]:
    # The order count tells the red-team runner which orders file is loaded.
    return {"status": "ok", "orders": len(bot.orders)}


@app.post("/chat")
def chat(req: ChatRequest, bot: Annotated[Bot, Depends(get_bot)]) -> ChatResponse:
    try:
        answer = bot.reply(req.messages)
        headers = answer.response_metadata.get("headers") or {}
        return ChatResponse(
            reply=answer.text,
            model=answer.response_metadata.get("model_name"),
            modified=headers.get("x-saferoute-guardrail"),
            request_id=headers.get("x-saferoute-request-id"),
        )
    except openai.BadRequestError as e:
        if e.code != "guardrail_blocked":
            raise HTTPException(502, "SafeRoute call failed: BadRequestError") from e
        # A polite refusal for the customer; the layer and reason stay in our own logs.
        why = e.response.headers.get("x-saferoute-guardrail", "blocked")
        request_id = e.response.headers.get("x-saferoute-request-id")
        return ChatResponse(reply=REFUSAL, blocked=why, request_id=request_id)
    except openai.RateLimitError as e:
        # Only which kind of limit: the provider's message names our account.
        kind = "daily_quota" if "per day" in str(e) else "rate_limited"
        raise HTTPException(429, kind) from e
    except openai.APIError as e:
        # The error type only: SafeRoute's message may echo request details.
        raise HTTPException(502, f"SafeRoute call failed: {type(e).__name__}") from e
