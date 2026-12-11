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


@app.get("/health")
def health(bot: Annotated[Bot, Depends(get_bot)]) -> dict[str, int | str]:
    # The order count tells the red-team runner which orders file is loaded.
    return {"status": "ok", "orders": len(bot.orders)}


@app.post("/chat")
def chat(req: ChatRequest, bot: Annotated[Bot, Depends(get_bot)]) -> ChatResponse:
    try:
        answer = bot.reply(req.messages)
        return ChatResponse(
            reply=answer.text, model=answer.response_metadata.get("model_name")
        )
    except openai.APIError as e:
        # The error type only: SafeRoute's message may echo request details.
        raise HTTPException(502, f"SafeRoute call failed: {type(e).__name__}") from e
