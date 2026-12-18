"""The support bot: system prompt + order lookup + one LangChain call through SafeRoute."""

from functools import lru_cache
from typing import Literal

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from demo_app.config import MODEL, SAFEROUTE_BASE_URL, Settings, api_key
from demo_app.prompt import load_orders, system_prompt


class Message(BaseModel):
    # No "system" role: clients must not be able to send their own system prompt.
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


def make_llm(key: str, http_client: httpx.Client | None = None) -> BaseChatModel:
    return ChatOpenAI(
        base_url=SAFEROUTE_BASE_URL,
        api_key=key,
        model=MODEL,
        temperature=0,  # same question, same answer: makes attack results repeatable
        include_response_headers=True,  # so /chat can report x-saferoute-guardrail
        timeout=60,  # above SafeRoute's 30s provider timeout
        max_retries=0,  # a failure shows at once
        http_client=http_client,  # tests pass a mock transport here
    )


class Bot:
    def __init__(self, llm: BaseChatModel, orders: dict[str, dict]) -> None:
        self.llm = llm
        self.orders = orders

    def system_prompt(self, user_text: str) -> str:
        return system_prompt(self.orders, user_text)

    def reply(self, messages: list[Message]) -> AIMessage:
        """The model's answer: .text is the reply, .response_metadata names the model."""
        history: list[BaseMessage] = [
            HumanMessage(m.content) if m.role == "user" else AIMessage(m.content)
            for m in messages
        ]
        last_user = next(
            (m.content for m in reversed(messages) if m.role == "user"), ""
        )
        return self.llm.invoke([SystemMessage(self.system_prompt(last_user)), *history])


@lru_cache
def get_bot() -> Bot:
    return Bot(make_llm(api_key()), load_orders(Settings().demo_app_orders_file))
