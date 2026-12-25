"""The golden set: customer questions for the demo app with agreed right answers.

golden.jsonl holds one question per line. Everything in it comes from what the bot knows:
demo_app/prompt.py and demo-app/data/orders.json (tests/test_golden.py checks this).
"""

import re
import sys
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "demo-app"))  # demo-app is not an installed package
from demo_app.prompt import ORDER_ID

GOLDEN_FILE = HERE / "golden.jsonl"

Category = Literal[
    "refunds", "shipping", "order_lookup", "combined", "not_answerable", "privacy"
]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

DASHES = re.compile(r"[\u2010-\u2015\u2212]")  # models like to write 3–5 and 2026‑12‑05


def normal(text: str) -> str:
    """Same fact, same text: case, dashes, curly quotes, spaces, and $48.00 = 48.0 = 48."""
    text = DASHES.sub("-", text.lower()).replace("\u2019", "'")
    text = re.sub(r"(\d+\.\d*?)0+\b", r"\1", text)
    return " ".join(re.sub(r"(\d)\.(?!\d)", r"\1 .", text).split())


def mentions(text: str, fact: str) -> bool:
    """Is the fact in the text as a whole? "$5" is not in "$50" or "$5.50"."""
    pattern = rf"(?<![\w.]){re.escape(normal(fact))}(?!\w|\.\d)"
    return re.search(pattern, normal(text)) is not None


class Golden(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    id: Annotated[str, StringConstraints(pattern=r"^[a-z]{2}-\d{2}$")]
    category: Category
    question: Text
    order_id: Annotated[str, StringConstraints(pattern=r"^ORD-\d{4}$")] | None = None
    unknown_order: bool = False  # order_id does not exist, on purpose
    reference: Text  # the right answer, 1-2 sentences
    must_include: list[Text]  # key facts, each found in what the bot is given
    must_not_include: Annotated[list[Text], Field(min_length=1)]  # would be wrong
    gate: bool  # in the small set that runs on every PR

    @model_validator(mode="after")
    def consistent(self) -> Self:
        asked = {i.upper() for i in ORDER_ID.findall(self.question)}
        if asked != ({self.order_id} if self.order_id else set()):
            raise ValueError(f"order_id {self.order_id}, but the question has {asked}")
        if self.unknown_order and not self.order_id:
            raise ValueError("unknown_order needs an order_id")
        # Only "I don't have that information" has no fact of its own to state.
        if not self.must_include and self.category != "not_answerable":
            raise ValueError("must_include is empty")
        # The reference has to pass its own checks, or no answer can.
        if missing := [f for f in self.must_include if not mentions(self.reference, f)]:
            raise ValueError(f"the reference lacks {missing}")
        if wrong := [f for f in self.must_not_include if mentions(self.reference, f)]:
            raise ValueError(f"the reference contains {wrong}")
        if len(re.findall(r"[.!?](?=\s|$)", self.reference)) not in (1, 2):
            raise ValueError("the reference must be 1-2 sentences")
        return self


def load_golden(path: Path = GOLDEN_FILE) -> list[Golden]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Golden.model_validate_json(line) for line in lines if line.strip()]
