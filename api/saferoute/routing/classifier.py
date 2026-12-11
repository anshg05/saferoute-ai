"""Trained router: logistic regression over the embedding of what the user asked.

Weights, bias and threshold come from benchmarks/router/train.py (scikit-learn is used
there only). Here it is one dot product: p(hard) = sigmoid(weights . embedding + bias).
Fails open: if embedding fails, the caller falls back to the rules router.
"""

import json
import logging
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import Depends

from saferoute.cache.semantic import EMBEDDING_MODEL, Embedder, shared_embedder
from saferoute.config import Settings, get_settings
from saferoute.routing.rules import RouteDecision, user_text

logger = logging.getLogger(__name__)

WEIGHTS_FILE = Path(__file__).with_name("router_weights.json")


def sigmoid(z: float) -> float:
    # Two branches so math.exp never overflows for very negative/positive z.
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


@dataclass(frozen=True)
class Classifier:
    weights: np.ndarray
    bias: float
    threshold: float  # p(hard) at or above this goes to the strong model

    @classmethod
    def load(cls, path: Path = WEIGHTS_FILE) -> "Classifier":
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["embedding_model"] != EMBEDDING_MODEL:
            raise ValueError(
                f"{path.name} was trained on {data['embedding_model']}, "
                f"but the gateway embeds with {EMBEDDING_MODEL}"
            )
        return cls(np.asarray(data["weights"]), float(data["bias"]), data["threshold"])

    def probability(self, embedding: list[float]) -> float:
        """p(hard): how likely the cheap model's answer is clearly worse."""
        return sigmoid(float(self.weights @ np.asarray(embedding)) + self.bias)

    def decide(self, embedding: list[float]) -> RouteDecision:
        p = self.probability(embedding)
        tier = "strong" if p >= self.threshold else "cheap"
        return RouteDecision(tier, f"classifier:{p:.2f}")


class ClassifierRouter:
    def __init__(self, classifier: Classifier, embedder: Embedder) -> None:
        self.classifier = classifier
        self.embedder = embedder

    async def decide(self, messages: list[dict[str, Any]]) -> RouteDecision | None:
        """None if the embedding failed: the caller then uses the rules."""
        # shortcut: trained on single-turn prompts; a conversation is embedded as all
        # user turns joined. Retrain with multi-turn labels if that traffic grows.
        try:
            embedding = await self.embedder.embed(user_text(messages))
        except Exception as error:  # noqa: BLE001
            logger.warning("router embedding failed, using rules: %r", error)
            return None
        return self.classifier.decide(embedding)

    async def warm_up(self) -> None:
        """Load the embedding model at startup, so the first request doesn't wait."""
        await self.decide([{"role": "user", "content": "warm up"}])


@lru_cache  # read the weights file once per process
def _classifier() -> Classifier:
    return Classifier.load()


def get_classifier_router(
    settings: Annotated[Settings, Depends(get_settings)],
) -> ClassifierRouter | None:
    """Dependency (tests swap in a fake embedder). None when ROUTER=rules."""
    if settings.router != "classifier":
        return None
    return ClassifierRouter(_classifier(), shared_embedder())
