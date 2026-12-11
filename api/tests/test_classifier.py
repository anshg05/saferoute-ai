import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from saferoute.cache.semantic import EMBEDDING_MODEL, Embedder
from saferoute.config import Settings
from saferoute.routing.classifier import (
    WEIGHTS_FILE,
    Classifier,
    ClassifierRouter,
    get_classifier_router,
    sigmoid,
)
from saferoute.routing.router import Route, route
from saferoute.routing.rules import RouteDecision

TOY = Classifier(np.array([2.0, 0.0]), 0.0, 0.5)  # p(hard) = sigmoid(2*x0)


def test_sigmoid_is_stable_at_the_extremes() -> None:
    assert sigmoid(0) == 0.5
    assert sigmoid(1000) == 1.0
    assert sigmoid(-1000) == 0.0  # no OverflowError


def test_decide_compares_probability_with_threshold() -> None:
    assert TOY.decide([1.0, 5.0]) == RouteDecision("strong", "classifier:0.88")
    assert TOY.decide([-1.0, 5.0]) == RouteDecision("cheap", "classifier:0.12")
    assert TOY.decide([0.0, 0.0]).tier == "strong"  # p == threshold -> strong


def test_shipped_weights_load_and_match_the_embedding_model() -> None:
    data = json.loads(WEIGHTS_FILE.read_text(encoding="utf-8"))
    model = Classifier.load()
    assert data["embedding_model"] == EMBEDDING_MODEL
    assert model.weights.shape == (384,)  # bge-small output size
    assert 0 < model.threshold < 1
    assert 0 < model.probability([0.05] * 384) < 1


def test_load_rejects_weights_for_another_embedding_model(tmp_path: Path) -> None:
    path = tmp_path / "w.json"
    other = {"embedding_model": "other", "weights": [1.0], "bias": 0, "threshold": 0.5}
    path.write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(ValueError, match="trained on other"):
        Classifier.load(path)


class RecordingEmbedder(Embedder):
    def __init__(self, fail: bool = False) -> None:
        self.texts: list[str] = []
        self.fail = fail

    async def embed(self, text: str) -> list[float]:
        self.texts.append(text)
        if self.fail:
            raise RuntimeError("boom")
        return [1.0, 0.0]


def test_router_embeds_only_what_the_user_wrote() -> None:
    embedder = RecordingEmbedder()
    messages = [
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Thanks"},
    ]
    decision = asyncio.run(ClassifierRouter(TOY, embedder).decide(messages))
    assert embedder.texts == ["Hi\nThanks"]
    assert decision == RouteDecision("strong", "classifier:0.88")


def test_router_returns_none_when_embedding_fails() -> None:
    router = ClassifierRouter(TOY, RecordingEmbedder(fail=True))
    assert asyncio.run(router.decide([{"role": "user", "content": "Hi"}])) is None


def test_router_setting_rules_turns_the_classifier_off() -> None:
    assert get_classifier_router(Settings(_env_file=None, router="rules")) is None


def test_route_uses_a_given_decision_for_auto_only() -> None:
    msgs = [{"role": "user", "content": "Hi"}]
    given = RouteDecision("strong", "classifier:0.73")
    assert route("saferoute-auto", msgs, ("c",), ("s",), given) == Route(
        ("s",), "strong:classifier:0.73"
    )
    assert route("saferoute-fast", msgs, ("c",), ("s",), given).label == "cheap:alias"
    assert route("saferoute-auto", msgs, ("c",), ("s",)).label == "cheap:simple"
