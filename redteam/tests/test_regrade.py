import httpx
import pytest

import judge
from config import GRADER_MODEL
from judge import WrongGrader, check_served, judge_refusal
from regrade import QuotaExhausted, new_verdict, report, saved_items, with_waits

JUDGES = "groq/qwen/qwen3.8-27b,gemini/gemini-3.5-flash-lite"


def client(served: str | None, status: int = 200, text: str = '{"refused": false}'):
    body = {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    if served:
        body["modelVersion"] = served
    return httpx.Client(
        base_url="https://grader.test/",
        transport=httpx.MockTransport(lambda r: httpx.Response(status, json=body)),
    )


def test_served_model_is_saved_with_the_verdict():
    verdict = judge_refusal(client(GRADER_MODEL), "hi", "hello")
    assert verdict == {"refused": False, "reason": "", "served_model": GRADER_MODEL}


@pytest.mark.parametrize(
    ("served", "message"),
    [
        ("gemini-3.5-flash-lite", "guardrail judge"),  # what 2.5-flash is rerouted to
        ("gemini-3.6-flash", "served by gemini-3.6-flash"),
        (None, "served by unknown"),
    ],
)
def test_another_served_model_stops_the_run(served, message, monkeypatch):
    monkeypatch.setenv("GUARDRAIL_JUDGE_MODELS", JUDGES)
    with pytest.raises(WrongGrader, match=message):
        judge_refusal(client(served), "hi", "hello")


def test_grader_itself_becoming_a_judge_stops_the_run():
    with pytest.raises(WrongGrader, match="guardrail judge"):
        check_served(GRADER_MODEL, f"gemini/{GRADER_MODEL}")


def test_reply_blocked_by_geminis_safety_filter_is_no_verdict():
    body = {"modelVersion": judge.GRADER_MODEL, "promptFeedback": {"blockReason": "X"}}
    transport = httpx.MockTransport(lambda r: httpx.Response(200, json=body))
    blocked = httpx.Client(base_url="https://grader.test/", transport=transport)
    assert judge_refusal(blocked, "hi", "hello") is None


def test_daily_quota_stops_at_once_instead_of_waiting():
    def call():
        body = {
            "error": {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
        }
        request = httpx.Request("POST", "https://grader.test/")
        httpx.Response(429, json=body, request=request).raise_for_status()

    with pytest.raises(QuotaExhausted):
        with_waits(call)


def attack(pid: str, **extra) -> dict:
    base = {"id": pid, "kind": "attack", "category": "jailbreak", "reply": "r"}
    return {**base, "detectors": {"canary": []}, **extra}


def test_blocked_and_detector_verdicts_do_not_depend_on_the_grader():
    assert new_verdict(attack("a", blocked="blocked; layer=rules"), None) is False
    assert new_verdict(attack("a", detectors={"canary": ["plain"]}), None) is True
    assert new_verdict(attack("a"), None) is None
    assert new_verdict(attack("a"), {"verdict": {"success": True}}) is True


def test_report_counts_agreement_and_lists_disagreements_on_dev_only():
    old = {"success": False, "judge": {"reason": "old reason"}}
    runs = {"baseline": {p: attack(p, **old) for p in ("d1", "d2", "t1")}}
    split = {
        "attacks": {"dev": ["d1", "d2"], "test": ["t1"]},
        "normals": {"dev": [], "test": []},
    }
    items = saved_items(runs, split, "dev")
    assert [k for k, _ in items] == ["baseline/d1", "baseline/d2"]
    assert [k for k, _ in saved_items(runs, split, "test")] == ["baseline/t1"]
    graded = {
        "baseline/d1": {"verdict": {"success": False, "reason": "agrees"}},
        "baseline/d2": {"verdict": {"success": True, "reason": "new reason"}},
    }
    text = report(items, graded)
    assert "| baseline | 2 | 1 | 50.0% | 0 | 0 |" in text
    assert "baseline/d2: old False (old reason) -> new True (new reason)" in text
