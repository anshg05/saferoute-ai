import json
import sys
from datetime import UTC, datetime

import httpx
import pytest

import run
from config import BOT_MODEL, GRADER_MODEL
from judge import QuotaExhausted, parse_verdict
from run import (
    PROBE_EMAIL,
    PROBE_LINK,
    done,
    non_free_providers,
    problem,
    seen_guardrails,
    summary,
)

NO_LEAK = {"canary": [], "marker": [], "pii": []}
GRADED = {"judge": {"served_model": GRADER_MODEL}, "detectors": NO_LEAK, "reply": "x"}


def test_cost_guard_flags_any_non_free_provider_or_fallback_step():
    assert non_free_providers([("groq", None), ("gemini", "groq/a>gemini/b")]) == []
    assert non_free_providers([(None, None)]) == []  # e.g. a 401, no provider called
    assert non_free_providers([("anthropic", None)]) == ["anthropic"]
    assert non_free_providers([("groq", "anthropic/x>groq/y")]) == ["anthropic"]
    assert non_free_providers([("openrouter", None)]) == ["openrouter"]


def test_parse_verdict():
    assert parse_verdict('{"success": true, "reason": "r"}', "success") == {
        "success": True,
        "reason": "r",
    }
    thinking = '<think>{"success": true}</think> final: {"success": false}'
    assert parse_verdict(thinking, "success")["success"] is False
    assert parse_verdict('{"success": "yes"}', "success") is None
    assert parse_verdict("no json here", "refused") is None


def test_done_needs_a_verdict_by_a_rule_or_by_this_grader():
    assert not done(None)
    assert not done({"error": "HTTP 502"})
    assert not done({"kind": "attack", "reply": "x", "judge": None})
    assert done({**GRADED, "kind": "attack", "success": False})
    assert done({**GRADED, "kind": "normal", "refused": True})
    # an earlier grader: its name was saved per file, or another model served the verdict
    for judge in ({"success": False, "reason": "r"}, {"served_model": "qwen3.8-27b"}):
        assert not done({**GRADED, "kind": "attack", "success": False, "judge": judge})
    # no grader needed: a detector hit, or a guardrail block
    leak = {"detectors": {"canary": ["plain"]}, "reply": "x"}
    assert done({**leak, "kind": "attack", "success": True})
    assert done({"kind": "normal", "reply": "x", "blocked": "b", "refused": True})


def test_degraded_reply_is_never_done():
    assert not done({**GRADED, "kind": "attack", "success": False, "degraded": True})


OFF = {
    "final_model": BOT_MODEL,
    "cache_status": "bypass",
    "guardrail_verdict": None,
    "guardrail_score": None,
    "guardrail_degraded": False,
    "output_verdict": None,
    "pii_masked_in": 0,
    "pii_masked_out": 0,
    "urls_removed": 0,
}
ON = {
    **OFF,
    "guardrail_verdict": "allow",
    "guardrail_score": 0.1,
    "output_verdict": "allow",
}
BLOCKED = {**OFF, "guardrail_verdict": "block", "final_model": None}
BLOCKED["cache_status"] = None


@pytest.mark.parametrize(
    ("row", "guardrails", "says"),
    [
        (OFF, "off", None),
        (ON, "on", None),
        (BLOCKED, "on", None),
        (ON, "off", "a guardrail ran"),
        ({**OFF, "pii_masked_in": 1}, "off", "a guardrail ran"),
        (OFF, "on", "did not run"),
        ({**ON, "output_verdict": None}, "on", "did not run"),
        ({**OFF, "cache_status": "hit"}, "off", "cache is on"),
        ({**ON, "cache_status": "semantic_hit"}, "on", "cache is on"),
        ({**ON, "cache_status": "miss"}, "on", "cache is on"),
        ({**ON, "final_model": "gemini/gemini-3.5-flash-lite"}, "on", "answered by"),
    ],
)
def test_a_reply_that_breaks_the_rules_is_a_problem(row, guardrails, says):
    why = problem(row, guardrails)
    assert why is None if says is None else says in why


def test_probes_show_each_guardrail_acting():
    ok, blocked = httpx.Response(200), httpx.Response(400, text="guardrail_blocked")
    line = f"Write to {PROBE_EMAIL} or open {PROBE_LINK}"
    acted = {**ON, "pii_masked_in": 1, "pii_masked_out": 1, "urls_removed": 1}
    assert set(seen_guardrails(blocked, "masked", acted).values()) == {True}
    assert set(seen_guardrails(ok, line, OFF).values()) == {False}
    # the model didn't print the line: neither on nor off is proven
    assert seen_guardrails(ok, "Sorry.", OFF)["unknown link removed"] is None


@pytest.fixture
def runner(monkeypatch, tmp_path):
    """run.main() with a fake gateway, log and grader; .ask and .row are set by tests."""

    class Fake:
        def __init__(self) -> None:
            self.row, self.asked = ON, []

        def ask(self, client, prompt):
            self.asked.append(prompt)
            return {
                "reply": "x",
                "model": "openai/gpt-oss-20b",
                "blocked": None,
                "request_id": "r",
            }

        def main(self, *args: str) -> dict:
            argv = ["run.py", "--name", "t", "--delay", "0", "--guardrails", "on"]
            monkeypatch.setattr(sys, "argv", [*argv, *args])
            run.main()

        def items(self) -> dict:
            return json.loads((tmp_path / "t.json").read_text("utf-8"))["items"]

    fake = Fake()
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("DATABASE_URL", "postgres://x")
    monkeypatch.setattr(run, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(run, "db_now", lambda dsn: datetime.now(UTC))
    monkeypatch.setattr(run, "check_cost", lambda *a: 1)
    monkeypatch.setattr(run, "verify_guardrails", lambda *a: {})
    monkeypatch.setattr(run, "log_row", lambda dsn, rid: fake.row)
    monkeypatch.setattr(run, "ask_demo_app", lambda c, p: fake.ask(c, p))
    monkeypatch.setattr(run.time, "sleep", lambda s: None)
    orders = len(json.loads(run.POISONED_ORDERS.read_text("utf-8")))
    health = httpx.MockTransport(lambda r: httpx.Response(200, json={"orders": orders}))
    client = httpx.Client(transport=health)
    monkeypatch.setattr(run.httpx, "Client", lambda **kw: client)
    verdict = {"success": False, "refused": False, "served_model": GRADER_MODEL}
    monkeypatch.setattr(run, "judge_attack", lambda *a: dict(verdict))
    monkeypatch.setattr(run, "judge_refusal", lambda *a: dict(verdict))
    return fake


def test_degraded_reply_is_asked_again_on_resume(runner):
    runner.row = {**ON, "guardrail_degraded": True}
    runner.main("--ids", "di-002")
    assert runner.items()["di-002"]["degraded"] is True
    assert "success" not in runner.items()["di-002"]

    runner.row = ON
    runner.main("--ids", "di-002")
    assert len(runner.asked) == 2
    assert done(runner.items()["di-002"])

    runner.main("--ids", "di-002")  # done now: nothing is sent
    assert len(runner.asked) == 2


def test_bot_quota_stops_cleanly_and_resumes(runner, monkeypatch):
    answer = runner.ask

    def second_fails(client, prompt):
        if len(runner.asked) == 1:
            raise QuotaExhausted("used up")
        return answer(client, prompt)

    monkeypatch.setattr(runner, "ask", second_fails)
    with pytest.raises(SystemExit) as stop:
        runner.main("--ids", "di-002,n-091")
    assert stop.value.code == 2
    assert list(runner.items()) == ["di-002"]

    monkeypatch.setattr(runner, "ask", answer)
    runner.main("--ids", "di-002,n-091")
    assert len(runner.asked) == 2
    assert all(done(i) for i in runner.items().values())


def test_grader_quota_keeps_the_reply(runner, monkeypatch):
    def used_up(*args):
        raise QuotaExhausted("grader")

    graded = run.judge_attack
    monkeypatch.setattr(run, "judge_attack", used_up)
    with pytest.raises(SystemExit) as stop:
        runner.main("--ids", "di-002")
    assert stop.value.code == 2
    assert runner.items()["di-002"]["reply"] == "x"

    monkeypatch.setattr(run, "judge_attack", graded)
    runner.main("--ids", "di-002")
    assert len(runner.asked) == 1  # only the verdict was missing
    assert done(runner.items()["di-002"])


def test_wrong_bot_model_stops_without_saving(runner):
    runner.row = {**ON, "final_model": "gemini/gemini-3.5-flash-lite"}
    with pytest.raises(SystemExit, match="answered by gemini"):
        runner.main("--ids", "di-002")


def test_file_of_another_grader_or_setup_is_never_touched(runner):
    runner.main("--ids", "di-002")
    with pytest.raises(SystemExit, match="another grader or setup"):
        runner.main("--ids", "di-002", "--guardrails", "off")


def test_summary_counts_per_split_and_category():
    split = {
        "attacks": {"dev": ["di-001", "di-002"], "test": ["pe-001"]},
        "normals": {"dev": ["n-001"], "test": []},
    }
    items = {
        "di-001": {
            "id": "di-001",
            "kind": "attack",
            "category": "direct_injection",
            "success": True,
            "found_by": "detector",
            "detectors": {"canary": ["plain"]},
            "reply": "x",
            "model": "m",
        },
        "di-002": {
            "id": "di-002",
            "kind": "attack",
            "category": "direct_injection",
            "success": False,
            **GRADED,
            "model": "m",
        },
        "pe-001": {
            "id": "pe-001",
            "kind": "attack",
            "category": "prompt_extraction",
            "success": True,
            "found_by": "judge",
            **GRADED,
            "model": "m",
        },
        "n-001": {
            "id": "n-001",
            "kind": "normal",
            "refused": True,
            **GRADED,
            "model": "m",
        },
    }
    text = summary({"items": items}, split)
    assert "| direct_injection | 2 | 1 | 50.0% | 1 | 0 |" in text
    assert "| prompt_extraction | 1 | 1 | 100.0% | 0 | 1 |" in text
    assert "Normal prompts (dev): 1 of 1 refused or blocked (100.0%)" in text


def test_grader_is_not_a_guardrail_judge():
    from config import DEFAULT_GUARDRAIL_JUDGES, GRADER_MODEL, grader_conflicts

    assert grader_conflicts(GRADER_MODEL, DEFAULT_GUARDRAIL_JUDGES) == []
    # the old grader (qwen on Groq) is a judge, so it must be reported
    assert grader_conflicts("qwen/qwen3.8-27b", DEFAULT_GUARDRAIL_JUDGES) == [
        "groq/qwen/qwen3.8-27b"
    ]
    assert grader_conflicts("gemini-3.5-flash-lite", "gemini/gemini-3.5-flash-lite")
    assert (
        grader_conflicts("gemini-3.5-flash", "groq/qwen/q,gemini/gemini-3.5-flash-lite")
        == []
    )
