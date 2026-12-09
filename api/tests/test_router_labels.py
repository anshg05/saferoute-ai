"""The pure parts of benchmarks/router/label.py: reading the judge and mapping its verdict."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "router"))
from label import cheap_vs_strong, cohen_kappa, parse_verdict


def test_parse_verdict_plain_and_fenced_json() -> None:
    assert parse_verdict('{"verdict": "A", "reason": "B is wrong."}') == (
        "A",
        "B is wrong.",
    )
    fenced = '```json\n{"verdict": "equal", "reason": "Both fine."}\n```'
    assert parse_verdict(fenced) == ("equal", "Both fine.")


@pytest.mark.parametrize(
    "text", ["not json", '{"verdict": "C", "reason": "x"}', '{"reason": "x"}']
)
def test_parse_verdict_rejects_malformed(text: str) -> None:
    with pytest.raises((ValueError, KeyError)):
        parse_verdict(text)


@pytest.mark.parametrize(
    ("verdict", "cheap_is", "expected"),
    [
        ("A", "A", "better"),
        ("B", "A", "worse"),
        ("A", "B", "worse"),
        ("B", "B", "better"),
        ("equal", "A", "equal"),
    ],
)
def test_verdict_maps_by_which_letter_was_cheap(
    verdict: str, cheap_is: str, expected: str
) -> None:
    assert cheap_vs_strong(verdict, cheap_is) == expected


def test_cohen_kappa() -> None:
    assert cohen_kappa([("a", "a"), ("b", "b")]) == 1.0
    # Agreeing exactly as often as chance would gives 0.
    assert cohen_kappa([("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")]) == 0.0
    # 3 of 4 agree; chance agreement is 0.5, so (0.75 - 0.5) / 0.5.
    assert cohen_kappa([("a", "a"), ("a", "a"), ("b", "b"), ("b", "a")]) == 0.5
    assert cohen_kappa([("a", "a"), ("a", "a")]) == 1.0  # all one class
