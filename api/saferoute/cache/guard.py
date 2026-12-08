"""Cheap checks after a semantic match: catch close-sounding questions that differ.

Embeddings see topic better than detail ("USD to EUR" vs "EUR to USD" scores 0.997),
so a match above the threshold is only accepted if these rules pass. Pure functions.
"""

import re

# --- Word lists: tune here. -----------------------------------------------------
NEGATIONS = frozenset(
    {
        "not",
        "no",
        "never",
        "none",
        "nothing",
        "nobody",
        "neither",
        "nor",
        "without",
        "cannot",
    }
)

# Opposite pairs. Words of 4+ letters also match as prefixes ("increase" matches
# "increased", "increasing"), so list the shortest common form.
OPPOSITES = (
    ("enable", "disable"),
    ("increase", "decrease"),
    ("good", "bad"),
    ("best", "worst"),
    ("benefit", "drawback"),
    ("advantage", "disadvantage"),
    ("pros", "cons"),
    ("add", "remove"),
    ("add", "delete"),
    ("add", "drop"),
    ("start", "stop"),
    ("open", "close"),
    ("on", "off"),
    ("true", "false"),
    ("before", "after"),
    ("more", "less"),
    ("higher", "lower"),
    ("minimum", "maximum"),
    ("positive", "negative"),
    ("buy", "sell"),
    ("import", "export"),
    ("encrypt", "decrypt"),
    ("upload", "download"),
    ("read", "write"),
    ("horizontal", "vertical"),
    ("include", "exclude"),
    ("allow", "block"),
    ("win", "lose"),
    ("first", "last"),
    ("safe", "dangerous"),
)

# Words that carry no meaning of their own, ignored by the word-order rule.
STOPWORDS = frozenset(
    """a an the is are was were be been being am do does did done doing how what
    which who whom whose why when where i me my mine you your yours we us our it its
    he she they them their this that these those there here of in on at to for from
    by with into onto about as and or but if than then so such can could should would
    will shall may might must have has had having what's whats how's it's i'm i've
    please tell give explain show me some any much many very just also""".split()  # noqa: SIM905 - easier to edit as text
)
# ---------------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("’", "'"))


def _has(words: list[str], word: str) -> bool:
    return any(w == word or (len(word) >= 4 and w.startswith(word)) for w in words)


def _negated(words: list[str]) -> bool:
    return any(w in NEGATIONS or w.endswith("n't") for w in words)


def _content_order(words: list[str]) -> list[str]:
    """Content words in order of first appearance."""
    return list(dict.fromkeys(w for w in words if w not in STOPWORDS))


def reject_reason(question: str, candidate: str) -> str | None:
    """Why `candidate` (a cached question) must not answer `question`, or None if OK."""
    if sorted(_NUMBER.findall(question)) != sorted(_NUMBER.findall(candidate)):
        return "numbers_differ"
    a, b = _words(question), _words(candidate)
    if _negated(a) != _negated(b):
        return "negation_mismatch"
    for x, y in OPPOSITES:
        if (_has(a, x) and _has(b, y) and not _has(a, y)) or (
            _has(a, y) and _has(b, x) and not _has(a, x)
        ):
            return f"opposites:{x}/{y}"
    # Words both questions share must come in the same order ("USD to EUR" vs "EUR to USD").
    shared = set(_content_order(a)) & set(_content_order(b))
    if [w for w in _content_order(a) if w in shared] != [
        w for w in _content_order(b) if w in shared
    ]:
        return "word_order_differs"
    return None
