"""Recorded ``calc`` calls of an open model, replayed: a small sample of whole episodes
(``tests/data/calc_corpus_sample.jsonl``; whole episodes, because the names of one call are there for the next). The
replay gives the stored outcome of every call, twice the same, and what is still refused is the model's own slip."""
import hashlib
import json
import os
import re

import pytest

from mrgym import calc as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(ROOT, "tests", "data", "calc_corpus_sample.jsonl")
SLIPS = ("arguments", "not Python", "unknown name", "agent: ")           # classes that are the agent's own slips


def norm(message: str) -> str:
    message = re.sub(r"'[^']*'|\"[^\"]*\"", "'..'", message)
    message = re.sub(r"-?\d+(\.\d+)?(e[-+]?\d+)?", "N", message)
    return message


# Refusals of a value that are the text's own mistake (Python refuses the same text), by the start of the message.
AGENT = (
    "index N is out of range", "index out of range", "none has no", "arithmetic with none", "cannot loop over none", "a number is needed here, not none",
    "N names on the left", "no key", "an index is a whole number", "a slice takes whole numbers", "len of", "cannot loop over a number",
    "a number has no elements", "min / max of an empty", "the text has N % place", "arithmetic needs lists of one length",
    "arithmetic needs a list of numbers of one length", "text takes no arithmetic", "a number is needed here, not text",
    "a number is needed here, not a dictionary", "a number is needed here, not a function", "functions nested more than", "assert failed",
    "none and", "a list and", "a number and", "text and", "none has no order", "pop from an empty", "a tuple cannot be changed",
    "a list of comparisons is neither", "true / false has no elements", "a function has no elements", "a list has no elements",
    "mean of an empty", "only an element of", "a key is text or a number", "range takes one to three whole numbers", "complex numbers have no order",
    "%", "the format", "interp(x, xs, ys) needs", "polyfit", "brentq(f, a, b) needs f(a) and f(b)", "dot: the shapes",
    "solve(A, b)", "curve_fit", "index: ", "remove: ", "`in` needs", "value N for %", "a range of more than N numbers can only", "a list of more than",
    "a grid of more than", "a range of more than", "these lists do not fit together", "nothing to stack", "the number of repeats",
    "these values cannot be ordered", "fsolve did not converge", "least_squares", "minimize", "interp(x, xp, fp", "text * n repeats",
    "the result has more than", "argmin / argmax of an empty", "N unknowns need", "** takes a dictionary",
)


def classify(error) -> str:
    """The class of a refusal: whose slip it is, and what it is."""
    if error is None:
        return "ok"
    if isinstance(error, SyntaxError):
        return "not Python"
    kind = getattr(error, "kind", "value")
    message = norm(str(error))
    if isinstance(error, C._Stop):
        return "step limit"
    if kind == "unknown":
        return "unknown name"
    if kind == "unsupported":
        return "calc has no: " + message[:44]
    called = re.match(r"^([\w.]+|the function) takes N argument|^[\w.]+ has no argument|^[\w.]+: \w+ is given twice|^\S+ is .*, not a function", message)
    if called or any(message.startswith(a) for a in AGENT) or re.match(r"^[\w.\[\]'() ]+: ", message):
        return "agent: " + message[:44]
    return "value: " + message[:44]


@pytest.fixture(scope="module")
def episodes():
    with open(SAMPLE) as f:
        return [json.loads(line) for line in f if line.strip()]


def replay(episodes):
    out = []
    for episode in episodes:
        names = {}
        for call in episode["calls"]:
            try:
                shown, error = C.render(C.calc(call["text"], names)), None
            except C._CALC_ERRORS as e:
                shown, error = None, e
            said = shown if error is None else str(error)[:200]
            out.append((classify(error), hashlib.sha256((said or "").encode()).hexdigest()[:16]))
    return out


def test_the_sample_replays_as_stored_and_the_same_twice(episodes):
    stored = [(call["cls"], call["shown"]) for episode in episodes for call in episode["calls"]]
    assert 60 <= len(stored) <= 150 and len(episodes) >= 12
    first = replay(episodes)
    assert first == replay(episodes)                                     # no clock, no random number, no state between episodes
    differ = [(k, a[0], b[0]) for k, (a, b) in enumerate(zip(first, stored)) if a != b]
    assert not differ, differ[:5]


def test_what_the_sample_still_refuses_is_the_models_own_slip(episodes):
    calls = [call for episode in episodes for call in episode["calls"]]
    before = sum(call["was_refused"] for call in calls)
    after = [call["cls"] for call in calls if call["cls"] != "ok"]
    assert before >= 20 and len(after) <= before // 2                    # the sample is drawn from episodes with a refusal
    assert all(cls.startswith(SLIPS) for cls in after), sorted(set(after))
    lifted = [call for call in calls if call["was_refused"] and call["cls"] == "ok"]
    assert sum(call["was_limit"] for call in lifted) >= 3                # programs the old step limit stopped, finishing now


def test_the_classes_of_a_refusal():
    assert classify(None) == "ok" and classify(SyntaxError("x")) == "not Python"
    assert classify(C.CalcError("unknown name 'x'", "unknown")) == "unknown name"
    assert classify(C._Stop("stopped after 5 steps")) == "step limit"
    assert classify(C.CalcError("index 5 is out of range: the list has 3 element(s)", "value")).startswith("agent: ")
    assert classify(C.CalcError("no sets in calc: use a list", "unsupported")).startswith("calc has no: ")
