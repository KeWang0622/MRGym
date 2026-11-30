"""One ``step`` is bounded and never raises: the two findings of the code review that are not about ``calc``.

1. A numeric argument written as text with a unit is read in time linear in its length. The pattern that read it took
   cubic time on a digit, a run of spaces and one character that is no unit (689 s at 8,000 spaces); the reading is the
   same as that pattern's on 20,000 generated texts, and on every text of the kinds an agent writes.
2. ``Env.step`` answers a value it cannot copy with an error observation; it does not raise (Python >= 3.12 let ``calc``
   show a list nested deeper than ``copy.deepcopy`` can walk).
"""
import itertools
import random
import re
import time

import pytest

import mrgym
from mrgym import interface as I
from mrgym import tools as T
from mrgym.env import Observation

# ---------------------------------------------------------------------------------------------- 1. number with a unit
_OLD = re.compile(rf"^\s*({I._NUMBER})\s*([a-zA-Zµ°%/ ]+?)\s*$")           # the pattern before the change, kept here as the oracle


def _old_number_with_unit(name: str, text: str):
    m = _OLD.match(text)
    if not m:
        return None
    number, unit = float(m.group(1)), m.group(2).strip().lower()
    if unit == "%":
        return ("other", number, "%", round(number / 100, 9), "a fraction") if I.is_fraction(name) else None
    entry = I._own_units(name)
    if not entry:
        return None
    own, others, unit_name = entry
    if unit in own:
        return ("own", number)
    if unit in others:
        return ("other", number, unit, round(number * others[unit], 9), unit_name)
    return None


NAMES = ("tr_ms", "te_ms", "fov_mm", "centre_x_mm", "shim_x_hz_per_mm", "flip_deg", "rotation_deg", "bandwidth_hz_per_px", "offset_hz",
         "phase_fov", "phase_oversampling", "partial_fourier", "water_frac", "matrix", "averages", "sequence")
SPACES = (" ", " ", " ", "  ", "\t", "\n", "\r", "\x0b", "\x0c", "\x1c", "\x1f", "\x85", " ", " ", "　", "")
UNITS = sorted({u for own, others, _ in I.UNITS.values() for u in (*own, *others)} | {"%", "MS", "Ms", "mS", "per", "hz per", "/", "µ", "°", "e", "E",
                                                                                     "k", "m m", "m  s", "ms ms", "hz/ mm", "hz /mm"})
DIGITS = ("0", "1", "5", "12", "250", "0001", "9" * 12, "٣", "１２")           # two with digits that are not ASCII
JUNK = ("!", "?", ",", ";", ":", "_", "-", "+", ".", "(", ")", "[", "=", "*", "\\", "'", '"', "é", "μ", "​", "0", "7")


def _number(rng) -> str:
    kind = rng.randrange(8)
    d = rng.choice(DIGITS)
    body = (d, d + ".", d + "." + rng.choice(DIGITS), "." + d, d + "e" + rng.choice(DIGITS[:4]), d + "E-" + rng.choice(DIGITS[:3]),
            d + "e", d + ".e" + rng.choice(DIGITS[:3]))[kind]
    return rng.choice(("", "", "", "-", "+", "--", "+ ")) + body


def _text(rng, name) -> str:
    """A number, spaces and a unit in the shapes an agent writes, and the same with one or more parts out of place."""
    entry = I._own_units(name)
    fitting = [*entry[0], *entry[1]] if entry else ["%"]               # the units this parameter reads: half of the texts use one
    unit = rng.choice(fitting) if rng.random() < 0.5 else rng.choice(UNITS)
    unit = unit.upper() if rng.random() < 0.2 else unit
    parts = [rng.choice(SPACES), _number(rng), "".join(rng.choice(SPACES) for _ in range(rng.choice((0, 0, 1, 1, 2, 5, 30)))), unit,
             "".join(rng.choice(SPACES) for _ in range(rng.choice((0, 0, 1, 3, 20))))]
    for _ in range(rng.choice((0, 0, 0, 1, 1, 2, 4))):                 # damage: a part dropped, doubled, swapped, or junk put in
        k = rng.randrange(len(parts))
        how = rng.randrange(5)
        if how == 0:
            parts[k] = ""
        elif how == 1:
            parts.insert(k, parts[k])
        elif how == 2:
            parts.insert(k, rng.choice(JUNK))
        elif how == 3:
            parts.insert(k, rng.choice(UNITS))
        else:
            j = rng.randrange(len(parts))
            parts[k], parts[j] = parts[j], parts[k]
    return "".join(parts)[:200]


def test_unit_reading_is_the_old_pattern_on_20000_generated_texts():
    rng = random.Random(20261129)
    seen = {"own": 0, "other": 0, None: 0}
    for k in range(20_000):
        name = NAMES[k % len(NAMES)]
        text = _text(rng, name)
        new, old = I._number_with_unit(name, text), _old_number_with_unit(name, text)
        assert new == old, (name, text, new, old)
        seen[new[0] if new else None] += 1
    assert min(seen.values()) > 1500, seen                             # the generator reaches every outcome, each often


def test_unit_reading_is_the_old_pattern_on_every_short_text_of_a_small_alphabet():
    """Exhaustive: every text of up to five characters over a digit, a dot, an exponent letter, a sign, two spaces, two unit
    letters, the percent sign and one character that is none of them (11 characters: 177,155 texts)."""
    alphabet = "1.e- \tms%!E"
    n = 0
    for length in range(6):
        for chars in itertools.product(alphabet, repeat=length):
            text = "".join(chars)
            for name in ("tr_ms", "phase_fov"):
                assert I._number_with_unit(name, text) == _old_number_with_unit(name, text), (name, text)
            n += 1
    assert n == sum(len(alphabet) ** k for k in range(6))


@pytest.mark.parametrize("tail", ["!", "x", "\t", "", "ms", " ms", "é"])
def test_a_long_run_of_spaces_is_read_in_milliseconds(tail):
    """The review's text at the size limit of one string: 0.17 s at 500 spaces, 689 s at 8,000 before the change."""
    text = ("1" + " " * T.MAX_STRING + tail)[:T.MAX_STRING]
    worst = 0.0
    for name in NAMES:
        t0 = time.perf_counter()
        I._number_with_unit(name, text)
        worst = max(worst, time.perf_counter() - t0)
    assert worst < 0.05, worst
    for spaces in (40, 150):                                           # and the same answer as the old pattern where that one still ends
        short = "1" + " " * spaces + tail
        assert I._number_with_unit("tr_ms", short) == _old_number_with_unit("tr_ms", short)


def test_a_refused_plan_with_a_long_argument_takes_no_time():
    env = mrgym.make("Scanner/NoWrap-v1", level=2, seed=0)
    env.reset()
    for filler in (" ", "\t", " \t", "9", ".", "e", "m", "m ", " m", "/ "):
        text = ("1" + filler * T.MAX_STRING)[:T.MAX_STRING - 1] + "!"
        t0 = time.perf_counter()
        result = env.step({"name": "plan", "arguments": {"sequence": "se", "tr_ms": text}})
        assert time.perf_counter() - t0 < 1.0, filler
        assert result.observation.is_error and not result.terminated
        if env.state()["done"]:                                        # eight refusals end an episode: start another
            env.reset()


# ---------------------------------------------------------------------------------------------- 2. step never raises
class _NoCopy:
    def __deepcopy__(self, memo):
        raise RecursionError("maximum recursion depth exceeded")


def test_step_answers_a_value_it_cannot_copy_and_does_not_raise(monkeypatch):
    env = mrgym.make("Scanner/NoWrap-v1", level=2, seed=0)
    env.reset()
    real = env._call
    monkeypatch.setattr(env, "_call", lambda name, args: Observation(text="x", data={"value": _NoCopy()}) if name == "status" else real(name, args))
    result = env.step({"name": "status", "arguments": {}})              # raised RecursionError before the change
    obs = result.observation
    assert obs.is_error and obs.data["error"]["type"] == "internal_error" and not result.terminated and not result.truncated
    state = env.state()
    assert state["internal_errors"] == 1 and state["rejected_calls"] == 1 and state["tool_calls"] == 0
    assert len(env.transcript()) == 2 and env.transcript()[-1]["is_error"]          # the call is in the transcript
    assert "RecursionError" in env.faults()[0]
    monkeypatch.undo()
    nxt = env.step({"name": "status", "arguments": {}})
    assert not nxt.observation.is_error and env.state()["tool_calls"] == 1


@pytest.mark.parametrize("depth", [20, 100, 300, 480, 500, 600, 800, 990, 1500, 5000])
@pytest.mark.parametrize("shape", ["a = [a]", "a = {'k': a}", "a = {'k': [a]}", "a = (a, 1)"])
def test_step_does_not_raise_for_a_deeply_nested_calc_value(depth, shape):
    """Python >= 3.12 raised from ``step`` between about 490 and 990 levels (lists, dictionaries) and 250 and 490 (a list
    in a dictionary). Whatever the depth and the Python, the answer is an observation and the episode goes on."""
    env = mrgym.make("Scanner/NoWrap-v1", level=2, seed=0)
    env.reset()
    result = env.step({"name": "calc", "arguments": {"expressions": f"a = [1]\nfor i in range({depth}): {shape}\na"}})
    obs = result.observation
    assert obs.tool == "calc" and not result.terminated and not result.truncated
    if obs.is_error:
        assert obs.data["error"]["type"] in ("invalid_value", "internal_error"), obs.text
    assert len(env.transcript()) == 2
    state = env.state()
    assert state["tool_calls"] + state["rejected_calls"] == 1
    assert not env.step({"name": "status", "arguments": {}}).observation.is_error


def test_what_step_returns_shares_nothing_with_the_episode():
    """The copy moved into the ``try``; what it guarantees is unchanged: changing a returned value changes nothing kept."""
    env = mrgym.make("Scanner/NoWrap-v1", level=2, seed=0)
    env.reset()
    first = env.step({"name": "plan", "arguments": {"sequence": "se", "tr_ms": "500 ms", "te_ms": 20}})          # a coerced call
    data = first.observation.data
    assert data.get("coercions"), data.keys()
    kept = repr(env._log[-1]["call"])

    def scribble(v):
        if isinstance(v, dict):
            for k in list(v):
                scribble(v[k])
            v["scribble"] = 1
        elif isinstance(v, list):
            for x in v:
                scribble(x)
            v.append("scribble")
    scribble(data)
    assert repr(env._log[-1]["call"]) == kept
    again = mrgym.make("Scanner/NoWrap-v1", level=2, seed=0)
    again.reset()
    again.step({"name": "plan", "arguments": {"sequence": "se", "tr_ms": "500 ms", "te_ms": 20}})
    for call in ({"name": "plan", "arguments": {"sequence": "se", "tr_ms": 600, "te_ms": 20}}, {"name": "status", "arguments": {}}):
        a, b = env.step(call).observation, again.step(call).observation
        assert a.text == b.text and a.data == b.data

