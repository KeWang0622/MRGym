"""The stated bounds of ``calc`` hold: time, memory, what is kept between calls, and a typed refusal for a solver that
runs out of iterations (code review of 2026-11-29, findings 3 to 5).

Before: ``e.update(d)`` on 100,000 entries cost 19 steps and 28 ms, so a loop of it reached the step limit after
hours; ``itertools.accumulate`` on text held 2.1 GB against a stated 750 MB; a method kept under a name held 300,000
numbers against a stated 50,000; ``brentq(..., maxiter=5)`` was answered as a fault of the environment; a size of
choices with 10 ** 300 did not come back.

The test of the whole surface (every function, method and syntax form on operands of ``MAX_ITEMS`` elements: about
100,000 probes, half an hour) is not run here; ``PROBES`` is the part of it that failed before, and one probe of every
kind of work.
"""
import math
import resource
import time

import numpy as np
import pytest

import mrgym
from mrgym import calc as C

SETUP = ("import itertools, bisect, functools, copy\nx = list(range(100000))\na = arange(100000)\nd = {i: i for i in range(100000)}\ne = {}\n"
         "s = 'a' * 2000\nls = ['a' * 2000] * 100000\nt = zip(x, x)\nxx = [[1.5] * 300 for _ in range(300)]\nm = array(xx)\ntp = tuple(x)\nbig = 1e9\nhuge = 1e300\n"
         "def f(*v):\n    return 1.0\n")


@pytest.fixture(scope="module")
def operands():
    names = {}
    _execute(SETUP, names)
    return names


def _execute(text, names):
    """Run a text on the given names without ``calc``'s bookkeeping of kept names. Returns (seconds, steps, error or None)."""
    program = C._Compiler().block(C._parse(text).body, True)
    run = C._Run(names)
    before, C._CURRENT.run = getattr(C._CURRENT, "run", None), run
    error, t0 = None, time.thread_time()
    try:
        with np.errstate(all="ignore"):
            program(run)
    except (C.CalcError, MemoryError, RecursionError) as e:
        error = e
    finally:
        seconds = time.thread_time() - t0
        C._CURRENT.run = before
    return seconds, run.steps, error


def _probe(expr, operands, statement=False):
    """One call inside ``try``, on fresh copies of the operands: (best seconds of 3, steps charged, whether it succeeded)."""
    body = expr if statement else f"r_ = {expr}"
    text = f"ok_ = 0\ntry:\n    {body}\n    ok_ = 1\nexcept Exception:\n    pass"
    best = None
    for _ in range(3):
        names = {k: list(v) if type(v) is list else dict(v) if type(v) is dict else v.copy() if isinstance(v, np.ndarray) else v for k, v in operands.items()}
        seconds, steps, error = _execute(text, names)
        assert error is None, (expr, error)
        if best is None or seconds < best[0]:
            best = (seconds, steps, bool(names["ok_"]))
        if seconds < 0.002:
            break
    return best


# (expression, least steps it must be charged). Work on 100,000 elements that was charged 5 to 300 steps before.
PROBES = [
    ("e.update(d)", 100_000), ("d.update(d)", 100_000), ("e.update(t)", 100_000), ("print(x)", 100_000), ("print(d)", 100_000), ("print(xx)", 90_000),
    ("{**d}", 100_000), ("first, *rest = x", 100_000), ("f'{x}'", 100_000), ("'%s' % x", 100_000), ("'%s %s' % (x, x)", 200_000),
    ("a.sum()", 100_000), ("a.max()", 100_000), ("a.argmax()", 100_000), ("a.mean()", 100_000), ("a.fill(1)", 100_000), ("argmin(a)", 100_000),
    ("bisect.bisect(x, 5)", 12_500), ("x[:] = x", 100_000), ("assert not x, x", 100_000), ("x.reverse()", 781), ("x.pop(0)", 781), ("x.insert(0, 1)", 0),
    ("-1 in a", 781), ("a[:] = 1", 781), ("x.clear()", 781),
    # refused, after work on what it was handed: charged all the same
    ("sin(t)", 100_000), ("mean(t)", 100_000), ("array(t)", 100_000), ("reshape(m, ls)", 100_000), ("zeros(x)", 100_000), ("full(x, t)", 100_000),
    ("logspace(a, a)", 200_000), ("linspace(a, 5)", 100_000), ("sum(a, t)", 100_000), ("sum(a, ls)", 100_000), ("isinstance(ls, tp)", 100_000),
    ("np.linalg.solve(t, big)", 100_000), ("subtract(t, x)", 100_000), ("x - ls", 100_000), ("exp(ls)", 100_000), ("reshape(big, xx)", 90_000),
    ("minimize(f, huge, a)", 10_000_000),
]


@pytest.mark.parametrize("expr, least", PROBES, ids=[p[0] for p in PROBES])
def test_work_on_a_large_operand_is_charged_where_it_is_done(operands, expr, least):
    statement = expr.startswith(("print", "assert")) or " = " in expr.split("(")[0]
    seconds, steps, _ = _probe(expr, operands, statement)
    assert steps >= least, (expr, steps)
    # a call that reached MAX_STEPS at this rate would take seconds * MAX_STEPS / steps: under a minute and a half here,
    # with room for a slow machine (the slowest of these takes 0.6 microseconds per step on the reference machine)
    assert seconds * C.MAX_STEPS / steps < 90.0 or seconds < 2e-4, (expr, seconds, steps)


def test_the_loops_of_the_review_end_at_the_step_limit_in_seconds():
    """``e.update(d)`` and ``print(x)`` in a loop: 42,000 s and 6,500 s to the step limit before (scaled from the measured rate)."""
    for body, turns in (("e.update(d)", 400), ("print(x)", 400)):
        text = f"x = list(range(100000))\nd = {{i: i for i in range(100000)}}\ne = {{}}\nfor k in range({turns}):\n    {body}"
        t0 = time.thread_time()
        with pytest.raises(C._Stop, match=f"stopped after {C.MAX_STEPS} steps in the loop of line 4"):
            C.calc(text, {})
        assert time.thread_time() - t0 < 60.0, body                     # 8 s and 1 s on the reference machine


@pytest.mark.parametrize("text", [
    "import itertools\nitertools.combinations_with_replacement(range(100000), 1e300)", "import itertools\nitertools.combinations_with_replacement(range(100000), 1e9)",
    "import itertools\nitertools.combinations(range(100000), 50000)", "import itertools\nitertools.permutations(range(100000))",
    "import itertools\nitertools.permutations(range(100000), 50000)", "import itertools\nitertools.product(range(100000), repeat=1e9)",
    "import itertools\nitertools.product([1, 2], repeat=1e300)", "diff(list(range(100000)), 1e9)", "round(list(range(100000)), 1e9)"])
def test_an_astronomical_count_is_refused_before_it_is_computed(text):
    """``combinations_with_replacement(range(100000), 1e300)`` did not come back (killed after 75 s); ``math.comb(100000,
    50000)`` took a second; ``diff(x, 1e9)`` and ``round(x, 1e9)`` looped in numpy."""
    t0 = time.thread_time()
    try:
        rows = C.calc(text, {})
    except C.CalcError as e:
        rows = None
        assert "more than" in str(e) or "stopped after" in str(e), str(e)
    assert time.thread_time() - t0 < 5.0
    if rows is not None:                                                 # diff and round have an answer (nothing left; nan)
        assert text.startswith(("diff", "round"))


def test_the_number_of_choices_is_exact_below_the_bound_and_capped_above_it():
    cap = C.MAX_ITEMS + 1
    for n in range(0, 26):
        for r in range(0, 28):
            assert C._choices("combinations", n, r) == min(math.comb(n, r), cap), (n, r)
            assert C._choices("permutations", n, r) == min(math.perm(n, r), cap), (n, r)
            if n or r:                                                   # (nothing out of nothing: math.comb(-1, 0) refuses, and so does calc)
                assert C._choices("combinations_with_replacement", n, r) == min(math.comb(n + r - 1, r) if n else 0, cap), (n, r)
    for n, r in ((100000, 2), (100000, 99998), (447, 2), (448, 2), (100000, 1), (100001, 1), (60, 30), (10 ** 6, 10 ** 300)):
        assert C._choices("combinations", n, r) == min(math.comb(n, r) if r < 10 ** 6 else 0, cap), (n, r)
    show = lambda text: C.render(C.calc(text, {}))                       # noqa: E731
    assert show("import itertools\nitertools.combinations([1, 2, 3], 2)") == "[[1, 2], [1, 3], [2, 3]]"
    assert show("import itertools\nlen(itertools.permutations(range(6))); len(itertools.combinations_with_replacement(range(5), 3)); itertools.combinations([1, 2], 5)") \
        == "720\n35\n[]"
    assert show("import itertools\nlen(itertools.product(range(10), repeat=4)); itertools.accumulate([1, 2, 3, 4]); itertools.accumulate([[1], [2]]); "
                "itertools.accumulate(['a', 'b', 'c'])") == "10000\n[1, 3, 6, 10]\n[[1], [1, 2]]\n[a, ab, abc]"
    assert show("diff([1, 4, 9, 16, 25], 2); diff([1, 4, 9], 7); round([1.26, 2.34], 1)") == "[2, 2, 2]\n[]\n[1.3, 2.3]"


# ---------------------------------------------------------------------------------------------- memory
def _peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


@pytest.mark.parametrize("text", [
    "import itertools\nx = itertools.accumulate(['a' * 2000] * 100000)\nlen(x)",            # 2,134 to 2,189 MB in 1.1 s before
    "import itertools\nx = itertools.accumulate([[1.0] * 1000] * 100000)\nlen(x)",
    "import itertools\nx = itertools.accumulate([(1.0,) * 1000] * 100000)\nlen(x)",
    "ls = ['a' * 2000] * 100000\ny = array(ls)", "ls = ['a' * 2000] * 100000\ny = exp(ls)", "ls = ['a' * 2000] * 100000\ny = sum(arange(10), ls)",
    "ls = ['a' * 2000] * 100000\ny = [1.0] - ls", "xx = [['a' * 2000] * 300] * 300\ny = array(xx)", "import itertools\nitertools.product([1, 2], repeat=1e9)"])
def test_no_call_holds_more_than_the_stated_memory(text):
    """An intermediate of numpy or of Python's ``+`` that no step was charged for: an array of 100,000 texts of 2,000
    characters is 800 MB before numpy refuses it."""
    before, t0 = _peak_mb(), time.thread_time()
    with pytest.raises(C.CalcError):
        C.calc(text, {})
    assert time.thread_time() - t0 < 5.0 and _peak_mb() - before < 100.0, (text, _peak_mb() - before)
    assert _peak_mb() < C.MEMORY_BOUND_MB + 600                          # the process, with whatever the other tests of this file left


def test_a_method_kept_under_a_name_counts_what_it_holds():
    """``m = list(range(100000)).copy`` was counted as one number: 40 of them a call, three calls, 300,000 numbers read back
    in a later call against ``MAX_KEPT`` = 50,000."""
    env = mrgym.make("Scanner/NoWrap-v1", level=2, seed=0)
    env.reset()
    for k in range(3):
        r = env.step({"name": "calc", "arguments": {"expressions": "\n".join(f"m{k}_{i} = list(range(100000)).copy" for i in range(40))}})
        assert not r.observation.is_error
        kept = sum(C._size(v) for name, v in env._names.items() if name != C._DROPPED)
        assert kept <= C.MAX_KEPT and not [n for n in env._names if n.startswith("m")], (k, kept)
    r = env.step({"name": "calc", "arguments": {"expressions": "len(m0_0()) + len(m1_0()) + len(m2_0())"}})
    assert r.observation.is_error and ("was not kept" in r.observation.text or "unknown name" in r.observation.text)
    names = {}
    C.calc("x = [1, 2, 3]\nadd = x.append\nadd(4)", names)              # a method of a small list stays, and works in the next call
    assert C._size(names["add"]) == 1 + C._size(names["x"]) == 6 and C._size(7.0) == 1
    assert C.render(C.calc("add(5)\nx", names)) == "x = [1, 2, 3, 4, 5]"


# ---------------------------------------------------------------------------------------------- a typed refusal
@pytest.mark.parametrize("text", ["brentq(lambda x: x * x - 2, 0, 2, maxiter=5)", "import scipy.optimize\nscipy.optimize.ridder(lambda x: x * x - 2, 0, 2, maxiter=6)",
                                  "from scipy.optimize import bisect\nbisect(lambda x: x * x - 2, 0, 2, maxiter=3)"])
def test_a_root_finder_out_of_iterations_is_the_calculators_refusal_not_a_fault_of_the_environment(text):
    with pytest.raises(C.CalcError, match="did not reach its tolerance in [356] iterations"):
        C.calc(text, {})
    env = mrgym.make("Scanner/NoWrap-v1", level=2, seed=0)
    env.reset()
    r = env.step({"name": "calc", "arguments": {"expressions": text}})
    error = r.observation.data["error"]
    assert error["type"] == "invalid_value" and env.state()["internal_errors"] == 0 and env.faults() == []      # was internal_error, 1 fault
    assert env.state()["tool_calls"] == 1 and env.state()["rejected_calls"] == 0                               # a tool call, not a rejected one
    assert C.render(C.calc("round(brentq(lambda x: x * x - 2, 0, 2), 6); round(brentq(lambda x: x * x - 2, 0, 2, maxiter=60), 6)", {})) == "1.414214\n1.414214"


# ---------------------------------------------------------------------------------------------- the clock behind the count
def test_the_clock_stops_what_the_count_does_not_and_only_that(monkeypatch):
    spin = "n = 0\nwhile True:\n    n += 1"
    t0 = time.thread_time()
    with pytest.raises(C._Stop, match=f"stopped after {C.MAX_STEPS} steps"):       # the count, as before: the clock is far away
        C.calc(spin, {})
    assert time.thread_time() - t0 < C.MAX_SECONDS / 10
    monkeypatch.setattr(C, "MAX_SECONDS", 0.2)
    t0 = time.thread_time()
    with pytest.raises(C._Stop, match="stopped after 0.2 seconds of computing: ") as e:
        C.calc(spin, {})
    assert 0.15 < time.thread_time() - t0 < 5.0 and isinstance(e.value, C.CalcError) and "coarser grid" in str(e.value)
    env = mrgym.make("Scanner/NoWrap-v1", level=2, seed=0)             # through the environment: a typed refusal, the episode goes on
    env.reset()
    r = env.step({"name": "calc", "arguments": {"expressions": spin}})
    assert r.observation.data["error"]["type"] == "invalid_value" and "seconds of computing" in r.observation.text and not r.terminated
    assert not env.step({"name": "calc", "arguments": {"expressions": "1 + 1"}}).observation.is_error
    # work that no step is charged for is looked at as well: one slow call per turn, a handful of steps each
    monkeypatch.setitem(C.FUNCTIONS, "slow", lambda: time.sleep(0.01) or sum(range(20000)) and 1.0)
    t0 = time.thread_time()
    with pytest.raises(C._Stop, match="seconds of computing"):
        C.calc("for k in range(100000):\n    slow()", {})
    assert time.thread_time() - t0 < 30.0


def test_the_clock_is_the_threads_own_and_a_run_with_its_own_limit_has_none():
    assert C._clock is getattr(time, "thread_time", time.process_time) and C.MAX_SECONDS == 300 and C._LOOK == 4096
    assert C._IDLE.deadline is None and C._IDLE.limit == C._IDLE.most == 1 << 62
    run = C._Run({})
    assert run.most == C.MAX_STEPS and run.limit == C._LOOK and run.deadline is not None
    run.steps = C._LOOK + 1
    run.stop(None)                                                       # a look at the clock: nothing happens, the next look is set
    assert run.limit == run.steps + C._LOOK
    run.steps = C.MAX_STEPS + 1
    with pytest.raises(C._Stop, match=f"stopped after {C.MAX_STEPS} steps"):
        run.stop(3)
    limited = C._Run({}, limit=10)
    limited.steps = 11
    with pytest.raises(C._Stop, match="stopped after 10 steps"):
        limited.stop(None)


# ---------------------------------------------------------------------------------------------- what did not change
# Steps charged for programs of the kind a model writes, recorded on the tree before the change (commit 4a32018).
UNCHANGED = [
    ("x = [i * 0.5 for i in range(1000)]\ns = sum(x); m = max(x); n = len(x)\nprint(s, m, n)", 10027),
    ("best = None\nfor T1 in range(100, 3000, 5):\n    r = sum((1 - 2 * exp(-ti / T1) - s) ** 2 for ti, s in zip([50, 400, 900, 2000], [-0.9, -0.3, 0.3, 0.8]))\n"
     "    if best is None or r < best[0]:\n        best = (r, T1)\nprint(best)", 72560),
    ("d = {}\nfor k in range(5000):\n    d[k % 37] = d.get(k % 37, 0) + 1\nprint(len(d), d[3])", 105022),
    ("stack = list(range(3000))\nn = 0\nwhile stack:\n    n += stack.pop()\nprint(n)", 51015),
    ("q = list(range(1500))\nn = 0\nwhile q:\n    n += q.pop(0)\nprint(n)", 27015),
    ("x = []\nfor i in range(20000):\n    x.append(i * 2)\nprint(len(x), x[-1])", 220016),
    ("rows = [(i, i * i) for i in range(500)]\nrows.sort(key=lambda r: -r[1])\nprint(rows[0], min(rows), sorted(rows)[:2])", 28042),
    ("f = lambda T: 1 - 2 * exp(-300 / T)\nprint(brentq(f, 100, 3000))", 744),
    ("popt, pcov = curve_fit(lambda t, a, T: a * (1 - 2 * exp(-t / T)), [50, 400, 900, 2000], [-0.9, -0.3, 0.3, 0.8], [1, 800])\nprint(popt)", 4216),
    ("print('%.2f %.3f' % (3.14159, 2.71828)); print(f'{1/3:.4f}', [round(v, 2) for v in (1.234, 5.678)])", 33),
    ("x = list(range(100)); y = x[10:20] + x[:5]; z = [v for v in x if v % 3 == 0]\nprint(len(y), len(z), 17 in x, x.index(42), x.count(3))", 1789),
    ("import itertools\nprint(len(itertools.product([1, 2, 3], [4, 5])), itertools.accumulate([1, 2, 3, 4]), len(itertools.combinations(range(8), 3)), "
     "len(itertools.permutations([1, 2, 3])))", 702),
    ("m = [[1, 2], [3, 4]]\nprint(np.linalg.inv(m), dot(m, [1, 1]), transpose(m))", 131),
    ("t = [10, 20, 40, 80]; s = [0.9, 0.8, 0.65, 0.42]\np = polyfit(t, log(s), 1)\nprint(-1 / p[0])", 191),
    ("first, *rest = [1, 2, 3, 4]\na, b = (5, 6)\nd = {**{'x': 1}, 'y': 2}\nprint(first, rest, a, b, d)", 46),
    ("words = 'a b c d'.split()\nprint(' '.join(words), len(words), 'TR %d ms' % 500, 'x'.upper())", 39),
    ("x = linspace(0, 1, 101)\nprint(interp(0.333, x, x * x), trapz(x * x, x), diff([1, 4, 9])[0], percentile(x, 50), median(x))", 2084),
    ("a = array([3.0, 1.0, 2.0]); b = a.copy(); b.sort()\nprint(a.sum(), a.mean(), a.max(), a.argmin(), b, a.tolist(), a.round(1))", 128),
    ("x = [5, 3, 8]; x.insert(0, 1); x.reverse(); x.extend([9, 9]); x.remove(3); y = x.copy(); y.clear()\nprint(x, y, sorted(x), sum(x) / len(x))", 113),
    ("def model(ti, t1):\n    return abs(1 - 2 * exp(-ti / t1))\ngrid = [[model(ti, t1) for ti in (100, 500, 900)] for t1 in range(200, 2000, 50)]\n"
     "print(len(grid), min(min(r) for r in grid))", 2878),
    ("n = 0\ni = 0\nwhile i < 200000:\n    i += 1\n    n += i % 7\nprint(n)", 2800013),
    ("x = list(range(2000))\ntotal = 0\nfor i in range(len(x)):\n    if i < len(x) - 1:\n        total += x[i + 1] - x[i]\nprint(total)", 62006),
    ("import math\nvals = [math.sqrt(v) for v in range(1, 400)]\nprint(max(vals), min(vals), round(sum(vals) / len(vals), 3), any(v > 19 for v in vals), "
     "all(v > 0 for v in vals))", 8820),
]
# ... and the four of that list of 27 whose count rose, with what each now pays for: (text, steps before, steps now).
CHANGED = [
    ("import numpy as np\nt = np.linspace(0, 3000, 2000)\ns = 1 - 2 * np.exp(-t / 900)\ni = int(np.argmin(np.abs(s)))\nprint(t[i])", 20054, 22050),   # argmin of 2,000
    ("a = arange(5000)\nprint(a.sum(), a.mean(), a.max(), a.std(), a.argmax())", 20082, 35056),      # three reductions written as methods: as sum(a) always was
    ("x = list(range(5000))\nprint(x)", 35010, 40010),                                                # 5,000 numbers written out
    ("big = list(range(3000))\nq = 0\nwhile big:\n    q += big.pop(0)\nprint(q)", 54015, 72311),      # pop(0) of a list of more than 2,048: the rest moves up
]


def _steps(text):
    runs, init = [], C._Run.__init__

    def record(self, *a, **kw):
        init(self, *a, **kw)
        runs.append(self)
    C._Run.__init__ = record
    try:
        C.calc(text, {})
    finally:
        C._Run.__init__ = init
    return runs[-1].steps


@pytest.mark.parametrize("text, steps", UNCHANGED, ids=[f"program {k}" for k in range(len(UNCHANGED))])
def test_a_program_that_handles_little_data_per_call_is_charged_what_it_was(text, steps):
    assert _steps(text) == steps


@pytest.mark.parametrize("text, before, now", CHANGED, ids=[f"program {k}" for k in range(len(CHANGED))])
def test_the_programs_whose_count_rose_and_by_how_much(text, before, now):
    assert before < _steps(text) == now < 2.5 * before


def test_what_is_exempt_stays_exempt():
    assert C._LIGHT[C.FUNCTIONS["len"]] is None and C._SMALL == 64
    # the counts of the tree before the change: len(x) of a long list in a loop condition, d.get / d.setdefault on a large
    # dictionary, x.append / x.pop() on a long list are constant work, and are charged as that
    assert _steps("x = list(range(50000))\nn = 0\ni = 0\nwhile i < len(x):\n    n += x[i]\n    i += 1000\nlen(x); n") == 350823
    assert _steps("d = {i: i for i in range(50000)}\nfor k in range(1000):\n    v = d.get(k, 0)\n    d.setdefault(k, 0)\nlen(d)") == 370020
    assert _steps("x = list(range(50000))\nfor k in range(1000):\n    x.append(k)\n    v = x.pop()\nlen(x)") == 365014
