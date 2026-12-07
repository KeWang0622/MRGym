"""The generator ``minphase`` builds or refuses a call the same way however numpy's linear algebra is threaded.

The case that made this file: twelve ``design`` calls of 1000 to 2000 samples with tbw x transition between 7.2 and
16.8 (``OVER_LENGTH``). A process with one BLAS thread built all twelve; the same package with two threads built
three; with another numpy and scipy it built six with one thread and none with two. For such a call
``scipy.signal.remez`` gives up, the exchange of ``bound.best`` starts from ``numpy.linalg.lstsq`` instead, and the
error of that start on the two bands is rounding noise: it differs in the last bits with the number of threads and
with the version of the linear algebra library, and whether the exchange found its alternations in it, and whether
the polynomial it levelled stayed between 0 and 1 in the free band, differed with them. (The package asks for one
thread when it is imported, ``mrgym/__init__.py``; that reaches numpy only when the package is imported first.)

``bound.equiripple_b`` refuses a call above ``bound.MAX_FREE_BAND`` = 6 of tbw x transition before anything is
computed: a product of the arguments, the same on every machine. Below it the exchange decides as before
(``LADDER``: one specification at one gradient, from the shortest pulse to five and a half times its length).

    in this process          the twelve calls and the calls above the limit are refused by the closed form (the
                             exchange is replaced by a function that fails); the limit itself is not refused by it;
                             a gradient that is too strong for the raster is still named first; the ladder builds
                             and refuses as written here (the same on every numerical stack the tests run on)
    in fresh interpreters    numpy imported before the package, ``OMP_NUM_THREADS`` 1 and 4 and no other thread
                             variable: the same calls built, the same refusals word for word, the waveforms equal
                             to ``WAVEFORM_RTOL`` of their peak (last-bit differences of the linear algebra remain)
"""
import json
import math
import os
import subprocess
import sys

import numpy as np

from mrgym.design import bound, tool
from mrgym.design.units import HZ_PER_MT_M_MM

KEYS = ("duration_ms", "tbw", "transition", "flip_deg", "thickness_mm", "tol_in_deg", "max_out_deg")
OVER_LENGTH = (
    (18.0, 20.0, 0.5, 32.0, 5.0, 1.3, 1.3),
    (16.0, 24.0, 0.5, 32.0, 8.0, 2.0, 1.0),
    (14.0, 24.0, 0.3, 23.0, 5.0, 1.2, 0.7),
    (20.0, 24.0, 0.7, 28.0, 6.0, 20.0, 20.0),
    (12.0, 24.0, 0.45, 39.0, 3.125, 1.0, 1.6),
    (20.0, 24.0, 0.5, 37.0, 3.5, 1.9, 1.5),
    (10.0, 24.0, 0.4, 32.0, 4.0, 2.0, 2.0),
    (10.0, 24.0, 0.3, 24.0, 5.0, 1.2, 0.7),
    (20.0, 24.0, 0.6, 34.0, 3.5, 1.7, 1.4),
    (15.0, 24.0, 0.5, 39.0, 2.4, 1.6, 1.2),
    (17.3, 24.0, 0.3, 20.0, 1.0, 1.0, 0.6),
    (20.0, 24.0, 0.45, 39.0, 4.2, 5.0, 5.0),
)
SPEC = dict(flip_deg=30.0, thickness_mm=5.0, transition=0.3, tol_in_deg=1.5, max_out_deg=1.2)   # 53 samples at 32 mT/m: the bound
LADDER = ((53, "built"), (106, "built"), (159, "built"), (212, "built"), (245, "built"), (280, "no profile found"), (293, "no profile found"),
          (294, "tbw x transition"), (336, "tbw x transition"))
WAVEFORM_RTOL = 1e-5
ABOVE = "is above 6: the pulse is several times longer than its mask needs and the generator does not build it"


def over_length(row) -> dict:
    return dict(zip(KEYS, row), kind="minphase", amplitude=1.0, freq_hz=0.0)


def ladder(samples: int) -> dict:
    """``SPEC`` at 32 mT/m with this many samples: tbw x transition = 0.0204 x samples."""
    t = round(samples * 0.01, 6)
    return dict(kind="minphase", duration_ms=t, tbw=math.floor(HZ_PER_MT_M_MM * 32.0 * 5.0 * t * 1e-3 * 1e6) / 1e6, **SPEC)


def outcome(call) -> tuple:
    try:
        return "built", tool.build(call)[0]
    except tool.Refusal as e:
        return "refused", e


def test_the_twelve_calls_are_refused_by_the_closed_form(monkeypatch):
    def no_exchange(*a, **k):
        raise AssertionError("the exchange ran")
    monkeypatch.setattr(bound, "best", no_exchange)
    for row in OVER_LENGTH:
        call = over_length(row)
        how, e = outcome(call)
        assert how == "refused" and e.parameter == "tbw"
        assert f"tbw x transition = {call['tbw'] * call['transition']:.4g} {ABOVE}" in e.message
        assert e.message.endswith("keeps its gradient)")                 # the tool passes on 220 characters: nothing is cut


def test_the_limit_is_on_the_product_and_the_limit_itself_passes_it(monkeypatch):
    seen = []
    monkeypatch.setattr(bound, "best", lambda n, p, **k: seen.append(n))            # returns None: "no profile found", after the closed form
    base = dict(kind="minphase", flip_deg=30.0, duration_ms=3.0, thickness_mm=5.0, tol_in_deg=1.5, max_out_deg=1.2)
    for tbw, transition, above in ((24.0, 0.25, False), (12.0, 0.5, False), (7.5, 0.8, False), (24.0, 0.2501, True), (12.0, 0.5001, True),
                                   (6.4, 0.95, True), (24.0, 0.95, True)):
        how, e = outcome(dict(base, tbw=tbw, transition=transition))
        assert how == "refused" and ("tbw x transition" in e.message) == above, (tbw, transition, e.message)
    assert seen == [300, 300, 300]
    assert bound.MAX_FREE_BAND == 6.0


def test_a_gradient_too_strong_for_the_raster_is_still_named_first():
    how, e = outcome(dict(kind="minphase", flip_deg=30.0, duration_ms=0.3, tbw=24.0, thickness_mm=5.0, transition=0.5, tol_in_deg=1.5, max_out_deg=1.2))
    assert how == "refused" and "gradient is too strong" in e.message and e.parameter == "tbw"


def test_the_ladder_builds_and_refuses_as_written():
    for samples, want in LADDER:
        how, got = outcome(ladder(samples))
        if want == "built":
            assert how == "built" and got.n == samples and got.call["design"]["use"] <= 1.0, samples
        else:
            assert how == "refused" and want in got.message, (samples, got)
            assert got.parameter == ("tbw" if want == "tbw x transition" else "duration_ms")


CHILD = """
import json, sys
import numpy, scipy.signal                      # before the package: numpy's BLAS takes its thread count from the environment
from mrgym.design import tool
out = []
for call in json.loads(sys.argv[1]):
    try:
        p = tool.build(call)[0]
        out.append(["built", [float(x) for x in p.b1_ut.real], [float(x) for x in p.b1_ut.imag]])
    except tool.Refusal as e:
        out.append(["refused", e.message])
print(json.dumps(out))
"""


def fresh(calls, threads: int) -> list:
    env = {k: v for k, v in os.environ.items() if k not in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    env.update(PYTHONHASHSEED="1", OMP_NUM_THREADS=str(threads))
    out = subprocess.run([sys.executable, "-c", CHILD, json.dumps(calls)], env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_fresh_interpreters_with_one_and_four_threads_build_and_refuse_the_same_calls():
    calls = [over_length(row) for row in OVER_LENGTH] + [ladder(samples) for samples, _ in LADDER]
    one, four = fresh(calls, 1), fresh(calls, 4)
    assert [r[0] for r in one] == [r[0] for r in four], "built / refused differs between 1 and 4 threads"
    assert [r[0] for r in one] == ["refused"] * len(OVER_LENGTH) + ["built" if want == "built" else "refused" for _, want in LADDER]
    for call, a, b in zip(calls, one, four):
        if a[0] == "refused":
            assert a[1] == b[1], call
        else:
            wa, wb = np.array(a[1]) + 1j * np.array(a[2]), np.array(b[1]) + 1j * np.array(b[2])
            assert wa.shape == wb.shape and float(np.abs(wa - wb).max()) <= WAVEFORM_RTOL * float(np.abs(wa).max()), call
