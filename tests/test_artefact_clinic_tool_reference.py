"""``tool_reference`` of ``Scanner/ArtefactClinic-v0``: the decisions of the reference from what the tools return.

What is pinned here: the policy is a reported control (the gate plays it and no verdict depends on it) that the gate
classifies as tool-only; it plays with ``scanner_info``, ``plan``, ``scan``, ``read_regions`` and ``submit`` alone, on a
scanner that hands out no image array and behind an environment that offers nothing but its tools; every pixel it
uses is a number of the read-out table as printed; its noise is the spread of the pixels of its circles at the ends
of the readout axis; of a finer image it reads the pixels the block average needs; and on fixed seeds of every level
it passes with the scans and the answer of the reference.
"""
import collections

import numpy as np
import pytest

import mrgym
from mrgym import gate, policies
from mrgym.envs.artefact_clinic import controls, metrics

ID = "Scanner/ArtefactClinic-v0"
NAME = "tool_reference"
TOOLS = {"scanner_info", "plan", "scan", "read_regions", "submit"}
# (level, seed, what the episode holds): both fat mechanisms of the searched levels, both looks of level 3
EPISODES = [(1, 0, "opposed_phase_cancellation"), (2, 1, "chemical_shift_displacement"), (3, 0, "susceptibility_signal_loss"),
            (3, 2, "periodic_motion_ghost")]


class OnlyTools:
    """An environment reduced to what ``ToolScanner`` needs to pass a tool call on. Anything else (the stored arrays,
    the hidden world, the episode config, a private attribute) is not there: reaching for it raises."""

    def __init__(self, env):
        self.step, self.state, self._tool_specs = env.step, env.state, env._tool_specs


def _play(level, seed, name, guarded=False):
    """One episode of a control policy: (result, delivered answer, {tool name: calls})."""
    env = mrgym.make(ID, level=level, seed=seed)
    calls, step, answer = collections.Counter(), env.step, {}

    def counted(call):
        calls[call["name"]] += 1
        return step(call)
    env.step = counted

    def policy(sc):
        answer.update(controls.policies()[name](policies.ToolScanner(OnlyTools(sc.env)) if guarded else sc))
        return answer
    result = policies.run(env, policy)
    del env.step
    return result, answer, dict(calls)


def test_it_is_a_reported_control_classified_tool_only_and_no_verdict_depends_on_it():
    assert NAME in controls.REPORTED and NAME in controls.policies() and controls.DESCRIPTIONS[NAME]
    assert controls.REFERENCE == "reference" and NAME not in controls.MUST_FAIL and NAME not in controls.ABLATIONS
    access = gate.reference_access(mrgym.spec(ID))
    assert access[NAME] == "tool-only" and access["reference"] == "reads arrays"
    n = 300
    passes = {controls.REFERENCE: np.ones(n, bool), "fixed_recipe#0": np.zeros(n, bool)}
    passes.update({k: np.zeros(n, bool) for k in (*controls.MUST_FAIL, *controls.ABLATIONS) if k != "fixed_recipe"})
    passes.update({k: np.ones(n, bool) for k in controls.REPORTED})
    for level in (1, 2, 3):
        passed = gate.decide(passes, controls, level, n)
        failed = gate.decide(dict(passes, **{NAME: np.zeros(n, bool)}), controls, level, n)
        assert passed["verdict"] == failed["verdict"] == "admitted" and passed["reasons"] == failed["reasons"] == []
        assert {k: v for k, v in passed.items() if k != "reported"} == {k: v for k, v in failed.items() if k != "reported"}
        assert passed["reported"][-1] == dict(policy=NAME, passed=n, rate=1.0)
        assert failed["reported"][-1] == dict(policy=NAME, passed=0, rate=0.0)


@pytest.mark.parametrize("level,seed,holds", EPISODES, ids=[f"level{lv}-{what}" for lv, _, what in EPISODES])
def test_it_passes_through_the_tools_alone_with_the_scans_and_the_answer_of_the_reference(level, seed, holds, monkeypatch):
    ref, ref_answer, ref_calls = _play(level, seed, "reference")
    assert ref.reward == 1.0 and holds in {c for v in ref_answer["causes"].values() for c in v}
    assert ref_calls["view"] >= 1 and "read_regions" not in ref_calls   # the reference reads arrays, in process

    def no_array(*a, **kw):
        raise AssertionError("the policy asked for the image array")
    monkeypatch.setattr(policies.ToolScanner, "view", no_array)
    got, answer, calls = _play(level, seed, NAME, guarded=True)
    assert got.reward == 1.0 and not got.info["policy_error"] and got.info["score"]["checks"]["measured"]
    assert set(calls) == TOOLS and calls["submit"] == 1 and sum(calls.values()) <= 100 < mrgym.spec(ID).max_steps
    assert answer["causes"] == ref_answer["causes"] and answer["protocol"] == ref_answer["protocol"]
    assert got.info["budget"]["scans"] == ref.info["budget"]["scans"] == calls["scan"]
    assert got.info["budget"]["used_s"] == ref.info["budget"]["used_s"] <= got.info["budget"]["budget_s"]


@pytest.fixture(scope="module")
def first_scan():
    """The complaint protocol of a level-3 instance, scanned through the tools: (env, scanner, task, dry run, scan)."""
    env = mrgym.make(ID, level=3, seed=0)
    env.reset()
    sc = policies.ToolScanner(env)
    t = sc.info()["task"]
    return env, sc, t, sc.plan(t["current_protocol"]), sc.scan(t["current_protocol"], rois=[])


def test_every_pixel_it_uses_is_a_number_the_read_out_table_prints(first_scan):
    env, sc, t, pl, r = first_scan
    px = controls._Pixels(sc, r["scan_index"], pl["realised"], r["shape"][1:])
    wanted = metrics.area_mask(pl["realised"], t["findings"][0])
    px.read(wanted)
    cells = np.argwhere(px.known)
    assert 4 <= len(cells) <= controls.CIRCLES_PER_CALL and np.array_equal(px.known, wanted != 0)
    # the same circles as an agent calls them: the text of the observation holds every number the policy kept
    circles = [dict(id=f"p{n}", y_mm=float(px.y[i]), x_mm=float(px.x[j]), radius_mm=controls.PIXEL_RADIUS_MM) for n, (i, j) in enumerate(cells)]
    obs = env.step({"name": "read_regions", "arguments": {"scan_index": r["scan_index"], "regions": [], "circles": circles}})[0]
    lines = obs.text.splitlines()
    assert not obs.is_error and lines[1].split() == ["region", "n_px", "|complex_mean|", "phase_rad", "mean|S|", "sd|S|"]
    assert len(lines) == 2 + len(cells) + 1 and lines[-1].startswith("[")   # one row per circle, then the status line
    for n, ((i, j), line) in enumerate(zip(cells, lines[2:])):
        name, n_px, magnitude, phase, _, sd = line.split()
        assert (name, n_px, sd) == (f"p{n}", "1", "-")
        assert px.values[i, j] == float(magnitude) * np.exp(1j * float(phase))
    # trainer side: they are the pixels of the stored image, to the digits printed (five of the magnitude, four of the phase)
    stored = env.stored_scans()[r["scan_index"]]
    assert np.allclose(px.magnitude()[px.known], stored["magnitude"][0][px.known], rtol=5.1e-5, atol=0.0)
    turn = np.angle(px.values[px.known] * np.exp(-1j * stored["phase"][0][px.known].astype(float)))
    assert np.abs(turn).max() <= 5.1e-4 and not px.values[~px.known].any()


def test_the_noise_is_the_spread_of_its_circles_at_the_two_ends_of_the_readout_axis(first_scan):
    env, sc, _, pl, r = first_scan
    rp, circles, read = pl["realised"], [], sc.read_regions

    class Recording:
        """The scanner of the policy with its read-out circles kept."""
        def read_regions(self, scan, rois):
            circles.extend(rois)
            return read(scan, rois)
    px = controls._Pixels(Recording(), r["scan_index"], rp, r["shape"][1:])
    sd = px.noise()
    image = env.stored_scans()[r["scan_index"]]["magnitude"][0].astype(float)
    y, x = np.meshgrid(px.y, px.x, indexing="ij")
    inside = [(y - c["y_mm"]) ** 2 + (x - c["x_mm"]) ** 2 <= c["radius_mm"] ** 2 for c in circles]
    ro = x if rp["pe_dir"] == "y" else y
    assert len(circles) == 2 * int(rp["fov_pe_mm"] // 10.0) and all(m.any() and (np.abs(ro[m]) >= rp["fov_mm"] / 2 - 10.0).all() for m in inside)
    pixels = np.concatenate([image[m] for m in inside])
    assert len(pixels) >= 80 and abs(sd / (pixels.std() / 0.655) - 1.0) < 0.01     # the SD of each circle is printed with three digits
    assert 0.8 < sd / controls._noise(image, rp) < 1.25                             # the estimate of the reference on the whole strips


def test_the_pixels_read_of_a_finer_image_are_the_ones_the_block_average_needs():
    coarse = dict(pe_dir="y", fov_mm=240.0, fov_pe_mm=125.0, matrix=96, matrix_pe=50)
    fine = dict(pe_dir="y", fov_mm=240.0, fov_pe_mm=127.5, matrix=192, matrix_pe=102)
    y, x = metrics.pixel_axes(coarse)
    circles = [dict(y_mm=11.3, x_mm=-40.2, radius_mm=3.2), dict(y_mm=float(y[0]), x_mm=float(x[-1]), radius_mm=3.2)]   # one at a corner
    wanted = sum(metrics.area_mask(coarse, c) for c in circles)
    need = controls._finer(wanted, coarse, fine)
    full = np.random.default_rng(5).uniform(0.5, 1.5, need.shape)
    whole, sparse = metrics.block_average(full, fine, coarse), metrics.block_average(np.where(need, full, 0.0), fine, coarse)
    assert np.array_equal(whole[wanted != 0], sparse[wanted != 0])
    assert np.count_nonzero(wanted) < need.sum() <= 9 * np.count_nonzero(wanted) < need.size // 20
    for i, j in np.argwhere(need):                                       # and none of them is spare
        less = need.copy()
        less[i, j] = False
        assert not np.array_equal(metrics.block_average(np.where(less, full, 0.0), fine, coarse)[wanted != 0], whole[wanted != 0])
