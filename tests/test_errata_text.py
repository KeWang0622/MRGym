"""Text errata of 2026-11-29: sentences an agent or a reader was given that were not true, and the tests that keep the
corrected ones true. (Formulas of the manual: tests/test_manual_formulas.py. Object properties in statements:
tests/test_statement_object.py.)

Nothing here pins a reward: no scoring rule, threshold or tool behaviour was changed with the text.
"""
import contextlib
import io
import math

import numpy as np
import pytest

import mrgym
from mrgym import cli, keys, policies
from mrgym.design import bound, hardware, pulses, tool
from mrgym.design.units import HZ_PER_MT_M_MM
from mrgym.envs import scanner_env
from mrgym.envs.rf_pulse_v1 import model
from mrgym.envs.rf_pulse_v1 import task as rf_task
from mrgym.scanner import world as W

RFPULSE = "Scanner/RFPulse-v1"


def flat(text: str) -> str:
    return " ".join(text.split())


# ---------------------------------------------------------------------------------------------- `mrgym demo --level 0`
def demo_header(*argv) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert cli.main(["demo", *argv, "--only"]) == 0
    return buf.getvalue().split("\n")[0]


def test_demo_plays_level_0_when_asked_for_level_0():
    """``--level 0`` was read as "no level given" and the default level was played (cli.py: ``a.level or default``)."""
    with_level_0 = [i for i in mrgym.list_envs() if mrgym.spec(i).family and 0 in mrgym.spec(i).levels]
    assert set(with_level_0) == {"Scanner/NullTissue-v0", "Scanner/NoWrap-v1", "Scanner/GradientCal-v0"}
    for env_id in with_level_0:
        assert mrgym.spec(env_id).default_level != 0                     # so the two readings differ
        assert demo_header("--id", env_id, "--level", "0", "--seed", "1") == f"{env_id} · level 0 · seed 1"
    env_id = "Scanner/GradientCal-v0"
    assert demo_header("--id", env_id, "--seed", "1") == f"{env_id} · level {mrgym.spec(env_id).default_level} · seed 1"   # no level given: the default
    assert demo_header("--id", env_id, "--level", "1", "--seed", "1") == f"{env_id} · level 1 · seed 1"


# ---------------------------------------------------------------------------------------------- Scanner/RFPulse-v1: what is proven
def statement(level, seed=0) -> str:
    env = mrgym.make(RFPULSE, level=level, seed=seed)
    obs, _ = env.reset()
    env.close()
    return obs.text


@pytest.fixture(scope="module")
def statements():
    return {level: statement(level) for level in mrgym.spec(RFPULSE).levels}


def test_the_statement_says_what_is_proven_about_the_duration(statements):
    """Before: "the bound, the shortest duration any pulse of this class can have on this scanner within the limits
    (proven ...)". Proven is a lower bound for the stated class; where the RF power limit binds no pulse as short is
    known. The pass rule (duration <= factor x bound) is the one it was."""
    for level, text in statements.items():
        said = flat(text)
        factor = rf_task.FACTORS[level]
        assert (f"Duration: at most {factor:g} times the bound, a proven lower bound for pulses of this class on this scanner within the limits "
                "(not always reached; scanner_info topic design). A longer pulse fails although it meets the mask.") in said
        assert "shortest duration any pulse" not in said and "(proven;" not in said
        assert "Class of pulses: samples of 0.01 ms played as hard sub-pulses under one constant slice gradient" in said    # the class the bound is for
    manual = flat(rf_task.DESIGN_MANUAL)
    assert "decided exactly" not in manual and "fits the mask at any gradient the limits leave is proven (by certificates" in manual
    assert "It is a lower bound for this class and these limits and need not be attained." in manual
    assert "they enter through an inequality that is not sharp" in manual
    assert "where they bind, the shortest pulse known is longer than the bound, and the factor of the task allows for that" in manual
    assert "The limits of a design are those of the task statement, not the hardware line of the overview." in manual
    assert "the bound is the duration of minphase there" in manual
    card = rf_task.card()["summary"]
    assert "more loosely" not in card and "tight where the mask decides" not in card
    assert "not known to be attained where the RF power limit binds" in card


def test_the_manual_of_designed_pulses_is_what_the_agent_reads(statements):
    env = mrgym.make(RFPULSE, level=2, seed=0)
    env.reset()
    served = env.step({"name": "scanner_info", "arguments": {"topic": "design"}}).observation.text
    env.close()
    assert flat(rf_task.DESIGN_MANUAL) in flat(served)


def test_where_the_rf_power_limit_binds_the_flag_of_the_bound_is_not_tightness():
    """``info["score"]["bound"]`` carried ``tight = (samples == found_samples)`` and ``limited_by``. On the level-3
    instance of seed 0 (review of 2026-11-29: "train 0") the bound is labelled ``gradient`` and the two counts are equal, yet
    the pulse of that many samples at the gradient limit, played as strong as this scanner needs it, breaks the RF
    power limit, and the pulse the public model builds within the limits is longer. So ``found_samples`` is the count
    of a polynomial that fits the MASK at the gradient cap of the proof (the field is now named for that), and
    ``limited_by`` names the cap the proof used, not the limit that binds a pulse."""
    seed_hex = keys.world_seed(RFPULSE, 3, "train", 0)
    cfg = rf_task.make_instance(seed_hex, 3)
    scale = rf_task.chain_of(W.make_world(seed_hex, cfg["world_spec"])).tx_scale
    b = rf_task.bound_of(cfg["task"], scale)
    spec, limits = model.spec_of(cfg["task"]), model.limits_of(cfg["task"])
    assert b["limited_by"] == "gradient" and b["samples"] == b["found_samples"]          # what was reported as "tight"
    at_the_bound, _ = tool.build(model.call_of(spec, b["samples"], limits.g_max_mt_m, share=(1.0, 1.0), amplitude=1 / scale), limits)
    facts = tool.facts(at_the_bound, limits)
    assert at_the_bound.n == b["samples"] and [v["code"] for v in facts["limits"]["violations"]] == ["RF_POWER_LIMIT"]
    built, _ = model.design_rule(spec, limits, scale)
    assert tool.facts(built, limits)["limits"]["ok"] and built.n > 1.1 * b["samples"]
    doc = flat(bound.duration_bound.__doc__)
    assert "the bound is tight when the two are equal" not in doc
    assert "It does not say which limit binds a real pulse" in doc and "not about a pulse within the RF limits" in doc


def test_the_score_names_the_flag_for_what_it_is():
    env = mrgym.make(RFPULSE, level=1, seed=0, reveal_score=True)
    r = policies.run(env, "reference")
    info = r.info["score"]["bound"]
    assert r.reward == 1.0
    assert set(info) == {"kind", "statement", "samples", "limited_by", "gradient_cap_mt_m", "certificates", "mask_fits_at_cap"}
    assert info["mask_fits_at_cap"] is True and info["limited_by"] == "gradient" and "tight" not in info


def test_a_long_minphase_is_not_refused_for_too_few_samples():
    """The exchange of the generator fails when a pulse has several times the samples the mask needs at its gradient;
    the refusal said "too few samples for a slice profile". (review of 2026-11-29; in the task's range it does not happen.)
    Above 6 of tbw x transition the generator no longer runs the exchange and the refusal names that product
    (``tests/test_minphase_free_band.py``): the sentence is held on a pulse below it, the product on the one above."""
    limits = tool.Limits(b1_peak_ut=40.0, g_max_mt_m=32.0, slew_t_m_s=120.0, b1rms_ut=6.0, tr_ms=10.0)
    spec = dict(flip_deg=30.0, thickness_mm=5.0, transition=0.3, tol_in_deg=1.5, max_out_deg=1.2)

    def call(n):
        t = round(n * 0.01, 6)
        return dict(kind="minphase", duration_ms=t, tbw=math.floor(HZ_PER_MT_M_MM * 32.0 * 5.0 * t * 1e-3 * 1e6) / 1e6, **spec)
    n_star = bound.duration_bound(dict(spec), 32.0)["samples"]
    assert tool.build(call(n_star), limits)[0].n == n_star and tool.build(call(4 * n_star), limits)[0].n == 4 * n_star
    with pytest.raises(tool.Refusal) as e:
        tool.build(call(5 * n_star + 15), limits)                        # 280 samples for a mask that needs 53: tbw x transition 5.72
    said = e.value.message
    assert "too few samples for a slice profile" not in said
    assert said.endswith("too few samples, or several times more than the mask needs there (the generator's exchange fails: shorten the pulse or raise tbw)")
    assert e.value.parameter == "duration_ms"
    with pytest.raises(tool.Refusal) as e:
        tool.build(call(6 * n_star + 18), limits)                        # 336 samples: tbw x transition 6.87
    assert "too few samples" not in e.value.message and "tbw x transition = 6.867 is above 6" in e.value.message and e.value.parameter == "tbw"
    import inspect
    source = inspect.getsource(bound) + inspect.getsource(model)
    assert "no pulse of up to 2048 samples meets" not in source and "not a proof that none exists" in source


def test_off_resonance_moves_the_slice_the_way_the_text_says(statements):
    """The statement and the manual gave the shift of the slice as +offset / (gamma G); the transmit chain (and the
    image) move it by -offset / (gamma G). (review of 2026-11-29.) The correction `freq_hz = f` was right and is unchanged."""
    for level in (2, 3):
        assert f"it moves the slice by -offset / ({HZ_PER_MT_M_MM:.3f} x G) mm" in statements[level]
    assert f"the slice moves by -f / ({HZ_PER_MT_M_MM:.3f} x G) mm" in rf_task.DESIGN_MANUAL
    assert "slice shift = -offset / (gamma G)" in rf_task.card()["world"]["agent_side_formulas"]
    z = np.linspace(-6.0, 6.0, 4801)

    def centre(pulse, offset):
        """Middle of the slice the pulse excites on a scanner that is ``offset`` Hz off: between its two half-maximum edges."""
        flip = hardware.flip_deg(pulse, hardware.Chain(model="split", guard=True, df_hz=offset), z)
        inside = z[flip >= 0.5 * flip.max()]
        return 0.5 * (inside[0] + inside[-1])
    sinc = pulses.sinc(30.0, 2.0, 8.0, 5.0)
    shaped = dict(kind="minphase", flip_deg=30.0, duration_ms=1.0, tbw=5.0, thickness_mm=5.0, transition=0.3, tol_in_deg=1.5, max_out_deg=1.2)
    for offset in (-354.0, 200.0):
        assert abs(centre(sinc, offset) - -offset / (HZ_PER_MT_M_MM * float(sinc.g_mt_m[0]))) < 0.005
        plain, corrected = (tool.build(dict(shaped, freq_hz=f), tool.Limits())[0] for f in (0.0, offset))
        assert abs(centre(plain, offset) - centre(plain, 0.0) - -offset / (HZ_PER_MT_M_MM * float(plain.g_mt_m[0]))) < 0.005
        assert abs(centre(corrected, offset) - centre(plain, 0.0)) < 0.005          # the stated correction, freq_hz = f, puts the slice back


# ---------------------------------------------------------------------------------------------- GradientCal level 3 and the manual
def test_the_manual_does_not_deny_the_non_linearity_a_task_states():
    """Level 3 of GradientCal says "The gradients of this scanner are not linear"; the manual of the same episode
    listed gradient non-linearity under "Not simulated". The world has it: the manual was wrong."""
    env = mrgym.make("Scanner/GradientCal-v0", level=3, seed=0)
    obs, _ = env.reset()
    world = env.hidden_world()
    hidden = flat(env.step({"name": "scanner_info", "arguments": {"topic": "hidden"}}).observation.text)
    env.close()
    assert "The gradients of this scanner are not linear" in obs.text and world["gnl"]
    not_simulated = hidden[hidden.index("Not simulated:"):hidden.index("The gradients are linear")]
    assert "non-linearity" not in not_simulated
    assert ("The gradients are linear and calibrated unless the task says otherwise; where a task says they are not linear, positions are drawn at a "
            "scale that changes with the square of the distance from the isocentre, and the reconstruction does not correct it.") in hidden
    # the other side of the sentence: a world without the key has linear gradients, and only two families ever set it
    assert W.DEFAULT_SPEC["gnl"] is None
    for level in (0, 1, 2):
        e = mrgym.make("Scanner/GradientCal-v0", level=level, seed=0)
        o, _ = e.reset()
        assert "The gradients are linear over the phantom." in o.text and not e.hidden_world()["gnl"]
        e.close()


# ---------------------------------------------------------------------------------------------- the card of T1Vial
def test_the_t1vial_card_describes_what_is_asked_not_one_method():
    """The card said "T1 by inversion recovery ... as one skill"; the task asks for T1 within a tolerance, and two
    non-selective spgr scans with the two-angle formula deliver it (review of 2026-11-29). The route is played here on three
    instances of level 1."""
    from mrgym.envs.t1_vial import task
    card = task.card()
    assert card["summary"].startswith("T1 of every marked vial within the tolerance. No method is prescribed")
    assert "inversion recovery, the reference method of relaxometry, for example" in card["summary"]
    assert "two non-selective spgr scans at two flip angles and the two-angle formula also give T1 within the tolerance" in card["summary"]
    assert "That route is not among the control policies" in card["summary"]
    assert all("for inversion recovery" in card["levels"][lv]["summary"] for lv in (2, 3))
    flips, tr = (4.0, 22.0), 15.0
    for seed in range(3):
        env = mrgym.make("Scanner/T1Vial-v0", level=1, seed=seed)
        obs, _ = env.reset()
        regions = obs.data["task"]["regions"]
        circles = [{k: r[k] for k in ("id", "y_mm", "x_mm", "radius_mm")} for r in regions]
        signal = {}
        for flip in flips:
            o = env.step({"name": "scan", "arguments": dict(sequence="spgr", tr_ms=tr, matrix=32, excitation="nonselective", slice_mm=10, averages=2,
                                                            flip_deg=flip, circles=circles)}).observation
            assert not o.is_error, o.text
            signal[flip] = {r["id"]: r["complex_mean_magnitude"][0] for r in o.data["roi_readouts"]}
        a1, a2 = (math.radians(f) for f in flips)
        t1 = {}
        for r in regions:
            s1, s2 = signal[flips[0]][r["id"]], signal[flips[1]][r["id"]]
            e = (s2 / math.sin(a2) - s1 / math.sin(a1)) / (s2 / math.tan(a2) - s1 / math.tan(a1))
            t1[r["id"]] = -tr / math.log(e)
        step = env.step({"name": "submit", "arguments": {"t1_ms": t1}})
        assert step.reward == 1.0, (seed, t1)
        env.close()


# ---------------------------------------------------------------------------------------------- every family: the manual it serves
def test_the_corrected_topics_are_served_in_an_episode():
    """The corrections of the manual reach the agent through ``scanner_info`` (here: a console with the six sequences)."""
    env = mrgym.make("Scanner/NullTissue-v0", level=1, seed=0)
    env.reset()
    topic = lambda name: flat(env.step({"name": "scanner_info", "arguments": {"topic": name}}).observation.text)      # noqa: E731
    ir, fat, physics, profile = topic("ir"), topic("fat"), topic("physics"), topic("slice_profile")
    env.close()
    assert "has recovered only for TR - TI - TE/2" not in ir and "is exactly S(TI) = A - B · E(TI)" in ir
    assert "S = M0 · (1 - (1 + κ) E(TI) + 2 κ E(TR - TE/2) - κ E(TR)) · exp(-TE / T2)" in ir
    assert "An idealised frequency-selective saturation" in fat and "edges about 8 Hz soft" not in fat and "This is a declared idealisation" in fat
    assert "to within 1 % of the largest signal of the scans compared" in profile and "Notation: a = (local transmit factor)" in physics
    assert "a Hann-windowed sinc of 128 samples" in profile and "section" not in profile
    parts = scanner_env.datasheet_parts()
    assert "c' = c / k" in parts["gradient_echo"] and "exp(-TE / T2)" in parts["bssfp"]
