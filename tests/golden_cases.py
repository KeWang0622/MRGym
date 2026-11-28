"""What the golden files hold and how it is computed. Used by ``tests/test_golden.py``, ``tests/test_task_snapshots.py``
and by ``tools/golden.py``, which writes the files (nothing under ``tests/golden/`` is typed by hand).

``engine_digests.json``   a function of the engine and the numerical stack only
    engine    ``mrgym.ENGINE_VERSION`` the numbers were recorded on
    stack     numpy, scipy, machine, the SIMD extensions numpy found: the reference stack (bit-exact there)
    images    6 sequences x 3 phantoms x 2 field strengths, on one phantom the variants of engine 0.2.0 (hard pulses,
              other pulse shapes, a turned field of view), and on a phantom with oil vials the variants of engine 0.3.0
              (fat saturation of the six-line fat, partial Fourier, the adjustments): the noise-free image (sha256 of
              the float32 magnitude and phase, the 8 x 8 block fingerprint of the magnitude, the shape)
    noisy     one session: every sequence once with noise, one protocol twice (sha256, fingerprint), the chain head
    prices    lines and scan seconds of a grid of protocols (console arithmetic: equal on every stack)
    core      additive: the sequences served from the block-list core (fse, mese, megre, dwse, satrec) on two worlds whose
              console lists them: noise-free images, prices and header lines, one noisy session (``core_cases``)
    worlds    additive: four hidden worlds as ``world.make_world`` builds them (the tissue weights and the four field
              maps as 8 x 8 block fingerprints, the sha256 of the system card, the tissues and the regions). Their
              sha256 on engine 0.1.0 is pinned in ``tests/test_engine_0_2.py``, which compares it bit for bit on the
              recorded stack and these fingerprints within ``REPLAY_RTOL`` on any other (``world_case``)
``task_snapshots.json``   a function of the engine AND of the task and control code of each id
    per id    instance (seed 0) and statement per level, the submit schema, the card, the module constants, and one
              episode of the reference policy (sha256 of every observation text, chain head, reward)
    shared    the constants of the gate, of ``family.py``, of the log and the console's cost table

Rules (CONTRIBUTING.md, "Golden data"): a change of ``images`` / ``noisy`` / ``prices`` needs a new ``ENGINE_VERSION``;
a change of a task snapshot of a released id needs a new ``-vN``.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import re

import numpy as np
import scipy

import mrgym
from mrgym import gate, policies
from mrgym.env import derive_seed
from mrgym.envs import family
from mrgym.scanner import console, kspace, session
from mrgym.scanner import world as W

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden")
ENGINE_FILE = os.path.join(HERE, "engine_digests.json")
TASK_FILE = os.path.join(HERE, "task_snapshots.json")
SEED = "000102030405060708090a0b0c0d0e0f"
GRID = 320                                  # master grid of the image cases (the engine is the same code at any grid)
PHANTOMS, FIELDS = ("qa", "brain", "abdomen"), (1.5, 3.0)
PROTOCOLS = dict(
    spgr=dict(sequence="spgr", tr_ms=30.0, flip_deg=20.0, matrix=64, n_echoes=2, ro_polarity=-1),
    afi=dict(sequence="afi", tr_ms=25.0, flip_deg=55.0, matrix=64),
    se=dict(sequence="se", tr_ms=500.0, matrix=64, pe_dir="x", centre_x_mm=12.0, phase_fov=0.75),
    ir=dict(sequence="ir", tr_ms=1500.0, ti_ms=400.0, matrix=64, fat_sat=True),
    bssfp=dict(sequence="bssfp", tr_ms=8.0, flip_deg=30.0, matrix=64, phase_oversampling=0.25),
    epi=dict(sequence="epi", tr_ms=200.0, matrix=64, partial_fourier=0.75),
)
# What engine 0.2.0 added, on the QA phantom at 3 T: every sequence with hard pulses (``excitation: nonselective``, the
# 3D path), the two other pulse shapes, a turned field of view, a shifted fat-saturation pulse.
VARIANTS = dict(
    **{f"{k}+nonselective": dict(v, excitation="nonselective") for k, v in PROTOCOLS.items()},
    **{"spgr+sharp": dict(PROTOCOLS["spgr"], rf_pulse="sharp"), "se+fast": dict(PROTOCOLS["se"], rf_pulse="fast"),
       "se+rotated": dict(PROTOCOLS["se"], rotation_deg=30.0), "ir+fatsat_offset": dict(PROTOCOLS["ir"], fatsat_offset_hz=40.0)})
# What engine 0.3.0 changed or added, on a QA phantom with three oil vials at 3 T (``qa_oil``): fat saturation of a fat
# with six lines (with hard pulses: nothing but the saturation differs from the unsaturated scan), partial Fourier
# reconstructed by homodyne detection, the four adjustment parameters, and a `bssfp` phase cycle that is neither 0 nor 180 degrees.
WORLD_SPECS = dict(qa_oil=dict(kind="qa", qa=dict(n_oil=3)))
VARIANTS_0_3 = {
    "se+fat_sat+nonselective": dict(sequence="se", tr_ms=500.0, matrix=64, fat_sat=True, excitation="nonselective"),
    "spgr+fat_sat": dict(sequence="spgr", tr_ms=30.0, flip_deg=20.0, matrix=64, fat_sat=True),
    "epi+fat_sat": dict(sequence="epi", tr_ms=200.0, matrix=64),
    "se+partial_fourier+nonselective": dict(sequence="se", tr_ms=500.0, matrix=64, partial_fourier=0.6, excitation="nonselective"),
    "spgr+adjusted": dict(sequence="spgr", tr_ms=30.0, flip_deg=20.0, matrix=64, cf_shift_hz=40.0, tx_scale=1.15, shim_y_hz_per_mm=0.2,
                          shim_x_hz_per_mm=-0.1),
    "bssfp+adjusted": dict(sequence="bssfp", tr_ms=8.0, flip_deg=30.0, matrix=64, cf_shift_hz=-25.0, shim_x_hz_per_mm=0.3),
    "bssfp+phase_cycle": dict(sequence="bssfp", tr_ms=8.0, flip_deg=30.0, matrix=64, phase_cycle_deg=90.0),
    "bssfp+phase_cycle+nonselective": dict(sequence="bssfp", tr_ms=8.0, flip_deg=30.0, matrix=64, phase_cycle_deg=90.0, excitation="nonselective"),
}
PRICE_GRID = [dict(sequence=s, **geo) for s in ("se", "spgr", "epi")
              for geo in (dict(), dict(partial_fourier=0.55), dict(partial_fourier=0.75), dict(phase_oversampling=0.5),
                          dict(averages=4), dict(phase_fov=0.5, partial_fourier=0.75, phase_oversampling=0.5, averages=4),
                          dict(matrix=64), dict(excitation="nonselective"), dict(excitation="nonselective", slice_mm=10.0),
                          dict(rf_pulse="sharp"))]
PRICE_BASE = dict(se=dict(tr_ms=500.0), spgr=dict(tr_ms=20.0, flip_deg=15.0), epi=dict(tr_ms=200.0))


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def jsonable(obj):
    """Tuples become lists and numpy scalars Python numbers, as a JSON round trip leaves them."""
    return json.loads(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else list(o)))


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------------------------------------- the stack
def stack() -> dict:
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as feats
    except ImportError:                                                 # numpy 1.x
        from numpy.core._multiarray_umath import __cpu_features__ as feats
    return dict(numpy=np.__version__, scipy=scipy.__version__, machine=platform.machine(),
                simd=sorted(k for k, v in feats.items() if v))


def mode(recorded: dict) -> tuple[str, str]:
    """("bit-exact" | "tolerance", why). Bit for bit only on the stack the digests were recorded on."""
    forced = os.environ.get("MRGYM_GOLDEN_MODE")
    if forced in ("bit-exact", "tolerance"):
        return forced, "MRGYM_GOLDEN_MODE"
    now = stack()
    diff = [k for k in ("numpy", "scipy", "machine", "simd") if now[k] != recorded.get(k)]
    if diff:
        return "tolerance", "this stack differs from the recorded one in " + ", ".join(diff)
    return "bit-exact", f"numpy {now['numpy']}, scipy {now['scipy']}, {now['machine']}: the recorded stack"


# ---------------------------------------------------------------------------------------------- engine digests
def _digest(images) -> dict:
    mag, ph = np.abs(images).astype(np.float32), np.angle(images).astype(np.float32)
    return dict(shape=list(images.shape), sha256=hashlib.sha256(mag.tobytes() + ph.tobytes()).hexdigest(),
                fingerprint=session.fingerprint(mag))


def image_keys() -> list[str]:
    return ([f"{p}/{b}T/{s}" for p in PHANTOMS for b in FIELDS for s in PROTOCOLS] + [f"qa/3.0T/{v}" for v in VARIANTS]
            + [f"qa_oil/3.0T/{v}" for v in VARIANTS_0_3])


_ENGINES: dict = {}


def image_case(key: str) -> dict:
    phantom, field, seq = key.split("/")
    k = (phantom, field)
    if k not in _ENGINES:
        _ENGINES.clear()                                                # one world at a time: the keys come grouped
        _ENGINES[k] = kspace.Engine(W.make_world(SEED, dict(WORLD_SPECS.get(phantom, dict(kind=phantom)), b0_t=float(field[:-1]), n=GRID)))
    protocol = VARIANTS_0_3[seq] if phantom in WORLD_SPECS else PROTOCOLS[seq] if seq in PROTOCOLS else VARIANTS[seq]
    return _digest(_ENGINES[k].scan(protocol)["images"])


def noisy_session() -> dict:
    cfg = dict(task_id="golden", seed=SEED, world_spec=dict(kind="qa", n=GRID), budget_s=1e5, max_requests=32, task=dict(regions=[]))
    s = session.ScannerSession(cfg)
    out = {}
    for name in [*PROTOCOLS, "se"]:                                      # the second se scan draws other noise
        s.scan({"protocol": PROTOCOLS[name]})
        ev = s.events[-1]
        out[f"{len(out)}:{name}"] = dict(shape=ev["shape"], sha256=ev["data_sha256"], fingerprint=ev["fingerprint"])
    out["chain_head"] = s.chain
    return out


def price_key(p: dict) -> str:
    return " ".join(f"{k}={v}" for k, v in p.items())


def prices() -> dict:
    out = {}
    for p in PRICE_GRID:
        pl = console.plan(dict(PRICE_BASE[p["sequence"]], **p), dict(fov_mm=240.0, min_pixel_mm=0.8, b1rms_limit_ut=6.0, b0_t=1.5))
        out[price_key(p)] = dict(lines=pl["realised"]["lines"], lines_full=pl["realised"]["lines_full"], scan_s=pl["scan_s"],
                                 parts=pl["scan_s_parts"])
    return out


# The additive section ``core``: the sequences a console serves from the block-list core (``scanner/served.py``), on
# worlds whose console card lists them. Nothing above depends on it: a world without ``console_sequences`` is the world
# of before.
CORE_PROTOCOLS = {
    "fse": dict(sequence="fse", tr_ms=2500.0, etl=8, te_ms=60.0, echo_order="linear", matrix=64, refocus_deg=150.0),
    "fse centric, partial Fourier, along x": dict(sequence="fse", tr_ms=2500.0, etl=12, echo_order="centric", matrix=64, partial_fourier=0.75, pe_dir="x",
                                                  centre_x_mm=12.0),
    "fse hard pulses": dict(sequence="fse", tr_ms=1500.0, etl=16, te_ms=40.0, echo_order="linear", matrix=64, excitation="nonselective"),
    "mese": dict(sequence="mese", tr_ms=1500.0, n_echoes=8, matrix=64, rf_pulse="fast"),
    "megre": dict(sequence="megre", tr_ms=60.0, flip_deg=20.0, n_echoes=4, matrix=64, ro_polarity=-1),
    "megre bipolar": dict(sequence="megre", tr_ms=60.0, flip_deg=20.0, n_echoes=3, matrix=64, readout="bipolar", phase_fov=0.75),
    "dwse b 0": dict(sequence="dwse", tr_ms=1500.0, b_value=0.0, matrix=64),
    "dwse b 800": dict(sequence="dwse", tr_ms=1500.0, b_value=800.0, matrix=64, tx_scale=0.9),
    "satrec": dict(sequence="satrec", tr_ms=700.0, ts_ms=300.0, flip_deg=60.0, matrix=64),
    "fse with an inversion": dict(sequence="fse", tr_ms=6000.0, etl=8, prep="inversion", ti_ms=2000.0, matrix=64),
    "fse with a saturation, short TR": dict(sequence="fse", tr_ms=600.0, etl=4, prep="saturation", ti_ms=300.0, matrix=64, refocus_deg=140.0),
    "mese with a refocusing slice of 1.2": dict(sequence="mese", tr_ms=1500.0, n_echoes=6, matrix=64, refocus_slice_ratio=1.2),
}
CORE_WORLDS = (("brain", 3.0), ("qa_oil", 1.5))


def core_cases(worlds=CORE_WORLDS, noisy=True) -> dict:
    """``worlds``, ``noisy``: a part of the section (the test suite checks the first world; ``tools/golden.py``
    checks all of it)."""
    out = dict(images={}, prices={})
    for phantom, field in worlds:
        eng = kspace.Engine(W.make_world(SEED, dict(WORLD_SPECS.get(phantom, dict(kind=phantom)), b0_t=field, n=GRID, console_sequences="all")))
        for name, protocol in CORE_PROTOCOLS.items():
            res = eng.scan(protocol)
            out["images"][f"{phantom}/{field}T/{name}"] = _digest(res["images"])
            if phantom == "brain":
                out["prices"][name] = dict(lines=res["plan"]["realised"]["lines"], scan_s=res["plan"]["scan_s"], te_ms=res["plan"]["realised"]["te_ms"],
                                           rf_power_percent=res["plan"]["limits"]["rf_power_percent"], header=res["plan"]["header"])
    if not noisy:
        return out
    cfg = dict(task_id="golden-core", seed=SEED, world_spec=dict(kind="brain", n=GRID, console_sequences="all"), budget_s=1e5, max_requests=32, task=dict(regions=[]))
    s = session.ScannerSession(cfg)
    noisy = {}
    for name in ("fse", "mese", "megre bipolar", "dwse b 800", "fse"):   # the second fse scan draws other noise
        s.scan({"protocol": CORE_PROTOCOLS[name]})
        ev = s.events[-1]
        noisy[f"{len(noisy)}:{name}"] = dict(shape=ev["shape"], sha256=ev["data_sha256"], fingerprint=ev["fingerprint"])
    noisy["chain_head"] = s.chain
    out["noisy"] = noisy
    return out


# The additive section ``design``: the scan ``rfscan`` that plays a stored design through the transmit chain of a world
# whose spec gives ``rf_hardware``, for a chain of held samples with an amplifier that compresses
# and for the chain of ``Scanner/RFPulse-v1`` (hard sub-pulses, a plateau that outlasts the pulse, a late gradient, an
# off-resonance). Nothing above depends on it: a world without ``rf_hardware`` stores no design and offers no ``rfscan``.
DESIGN_CHAINS = {
    "held samples, amplifier": dict(cf_offset_hz=3.0, rf_hardware=dict(tx_scale=(0.8, 0.8), amp_sat_ut=(13.0, 13.0))),
    "hard sub-pulses, late plateau": dict(cf_offset_hz=300.0, rf_hardware=dict(tx_scale=(1.3, 1.3), grad_delay_us=(90.0, 90.0), model="split", guard=True)),
}
DESIGN_CALLS = {
    "sinc": dict(kind="sinc", flip_deg=30.0, duration_ms=2.0, tbw=16.0, thickness_mm=50.0),
    "slr": dict(kind="slr", flip_deg=45.0, duration_ms=1.2, tbw=5.0, thickness_mm=5.0, tol_in_deg=2.0, max_out_deg=1.5, amplitude=1.1),
    "minphase": dict(kind="minphase", flip_deg=30.0, duration_ms=0.6, tbw=4.08, thickness_mm=5.0, transition=0.3, tol_in_deg=1.2, max_out_deg=0.9,
                     freq_hz=300.0, rephase_fraction=0.35),
}
DESIGN_SCANS = (("sinc", dict(tr_ms=500.0, te_ms=8.0, matrix=96)), ("slr", dict(tr_ms=300.0, matrix=64)),
                ("minphase", dict(tr_ms=300.0, matrix=64)), ("slr", dict(tr_ms=300.0, matrix=64, rf_axis="slice")))


def design_cases() -> dict:
    out = {}
    for chain, spec in DESIGN_CHAINS.items():
        cfg = dict(task_id="golden-design", seed=SEED, budget_s=1e5, max_requests=32, task=dict(regions=[]),
                   world_spec=dict(kind="qa", n=GRID, b0_t=3.0, b0_hz=2.0, console_sequences=["rfscan"], **spec))
        s = session.ScannerSession(cfg)
        numbers = {name: s.design(call)["index"] for name, call in DESIGN_CALLS.items()}
        for name, protocol in DESIGN_SCANS:
            s.scan({"protocol": dict(protocol, sequence="rfscan", rf_design=numbers[name])})
            ev = s.events[-1]
            out[f"{chain}/{name} on {protocol.get('rf_axis', 'readout')}"] = dict(shape=ev["shape"], sha256=ev["data_sha256"], fingerprint=ev["fingerprint"])
        out[f"{chain}/chain_head"] = s.chain
    return out


# The additive section ``worlds``: the worlds whose bytes ``tests/test_engine_0_2.py`` pins to engine 0.1.0. The field maps
# of an anatomical world go through a least-squares shim (LAPACK), so their last bits belong to the numerical stack:
# off the recorded stack the test compares these block fingerprints instead of the sha256.
WORLDS = dict(qa=dict(kind="qa"), qa_15t=dict(kind="qa", b0_t=1.5, qa=dict(n_ring=(4, 5)), rfi="random"),
              brain_ms=dict(kind="brain", lesion="ms"), abdomen=dict(kind="abdomen", lesion="liver"))
WORLD_MAPS = ("weights", "b0_hz", "dbdz_hz_per_mm", "b1", "rx_real", "rx_imag")


def world_text(w: dict) -> str:
    """What a world holds besides arrays (the system card without the fat-saturation offset of engine 0.2.0, the
    tissues, the regions), as the text ``tests/test_engine_0_2.py`` hashes."""
    return (json.dumps({k: v for k, v in w["system"].items() if k != "fatsat_offset_hz"}, sort_keys=True)
            + json.dumps(w["tissues"], sort_keys=True) + json.dumps(w.get("regions", []), sort_keys=True))


def world_maps(w: dict) -> dict:
    """The arrays of a world as stacks of real maps: the tissue weights, the four fields (the receive field as two)."""
    f = w["fields"]
    one = lambda a: np.asarray(a, float)[None]                           # noqa: E731
    return dict(weights=np.asarray(w["weights"], float), b0_hz=one(f["b0_hz"]), dbdz_hz_per_mm=one(f["dbdz_hz_per_mm"]), b1=one(f["b1"]),
                rx_real=one(np.real(f["rx"])), rx_imag=one(np.imag(f["rx"])))


def world_case(name: str, w: dict | None = None) -> dict:
    w = w or W.make_world(SEED, WORLDS[name])
    return dict(text_sha256=sha(world_text(w)), fingerprint={k: session.fingerprint(v) for k, v in world_maps(w).items()})


def world_differs(got: dict, want: dict, rtol: float = session.REPLAY_RTOL) -> list:
    """Why two world cases are not the same world within ``rtol`` of the largest block of each map (empty: they are)."""
    bad = [] if got["text_sha256"] == want["text_sha256"] else ["the system card, the tissues or the regions"]
    return bad + [k for k in WORLD_MAPS if not session.fingerprints_close(got["fingerprint"][k], want["fingerprint"][k], rtol)]


def engine_digests() -> dict:
    return dict(engine=mrgym.ENGINE_VERSION, stack=stack(), images={k: image_case(k) for k in image_keys()},
                noisy=noisy_session(), prices=prices(), core=core_cases(), design=design_cases(),
                worlds={k: world_case(k) for k in WORLDS})


# ---------------------------------------------------------------------------------------------- the two ways to compare
SECTIONS = ("images", "noisy", "prices", "core", "design", "worlds")     # the numbers of ``engine_digests.json``
STACK_BOUND = ("sha256", "chain_head")        # leaves that are a hash over scan data: equal on the recorded stack, not promised elsewhere
TOLERANCE_NOTES: list = []                    # what this process compared within tolerance instead of bit for bit (printed by conftest.py)


def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[prefix + k] = v
    return out


def _is_fingerprint(key: str) -> bool:
    return key.endswith(".fingerprint") or ".fingerprint." in key


def fingerprint_gap(a, b) -> float:
    """Largest |a - b| of two fingerprints in units of the largest block of the image it lies in (``inf`` when the
    shapes differ): the quantity ``session.fingerprints_close`` holds against ``REPLAY_RTOL``."""
    if len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)):
        return float("inf")
    return max([float(np.max(np.abs(np.array(x) - np.array(y))) / max(np.max(np.abs(x)), 1e-30)) for x, y in zip(a, b)] or [0.0])


def compare_engine(old: dict, new: dict, how: str, rtol: float = session.REPLAY_RTOL) -> dict:
    """The numbers of two ``engine_digests`` dicts (the stored one, a fresh one), compared the way ``how`` says.

    ``bit-exact``   every leaf equal: ``changed`` lists the keys that differ.
    ``tolerance``   every fingerprint within ``rtol`` of the largest block of its image; shapes, prices, header lines and
                    every other leaf equal; a ``sha256`` or a ``chain_head`` (hashes over scan data and over the log that
                    records those hashes) may differ and is counted in ``digests_differ``, never silently: a hash that
                    differs has a fingerprint beside it (same scan) or covers scans that have one.
    Returns ``changed``, ``new``, ``gone`` (lists of keys), ``compared`` (fingerprints looked at), ``largest`` (the
    largest fingerprint difference, relative) and ``digests_differ`` (keys)."""
    a, b = flat({k: old[k] for k in SECTIONS if k in old}), flat({k: new[k] for k in SECTIONS if k in new})
    out = dict(changed=[], new=sorted(set(b) - set(a)), gone=sorted(set(a) - set(b)), compared=0, largest=0.0, digests_differ=[])
    for k in sorted(set(a) & set(b)):
        if how == "tolerance" and _is_fingerprint(k):
            gap = fingerprint_gap(b[k], a[k])
            out["compared"] += 1
            out["largest"] = max(out["largest"], gap)
            if not session.fingerprints_close(b[k], a[k], rtol):
                out["changed"].append(k)
        elif a[k] != b[k]:
            out["digests_differ" if how == "tolerance" and k.rsplit(".", 1)[-1].rsplit("/", 1)[-1] in STACK_BOUND else "changed"].append(k)
    return out


def compare_tasks(old: dict, new: dict, how: str) -> dict:
    """Two ``task_snapshots`` dicts. Statements, schemas, cards, constants, instances and, of the reference episode, the
    reward, the verdict, the steps, the scan seconds and the policy error are equal in both modes. Two leaves of an
    episode are hashes over scan data: the head of its log chain (the log records the sha256 of every scan) and the
    sha256 of its observation texts (numbers printed from the data, whose last printed digit can turn on a last bit).
    In ``tolerance`` mode one that differs is counted in ``digests_differ`` and is not a change."""
    a, b = flat(old or {}), flat(new)
    out = dict(changed=[], new=sorted(set(b) - set(a)), gone=sorted(set(a) - set(b)), digests_differ=[])
    for k in sorted(set(a) & set(b)):
        if a[k] != b[k]:
            out["digests_differ" if how == "tolerance" and k.endswith((".episode.chain_head", ".episode.texts_sha256")) else "changed"].append(k)
    return out


# ---------------------------------------------------------------------------------------------- task snapshots
def task_ids() -> list[str]:
    return sorted(i for i, s in mrgym.registry.items() if s.family and s.family.startswith("mrgym."))


def _constants(module) -> dict:
    out = {}
    for name in sorted(vars(module)):
        if name.isupper() and not name.startswith("_"):
            try:
                out[name] = jsonable(getattr(module, name))
            except TypeError:
                pass
    return out


def task_static(env_id: str) -> dict:
    """Everything of an id that does not need an episode: instances, texts, schema, card, constants."""
    spec = mrgym.spec(env_id)
    task = importlib.import_module(spec.family + ".task")
    out = dict(levels={}, constants=_constants(task))
    for level in spec.levels:
        cfg = task.make_instance(derive_seed(env_id, level, "train", 0, environ={}), level, task_id="snapshot")
        row = dict(instance=jsonable(cfg), statement=task.statement(cfg))
        if hasattr(task, "submit_schema"):
            row["submit_schema"] = jsonable(task.submit_schema(cfg))
        if hasattr(task, "hint_text"):
            row["hints"] = task.hint_text(cfg)                           # the hint tiers of the level, without acquired scans
        out["levels"][str(level)] = row
    if hasattr(task, "card"):
        out["card"] = jsonable(task.card())
    if hasattr(task, "SUBMIT_DOC"):
        out["submit_doc"] = task.SUBMIT_DOC
    return out


def episode(env_id: str) -> dict:
    """One episode of the reference policy on seed 0 of the default level."""
    controls = policies.controls_of(mrgym.spec(env_id))
    env = mrgym.make(env_id, seed=0)
    res = policies.run(env, getattr(controls, "REFERENCE", "reference"))
    texts = [e["text"] for e in env.transcript()]
    log = env.scanner_log()
    out = dict(reward=res.reward, passed=bool(res.info.get("score", {}).get("passed")), steps=len(texts) - 1,
               used_s=res.info.get("budget", {}).get("used_s"), texts_sha256=sha(canon(texts)),
               chain_head=log[-1]["chain"] if log else None, policy_error=res.info.get("policy_error"))
    env.close()
    return out


def shared_constants() -> dict:
    return dict(gate=dict(ALPHA=gate.ALPHA, REF_MIN=gate.REF_MIN, BLIND_MAX=gate.BLIND_MAX, SEP_MIN=gate.SEP_MIN,
                          TUNING_SETS=gate.TUNING_SETS, TUNING_WORLDS=gate.TUNING_WORLDS, SCHEMA=gate.SCHEMA),
                family=dict(GATES=list(family.GATES)),
                log=dict(LOG_VERSION=session.LOG_VERSION, REPLAY_RTOL=session.REPLAY_RTOL, MAX_ROIS=session.MAX_ROIS,
                         MAX_POSITION_MM=session.MAX_POSITION_MM, FINGERPRINT_BLOCKS=session.FINGERPRINT_BLOCKS),
                console=jsonable(console.SYSTEM))


def task_snapshots() -> dict:
    ids = {}
    for env_id in task_ids():
        try:
            ids[env_id] = dict(task_static(env_id), episode=episode(env_id))
        except Exception as e:  # noqa: BLE001  a family that cannot be snapshotted is a named entry, not a lost file
            ids[env_id] = dict(error=f"{type(e).__name__}: {e}"[:300])
    return dict(engine=mrgym.ENGINE_VERSION, shared=shared_constants(), ids=ids)


def load(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def dump(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    text = json.dumps(obj, indent=1, sort_keys=True)
    # lists of plain values on one line (a fingerprint is 64 numbers): the file stays readable in a diff
    text = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + re.sub(r"\s*\n\s*", " ", m.group(1)) + "]", text)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
