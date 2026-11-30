"""``mrgym check <id>``: what must hold before an environment id is published.

Structure (every id): reset and step follow the contract and are deterministic; tool schemas are portable; errors
are observations and cost nothing; a repeated scan is a new measurement; nothing hidden is served, and what the agent
reads at reset does not hold a hidden quantity of the instance to three significant digits (``stated_hidden``: a
material, the system state or the true value of a marked region, on each of ``STATED_SEEDS`` seeds).
Scored ids: the family defines the contract of ``envs/family.py``; every number of the deliverable names its unit
(``unit_problems``); the reference policy passes through the tools; the no-scan answer and the wrong-unit answer earn
the floor; every must-fail policy plays without a programming error (the gate holds the ablations to the same:
``gate.not_played``); the card is complete; and the status in the registry (``kind``) agrees with the evidence, the stored gate result
(``envs/results/<id>.gate.json``, schema ``mrgym-gate/2``), which must describe the verifier as it is (``gate.stale``):

    sandbox     no reward, no gate
    candidate   the gate has not been stored on this engine yet: nothing is required of it
    practice    scored and outside any claim. A stored gate, if there is one, must say why: it rejects a level the id
                would claim, or its reported ``open_loop`` row (a fixed scan list with a fixed estimator) passes within
                ``OPEN_LOOP_POINTS`` of the reference at every level: a measurement task, where no decision is tested
    admitted    the stored gate exists, was measured on the current engine and admits every level of the claim
                (``gate.claim_levels``)

There is no verdict per instance: every instance of a level is served.
"""
from __future__ import annotations

import importlib
import json
import math
import re

from . import cards as card_mod
from . import gate, policies
from . import tools as T

REFERENCE_SEEDS, REFERENCE_MIN = 3, 2           # the reference is played on this many instances and must pass this many
OPEN_LOOP_POINTS = 0.25                         # a fixed protocol this close to the reference makes the task a measurement task
STATED_SEEDS = 5                                # a hidden quantity counts as stated when it is read at reset on every one of this many seeds


def open_loop_gap(stored: dict, levels) -> float | None:
    """Largest gap over ``levels`` between the pass rate of the reference and of the reported ``open_loop`` policy in a
    stored gate result; None when a level has no such row."""
    gaps = []
    for lv in levels:
        level = (stored.get("levels") or {}).get(str(lv)) or {}
        row = next((r for r in level.get("reported", ()) if r["policy"] == "open_loop"), None)
        if row is None or "reference" not in level:
            return None
        gaps.append(level["reference"]["rate"] - row["rate"])
    return max(gaps) if gaps else None


def served(secret: str, text: str) -> bool:
    """Whether a hidden value stands in ``text`` as a number of its own. Its digits inside another number are not the
    value: a hidden T1 of 150 ms is not served by a read-out of 0.0121506732 or a phase of 2.251500048 (which a plain
    substring search reports, and did when the scan data of an engine version happened to hold those digits). A value
    written without a decimal point must not be preceded by a digit or a point nor followed by a digit ("150", "150.0"
    and "150 ms" count); a value with a decimal point, and the seed, must not be preceded by a digit or a point."""
    after = r"(?![0-9])" if re.fullmatch(r"-?[0-9]+", secret) else ""
    return re.search(r"(?<![0-9.])" + re.escape(secret) + after, text) is not None


# ---- a hidden quantity in what the agent reads at reset
NUMBER = re.compile(r"(?<![0-9A-Za-z_.])[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?")
HIDDEN_WORLD = ("tissues", "system")            # the parts of a world that hold what only a scan can measure


def _sig3(value: float) -> float:
    return float(f"{abs(value):.3g}")


def stated_numbers(text: str) -> set:
    """The numbers of a text that are written with at least three significant digits, each rounded to three."""
    out = set()
    for token in NUMBER.findall(text):
        if len(re.split("[eE]", token)[0].replace(".", "").lstrip("0")) >= 3:
            out.add(_sig3(float(token)))
    return out - {0.0}


def hidden_quantities(world: dict, cfg: dict) -> dict:
    """{path: value} of the hidden quantities of an instance: every number of its materials and of its system state
    (``HIDDEN_WORLD``) and of the true values of its marked regions (``world.truth``). A value that is round at two
    significant digits is a constant of the task, not a draw, and is left out."""
    from .scanner import world as W

    def walk(obj, path):
        if isinstance(obj, bool) or obj is None or isinstance(obj, str):
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield from walk(v, f"{path}.{k}")
        elif isinstance(obj, (list, tuple)):
            for k, v in enumerate(obj[:64]):
                yield from walk(v, f"{path}[{k}]")
        elif getattr(obj, "shape", ()) == ():
            v = float(obj)
            if math.isfinite(v) and v != 0.0 and v != float(f"{v:.2g}"):
                yield path, v
    out = dict(walk(W.truth(world), "truth"))                           # first: these name the region an agent is asked about
    for key in HIDDEN_WORLD:
        out.update(walk(world.get(key), key))
    return out


def reset_text(env) -> str:
    """Everything an agent can read before its first scan, of an environment that was reset (and may have been played
    since): the reset observation, the task card ``scanner_info`` returns and the tool schemas."""
    obs = env._log[0]["observation"]
    return "\n".join([obs.text, json.dumps(obs.data, default=str), json.dumps(env._cfg.get("task"), default=str), json.dumps(env.tools("openai"), default=str)])


def stated_hidden(instances) -> list[str]:
    """The hidden quantities that stand in what the agent reads at reset, to three significant digits, on every one of
    ``instances`` ([(hidden_quantities, reset_text)], at least two, of different seeds) while their value differs
    between the instances. One instance alone proves nothing: some number of a statement equals some hidden number to
    three digits by chance on most instances, and one and the same quantity on up to a quarter of the seeds (measured
    on 50 seeds of every id and level); the same quantity on every one of ``STATED_SEEDS`` seeds is served."""
    if len(instances) < 2:
        return []
    stated = [stated_numbers(text) for _, text in instances]
    out = []
    for path, first in instances[0][0].items():
        values = [hidden.get(path) for hidden, _ in instances]
        if None in values or len({_sig3(v) for v in values}) < 2:
            continue
        if all(_sig3(v) in said for v, said in zip(values, stated)):
            out.append(f"{path} ({first:.3g} on the first instance)")
    return out


# ---- units in the deliverable
UNIT_TOKENS = frozenset("s ms us mm cm m um deg rad hz khz mhz ppm percent px ut mt t db".split())
UNIT_WORDS = re.compile(r"(?i)\b(milliseconds?|microseconds?|seconds?|millimet(?:re|er)s?|degrees?|radians?|hertz|percent|ms|mm|hz|khz|ppm|"
                        r"ratio|fraction|factor|number of|count|dimensionless|unitless|no unit|pixels?)\b|%|\u00b5T|\bmT\b")


def unit_problems(schema: dict, console_parameters=()) -> list[str]:
    """The numbers of a deliverable schema that do not name their unit. A number names it when a key on its path ends
    in a unit (``t2_ms``, ``flip_deg``, ``offset_hz``: the console's convention), when it is a console parameter by
    its own name (``matrix``, ``averages``: ``plan`` documents those), or when its description or that of an object
    around it names a unit or says that it has none (a ratio, a fraction, a number of something)."""
    bad = []

    def walk(node, path, described):
        if not isinstance(node, dict):
            return
        described = described or bool(UNIT_WORDS.search(str(node.get("description", ""))))
        for alt in node.get("anyOf", []) + node.get("oneOf", []):
            walk(alt, path, described)
        kinds = node.get("type") if isinstance(node.get("type"), list) else [node.get("type")]
        if "object" in kinds:
            for k, v in (node.get("properties") or {}).items():
                walk(v, path + [k], described)
            walk(node.get("additionalProperties"), path + ["*"], described)
        if "array" in kinds:
            walk(node.get("items"), path, described)
        if {"number", "integer"} & set(kinds) and "enum" not in node:
            named = any(set(k.lower().split("_")[1:]) & UNIT_TOKENS for k in path)
            if not (named or described or (path and path[-1] in console_parameters)):
                bad.append(".".join(path) or "(the deliverable)")
    walk(schema, [], False)
    return sorted(set(bad))


def claim_evidence(spec, stored: dict | None, engine_id: str) -> tuple[bool, str]:
    """(the registered ``kind`` agrees with the stored gate result, why). ``stored``: ``gate.load(id)``."""
    levels = [str(lv) for lv in gate.claim_levels(spec)]
    if spec.kind == "sandbox":
        return True, "no reward"
    here = bool(stored) and stored.get("schema") == gate.SCHEMA and stored.get("engine") == engine_id
    verdicts = {lv: (stored["levels"].get(lv) or {}).get("verdict") for lv in levels} if here else {}
    all_admitted = here and all(v == "admitted" for v in verdicts.values())
    said = ", ".join(f"level {lv} {v or 'not run'}" for lv, v in verdicts.items())
    if spec.kind == "candidate":
        return True, ("no gate stored on this engine" if not here else said)
    if spec.kind == "practice":
        if all_admitted:
            gap = open_loop_gap(stored, levels)
            if gap is not None and gap <= OPEN_LOOP_POINTS:
                return True, f"{said}; a fixed protocol (open_loop) passes within {100 * gap:.0f} points of the reference: a measurement task"
            return False, f"the stored gate admits every claim level ({said}) and reports no fixed protocol near the reference: the id is not a practice id"
        return True, ("no gate stored on this engine" if not here else said)
    if spec.kind == "admitted":
        if not stored:
            return False, "no stored gate result"
        old = gate.stale(spec.id)
        if old:
            return False, f"the stored gate is stale: {old['why']}"
        if stored.get("schema") != gate.SCHEMA:
            return False, f"the stored result has schema {stored.get('schema')!r}, not {gate.SCHEMA!r}"
        if stored.get("engine") != engine_id:
            return False, f"the stored gate was measured on {stored.get('engine')}, the engine is {engine_id}"
        return all_admitted, said
    return False, f"unknown kind {spec.kind!r}"


def contract_problems(spec) -> list[str]:
    """What a scored family lacks of the contract of ``envs/family.py``."""
    task, controls = (importlib.import_module(f"{spec.family}.{m}") for m in ("task", "controls"))
    bad = [f"task.{n}" for n in ("FAMILY", "LEVELS", "SUBMIT_DOC", "make_instance", "statement", "submit_schema", "check", "score", "card")
           if not hasattr(task, n)]
    bad += [f"controls.{n}" for n in ("REFERENCE", "MUST_FAIL", "ABLATIONS", "REPORTED", "DESCRIPTIONS", "policies", "tune") if not hasattr(controls, n)]
    if bad:
        return ["missing: " + ", ".join(bad)]
    names = [controls.REFERENCE, *controls.MUST_FAIL, *controls.ABLATIONS, *controls.REPORTED]
    table = controls.policies()
    bad += [f"policy {n} is listed and not in policies()" for n in names if n not in table]
    bad += [f"policy {n} has no description" for n in names if n not in controls.DESCRIPTIONS]
    bad += [f"policy {n} is not a callable of the scanner (the (fn, budget_scale) table is gone)" for n, v in table.items() if not callable(v)]
    bad += [f"ablation {n} names level {lv}, which is not registered" for n, lvs in controls.ABLATIONS.items() for lv in lvs if lv not in spec.levels]
    if set(task.LEVELS) != set(spec.levels):
        bad.append(f"task.LEVELS {sorted(task.LEVELS)} and the registered levels {sorted(spec.levels)} differ")
    if not gate.claim_levels(spec):
        bad.append("every level is a practice level")
    return bad


def check_env(id: str, level: int | None = None, seed: int = 7, verbose: bool = False) -> list[tuple[str, bool, str]]:
    """Returns [(check name, ok, detail)]. All must be ok."""
    import mrgym
    spec = mrgym.spec(id)
    level = spec.default_level if level is None else level
    scored = spec.kind != "sandbox"
    res = []

    def add(name, ok, detail=""):
        res.append((name, bool(ok), detail))

    env = mrgym.make(id, level=level, seed=seed)
    # ---- API
    try:
        env.step({"name": "scanner_info", "arguments": {}})
        add("step before reset raises ResetNeeded", False)
    except mrgym.ResetNeeded:
        add("step before reset raises ResetNeeded", True)
    obs, info = env.reset()
    add("reset returns (Observation, info) with text and tools", isinstance(obs, mrgym.Observation) and obs.text and info["tools"])
    add("info names the instance and carries no verdict per instance", "task_id" in info and "admitted" not in info)
    specs = env._tool_specs()
    terminal = [t.name for t in specs if t.terminal]
    lint = [p for t in specs for p in T.check_schema(t.parameters, t.name, described=not t.see)]     # scan: the parameters plan documents
    add("tool schemas stay inside the portable JSON-Schema subset", not lint, "; ".join(lint[:3]))
    add("no tool uses a reserved name; exactly one terminal tool", not {t.name for t in specs} & T.RESERVED and len(terminal) == 1)
    for fmt in ("openai", "mcp", "anthropic"):
        json.dumps(env.tools(fmt))
    add("tools serialise as openai / mcp / anthropic", True)
    # ---- errors are observations and cost nothing
    before = env.state()["scan_time_used_s"]
    bad = [env.step({"name": "nope", "arguments": {}}),
           env.step({"name": "scan", "arguments": {"sequence": "spgr", "seed": 1}}),
           env.step({"name": "scan", "arguments": "{not json"}),
           env.step({"name": "scan", "arguments": {"sequence": "spgr", "tr_ms": 3.0, "flip_deg": 10}}),
           env.step({"name": "plan", "arguments": {"sequence": "ir", "tr_ms": 20000, "ti_ms": 500, "averages": 64}})]
    add("malformed and refused calls are error observations, not exceptions", all(s.observation.is_error for s in bad[:4]) and not any(s.done for s in bad))
    add("refusals and plans cost no scan time", env.state()["scan_time_used_s"] == before)
    # ---- determinism and noise
    prot = {"sequence": "spgr", "matrix": 48, "tr_ms": 12.0, "flip_deg": 8.0}
    first = env.state()["scans"]                                         # a level may acquire scans at reset
    a1 = env.step({"name": "scan", "arguments": prot}).observation
    a2 = env.step({"name": "scan", "arguments": prot}).observation
    add("a repeated scan is a new noise draw", not a1.is_error and not a2.is_error and a1.data["data_sha256"] != a2.data["data_sha256"])
    env.step({"name": "view", "arguments": {"scan_index": first}})
    env_b = mrgym.make(id, level=level, seed=seed)
    env_b.reset()
    for call in [e["call"] for e in env.transcript()[1:]]:
        env_b.step(call if "raw" not in call else call["raw"])
    add("same seed and calls -> identical transcript and log head",
        [e["text"] for e in env.transcript()] == [e["text"] for e in env_b.transcript()] and env._session.chain == env_b._session.chain)
    env_c = mrgym.make(id, level=level, seed=seed + 1)
    env_c.reset()
    c1 = env_c.step({"name": "scan", "arguments": prot}).observation
    add("another seed -> another world", not c1.is_error and not a1.is_error and c1.data["data_sha256"] != a1.data["data_sha256"])
    # ---- nothing hidden is served
    world, cfg = env._session.world, env._cfg
    # a transmit gain of exactly 1 is a calibrated transmitter, which a task states: it is not a hidden value, and its
    # text ("1") is in every observation
    secret = [cfg["seed"]] + [f"{c['t1_ms']:.6g}" for c in world["tissues"].values()] \
        + [f"{world['system'][k]:.6g}" for k in ("tx_gain", "sigma0", "cf_offset_hz") if not (k == "tx_gain" and world["system"][k] == 1.0)]
    blob = json.dumps([e["text"] for e in env.transcript()]) + json.dumps([e["observation"].data for e in env._log], default=str) + json.dumps(env.state())
    leaks = [s for s in secret if served(s, blob)]
    add("no seed, true T1, transmit gain, noise level or frequency offset in any observation or in state()", not leaks, str(leaks))
    reset = {seed: env}                                                  # {seed: an environment that was reset on it}: for the last check
    # ---- end of episode
    answer = policies.controls_of(spec).prior(policies.ToolScanner(env)) if scored else {}
    end = env.step({"name": terminal[0], "arguments": answer})
    add("the terminal tool ends the episode; reward is a finite float in the declared range",
        end.terminated and not end.truncated and math.isfinite(end.reward) and spec.reward_range[0] <= end.reward <= spec.reward_range[1])
    add("the scanner log of the episode replays", end.info["replay"]["ok"], str(end.info["replay"]["problems"]))
    try:
        env.step({"name": "scanner_info", "arguments": {}})
        add("step after the end raises ResetNeeded", False)
    except mrgym.ResetNeeded:
        add("step after the end raises ResetNeeded", True)
    short = mrgym.make(id, level=level, seed=seed, max_steps=2)
    short.reset()
    short.step({"name": "scanner_info", "arguments": {}})
    tr = short.step({"name": "scanner_info", "arguments": {}})
    add("max_steps truncates with reward 0", tr.truncated and not tr.terminated and tr.reward == 0.0)
    # ---- card
    card = mrgym.card(id)
    problems = card_mod.lint(card)
    add("environment card is complete", not problems, "; ".join(problems[:3]))
    if scored:
        # ---- the family contract
        problems = contract_problems(spec)
        add("the family defines the contract of envs/family.py (task, controls with callables, levels)", not problems, "; ".join(problems[:3]))
        from .envs import oracle
        if oracle.load(spec) is not None:
            problems = oracle.independence_problems(spec.family)
            add("the oracle does not import the policies and does not name the reference", not problems, "; ".join(problems[:3]))
        console = next((set(t.parameters.get("properties", {})) for t in specs if t.name == "plan"), set())
        unitless = unit_problems(next(t.parameters for t in specs if t.terminal), console)
        add("every number of the deliverable names its unit (in its key, as a console parameter, or in a description)", not unitless,
            "no unit: " + ", ".join(unitless[:4]) if unitless else "")
        # ---- reference and floor, through the tools
        played_on = [mrgym.make(id, level=level, seed=seed + k) for k in range(REFERENCE_SEEDS)]
        runs = [policies.run(e, "reference") for e in played_on]
        reset.update({seed + k: e for k, e in enumerate(played_on)})
        passed = [r.reward >= spec.reward_threshold and not r.info["policy_error"] for r in runs]
        errors = sorted({r.info["policy_error"] for r in runs if r.info["policy_error"]})
        add(f"reference policy passes through the tools on at least {REFERENCE_MIN} of {REFERENCE_SEEDS} instances", sum(passed) >= REFERENCE_MIN,
            f"passed {sum(passed)} of {REFERENCE_SEEDS} (seeds {seed} to {seed + REFERENCE_SEEDS - 1})" + (f", {errors[0]}" if errors else ""))
        floor = policies.run(mrgym.make(id, level=level, seed=seed), "prior")
        add("no-scan prior answer earns the floor", floor.reward == spec.reward_range[0], f"reward {floor.reward:.0f}")
        unit = policies.run(mrgym.make(id, level=level, seed=seed), "wrong_units")
        add("the reference's answer in the wrong unit earns the floor", unit.reward == spec.reward_range[0], f"reward {unit.reward:.0f}")
        add("the reward is 1 for a pass and 0 otherwise", all(r.reward in (0.0, 1.0) for r in runs + [floor, unit]))
        controls, played = policies.controls_of(spec), dict(prior=floor, wrong_units=unit)
        for name in controls.MUST_FAIL:                                 # each on one of the instances the reference was played on. The
            if name not in played:                                      # ablations are left to the gate: some cost minutes on their first call
                played[name] = policies.run(mrgym.make(id, level=level, seed=seed + len(played) % REFERENCE_SEEDS), name)
        broken = [f"{name}: {r.info['policy_error']}" for name, r in played.items() if set(gate.raised([r.info["policy_error"]])) - set(gate.REFUSALS)]
        add("every must-fail policy plays without a programming error (one instance each; the gate also plays the ablations)", not broken, "; ".join(broken[:3]))
    # ---- what is read at reset, on several seeds (the instances played above, and fresh ones for the other seeds)
    instances = []
    for k in range(STATED_SEEDS):
        e = reset.get(seed + k)
        if e is None:
            e = mrgym.make(id, level=level, seed=seed + k)
            e.reset()
        instances.append((hidden_quantities(e._session.world, e._cfg), reset_text(e)))
    told = stated_hidden(instances)
    add(f"what the agent reads at reset holds no hidden quantity of the instance to 3 significant digits (on each of {STATED_SEEDS} seeds)",
        not told, "; ".join(told[:3]))
    # ---- the claim against the evidence
    ok, why = claim_evidence(spec, card["gate"], mrgym.ENGINE_ID)
    add(f"listed as {spec.kind}: the claim agrees with the stored gate result", ok, why)
    if verbose:
        for name, ok, detail in res:
            print(f"{'ok  ' if ok else 'FAIL'} {name}{'  (' + detail + ')' if detail else ''}")
    return res
