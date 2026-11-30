"""The admission tooling notices the quiet mistakes: a control that raises, a statement that prints a hidden quantity,
a deliverable without units, a gate that was measured before the verifier changed, and it says which references read
what no tool returns.

Every mistake is planted here and must fail; the unplanted object must pass. The families are ``tests/stub_family``
(episodes that cost nothing) and ``examples/new_family`` (the skeleton of docs/adding-a-task.md).
"""
import ast
import importlib
import json
import os
import re
import sys

import pytest

import mrgym
from mrgym import check, cli, gate, policies
from mrgym.compat import fingerprint as F
from mrgym.scanner import session
from mrgym.scanner import world as W
from stub_family import controls as stub_controls

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
EXAMPLE_ID = "Example/T2Vials-v0"
ADMITTED = "Scanner/T2Decay-v0"                 # an admitted id with a stored gate
READS_ARRAYS = {"Scanner/NoWrap-v1", "Scanner/Resolve-v0", "Scanner/FoldAway-v0", "Scanner/GhostAside-v0", "Scanner/BandFree-v0",
                "Scanner/EPISetup-v0", "Scanner/ArtefactClinic-v0"}       # typed here: what the derivation must find today


# ---------------------------------------------------------------------------------------------- 1. a control that raises
def _stub_gate(in_process_pool, monkeypatch, n=30):
    monkeypatch.setattr(gate, "multiprocessing", in_process_pool)
    monkeypatch.setattr(gate, "_tune", lambda a: dict(value=5000))      # a constant no instance holds: without a mistake the level is admitted
    return gate.run("Test/Stub-v0", n=n, levels=[1], blocks=1)["levels"]["1"]


def test_a_must_fail_control_that_raises_fails_the_gate_and_the_exception_is_named(stub_env, in_process_pool, monkeypatch):
    clean = _stub_gate(in_process_pool, monkeypatch)
    assert clean["verdict"] == "admitted" and clean["reasons"] == []
    assert all("raised" not in r and "policy_errors" not in r for r in clean["must_fail"] + clean["ablations"] + clean["reported"])

    def typo(sc):                                                        # the review's planted mistake: a key that does not exist
        return dict(value=sc.info()["task"]["numbr"])
    monkeypatch.setattr(stub_controls, "brute_force", typo)
    level = _stub_gate(in_process_pool, monkeypatch)
    row = next(r for r in level["must_fail"] if r["policy"] == "brute_force")
    assert row["passed"] == 0 and row["cleared"] is False and row["raised"] == {"KeyError": 30} and row["policy_errors"] == ["KeyError: 'numbr'"]
    assert level["verdict"] == "practice"
    assert level["reasons"] == ["brute_force raised KeyError on 30 of 30 instances (KeyError: 'numbr'): a control that raises was not played"]
    table = gate.text_table(dict(env_id="Test/Stub-v0", levels={"1": level}, wall_seconds=0.0))
    line = next(ln for ln in table.splitlines() if ln.strip().startswith("brute_force"))
    assert "NOT CLEARED" in line and "raised KeyError on 30 of 30" in line and "reason: brute_force raised KeyError" in table


def test_an_ablation_that_raises_fails_the_gate_too_and_a_reported_policy_only_shows_it(stub_env, in_process_pool, monkeypatch):
    def boom(sc):
        raise ZeroDivisionError("division by zero")
    monkeypatch.setattr(stub_controls, "even_only", boom)
    monkeypatch.setattr(stub_controls, "late", boom)
    level = _stub_gate(in_process_pool, monkeypatch)
    ablation, reported = level["ablations"][0], level["reported"][0]
    assert ablation["policy"] == "even_only" and ablation["cleared"] is False and ablation["raised"] == {"ZeroDivisionError": 30}
    assert reported == dict(policy="late", passed=0, rate=0.0, raised={"ZeroDivisionError": 30}, policy_errors=["ZeroDivisionError: division by zero"])
    assert level["verdict"] == "practice" and len(level["reasons"]) == 1 and level["reasons"][0].startswith("even_only raised ZeroDivisionError on 30 of 30")


def test_the_console_stopping_a_control_is_not_a_programming_error_but_a_call_refused_everywhere_is(stub_env, in_process_pool, monkeypatch):
    def over_budget(sc):                                                 # built to exceed the budget, as four shipped controls are
        raise session.BudgetExhausted("this scan needs 30 s and 20 s are left")
    monkeypatch.setattr(stub_controls, "brute_force", over_budget)
    level = _stub_gate(in_process_pool, monkeypatch)
    row = next(r for r in level["must_fail"] if r["policy"] == "brute_force")
    assert level["verdict"] == "admitted" and row["cleared"] is True and row["raised"] == {"BudgetExhausted": 30}

    def mistyped(sc):                                                    # a parameter the console does not have: refused on every instance
        sc.scan(dict(sequence="epi", matrix=32, tr_mss=50.0))
        return dict(value=0)
    monkeypatch.setattr(stub_controls, "brute_force", mistyped)
    level = _stub_gate(in_process_pool, monkeypatch)
    row = next(r for r in level["must_fail"] if r["policy"] == "brute_force")
    assert level["verdict"] == "practice" and row["cleared"] is False and row["raised"] == {"InvalidRequest": 30}
    assert level["reasons"][0].startswith("brute_force was refused by the console on all 30 instances (InvalidRequest: ")
    assert level["reasons"][0].endswith("it was never played")


def test_not_played_and_raised_read_the_error_texts():
    assert gate.REFUSALS == ("BudgetExhausted", "InvalidRequest")
    assert gate.raised([None, "KeyError: 'a'", "KeyError: 'b'", "BudgetExhausted: x", None]) == {"BudgetExhausted": 1, "KeyError": 2}
    assert gate.raised([]) == {} and gate.raised(None) == {} and gate.raised([None, None]) == {}
    assert gate.not_played("p", [None] * 5, 5) is None
    assert gate.not_played("p", ["BudgetExhausted: x"] * 5, 5) is None                   # the budget ran out: an outcome of the shortcut
    assert gate.not_played("p", ["InvalidRequest: x"] * 4 + [None], 5) is None           # refused on some instances only
    assert gate.not_played("p", ["InvalidRequest: x"] * 5, 5) == "p was refused by the console on all 5 instances (InvalidRequest: x): it was never played"
    assert gate.not_played("p", [None, "TypeError: y", None], 3) == "p raised TypeError on 1 of 3 instances (TypeError: y): a control that raises was not played"


# ---------------------------------------------------------------------------------------------- 2. mrgym check
@pytest.fixture(scope="module")
def example():
    """examples/new_family registered for this module (as tests/test_new_family_example.py does)."""
    sys.path.insert(0, EXAMPLES)
    try:
        spec = importlib.import_module("new_family.spec")
        mrgym.register(**spec.SPECS[0])
        yield importlib.import_module("new_family.task"), importlib.import_module("new_family.controls")
    finally:
        mrgym.registry.pop(EXAMPLE_ID, None)
        sys.path.remove(EXAMPLES)
        for name in [n for n in sys.modules if n == "new_family" or n.startswith("new_family.")]:
            del sys.modules[name]


NEW_LINES = ("what the agent reads at reset holds no hidden quantity of the instance to 3 significant digits (on each of 5 seeds)",
             "every number of the deliverable names its unit (in its key, as a console parameter, or in a description)",
             "every must-fail policy plays without a programming error (one instance each; the gate also plays the ablations)")


def _lines(res):
    return {name: (ok, detail) for name, ok, detail in res}


def test_the_example_passes_the_three_checks_and_three_planted_mistakes_fail_them(example, monkeypatch):
    task, controls = example
    clean = _lines(check.check_env(EXAMPLE_ID))
    assert [clean[name][0] for name in NEW_LINES] == [True, True, True] and all(ok for ok, _ in clean.values())

    said, schema = task.statement, task.submit_schema

    def leaking_statement(cfg):                                          # M2: the true T2 of every region on a "QA sheet", to 0.1 ms
        truth = W.truth(W.make_world(cfg["seed"], cfg["world_spec"], layout_only=True))
        sheet = {r["id"]: round(truth[r["id"]]["t2_ms"], 1) for r in cfg["task"]["regions"]}
        return said(cfg) + f"\nQA sheet of this object, T2 in ms: {sheet}"

    def unitless_schema(cfg):                                            # M3: no unit in the key, none in a description
        inner = dict(schema(cfg)["properties"]["t2_ms"], description="T2 of every marked region")
        return {"type": "object", "additionalProperties": False, "required": ["t2"], "properties": {"t2": inner}}

    def typo(sc):                                                        # M1b: a must-fail control that raises on every instance
        return {"t2_ms": {r["id"]: 90.0 for r in sc.info()["task"]["regionz"]}}
    # the players and the verifier of the planted family speak the unitless key, so that only the missing unit is wrong
    def renamed(policy):
        def play(sc):
            answer = policy(sc)
            return {"t2": answer["t2_ms"]} if "t2_ms" in answer else answer
        return play

    def back(answer):
        return {"t2_ms": answer["t2"]} if isinstance(answer, dict) and "t2" in answer else answer
    table, verify, verdict = controls.policies, task.check, task.score
    monkeypatch.setattr(controls, "policies", lambda recipe=None: {k: renamed(v) for k, v in table(recipe).items()})
    monkeypatch.setattr(controls, "prior", renamed(controls.prior))
    monkeypatch.setattr(task, "check", lambda cfg, answer, exam: verify(cfg, back(answer), exam))
    monkeypatch.setattr(task, "score", lambda cfg, answer, world=None, engine=None: verdict(cfg, back(answer), world, engine))
    monkeypatch.setattr(task, "statement", leaking_statement)
    monkeypatch.setattr(task, "submit_schema", unitless_schema)
    monkeypatch.setattr(controls, "fixed_recipe", lambda recipe: typo)
    planted = _lines(check.check_env(EXAMPLE_ID))
    hidden, units, crash = (planted[name] for name in NEW_LINES)
    assert hidden[0] is False and "truth.R1.t2_ms" in hidden[1]
    assert units == (False, "no unit: t2.R1, t2.R2, t2.R3")
    assert crash == (False, "fixed_recipe: KeyError: 'regionz'")


def test_stated_hidden_needs_the_same_quantity_on_every_seed_and_ignores_constants():
    text = "T1 880.6 ms; field 1.5 T; the vial is at (12.5, -30.0) mm; data 0.0121506732"
    assert check.stated_numbers(text) == {881.0, 12.5, 30.0, 0.0122}                     # 1.5 has two digits; signs are dropped
    assert check.stated_numbers("R1 seed7 v1.2.3 150") == {150.0}                         # no number inside a word or a version
    a = ({"truth.R1.t2_ms": 77.301, "system.sigma0": 0.00659, "tissues.gel.t1_ms": 880.63}, "QA sheet 77.3; T1 880.6")
    b = ({"truth.R1.t2_ms": 91.27, "system.sigma0": 0.00712, "tissues.gel.t1_ms": 880.63}, "QA sheet 91.3; T1 880.6")
    c = ({"truth.R1.t2_ms": 64.02, "system.sigma0": 0.00801, "tissues.gel.t1_ms": 880.63}, "QA sheet 12.0; T1 880.6")
    assert check.stated_hidden([a, b]) == ["truth.R1.t2_ms (77.3 on the first instance)"]  # the gel's T1 is the same everywhere: told, not hidden
    assert check.stated_hidden([a, b, c]) == [] and check.stated_hidden([a]) == []        # a chance hit on two seeds of three; one seed proves nothing
    world = W.make_world("ab" * 16, dict(kind="qa"))
    hidden = check.hidden_quantities(world, {})
    assert {k.split(".")[0] for k in hidden} == {"tissues", "system", "truth"} and all(v != float(f"{v:.2g}") for v in hidden.values())
    assert not any(isinstance(v, bool) for v in hidden.values()) and len(hidden) > 20


def test_unit_problems_reads_keys_console_parameters_and_descriptions():
    number = {"type": "number"}
    def obj(**props):
        return {"type": "object", "properties": props}
    assert check.unit_problems(obj(t2_ms=number, flip_deg=number, offset_hz=number, pdff_percent=number)) == []
    assert check.unit_problems(obj(t2_ms=obj(R1=number, R2=number))) == []                 # the unit of the object around it
    assert check.unit_problems(obj(t2=obj(R1=number))) == ["t2.R1"]
    assert check.unit_problems(obj(t2=dict(obj(R1=number), description="T2 of every region"))) == ["t2.R1"]
    assert check.unit_problems(obj(t2=dict(obj(R1=number), description="T2 of every region, milliseconds"))) == []
    assert check.unit_problems(obj(snr={"type": "number", "description": "a plain ratio"}, matrix={"type": "integer"}), {"matrix"}) == []
    assert check.unit_problems(obj(matrix={"type": "integer"})) == ["matrix"]              # not this console's parameter
    assert check.unit_problems(obj(ms=number, s=number)) == ["ms", "s"]                    # a unit is a suffix, never the whole name
    assert check.unit_problems(obj(choice={"type": "integer", "enum": [1, 2]}, name={"type": "string"})) == []
    assert check.unit_problems(obj(scans={"type": "array", "items": obj(tr_ms=number, n=number)})) == ["scans.n"]
    assert check.unit_problems(obj(te={"anyOf": [{"type": "number"}, {"type": "string", "enum": ["min"]}]})) == ["te"]


# ---------------------------------------------------------------------------------------------- 3. what the references read
def _probe(env_id, level):
    """{policy: did it read the image array or the extent} for the reference and the reported policies, by playing them
    with a ``view`` that records what is read from its result."""
    controls = policies.controls_of(mrgym.spec(env_id))
    out = {}
    for name in [controls.REFERENCE, *controls.REPORTED]:
        read = set()

        class Recording(dict):
            def __getitem__(self, key):
                read.add(key)
                return dict.__getitem__(self, key)

            def get(self, key, default=None):
                read.add(key)
                return dict.get(self, key, default)
        view = policies.ToolScanner.view
        policies.ToolScanner.view = lambda self, *a, _v=view, **kw: Recording(_v(self, *a, **kw))
        try:
            policies.run(mrgym.make(env_id, level=level, seed=0), name)
        finally:
            policies.ToolScanner.view = view
        out[name] = bool(read & set(gate.ARRAY_READS))
    return out


def test_reference_access_is_read_from_the_code_and_every_id_is_listed():
    rows = {r["id"]: r for r in cli.list_rows()}
    for env_id, row in rows.items():
        spec = mrgym.spec(env_id)
        access = gate.reference_access(spec)
        assert row["reference_access"] == access
        if not spec.family:
            assert access == {}
            continue
        controls = policies.controls_of(spec)
        assert list(access) == [controls.REFERENCE, *controls.REPORTED] and set(access.values()) <= {"tool-only", "reads arrays"}
        assert (access[controls.REFERENCE] == "reads arrays") == (env_id in READS_ARRAYS), env_id
        # an independent reading of the same fact: the text of the controls module
        with open(controls.__file__, encoding="utf-8") as f:
            source = f.read()
        in_text = bool(re.search(r"""\[\s*["'](array|bounding_box)["']\s*\]""", source))
        assert in_text == ("reads arrays" in access.values()), env_id
    assert gate.ARRAY_READS == ("array", "bounding_box")
    doc = inspect_source(policies.ToolScanner)
    assert "the tool itself returns neither" in doc                     # the sentence the declaration rests on


def inspect_source(obj):
    import inspect
    return " ".join(inspect.getsource(obj).split())


@pytest.mark.parametrize("env_id", ["Scanner/NoWrap-v1", "Scanner/FoldAway-v0", "Scanner/GhostAside-v0", "Scanner/FrequencyAdjust-v0",
                                    "Scanner/T1Vial-v0", "Scanner/NullTissue-v0"])
def test_reference_access_agrees_with_what_the_policies_read_when_played(env_id):
    spec = mrgym.spec(env_id)
    played = _probe(env_id, spec.default_level)
    declared = {name: word == "reads arrays" for name, word in gate.reference_access(spec).items()}
    for name, did in played.items():
        assert not did or declared[name], (env_id, name)                # nothing that reads arrays is listed as tool-only
    assert played[policies.controls_of(spec).REFERENCE] == declared[policies.controls_of(spec).REFERENCE]


# ---------------------------------------------------------------------------------------------- 4. a gate that went stale
def _digest(text):
    return json.dumps(F._tree(F.without_text(F._strip_docstrings(ast.parse(text)))))


def test_text_does_not_move_the_verifier_digest_and_the_verifier_does():
    module = ('TOL = 0.10\nMETHOD = "Run two scans."\nLEVELS = {1: dict(budget_s=60.0)}\n\n\ndef method_text(cfg):\n    return METHOD\n\n\n'
              'def statement(cfg):\n    return "Measure T2. " + method_text(cfg) + str(TOL)\n\n\ndef card():\n    return dict(title="T2")\n\n\n'
              'def score(cfg, answer):\n    return abs(answer - 1.0) <= TOL\n')
    base = _digest(module)
    assert "statement" not in base and "method_text" not in base and "METHOD" not in base and "card" not in base
    assert "score" in base and "TOL" in base and "LEVELS" in base        # what the verifier uses stays, also when the text uses it too
    assert _digest(module.replace("Run two scans.", "Run three scans.").replace("Measure T2.", "Measure the T2.")) == base
    assert _digest(module.replace('title="T2"', 'title="T2 of vials"')) == base
    assert _digest(module.replace("TOL = 0.10", "TOL = 0.30")) != base                     # the review's loosened verifier
    assert _digest(module.replace("budget_s=60.0", "budget_s=90.0")) != base
    assert _digest(module.replace("<= TOL", "<= 2 * TOL")) != base
    stored = F.load()["ids"]
    for env_id in [i for i in mrgym.list_envs() if i != EXAMPLE_ID]:      # the stored file holds the digest of the code as it is
        assert stored[env_id]["verifier"] == F.verifier_digest(env_id), env_id
        assert "gate_stale" not in stored[env_id] and F.gate_stale(env_id) is None and gate.stale(env_id) is None


def test_writing_a_fingerprint_after_a_verifier_change_marks_the_stored_gate_stale_until_it_is_repeated(monkeypatch, tmp_path, capsys):
    file = str(tmp_path / "fingerprints.json")
    parts = dict(F.load()["ids"][ADMITTED]["parts"])
    monkeypatch.setattr(F, "parts", lambda env_id: dict(parts))
    monkeypatch.setattr(F, "path", lambda: file)
    notes = []
    assert F.write([ADMITTED], file, notes) == ([ADMITTED], []) and notes == [] and F.gate_stale(ADMITTED) is None
    spec, stored = mrgym.spec(ADMITTED), gate.load(ADMITTED)
    assert check.claim_evidence(spec, stored, mrgym.ENGINE_ID)[0] and gate.status_line(spec, stored).startswith("ADMITTED: on 300 fresh")
    # text alone: the statement part and the source part move, the verifier digest does not; the gate stays valid
    monkeypatch.setattr(F, "parts", lambda env_id: dict(parts, **{"L1.statement": "0" * 64, "scoring_source": "1" * 64}))
    assert F.write([ADMITTED], file, notes) == ([ADMITTED], []) and notes == [] and F.gate_stale(ADMITTED) is None
    # the verifier: the gate is stale, --write says so, the list, the status line and mrgym check show it
    monkeypatch.setattr(F, "verifier_digest", lambda env_id: "2" * 64)
    assert F.main(["--write", "--id", ADMITTED, "--file", file]) == 0
    said = capsys.readouterr().out
    assert f"written: {ADMITTED}" in said and "The stored admission (gate of " in said and "no longer describes the code" in said
    assert f"`mrgym gate {ADMITTED} --n 300 --write` is repeated" in said
    mark = F.gate_stale(ADMITTED)
    assert mark["gate_date"] == stored["date_utc"] and mark["moved"] == [] and "after the gate of " + stored["date_utc"] in mark["why"]
    line = gate.status_line(spec, stored)
    assert line.startswith("ADMITTED: STALE GATE: the verifier, the world or the registration of the id changed on ") and "says nothing about the code as it is" in line
    ok, why = check.claim_evidence(spec, stored, mrgym.ENGINE_ID)
    assert ok is False and why.startswith("the stored gate is stale: ")
    row = next(r for r in cli.list_rows() if r["id"] == ADMITTED)
    assert row["gate_stale"] == mark["why"] and set(row["gate"].values()) == {None} and "STALE GATE" in row["status"]
    assert all(r["gate_stale"] is None for r in cli.list_rows() if r["id"] != ADMITTED)        # (the list: every registered id)
    # the mark stays over further writes and ends when the gate is repeated (another gate file)
    assert F.write([ADMITTED], file) == ([ADMITTED], []) and F.gate_stale(ADMITTED) is not None
    sha, content = F._gate_file(ADMITTED)
    monkeypatch.setattr(F, "_gate_file", lambda env_id: ("f" * 64, content))
    assert F.gate_stale(ADMITTED) is None and check.claim_evidence(spec, stored, mrgym.ENGINE_ID)[0]
    assert F.write([ADMITTED], file) == ([ADMITTED], []) and "gate_stale" not in json.load(open(file))["ids"][ADMITTED]
    assert sha != "f" * 64


def test_no_stored_gate_file_changed_and_nothing_is_frozen():
    stored = F.load()["ids"]
    assert not any(row.get("frozen") for row in stored.values())        # freezing is the owner's decision
    for env_id in mrgym.list_envs():
        g = gate.load(env_id)
        if g:                                                           # a stored result keeps the schema it was written with
            assert g["schema"] == gate.SCHEMA == "mrgym-gate/2", env_id
