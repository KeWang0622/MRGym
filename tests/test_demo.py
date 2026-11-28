"""`mrgym demo` says what each scripted policy is for: the solution, the shortcuts that are built to fail, the controls
that may pass."""
import contextlib
import io

import mrgym
from mrgym import cli, policies

SOLUTION = "scripted solution (no language model): shows the task can be solved through the tools"
SHORTCUTS = "shortcuts that ignore the object: built to fail (this is what makes the reward mean something)"
OTHERS = "other scripted controls: may pass"
CLOSING = "a language model lands between; `mrgym run-agent` plays one"


def demo(*argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert cli.main(["demo", *argv]) == 0
    return buf.getvalue().rstrip("\n").split("\n")


def rows(lines, title):
    start = lines.index(title) + 1
    out = {}
    for ln in lines[start:]:
        if not ln.startswith("  "):
            break
        name, _, rest = ln.strip().partition("  reward ")
        out[name.strip()] = (int(rest[0]), rest[1:].strip())
    return out


def test_the_demo_labels_the_solution_the_shortcuts_and_the_other_controls():
    lines = demo()
    controls = policies.controls_of(mrgym.spec("Scanner/NoWrap-v1"))
    assert lines[0] == "Scanner/NoWrap-v1 · level 2 · seed 0" and lines[1] == SOLUTION and lines[-1] == CLOSING
    assert lines.index(SOLUTION) < lines.index(SHORTCUTS) < lines.index(OTHERS)
    assert lines[lines.index(SHORTCUTS) - 1].startswith("  reward 1 ·")                 # the solution passes on this instance
    shortcuts, others = rows(lines, SHORTCUTS), rows(lines, OTHERS)
    assert list(shortcuts) == list(controls.MUST_FAIL) and all(reward == 0 for reward, _ in shortcuts.values())
    assert list(others) == [p for p in controls.policies() if p != controls.REFERENCE and p not in controls.MUST_FAIL]
    assert set(others) == set(controls.ABLATIONS) | set(controls.REPORTED)
    assert others["open_loop"][0] == 1                                                   # a control that may pass, and does here
    for name, (_, text) in {**shortcuts, **others}.items():                              # one line each: the family's own description
        full = controls.DESCRIPTIONS[name]
        assert text == full or (text.endswith("...") and full.startswith(text[:-3]) and len(text) <= cli.DEMO_WIDTH)
    assert max(len(ln) for ln in lines[lines.index(SHORTCUTS):]) <= 2 + 16 + 12 + cli.DEMO_WIDTH


def test_the_demo_of_another_policy_or_family_keeps_the_groups():
    lines = demo("--policy", "prior")
    assert lines[1] == "policy prior (scripted, no language model)" and "reference" in rows(lines, OTHERS) and "prior" not in rows(lines, SHORTCUTS)
    lines = demo("--only")
    assert SHORTCUTS not in lines and OTHERS not in lines and CLOSING not in lines and lines[1] == SOLUTION
    lines = demo("--id", "Scanner/NullTissue-v0")
    controls = policies.controls_of(mrgym.spec("Scanner/NullTissue-v0"))
    assert list(rows(lines, SHORTCUTS)) == list(controls.MUST_FAIL) and list(rows(lines, OTHERS)) == list(controls.ABLATIONS)
    assert cli._short("x" * 200) == "x" * (cli.DEMO_WIDTH - 3) + "..." and cli._short("short") == "short"


def test_the_demo_of_the_sandbox_says_that_it_has_no_scripted_solution(capsys):
    assert cli.main(["demo", "--id", "Scanner/Explore-v0"]) == 1
    out = capsys.readouterr().out
    assert out.startswith("Scanner/Explore-v0 is a sandbox: it has no scripted solution and no score.") and "mrgym play" in out and len(out.splitlines()) == 1


def test_an_unknown_id_level_or_policy_is_one_line_and_no_traceback(capsys):
    """The package's own errors (``mrgym.Error``) end the command with status 2 and their message; the message of an
    unknown id names the registered versions."""
    for argv, said in ((["demo", "--id", "Scanner/NoWrap"], "malformed environment id 'Scanner/NoWrap'; ids look like 'Scanner/NoWrap-v1'"),
                       (["demo", "--id", "Scanner/NoWrap-v7"], "registered versions of Scanner/NoWrap: v1"),
                       (["demo", "--level", "9"], "Scanner/NoWrap-v1 has levels [0, 1, 2, 3], not 9"),
                       (["demo", "--policy", "nosuch"], "has no control policy 'nosuch'; policies: reference, "),
                       (["card", "Scanner/Nothing-v0"], "Scanner/Nothing-v0 is not registered"),
                       (["gate", "Scanner/Explore-v0", "--n", "3"], "Scanner/Explore-v0 is a sandbox: it has no gate")):
        assert cli.main(argv) == 2, argv
        got = capsys.readouterr()
        assert got.err.startswith(f"mrgym {argv[0]}: ") and said in got.err and "Traceback" not in got.err + got.out and len(got.err.splitlines()) == 1, argv


def test_play_ends_on_finish_as_its_banner_says(monkeypatch, capsys, tmp_path):
    """The task text of the sandbox says that ``finish`` ends the session: the console takes the word."""
    monkeypatch.setattr("sys.stdin", io.StringIO("budget\nfinish\nbudget\n"))
    assert cli.main(["play", "--phantom", "qa", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "`finish`" in out.split("commands")[0] and "help | quit (or finish)" in out
    assert out.count(" s used, ") == 1 and out.rstrip().endswith("session closed") and "unknown command" not in out


def test_a_gate_on_too_few_instances_says_that_no_verdict_can_be_reached():
    from mrgym import gate
    from mrgym.stats.gate import lower_bound
    note = cli.gate_note(10)
    assert note.startswith("note: with --n 10 no level can be admitted") and "lower bound of 74.1 %" in note and "the smallest n" in note.lower()
    least = int(note.split("clears it is ")[1].split(";")[0])
    assert lower_bound(least, least) >= gate.REF_MIN > lower_bound(least - 1, least - 1) and least == 29
    assert cli.gate_note(least) == "" and cli.gate_note(60) == "" and cli.gate_note(300) == "" and cli.gate_note(least - 1) != ""
    passes = {"reference": __import__("numpy").ones(10, bool), "prior": __import__("numpy").zeros(10, bool)}
    import types
    controls = types.SimpleNamespace(REFERENCE="reference", MUST_FAIL=("prior",), ABLATIONS={}, REPORTED=())
    assert gate.decide(passes, controls, 1, 10)["verdict"] == "practice"   # the rule is what it was: the note explains it
