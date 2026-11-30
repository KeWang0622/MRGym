"""Regenerate every generated file of the repository from the code, or check that none has drifted.

    python tools/generate.py            write
    python tools/generate.py --check    write nothing; exit 1 if a generated file or block differs
    python tools/generate.py --timing   also re-measure the scan timing table of docs/getting-started.md (machine dependent)

Generated: envs/ (README.md with the full environment table, one card per environment id), docs/physics/validation.md (the rows of ``mrgym
validate``, without the reference and the measured value, which the command prints), docs/physics/measured.md (the
comparison with measured data, from the stored table docs/physics/measured/results.json that
``python tools/measured/run_all.py --write`` computes), docs/tasks.md (the map, from ``mrgym.physics_map``; a map that
is inconsistent with the registry or names a check that does not exist stops both modes) and the marked blocks listed
in ``BLOCKS`` (README.md: the task table, grouped by the subjects of the map; docs/getting-started.md: inventory
counts, the demo transcript, the timing table). Numbers that depend on the machine (timings) are written but not
compared by ``--check``. One block is optional: when ``docs/experiments/baselines.json`` exists, README.md gets the
table of what untrained models pass (``baselines_block``) after its task table; without the file nothing is printed.

Not written here: the training block of README.md and docs/training.md and the report docs/experiments/results-27b.md
(``python docs/experiments/27b/report.py``), docs/physics/external.md (``python tools/external/run_all.py --write``)
and docs/physics/phantoms.md (``mrgym qa acr --doc docs/physics/phantoms.md``).

Both modes also apply the reporting rules of ``mrgym.stats.lint`` to the hand-written text of README.md, docs/*.md and
envs/*/README.md, and exit 1 when one is broken: a rate typed by hand, a comparison of two agents without its planned
test, "always" about a rate without a bound.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# page -> the generated blocks it must hold (TIMING is rewritten only with --timing)
BLOCKS = {"README.md": ("TASKS",), "docs/getting-started.md": ("COUNTS", "DEMO", "TIMING")}
# The front page says in plain words what is done in each task. A family that is not listed here is shown with the title
# of its card, so a new family needs no edit of this file.
WHAT_YOU_DO = {
    "Scanner/NoWrap-v1": "find the smallest, fastest field of view around the object",
    "Scanner/NullTissue-v0": "find the inversion time that makes each vial dark",
    "Scanner/FatSuppress-v0": "choose the fat suppression that works in each region",
    "Scanner/BandFree-v0": "keep the dark bands of balanced SSFP off the object",
    "Scanner/SNRSpec-v0": "reach a required signal-to-noise ratio in the least scan time",
    "Scanner/PhantomQA-v0": "run the phantom quality tests and name what is broken",
    "Scanner/ArtefactClinic-v0": "say what causes each artefact and fix the protocol",
    "Scanner/ProtocolToSpec-v0": "turn written requirements into a protocol that meets them",
    "Scanner/T1Transmit-v1": "measure T1 when the transmit field is miscalibrated",
    "Scanner/Explore-v0": "scan freely; nothing is asked and nothing is scored",
    "Scanner/FrequencyAdjust-v0": "find how far off resonance the water is",
    "Scanner/TransmitAdjust-v0": "measure the real flip angle against the nominal one",
    "Scanner/ErnstFlip-v0": "find the flip angle that gives each vial most signal",
    "Scanner/RFPulse-v1": "design the shortest slice pulse that works on this scanner",
    "Scanner/T1Vial-v0": "measure the T1 of each vial",
    "Scanner/T2Decay-v0": "measure the T2 of each vial",
    "Scanner/FatFraction-v0": "measure the fat fraction of each mixture",
    "Scanner/Resolve-v0": "find the fastest scan that still separates two fine features",
    "Scanner/FoldAway-v0": "let the object wrap, but not onto your region",
    "Scanner/ShiftFree-v0": "choose the bandwidth that keeps shifted fat off the structure",
    "Scanner/GhostAside-v0": "steer motion ghosts away from the region you need",
    "Scanner/NoiseSNR-v0": "measure the signal-to-noise ratio the way the standards do",
    "Scanner/GradientCal-v0": "measure the gradient scale error with a known phantom",
    "Scanner/Conspicuity-v0": "choose the protocol that makes a lesion stand out most",
    "Scanner/EPISetup-v0": "set up echo-planar imaging within distortion and ghost limits",
    "Scanner/T2Echoes-v0": "measure T2 from an echo train despite imperfect refocusing",
}
# One vocabulary (README.md, ``mrgym list``, docs/tasks.md; defined in docs/design.md, "Admission by control policies"):
# the kind of a task is what is delivered (measure, set, trade, design: the map); its status is the registry's word
# (the keyword ``kind`` of a registration), shown in the registry's own words; a level is a practice level or a claim
# level (``mrgym.gate.level_roles``). The order is the order inside a kind.
STATUS = dict(admitted="admitted", candidate="candidate", practice="practice", sandbox="sandbox")
NOT_READY = "not ready"          # whatever its kind: an id registered as known not to work as stated on this engine (its card says why)


def _read(rel):
    try:
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return None


def _block(text, name, body):
    """Replace the block between <!-- NAME:START --> and <!-- NAME:END --> (markers kept)."""
    pat = re.compile(rf"(<!-- {name}:START -->\n).*?(<!-- {name}:END -->)", re.S)
    if not pat.search(text):
        raise SystemExit(f"the page has no {name} block")
    return pat.sub(lambda m: m.group(1) + body.rstrip() + "\n" + m.group(2), text)


def _get_block(text, name):
    m = re.search(rf"<!-- {name}:START -->\n(.*?)<!-- {name}:END -->", text, re.S)
    return m.group(1) if m else None


def _capture(argv):
    from mrgym import cli
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cli.main(argv)
    return buf.getvalue()


# ------------------------------------------------------------------ pieces
def env_cards():
    """envs/: one card per registered id and the table of envs/README.md. Kind and status come from the registry and
    from the stored gate result; nothing here is typed. (``mrgym list --json`` gives the same as data.)"""
    import mrgym
    from mrgym import cards, cli
    from mrgym.registry import retired
    out, rows = {}, []
    listed = {r["id"]: r for r in cli.list_rows()}
    for env_id in mrgym.list_envs():
        spec, card = mrgym.spec(env_id), mrgym.card(env_id)
        env = mrgym.make(env_id, seed=0)
        obs, _ = env.reset()
        tools = [dict(name=t.name, cost=t.cost, counted=t.counted, terminal=t.terminal) for t in env._tool_specs()]
        slug = cards.slug(env_id)
        out[f"envs/{slug}/README.md"] = cards.markdown(card, tools, obs.text)
        r = listed[env_id]
        head, _, rest = card["status"].partition(": ")
        gate = "no reward" if spec.kind == "sandbox" else rest if head.lower() == spec.kind else f"{head.lower()}: {rest}"
        levels = ", ".join(map(str, r["claim_levels"])) + (f" (practice: {', '.join(map(str, r['practice_levels']))})" if r["practice_levels"] else "")
        rows.append(f"| [`{env_id}`](envs/{slug}/) | {card['given']} | {card['deliver']} | {card['scored_by']} | {spec.kind} | "
                    f"{levels if spec.family else '-'} | {gate} |")
    table = "\n".join(["| Environment | Given | Deliver | Scored by | Kind | Levels of the claim | Stored gate |", "|---|---|---|---|---|---|---|"] + rows)
    gone = [dict(id=i, last_version=v, successor=s) for i, (v, s) in sorted(retired.items())]
    retired_md = "" if not gone else "\n## Retired ids\n\n" + "\n".join(
        f"- `{g['id']}`: not served by this package; the source at package version {g['last_version']} was the last that served it."
        + (f" Successor: `{g['successor']}`." if g["successor"] else "") for g in gone) + "\n"
    out["envs/README.md"] = ("<!-- Generated by tools/generate.py from the registry. -->\n# Environments\n\n"
                             + table.replace("](envs/", "](") + "\n\nAn **environment** is one job on the scanner with its own scoring "
                             "rule. A **level** sets the hidden-world prior and the budget; a level named under practice gives the method "
                             "in its text, every other level is a claim level. An **episode** is one seeded attempt. "
                             "**Kind** in this table is the status of the id in the registry (its keyword `kind`): `sandbox` (no reward), "
                             "`admitted` (scored; the stored gate, on 300 fresh instances per level on this engine, admits every level it "
                             "measures), `candidate` (scored; no gate is stored on this engine yet) or `practice` (scored; a level fails "
                             "the gate, so no claim rests on the id). The gate gives one verdict per level, never one per instance; the "
                             "words are defined in [docs/design.md](../docs/design.md#admission-by-control-policies), "
                             "`mrgym gate <id> --n 300 --write` measures and stores the gate, and "
                             "`mrgym check <id>` compares the status with what is stored. An id whose last column says NOT READY is "
                             "known not to examine on this engine what it was built for (an engine correction took the question "
                             "away); it stays registered and runnable, because an id is never changed or reused, and the column "
                             "says why.\n" + retired_md)
    return out, table


def tasks_table():
    """The task table of the front page: one row per registered id, linked to its card, under a bold row for its
    subject on the map (``mrgym.physics_map``; the sandbox first, outside the subjects), with what is done in the task
    in at most ten plain words (``WHAT_YOU_DO``, else the title of the card), the kind of the task (measure, set,
    trade, design) and its status in the registry (``STATUS``). Inside a subject: by kind, admitted tasks first.
    The practice levels of an id (the levels whose text gives the method) are not in this table: ``mrgym list`` and
    envs/README.md name them, and the paragraph under the table counts them."""
    import mrgym
    from mrgym import physics_map
    for env_id in mrgym.list_envs():
        text = WHAT_YOU_DO.get(env_id) or mrgym.card(env_id)["title"]
        if len(text.split()) > 10:
            raise SystemExit(f"the front-page line of {env_id} has more than ten words: {text!r}")
    return physics_map.readme_table(WHAT_YOU_DO, STATUS, not_ready=NOT_READY)


def tasks_note():
    """The paragraph under the task table: what the status words mean, and the counts of the map. Its numbers are read:
    the instances of the stored checks of the admitted tasks, and the counts of the map (items listed, formed by the
    scanner, isolated by a task, isolated by a task that is admitted and not marked not ready). A check counts on the
    engine it was made on: when no task is admitted because every stored check is from another engine version, the
    paragraph says that instead (the versions are read from the stored checks and from the package)."""
    import textwrap

    import mrgym
    from mrgym import cli, physics_map
    n = sorted({v["n"] for i in mrgym.list_envs() if mrgym.spec(i).kind == "admitted" for v in (mrgym.card(i)["gate"] or {}).get("levels", {}).values()})
    ready = "" if not n else (f"A task is admitted when it has been checked on {'' if len(n) == 1 else 'at least '}{n[0]} fresh objects per level: a "
                              "scripted solution passes, and shortcuts that ignore the object fail. A candidate has no such check stored on "
                              "this engine yet; a practice task has a level that fails it; the sandbox has no score. ")
    stale = [g for g in (mrgym.card(i)["gate"] for i in mrgym.list_envs()) if g and g.get("engine") != mrgym.ENGINE_ID]
    if not n and stale:
        short = lambda engine: engine.rsplit("-", 1)[-1]                 # noqa: E731  "mrgym-engine-0.3.0" -> "0.3.0"
        size = sorted({v["n"] for g in stale for v in g["levels"].values()})
        ready = (f"No task is admitted: the stored checks ({'' if len(size) == 1 else 'at least '}{size[0]} fresh objects each) were made on engine "
                 f"{', '.join(sorted({short(g['engine']) for g in stale}))}, not on engine {short(mrgym.ENGINE_ID)}. ")
    if any(mrgym.spec(i).not_ready for i in mrgym.list_envs()):
        ready += f"A task marked {NOT_READY} does not examine on this engine what it was built for; its card says why. "
    c = physics_map.coverage()["total"]
    served = {physics_map.family_of(i)[1].isolates for i in mrgym.list_envs()
              if physics_map.family_of(i) and mrgym.spec(i).kind == "admitted" and not mrgym.spec(i).not_ready}
    k = cli.level_counts()
    levels = ("A practice level gives the method in its text; the other levels do not"   # the front page says
              + (f": the checks admit {k['claim']} of those and {k['practice']} practice levels" if n else "")           # "claim level" in plain words
              + " (`mrgym list`, [envs/](envs/README.md)). ")
    text = (ready + levels +
            f"[The map](docs/tasks.md) lists {c['listed']} pieces of MR physics: the scanner forms {c['formed']}, and "
            f"{c['isolated']} have a task of their own, {len(served)} of them an admitted task.")
    text = re.sub(r"\[[^\]]*\]|`[^`]*`", lambda m: m.group(0).replace(" ", "\0"), text)            # no line break inside a link text or a command
    return textwrap.fill(text, width=120, break_long_words=False, break_on_hyphens=False).replace("\0", " ")


def tasks_block():
    return tasks_table() + "\n\n" + tasks_note()


BASELINES = "docs/experiments/baselines.json"


def baselines_block():
    """The table of what untrained models pass, from ``BASELINES`` when that file exists; None without it (nothing is
    printed). The file is written by whoever ran the calibration (``mrgym calibrate``), never typed here:

        {"engine": "mrgym-engine-0.3.0", "date_utc": "...", "command": "mrgym calibrate ...", "episodes_per_cell": 32,
         "models": ["<model>", ...],
         "rows": [{"id": "Scanner/NoWrap-v1", "level": 2, "passed": {"<model>": 7, ...}}, ...]}

    One row per id and level, with the role of the level from the registry; the system prompt the models were given is
    the one docs/training.md prints. A file from another engine is named as that above its table."""
    import mrgym
    from mrgym import gate
    raw = _read(BASELINES)
    if raw is None:
        return None
    data = json.loads(raw)
    models, n = data["models"], data["episodes_per_cell"]
    out = [f"Passes of untrained models on {n} episodes per level (engine `{data['engine']}`"
           + ("" if data["engine"] == mrgym.ENGINE_ID else f"; this package serves `{mrgym.ENGINE_ID}`, on which they have not been repeated")
           + f"; `{data['command']}`, {data['date_utc']}; the system prompt is in [docs/training.md](docs/training.md)):", "",
           "| Task | Level | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
    for row in sorted(data["rows"], key=lambda r: (r["id"], r["level"])):
        role = gate.level_roles(mrgym.spec(row["id"]))[row["level"]]
        out.append(f"| `{row['id']}` | {row['level']} ({role}) | " + " | ".join(f"{row['passed'][m]} / {n}" if m in row["passed"] else "-" for m in models) + " |")
    return "\n".join(out)


def with_baselines(readme: str) -> str:
    """README.md with the optional BASELINES block after the task block: present exactly when ``BASELINES`` exists."""
    body = baselines_block()
    readme = re.sub(r"\n<!-- BASELINES:START -->\n.*?<!-- BASELINES:END -->\n", "", readme, flags=re.S)
    if body is None:
        return readme
    return readme.replace("<!-- TASKS:END -->\n", f"<!-- TASKS:END -->\n\n<!-- BASELINES:START -->\n{body.rstrip()}\n<!-- BASELINES:END -->\n", 1)


def task_map(full: bool = False):
    """docs/tasks.md from ``mrgym.physics_map``, or with ``full`` its second page docs/physics/map.md. The pages are
    written only from a map without problems."""
    from mrgym import physics_map
    problems = physics_map.validate(ROOT)
    if problems:
        raise SystemExit("the map (src/mrgym/physics_map.py) has problems:\n  " + "\n  ".join(problems))
    return physics_map.full_page() if full else physics_map.doc_page()


CHECK_WORDS = 13                 # words of a check shown on the page; the command prints the whole sentence


def _short_check(text):
    words = text.split()
    return text if len(words) <= CHECK_WORDS else " ".join(words[:CHECK_WORDS]) + " ..."


def validation():
    """docs/physics/validation.md: every row of ``mrgym validate`` with its bound and verdict. The reference and the
    measured value of a row are printed by the command, not on the page."""
    import mrgym
    from mrgym import validate
    rows, _ = validate.run()
    groups = getattr(validate, "GROUPS", dict(signal="Signal models", encoding="Image formation in k-space", console="Console arithmetic"))
    measured = [(i, mrgym.card(i)["validity"]) for i in mrgym.list_envs() if mrgym.card(i)["validity"]]       # the stored perturbation tables
    perturbed = ("No card holds such a table yet." if not measured else
                 f"{len(measured)} of {len(mrgym.list_envs())} cards hold{'s' if len(measured) == 1 else ''} such a table: "
                 + ", ".join(f"`{i}` (measured on engine `{v['engine']}`)" for i, v in measured) + ".")
    out = ["<!-- Generated by tools/generate.py from `mrgym validate`. -->", "# Physics validation", "",
           f"`mrgym validate` runs {len(rows)} checks of engine `{mrgym.ENGINE_ID}`; all must pass, and the test suite asserts it. "
           "Each row compares the scanner with an analytic formula or with a calculation written separately from the engine. "
           "This page lists the rows; `mrgym validate` prints each with its reference and its measured value "
           "(`--group signal|rf|encoding|console|core` for one group, `--json` as data).", "",
           "What this establishes: the scanner computes the equations it states, to the bounds listed. What it does not: "
           "agreement with a measurement or with a real scanner. Comparisons with another group's code and with published "
           "operating points: [external.md](external.md); with public measurements on real scanners: [measured.md](measured.md). "
           "Whether a simplification can change a scored answer is what `mrgym validate --perturb <id>` measures for one "
           f"environment; the result is printed in the Validity section of its card. {perturbed} "
           "References: [references.md](references.md). Simplifications: [limits.md](limits.md).", ""]
    for g, title in groups.items():
        part = [r for r in rows if r["group"] == g]
        out += [f"## {title}", "", f"{len(part)} rows.", "", "| # | Check | Bound | |", "|---|---|---|---|"]
        for r in part:
            bound = ("≤ " if r["kind"] == "max" else "≥ ") + f"{r['limit']:g}"
            out.append(f"| {r['id']} | {_short_check(r['check'])} | {bound} | {'pass' if r['ok'] else '**FAIL**'} |")
        out.append("")
    return "\n".join(out), rows


def measured_page():
    """docs/physics/measured.md: the stored table of the comparison with measured data as a page (``tools/measured/page.py``,
    a pure function of the table). None when no table is stored. Whether the table is current is the business of
    ``python tools/measured/run_all.py --check``, which runs the engine; this only keeps the page equal to the table."""
    import importlib.util
    raw = _read("docs/physics/measured/results.json")
    if raw is None:
        return None
    spec = importlib.util.spec_from_file_location("measured_page", os.path.join(ROOT, "tools", "measured", "page.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.markdown(json.loads(raw))


def counts(rows):
    import mrgym
    from mrgym.scanner import console, tissue
    from mrgym.scanner import world as W
    kinds = {mrgym.spec(i).kind for i in mrgym.list_envs()}
    n_env = len(mrgym.list_envs())
    return (f"| {len(console.SEQUENCES)} sequences | {len(W.KINDS)} phantoms | 2 field strengths | {len(tissue.NAMES)} tissue rows, each with a source tag "
            f"| {len(rows)} physics checks | {n_env} environments ({', '.join(sorted(kinds))}) |\n|---|---|---|---|---|---|")


def demo():
    text = _capture(["demo"])
    return "```text\n$ mrgym demo\n" + text.rstrip() + "\n```"


LINTED = ("README.md", "docs/*.md", "envs/*/README.md")


def lint_docs(files):
    """The reporting rules on the hand-written text of the documentation (``mrgym.stats.lint``): generated blocks and
    STAT spans are trusted, everything else is scanned. ``files`` holds the fresh content of the generated files.
    Returns ``file:line: rule: message`` lines."""
    import glob

    from mrgym.stats import lint
    out = []
    for pattern in LINTED:
        for path in sorted(glob.glob(os.path.join(ROOT, pattern))):
            rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
            text = files.get(rel) or _read(rel) or ""
            out += [lint.format_violation(rel, v) for v in lint.lint_text(text, None)]
    return out


def timing_block():
    return _capture(["timing", "--markdown", "--cpu"]).rstrip()      # processor seconds: the number to read on a busy machine


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--timing", action="store_true")
    a = ap.parse_args(argv)
    files, _ = env_cards()
    val_md, rows = validation()
    files["docs/physics/validation.md"] = val_md
    measured = measured_page()
    if measured is not None:
        files["docs/physics/measured.md"] = measured
    files["docs/tasks.md"] = task_map()
    files["docs/physics/map.md"] = task_map(full=True)
    bodies = dict(TASKS=tasks_block, COUNTS=lambda: counts(rows), DEMO=demo)
    if a.timing:
        bodies["TIMING"] = timing_block
    for rel, names in BLOCKS.items():
        text = _read(rel)
        if text is None:
            raise SystemExit(f"{rel} does not exist; it holds the generated blocks {', '.join(names)}")
        for name in names:
            if f"<!-- {name}:START -->" not in text:
                raise SystemExit(f"{rel} has no {name} block")
            if name in bodies:
                text = _block(text, name, bodies[name]())
        files[rel] = with_baselines(text) if rel == "README.md" else text
    broken = lint_docs(files)
    drift = []
    for rel, text in files.items():
        old = _read(rel)
        same = old == text and (rel != "docs/physics/validation.md" or all(r["ok"] for r in rows))
        if not same:
            drift.append(rel)
            if not a.check:
                path = os.path.join(ROOT, rel)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text)
    for line in broken:
        print(line)
    if a.check:
        if drift:
            print("generated files differ from the code; run `python tools/generate.py`:\n  " + "\n  ".join(drift))
        if drift or broken:
            return 1
        print(f"{len(files)} generated files are up to date; the hand-written text breaks no reporting rule")
        return 0
    print(f"{len(files)} generated files, {len(drift)} written" + (": " + ", ".join(drift) if drift else ""))
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
