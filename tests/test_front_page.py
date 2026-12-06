"""The front page and the layout of the repository: README.md is short, runs as written and uses plain words; the
pages it links exist; the root holds what a user of the environment expects and nothing else."""
import importlib.util
import os
import re
import subprocess

import pytest

import mrgym
from mrgym import cards

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "README.md")), reason="needs a checkout: the pages are not part of the wheel")
# what the root of the repository holds (dot-files aside)
ROOT_ENTRIES = {"README.md", "LICENSE", "CITATION.cff", "CONTRIBUTING.md", "CHANGELOG.md", "AGENTS.md", "pyproject.toml",
                "Makefile", "src", "tests", "docs", "examples", "envs", "assets", "integrations", "tools"}
# words of the project that the front page does not use. The status words (admitted, candidate, practice, sandbox) are
# the registry's own, the same on every page a reader looks at, and the paragraph under the task table defines them
INTERNAL = r"\b(gate|gated|must[- ]fail|open[- _]loop|claim levels?|family contract|merit|pre-?regist\w*)\b"


def _read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return f.read()


def _tool(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "tools", f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_python_block_of_the_front_page_runs_as_written_and_ends_with_reward_1():
    blocks = re.findall(r"```python\n(.*?)```", _read("README.md"), re.S)
    assert len(blocks) == 1 and len(blocks[0].splitlines()) <= 14
    scope = {}
    exec(compile(blocks[0], "README.md", "exec"), scope)                      # noqa: S102  the page's own example
    assert scope["reward"] == 1.0 and scope["terminated"] and not scope["truncated"]
    assert scope["tools"] and "1.0 True" in blocks[0]                         # what the comment of the last line says


def test_the_front_page_is_short_and_uses_plain_words():
    readme = _read("README.md")
    lines = readme.rstrip("\n").split("\n")
    start, end = lines.index("<!-- TASKS:START -->"), lines.index("<!-- TASKS:END -->")
    rest = len(lines) - (end - start + 1)                                     # the task table grows with the tasks; the rest stays short
    if "<!-- BASELINES:START -->" in lines:
        # The summary of what untrained models pass also grows with its data: one table line per model. It is not
        # counted in the rest (the block, its two markers and the blank line before it) and has a limit of its own:
        # the table, a blank line and at most five lines of text. The limit of the rest is not moved.
        first, last = lines.index("<!-- BASELINES:START -->"), lines.index("<!-- BASELINES:END -->")
        block = lines[first + 1:last]
        table = [ln for ln in block if ln.startswith("|")]
        assert len(table) == 2 + len(_tool("generate").baselines_data()["models"]) and block[:len(table)] == table
        assert block[len(table)] == "" and 1 <= len(block) - len(table) - 1 <= 5
        rest -= last - first + 2
    assert rest <= 105
    code = False
    for n, ln in enumerate(lines, 1):
        code = code != ln.startswith("```")
        if not code and not ln.startswith("|"):
            assert len(ln) <= 160, f"README.md:{n}: {len(ln)} characters"
    prose = re.sub(r"```.*?```|\]\([^)]*\)|<!--.*?-->", " ", readme, flags=re.S)         # code, link targets and markers are not prose
    assert re.findall(INTERNAL, prose, re.I) == []
    assert "<details>" not in readme and readme.count("<img ") in (3, 4)    # the scanner, the training figure, the licence badge; the CI badge where CI runs
    assert not re.search(r"^[ \t]+[-*] ", re.sub(r"```.*?```", "", readme, flags=re.S), re.M)       # no nested list
    for page in ("README.md", "envs/README.md", "docs/adding-a-task.md"):    # where the words of the registry are defined
        assert all(w in _read(*page.split("/")) for w in ("admitted", "practice", "candidate")), page
    assert not re.search(r"\b(ready|experimental)\b", prose.replace("not ready", ""))        # one vocabulary: the registry's


def test_the_task_table_has_one_row_per_registered_id_with_its_card_and_a_plain_status():
    """One table, grouped by the subjects of the map (``mrgym.physics_map``): the sandbox, then a bold row per subject
    and under it its tasks. Columns: Task, What you do, Kind, Status."""
    from mrgym import physics_map
    generate = _tool("generate")
    table = generate.tasks_table()
    assert generate.tasks_block() == table + "\n\n" + generate.tasks_note() and generate.tasks_block() in _read("README.md")
    lines = table.splitlines()
    assert lines[0] == "| Task | What you do | Kind | Status |"
    assert [ln for ln in lines if ln.startswith("| **")] == [f"| **{s.letter} · {s.title}**: {s.line} | | | |" for s in physics_map.SUBJECTS]
    rows, subject, placed = [], None, {}
    for ln in lines[2:]:
        if ln.startswith("| **"):
            subject = ln[4]
        else:
            rows.append(ln.split(" | "))
            placed[re.search(r"`([^`]+)`", ln)[1]] = subject
    assert sorted(placed) == sorted(mrgym.list_envs())
    kinds = [k.name for k in physics_map.KINDS]
    for name, what, kind, status in rows:
        env_id = re.search(r"`([^`]+)`", name)[1]
        assert f"](envs/{cards.slug(env_id)}/)" in name and os.path.exists(os.path.join(ROOT, "envs", cards.slug(env_id), "README.md"))
        spec = mrgym.spec(env_id)                                       # an id known not to work as stated on this engine says so, whatever its kind
        assert status.rstrip(" |") == (generate.NOT_READY if spec.not_ready else generate.STATUS[spec.kind]) and 3 <= len(what.split()) <= 10, env_id
        assert "admitted" != status.rstrip(" |") or (mrgym.card(env_id)["gate"] or {}).get("engine") == mrgym.ENGINE_ID, env_id
        on_map = physics_map.family_of(env_id)
        assert kind == (kinds[on_map[1].kind - 1] if on_map else "-") and placed[env_id] == (physics_map.cell(on_map[1])[0] if on_map else None)
    assert set(generate.STATUS) == set(cards.KINDS) and all(word == kind for kind, word in generate.STATUS.items())      # the registry's own words
    for s in physics_map.SUBJECTS:                                       # inside a subject: by kind of task, and ready tasks first inside a kind
        mine = [(kinds.index(r[2]), [*generate.STATUS.values(), generate.NOT_READY].index(r[3].rstrip(" |"))) for r in rows
                if placed[re.search(r"`([^`]+)`", r[0])[1]] == s.letter]
        assert mine == sorted(mine), s.letter
    note, c = generate.tasks_note(), physics_map.coverage()["total"]    # the paragraph under the table: its numbers are those of the map
    served = {physics_map.family_of(i)[1].isolates for i in mrgym.list_envs()
              if physics_map.family_of(i) and mrgym.spec(i).kind == "admitted" and not mrgym.spec(i).not_ready}
    assert (f"[The map](docs/tasks.md) lists {c['listed']} pieces of MR physics: the scanner forms {c['formed']}, and {c['isolated']} have a task "
            f"of their own, {len(served)} of them an admitted task." in " ".join(note.split())) and len(served) <= c["isolated"]
    assert "A candidate has no such check stored on this engine yet; a practice task has a level that fails it; the sandbox has no score." in " ".join(note.split())
    assert len(note.splitlines()) <= 6 and all(len(ln) <= 120 for ln in note.splitlines()) and "[The\n" not in note
    # a check counts on the engine it was made on: with every stored check from another engine no task is ready, and the note says so
    gates = [g for g in (mrgym.card(i)["gate"] for i in mrgym.list_envs()) if g]
    if gates and all(g["engine"] != mrgym.ENGINE_ID for g in gates):
        assert "| admitted |" not in table and "No task is admitted" in note and mrgym.ENGINE_VERSION in note
    assert ("its card says why" in " ".join(note.split())) == any(mrgym.spec(i).not_ready for i in mrgym.list_envs())


def test_what_left_the_front_page_is_generated_on_the_getting_started_page():
    generate = _tool("generate")
    assert generate.BLOCKS == {"README.md": ("TASKS",), "docs/getting-started.md": ("COUNTS", "DEMO", "TIMING")}
    page = _read("docs", "getting-started.md")
    for name in generate.BLOCKS["docs/getting-started.md"]:
        assert len(generate._get_block(page, name).strip()) > 40, name
    for head in ("### What `mrgym demo` prints", "## Limits", "## Repository map"):
        assert head in page


def test_every_relative_link_of_the_pages_resolves():
    links = _tool("check_links")
    import glob
    pages = sorted({p for pat in links.PAGES for p in glob.glob(os.path.join(ROOT, pat), recursive=True)})
    assert len(pages) > 30 and [b for p in pages for b in links.broken(p)] == []
    # the checker notices a missing file and a missing heading
    assert links.anchors(os.path.join(ROOT, "docs", "getting-started.md")) >= {"limits", "what-mrgym-demo-prints"}
    assert links.broken(os.path.join(ROOT, "README.md")) == [] and "docs/getting-started.md#what-mrgym-demo-prints" in _read("README.md")


def test_the_docs_list_of_the_front_page_names_every_page_with_a_few_words():
    """The README lists the pages of docs/ (there is no separate index): one line each, a few words, and every page
    directly under docs/ is on the list. One page below it is listed too: what untrained models pass, when the
    generator has written it (``tools/generate.py``: it exists exactly when its data does)."""
    section = _read("README.md").split("## Docs\n", 1)[1].split("\n## ", 1)[0].strip().splitlines()
    assert 8 <= len(section) <= 10
    listed = set()
    for ln in section:
        m = re.fullmatch(r"- \[([^\]]+)\]\(([^)]+)\): (.+)", ln)
        assert m and len(m[3].split()) <= 6 and os.path.exists(os.path.normpath(os.path.join(ROOT, m[2]))), ln
        listed.add(m[2])
    pages = {"docs/" + n for n in os.listdir(os.path.join(ROOT, "docs")) if n.endswith(".md")}
    baselines = _tool("generate").BASELINES_PAGE
    assert {p for p in listed if p.startswith("docs/")} == pages | ({baselines} if os.path.exists(os.path.join(ROOT, baselines)) else set())
    assert listed - {p for p in listed if p.startswith("docs/")} == {"src/mrgym/scanner/datasheet.md"}      # the manual is the file the agent is given


def test_the_commands_tool_covers_both_pages_and_the_example_of_getting_started_is_accepted():
    """``tools/run_doc_commands.py`` runs the bash blocks of the front page and of docs/getting-started.md as printed (a
    run of it takes minutes and is not part of the suite). Here: it finds the blocks, runs no set-up line, the service
    walk-through writes the answer it verifies, and the one Python call of the page is a call the console accepts."""
    tool = _tool("run_doc_commands")
    assert tool.PAGES == ("README.md", os.path.join("docs", "getting-started.md"))
    found = [b for p in tool.PAGES for b in tool.blocks(os.path.join(ROOT, p))]
    assert len(found) >= 9 and not any(ln.strip().startswith(tool.SETUP) or ln.strip().startswith("#") for b in found for ln in b.splitlines())
    assert any(b == "mrgym demo" for b in found)
    service = next(b for b in found if "mrgym serve" in b)
    assert "> answer.json" in service and "--answer answer.json" in service and "<handle>" not in service and "kill $!" in service
    assert "python -m pytest -q tests/test_packaging.py tests/test_demo.py tests/test_front_page.py" in found
    blocks = re.findall(r"```python\n(.*?)```", _read("docs", "getting-started.md"), re.S)
    assert len(blocks) == 1
    scope = {}
    exec(compile(blocks[0], "docs/getting-started.md", "exec"), scope)        # noqa: S102  the page's own example
    assert not scope["obs"].is_error and scope["obs"].data["accept"] and scope["reward"] == 0.0 and not scope["terminated"]


def test_the_root_holds_what_a_user_expects_and_nothing_else():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0 or not out.stdout.strip():
        pytest.skip("needs a git checkout")
    top = {p.split("/")[0] for p in out.stdout.splitlines()}
    assert {p for p in top if not p.startswith(".")} == ROOT_ENTRIES


def test_the_levels_table_says_covered_only_where_the_registry_says_admitted():
    """ "Covered by the claim" is what the registry says: yes for a claim level of an admitted id, and for an id that is
    registered as candidate, practice or sandbox no level is covered, whatever is stored for single levels."""
    seen = set()
    for env_id in mrgym.list_envs():
        card = mrgym.card(env_id)
        kind = mrgym.spec(env_id).kind
        assert card["kind"] == kind
        seen.add(kind)
        md = cards.markdown(card)
        rows = md.split("| Level | Covered by the claim | Hidden-world prior | Budget (s) |\n|---|---|---|---|\n")[1].split("\n\n")[0].splitlines()
        assert len(rows) == len(card["levels"])
        for row, level in zip(rows, sorted(card["levels"])):
            cell = row.split(" | ")[1]
            assert row.startswith(f"| {level} | ") and cell == cards.covered(card, level)
            if level not in cards.claim_levels(card):
                assert cell == "no: practice level"
            else:
                assert cell == ("yes" if kind == "admitted" else f"no: the id is registered as {kind}")
        with open(os.path.join(ROOT, "envs", cards.slug(env_id), "README.md"), encoding="utf-8") as f:
            page = f.read()
        assert ("| yes |" in page.split("## Levels")[1].split("## Deliverable")[0]) == (kind == "admitted"), env_id
    assert seen == {"admitted", "candidate", "practice", "sandbox"}


def test_the_readme_names_the_tools_an_agent_gets():
    """Nine tools on every scored task, and the two more of a design task: the sentence of the README is the tool lists."""
    said = re.search(r"nine tools \(([^)]*)\)", " ".join(_read("README.md").split())).group(1)
    always, design = said.split("; a design task adds ")
    def names(env_id):
        env = mrgym.make(env_id, seed=0)
        env.reset()
        return [t["function"]["name"] for t in env.tools("openai")]
    assert sorted(re.findall(r"`(\w+)`", always)) == sorted(names("Scanner/NoWrap-v1")) and len(names("Scanner/NoWrap-v1")) == 9
    assert sorted(re.findall(r"`(\w+)`", design)) == sorted(set(names("Scanner/RFPulse-v1")) - set(names("Scanner/NoWrap-v1"))) == ["design", "simulate"]
    for env_id in mrgym.list_envs():
        if mrgym.spec(env_id).family and env_id != "Scanner/RFPulse-v1":
            assert sorted(names(env_id)) == sorted(names("Scanner/NoWrap-v1")), env_id
