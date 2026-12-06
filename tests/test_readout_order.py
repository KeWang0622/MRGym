"""The order in time of the two models in the final readout (``READOUT_ORDER`` of ``node/train.sh``).

What was there before: every readout played the base model on all held-out instances and then the final checkpoint on
all of them, so the two conditions of the paired comparison were never interleaved in time. ``abba`` plays four
blocks on two halves of the seeds (base, trained, trained, base). ``ab`` stays the default and writes what it wrote.

The first tests are the pure parts: the split rule, the block plan, what is left to play inside a block, the lines a
readout uses, the commitment in blocks, the refusal of the other order, what the readout says about the order. Nothing
there needs a GPU or verl. The last test runs the node script with its stand-ins (``MRGYM_STUB=1``): a job with
``abba`` that is killed inside block 2 and inside block 3, a job with ``ab``, a start of each with the other order, and
a readout-only run made from the checkpoint of a finished training. It is eight starts of a job and takes minutes.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADAPTER = os.path.join(ROOT, "integrations", "verl")
if not os.path.isdir(ADAPTER):
    pytest.skip("the tests are not running from a checkout of the repository", allow_module_level=True)
sys.path.insert(0, ADAPTER)

from mrgym_verl import commit, instances, order, readout, resume, stoprules  # noqa: E402

NODE = os.path.join(ADAPTER, "node")
NULL, NOWRAP = "Scanner/NullTissue-v0", "Scanner/NoWrap-v1"
CELLS = [(NULL, 1), (NOWRAP, 2)]
ARMS = f"{NULL}:1 {NOWRAP}:2"
SEEDS = range(5)                                                          # an odd count: the halves are 0, 1, 2 and 3, 4
SECRET = "ab" * 32
BASE, TRAINED = order.BASE, order.TRAINED


def _line(key, attempt, block=None, second=0, passed=None, step=0):
    env_id, level, split, seed, index = key
    row = dict(phase="test", step=step, attempt=attempt, env_id=env_id, level=level, split=split, seed=seed, session=index,
               passed=bool((seed + index + level) % 3 == 0) if passed is None else passed, cut_replies=0, wall_s=4.0,
               utc=f"2026-12-01T10:{second // 60:02d}:{second % 60:02d}Z")
    return row if block is None else dict(row, readout_order="abba", block=block)


def _keys(seeds=SEEDS, val_n=2):
    return [key for _, key in resume.expected(CELLS, seeds, val_n)]


def _abba(passed=None):
    """``(lines of the base part, lines of the trained part)`` of a readout played with ``abba`` and never interrupted:
    every block is a start of its own, ten minutes after the one before it."""
    logs = {BASE: [], TRAINED: []}
    for b in order.plan("abba", SEEDS):
        logs[b["part"]] += [_line(key, f"start{b['block']}", b["block"], 600 * b["block"] + i, passed, step=0 if b["part"] == BASE else 60)
                            for i, key in enumerate(_keys(b["seeds"]))]
    return logs[BASE], logs[TRAINED]


def _without(r, *names):
    return {k: v for k, v in r.items() if k not in names}


def _write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))


# ---------------------------------------------------------------------------------------------- 1. the split rule and the blocks
def test_the_halves_are_the_first_ceil_and_the_rest_of_the_sorted_seeds_in_every_cell():
    assert order.halves(range(6)) == ([0, 1, 2], [3, 4, 5])
    assert order.halves(range(5)) == ([0, 1, 2], [3, 4])                             # an odd count: the extra seed is in the first half
    assert order.halves([12, 0, 9, 3, 7, 3]) == ([0, 3, 7], [9, 12])                 # ascending, each seed once, whatever the order given
    assert order.halves([4]) == ([4], []) and order.halves(range(150)) == (list(range(75)), list(range(75, 150)))
    for n in range(2, 12):
        first, second = order.halves(range(n))
        assert len(first) == (n + 1) // 2 and len(second) == n // 2 and first + second == list(range(n))
    # the split is by seed: every cell has its instances of the same seeds in the same half
    for part in (BASE, TRAINED):
        halves = [{}, {}]
        for b in order.plan("abba", SEEDS):
            if b["part"] == part:
                for row in instances.static_rows(CELLS, b["seeds"], "test-iid", "test"):
                    x = row["extra_info"]
                    halves[b["half"] - 1].setdefault((x["env_id"], x["level"]), []).append(x["seed"])
        assert halves == [{cell: [0, 1, 2] for cell in CELLS}, {cell: [3, 4] for cell in CELLS}]


def test_the_plan_of_abba_is_base_trained_trained_base_and_ab_is_the_two_parts():
    plan = order.plan("abba", SEEDS)
    assert [(b["block"], b["part"], b["half"], b["seeds"], b["last"]) for b in plan] == [
        (1, BASE, 1, [0, 1, 2], False), (2, TRAINED, 1, [0, 1, 2], False), (3, TRAINED, 2, [3, 4], True), (4, BASE, 2, [3, 4], True)]
    assert [(b["block"], b["part"], b["half"], b["seeds"], b["last"]) for b in order.plan("ab", SEEDS)] == [
        (1, BASE, None, [0, 1, 2, 3, 4], True), (2, TRAINED, None, [0, 1, 2, 3, 4], True)]
    for part in (BASE, TRAINED):                                                     # every part plays every seed once, over its blocks
        assert sorted(s for b in plan if b["part"] == part for s in b["seeds"]) == list(SEEDS)
    # of a seed of the first half the base model is played first, of a seed of the second half the checkpoint
    assert all(order.block_of("abba", BASE, s, SEEDS) < order.block_of("abba", TRAINED, s, SEEDS) for s in (0, 1, 2))
    assert all(order.block_of("abba", TRAINED, s, SEEDS) < order.block_of("abba", BASE, s, SEEDS) for s in (3, 4))
    assert order.block("abba", 3, SEEDS)["seeds"] == [3, 4] and order.block_of("ab", TRAINED, 4, SEEDS) == 2
    for bad, said in ((("baab", SEEDS), "READOUT_ORDER is one of ab, abba"), (("abba", [7]), "abba needs two seeds or more"), (("abba", []), "no seeds")):
        with pytest.raises(ValueError, match=said):
            order.plan(*bad)
    with pytest.raises(ValueError, match="abba has no block 5"):
        order.block("abba", 5, SEEDS)


def test_the_command_prints_one_line_per_block(capsys):
    assert order.main(["--order", "abba", "--seeds", "0-5"]) == 0
    assert capsys.readouterr().out.splitlines() == ["1 test_base 0-2 0", "2 test_trained 0-2 0", "3 test_trained 3-5 1", "4 test_base 3-5 1"]
    assert order.main(["--order", "abba", "--seeds", "0,3,7,9,12"]) == 0 and capsys.readouterr().out.splitlines()[2] == "3 test_trained 9,12 1"
    assert order.main(["--order", "ab", "--seeds", "0-5"]) == 0 and capsys.readouterr().out.splitlines() == ["1 test_base 0-5 1", "2 test_trained 0-5 1"]
    assert order.main(["--order", "abba", "--seeds", "3"]) == 2 and "abba needs two seeds or more" in capsys.readouterr().out
    assert order.main(["--order", "abab", "--seeds", "0-5"]) == 2 and "READOUT_ORDER is one of ab, abba" in capsys.readouterr().out


def test_a_row_names_its_block_and_a_row_without_one_adds_nothing():
    rows = order.tag(instances.static_rows(CELLS, [0], "test-iid", "test"), "abba", 3)
    assert all(order.fields(r["extra_info"]) == dict(readout_order="abba", block=3) for r in rows)
    plain = instances.static_rows(CELLS, [0], "test-iid", "test")[0]["extra_info"]
    assert order.fields(plain) == {} and order.fields(dict(plain, block=None)) == {} and order.fields(dict(plain, block=float("nan"))) == {}
    assert order.FIELDS == ("readout_order", "block") and not set(order.FIELDS) & set(stoprules.FIELDS)
    # the log line of an episode takes the two fields beside its own, and a line without them is the line it was
    result = dict(env_id=NULL, level=1, seed=0, split="test-iid", passed=True)
    tagged = stoprules.line(result, phase="test", step=0, session=1, **order.fields(rows[0]["extra_info"]))
    bare = stoprules.line(result, phase="test", step=0, session=1, **order.fields(plain))
    assert (tagged["readout_order"], tagged["block"]) == ("abba", 3) and _without(tagged, "utc", *order.FIELDS) == _without(bare, "utc")
    assert not set(order.FIELDS) & set(bare)


# ---------------------------------------------------------------------------------------------- 2. what is left to play inside a block
def test_a_block_counts_its_own_episodes_and_the_lines_of_the_other_block_are_not_its_own():
    first, second = _keys([0, 1, 2]), _keys([3, 4])
    rows = [_line(k, "a", 1) for k in first] + [_line(k, "b", 4) for k in second[:3]] + [_line((NULL, 1, "test-iid", 99, 0), "b")]
    whole = resume.status(CELLS, SEEDS, 2, rows)
    assert (whole["expected"], whole["finished"], whole["to_play"], whole["starts"], whole["outside_list"]) == (20, 15, 5, 2, 1)
    one = resume.status(CELLS, SEEDS, 2, rows, block_seeds=[0, 1, 2])
    assert (one["expected"], one["finished"], one["to_play"], one["starts"], one["lines"], one["missing"]) == (12, 12, 0, 1, 12, [])
    four = resume.status(CELLS, SEEDS, 2, rows, block_seeds=[3, 4])
    assert (four["expected"], four["finished"], four["to_play"], four["starts"], four["lines"]) == (8, 3, 5, 1, 3)
    assert [key for _, key in four["missing"]] == second[3:] and four["outside_list"] == one["outside_list"] == 1
    assert four["cells"] == {f"{NULL}/L1": dict(expected=4, finished=3), f"{NOWRAP}/L2": dict(expected=4, finished=0)}
    assert resume.line("test_base block 4", four) == "test_base block 4: 3 of 8 episode(s) finished in 1 start(s), 5 to play; 1 line(s) are of no episode of the list"


def test_the_rows_of_a_block_are_its_instances_and_after_an_interruption_the_episodes_it_has_left(tmp_path, capsys):
    log, rest = str(tmp_path / "test_trained" / "episodes.jsonl"), str(tmp_path / "data" / "test_rest.jsonl")
    args = ["--name", "test_trained", "--episodes", log, "--arms", ARMS, "--seeds", "0-4", "--val-n", "2", "--order", "abba"]
    ask = lambda block, *more: (resume.main([*args, "--block", str(block), "--rows", rest, *more]), capsys.readouterr().out.splitlines())       # noqa: E731
    code, out = ask(2)                                                               # nothing of the block is finished: its instances, VAL_N each
    assert code == 0 and out == ["test_trained block 2: 0 of 12 episode(s) finished in 0 start(s), 12 to play", "block"]
    rows = instances.read_rows(rest)
    assert [(x["env_id"], x["level"], x["seed"]) for x in (r["extra_info"] for r in rows)] == [(e, lv, s) for e, lv in CELLS for s in (0, 1, 2)]
    assert all(x["readout_order"] == "abba" and x["block"] == 2 and "episode" not in x and x["phase"] == "test" and x["split"] == "test-iid"
               for x in (r["extra_info"] for r in rows)) and [r["extra_info"]["index"] for r in rows] == list(range(6))
    assert json.load(open(rest + ".json"))["rows"] == "block" and json.load(open(rest + ".json"))["block"] == 2
    whole = {(x["env_id"], x["level"], x["seed"]): r for r in instances.static_rows(CELLS, SEEDS, "test-iid", "test") for x in [r["extra_info"]]}
    for r in rows:                                                                   # a row of the list, plus the block
        x = r["extra_info"]
        source = whole[(x["env_id"], x["level"], x["seed"])]
        assert _without(r, "extra_info") == _without(source, "extra_info") and _without(x, "index", *order.FIELDS) == _without(source["extra_info"], "index")
    keys = _keys([0, 1, 2])
    done = keys[::3]
    _write(log, [_line(k, "a", 2) for k in done])                                    # interrupted after four episodes of the block
    with open(log, "a") as f:
        f.write('{"phase": "test", "env_id": "Scanner/Null')                         # a line cut by the kill
    code, out = ask(2)
    assert code == 0 and out == ["test_trained block 2: 4 of 12 episode(s) finished in 1 start(s), 8 to play", "rest"]
    rows = instances.read_rows(rest)
    left = [(x["env_id"], x["level"], x["split"], x["seed"], x["episode"]) for x in (r["extra_info"] for r in rows)]
    assert left == [k for k in keys if k not in done] and len(set(left)) == 8        # every episode the block has left, once, and no other
    assert all(r["extra_info"]["readout_order"] == "abba" and r["extra_info"]["block"] == 2 for r in rows)
    assert open(log).read().endswith('"Scanner/Null\n') and json.load(open(rest + ".json"))["rows"] == "rest"
    code, out = ask(3)                                                               # the other block of the part is not touched by these lines
    assert out == ["test_trained block 3: 0 of 8 episode(s) finished in 0 start(s), 8 to play", "block"]
    assert {r["extra_info"]["seed"] for r in instances.read_rows(rest)} == {3, 4} and all(r["extra_info"]["block"] == 3 for r in instances.read_rows(rest))
    _write(log, [_line(k, "b", 2) for k in left])
    assert ask(2) == (0, ["test_trained block 2: 12 of 12 episode(s) finished in 2 start(s), 0 to play", "none"])
    code, out = ask(2, "--whole")                                                    # a forced read: the whole block, whatever is finished
    assert out[-1] == "block" and len(instances.read_rows(rest)) == 6
    assert resume.main([*args, "--block", "3"]) == 0 and capsys.readouterr().out.splitlines() == ["test_trained block 3: 0 of 8 episode(s) finished in 0 start(s), 8 to play"]
    assert resume.main([*args[:-2]]) == 0 and capsys.readouterr().out.strip() == "test_trained: 12 of 20 episode(s) finished in 2 start(s), 8 to play"
    with pytest.raises(SystemExit, match="block 1 of abba is played by test_base, not by test_trained"):
        resume.main([*args, "--block", "1"])


# ---------------------------------------------------------------------------------------------- 3. the lines a readout uses
def test_a_part_played_in_two_blocks_is_read_as_it_is_and_an_interrupted_block_is_the_union_of_its_starts():
    base, _ = _abba()
    kept, info = resume.select(base)
    assert kept == base and info["rule"] == resume.ONE and info["starts"] == 2 and info["episodes_not_used"] == 0
    assert info["blocks"] == [dict(block=1, starts=1, finished=12, used=12), dict(block=4, starts=1, finished=8, used=8)]
    assert resume.describe("base", info) is None                                     # two blocks are two starts, and no interruption
    # block 1 interrupted after five episodes and continued by another start; block 4 played once
    first, second = _keys([0, 1, 2]), _keys([3, 4])
    cut = [_line(k, "a", 1) for k in first[:5]] + [_line(k, "b", 1) for k in first[5:]] + [_line(k, "c", 4) for k in second]
    kept, info = resume.select(cut)
    assert kept == cut and info["rule"] == f"{resume.ONE} / {resume.UNION}" and info["starts"] == 3
    assert info["blocks"] == [dict(block=1, starts=2, finished=12, used=12), dict(block=4, starts=1, finished=8, used=8)]
    assert resume.describe("base", info) == (
        "the base part was started 3 times in block 1 (2 start(s)), block 4 (1 start(s)): 20 episode(s) are used (one start / union of the starts; per "
        "start, in order: 5 of 5, 7 of 7, 8 of 8), 0 finished episode(s) are not used; the episodes kept from an interrupted start are those that ended first")
    # a block that was played again from its first episode (a forced read) is read by its complete start, inside the block
    again = cut + [_line(k, "d", 4, passed=True) for k in second]
    kept, info = resume.select(again)
    assert [r["attempt"] for r in kept if r["block"] == 4] == ["d"] * 8 and info["blocks"][1] == dict(block=4, starts=2, finished=16, used=8)
    # lines without a block are read as they always were, and say nothing of blocks
    plain = [_without(r, *order.FIELDS) for r in cut]
    assert "blocks" not in resume.select(plain)[1] and resume.select(plain)[1]["rule"] == resume.UNION


# ---------------------------------------------------------------------------------------------- 4. the commitment in blocks
def test_the_commitment_of_abba_names_the_order_and_ab_writes_the_file_it_always_wrote(tmp_path, monkeypatch):
    monkeypatch.setenv("MRGYM_SECRET", SECRET)
    ab, abba = str(tmp_path / "ab"), str(tmp_path / "abba")
    assert commit.write(ab, "run1", CELLS, SEEDS)[0] and commit.write(abba, "run1", CELLS, SEEDS, order="abba")[0]
    a, b = (json.load(open(os.path.join(folder, "commitment.json"))) for folder in (ab, abba))
    assert set(a) == {"schema", "run_id", "split", "epoch", "seeds", "indices_committed", "cells", "instances", "roots", "root", "engine", "utc", "scheme",
                      "key_id"}                                                      # nothing of the order in the commitment of ab
    assert _without(b, "utc", "readout_order", "readout_blocks") == _without(a, "utc")              # the same list, the same root
    assert b["readout_order"] == "abba" and b["readout_blocks"] == [
        dict(block=1, part=BASE, half=1, seeds="0-2"), dict(block=2, part=TRAINED, half=1, seeds="0-2"),
        dict(block=3, part=TRAINED, half=2, seeds="3-4"), dict(block=4, part=BASE, half=2, seeds="3-4")]
    assert sorted(os.listdir(ab)) == sorted(os.listdir(abba)) and not os.path.exists(os.path.join(ab, "reads.jsonl"))
    with pytest.raises(ValueError, match="abba needs two seeds or more"):
        commit.write(str(tmp_path / "one"), "run1", CELLS, [0], order="abba")
    assert not os.path.exists(os.path.join(str(tmp_path / "one"), "commitment.json"))


def test_each_part_is_read_once_in_two_blocks_and_a_finished_block_is_not_started_again(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MRGYM_SECRET", SECRET)
    folder = str(tmp_path / "commitment")
    logs = {part: str(tmp_path / part / "episodes.jsonl") for part in (BASE, TRAINED)}
    args = ["--dir", folder, "--run-id", "run1", "--arms", ARMS, "--seeds", "0-4", "--order", "abba"]

    def begin(part, block, *more):
        code = commit.main(["begin", *args, "--part", part, "--block", str(block), "--episodes", logs[part], "--val-n", "2", *more])
        return code, capsys.readouterr().out.strip()

    done = lambda part, block=None: commit.main(["done", "--dir", folder, "--part", part, *([] if block is None else ["--order", "abba", "--block", str(block)])])   # noqa: E731
    assert commit.main(["write", *args]) == 0 and "written, before the first training step" in capsys.readouterr().out
    code, out = begin(BASE, 1)
    assert code == 0 and out.endswith("test_base block 1 of 4 (abba): start 1")
    _write(logs[BASE], [_line(k, "a", 1) for k in _keys([0, 1, 2])])
    assert done(BASE, 1) == 0
    code, out = begin(TRAINED, 2)
    assert code == 0 and out.endswith("test_trained block 2 of 4 (abba): start 1")
    _write(logs[TRAINED], [_line(k, "b", 2) for k in _keys([0, 1, 2])[:5]])          # interrupted inside block 2
    code, out = begin(TRAINED, 2)
    assert code == 0 and out.endswith("test_trained block 2 of 4 (abba): start 2 (the earlier start was interrupted): the read continues, 5 of 12 episode(s) "
                                      "are finished, 7 to play")
    _write(logs[TRAINED], [_line(k, "c", 2) for k in _keys([0, 1, 2])[5:]])
    assert done(TRAINED, 2) == 0
    code, out = begin(TRAINED, 3)                                                    # the second block of the part: its own list, nothing of it finished
    assert code == 0 and out.endswith("test_trained block 3 of 4 (abba): start 1")
    _write(logs[TRAINED], [_line(k, "d", 3) for k in _keys([3, 4])])
    assert done(TRAINED, 3) == 0 and done(TRAINED) == 0                              # the part is finished with its last block
    code, out = begin(BASE, 4)
    assert code == 0 and out.endswith("test_base block 4 of 4 (abba): start 1")
    code, out = begin(BASE, 1)                                                       # block 1 is finished: another start of it is a second read
    assert code == 3 and "REFUSED: block 1 of test_base was already read under run id run1" in out
    _write(logs[BASE], [_line(k, "e", 4) for k in _keys([3, 4])])
    assert done(BASE, 4) == 0 and done(BASE) == 0
    code, out = begin(BASE, 4)
    assert code == 3 and "REFUSED: test_base was already read under run id run1" in out
    reads = [json.loads(x) for x in open(os.path.join(folder, "reads.jsonl"))]
    assert [(r["part"], r.get("block"), r["event"], r.get("read"), r.get("episodes_to_play")) for r in reads] == [
        (BASE, 1, "start", "first", 12), (BASE, 1, "block_done", None, None), (TRAINED, 2, "start", "first", 12), (TRAINED, 2, "start", "continued", 7),
        (TRAINED, 2, "block_done", None, None), (TRAINED, 3, "start", "first", 8), (TRAINED, 3, "block_done", None, None), (TRAINED, None, "done", None, None),
        (BASE, 4, "start", "first", 8), (BASE, 1, "refused", None, None), (BASE, 4, "block_done", None, None), (BASE, None, "done", None, None),
        (BASE, 4, "refused", None, None)]
    assert all(r["readout_order"] == "abba" for r in reads if r.get("block") is not None) and reads[3]["after_interrupted_starts"] == 1
    s = commit.summary(folder)
    assert s["reads"] == {BASE: dict(reads=1, starts=2, continued=0, finished=1), TRAINED: dict(reads=1, starts=3, continued=1, finished=1)}
    assert s["readout_order"] == "abba" and s["refused"] == 2 and not s["forced"]
    assert {n: (b["part"], b["starts"], b["continued"], b["finished"]) for n, b in s["block_reads"].items()} == {
        "1": (BASE, 1, 0, 1), "2": (TRAINED, 2, 1, 1), "3": (TRAINED, 1, 0, 1), "4": (BASE, 1, 0, 1)}
    assert all(b["first_start_utc"] and b["finished_utc"] for b in s["block_reads"].values())
    code, out = begin(BASE, 1, "--force")                                            # forced: recorded, and the whole block is played again
    assert code == 0 and "FORCED: test_base was already read" in out
    forced = [json.loads(x) for x in open(os.path.join(folder, "reads.jsonl"))][-1]
    assert (forced["forced"], forced["read"], forced["block"], forced["episodes_to_play"]) == (True, "again", 1, 12)
    assert commit.summary(folder)["reads"][BASE]["reads"] == 2
    # a start of a block names the block of its part; a part of abba is not started without one
    for bad, said in (((BASE, 2), "block 2 of abba is played by test_trained, not by test_base"), ((BASE, None), "a start names its block")):
        with pytest.raises(ValueError, match=said):
            commit.begin(folder, "run1", CELLS, SEEDS, bad[0], order="abba", block=bad[1])
    with pytest.raises(ValueError, match="a part is not started in blocks"):
        commit.begin(folder, "run1", CELLS, SEEDS, BASE, block=1)


# ---------------------------------------------------------------------------------------------- 5. one run, one order
@pytest.mark.parametrize("was, now", [("ab", "abba"), ("abba", "ab")])
def test_a_run_that_committed_to_one_order_is_not_continued_in_the_other(tmp_path, monkeypatch, capsys, was, now):
    monkeypatch.setenv("MRGYM_SECRET", SECRET)
    folder = str(tmp_path / "commitment")
    args = ["--dir", folder, "--run-id", "run1", "--arms", ARMS, "--seeds", "0-4"]
    flag = lambda name: [] if name == "ab" else ["--order", name]                    # noqa: E731  ab is what a start without the variable asks for
    assert commit.main(["write", *args, *flag(was)]) == 0
    before = open(os.path.join(folder, "commitment.json")).read()
    capsys.readouterr()
    assert commit.main(["write", *args, *flag(now)]) == commit.ORDER_REFUSED == 4
    out = capsys.readouterr().out
    assert out.startswith(f"REFUSED: run id run1 committed to READOUT_ORDER={was} on ") and f"this start asks for {now}" in out
    assert f"Start it with READOUT_ORDER={was}, or use a new run id for {now}" in out
    assert commit.main(["write", *args, *flag(now), "--force"]) == 4                 # FORCE_SECOND_READ does not override it
    block = ["--block", "1"] if now == "abba" else []
    assert commit.main(["begin", *args, *flag(now), "--part", BASE, *block]) == 4 and "REFUSED: run id run1 committed to" in capsys.readouterr().out
    assert open(os.path.join(folder, "commitment.json")).read() == before           # the commitment is the one it was
    reads = [json.loads(x) for x in open(os.path.join(folder, "reads.jsonl"))]
    assert [(r["event"], r["part"], r["readout_order"]) for r in reads] == [("refused", None, now), ("refused", None, now), ("refused", BASE, now)]
    assert commit.order_conflict(folder, was) is None and commit.order_conflict(str(tmp_path / "none"), now) is None
    # the same run id with its own order goes on: nothing but the notes of the refused starts was written
    assert commit.main(["write", *args, *flag(was)]) == 0 and "holds for these instances" in capsys.readouterr().out
    block = ["--block", "1"] if was == "abba" else []
    assert commit.main(["begin", *args, *flag(was), "--part", BASE, *block]) == 0
    assert commit.summary(folder)["refused"] == 3 and commit.summary(folder)["reads"][BASE]["reads"] == 1


def test_a_commitment_written_before_the_variable_existed_is_one_of_ab(tmp_path, monkeypatch):
    monkeypatch.setenv("MRGYM_SECRET", SECRET)
    folder = str(tmp_path / "commitment")
    assert commit.write(folder, "run1", CELLS, SEEDS)[0]
    assert "readout_order" not in json.load(open(os.path.join(folder, "commitment.json")))
    assert commit.order_conflict(folder, "ab") is None and "committed to READOUT_ORDER=ab" in commit.order_conflict(folder, "abba")
    ok, message = commit.begin(folder, "run1", CELLS, SEEDS, BASE)                    # the callers that name no order are not changed
    assert ok and message.endswith("test_base: start 1")
    line = [json.loads(x) for x in open(os.path.join(folder, "reads.jsonl"))][-1]
    assert not set(order.FIELDS) & set(line) and "block_reads" not in commit.summary(folder)


# ---------------------------------------------------------------------------------------------- 6. what the readout says
def test_the_readout_of_abba_has_the_numbers_of_the_same_lines_and_states_the_order_and_the_time_of_each_block():
    base, trained = _abba()
    r = readout.readout(base, trained, [NULL], min_envs=1, train_arms=[(NOWRAP, 2)])
    strip = lambda rows: [dict(_without(x, *order.FIELDS), attempt="a") for x in rows]                # noqa: E731  the same lines of a readout with ab
    plain = readout.readout(strip(base), strip(trained), [NULL], min_envs=1, train_arms=[(NOWRAP, 2)])
    assert "order" not in plain and "\norder: " not in readout.text_table(plain)     # lines that name no order add nothing to the output
    assert json.dumps(_without(r, "parts", "order")) == json.dumps(_without(plain, "parts"))
    assert r["episodes"] == dict(base=20, trained=20) and not r["caveats"]
    o = r["order"]
    assert (o["mode"], o["halves"], o["in_order"], o["problems"]) == ("abba", dict(first="0-2", second="3-4"), True, [])
    assert [(b["block"], b["part"], b["episodes"], b["instances"], b["seeds"]) for b in o["blocks"]] == [
        (1, BASE, 12, 6, "0-2"), (2, TRAINED, 12, 6, "0-2"), (3, TRAINED, 8, 4, "3-4"), (4, BASE, 8, 4, "3-4")]
    # the span of a block: from the begin of its earliest episode (the time of a line minus its duration) to its last line
    assert [(b["began"], b["first_line"], b["last_line"], b["minutes"]) for b in o["blocks"][:2]] == [
        ("2026-12-01T10:09:56Z", "2026-12-01T10:10:00Z", "2026-12-01T10:10:11Z", 0.25), ("2026-12-01T10:19:56Z", "2026-12-01T10:20:00Z", "2026-12-01T10:20:11Z", 0.25)]
    text = readout.text_table(r)
    assert "order: abba (four blocks in time: base, then trained, on the seeds 0-2; trained, then base, on the seeds 3-4)" in text
    assert text.count("\n  block ") == 4 and "  each block began after the block before it had ended: True" in text and "starts:" not in text
    assert "block 3  trained  seeds 3-4" in text and "2026-12-01T10:29:56Z to 2026-12-01T10:30:07Z" in text
    assert r["parts"]["base"]["blocks"] == [dict(block=1, starts=1, finished=12, used=12), dict(block=4, starts=1, finished=8, used=8)]


def test_lines_that_do_not_fit_the_plan_are_a_caveat_of_the_readout():
    base, trained = _abba()
    late = [dict(x, utc="2026-12-01T10:19:59Z") if x["block"] == 1 and x["seed"] == 2 else x for x in base]       # block 1 still running in block 2
    r = readout.readout(late, trained, [NULL], min_envs=1, train_arms=[(NOWRAP, 2)])
    assert r["order"]["in_order"] is False and r["order"]["problems"] == ["the blocks overlap in time or ran in another order than their numbers"]
    assert r["caveats"] == ["the lines do not fit READOUT_ORDER=abba: the blocks overlap in time or ran in another order than their numbers"]
    assert "order problem: the blocks overlap in time" in readout.text_table(r) and "1 caveat(s)" in readout.one_line(r)
    wrong = [dict(x, block=4) if x["block"] == 1 and x["seed"] == 0 else x for x in base]                 # an instance played base-last in the wrong half
    problems = readout.readout(wrong, trained, [NULL], min_envs=1, train_arms=[(NOWRAP, 2)])["order"]["problems"]
    assert "2 instance(s) were not played by the two models in the two blocks of one half" in problems
    mixed = base[:12] + [_without(x, *order.FIELDS) for x in base[12:]]                                   # a part that lost the fields of one block
    problems = readout.readout(mixed, trained, [NULL], min_envs=1, train_arms=[(NOWRAP, 2)])["order"]["problems"]
    assert "8 line(s) name no block" in problems and "no line of block(s) 4" in problems
    swapped = readout.readout(trained, base, [NULL], min_envs=1, train_arms=[(NOWRAP, 2)])["order"]["problems"]
    assert "block 1 is played by test_base in abba; its lines are in test_trained" in swapped
    untimed = readout.readout([_without(x, "utc") for x in base], [_without(x, "utc") for x in trained], [NULL], min_envs=1, train_arms=[(NOWRAP, 2)])
    assert untimed["order"]["in_order"] is None and not untimed["order"]["problems"] and "no times in the lines" in readout.text_table(untimed)


def test_the_readout_carries_the_committed_order_and_the_time_of_every_block(tmp_path, monkeypatch):
    monkeypatch.setenv("MRGYM_SECRET", SECRET)
    folder = str(tmp_path / "commitment")
    base, trained = _abba()
    for b in order.plan("abba", SEEDS):
        assert commit.begin(folder, "run1", CELLS, SEEDS, b["part"], order="abba", block=b["block"])[0]
        commit.done(folder, b["part"], b["block"], "abba")
        if b["last"]:
            commit.done(folder, b["part"])
    for name, rows in (("base", base), ("trained", trained)):
        _write(str(tmp_path / f"{name}.jsonl"), rows)
    out = str(tmp_path / "readout.json")
    assert readout.main(["--base", str(tmp_path / "base.jsonl"), "--trained", str(tmp_path / "trained.jsonl"), "--train-arms", f"{NOWRAP}:2",
                         "--untrained", NULL, "--min-envs", "1", "--commitment", os.path.join(folder, "commitment.json"), "--out", out]) == 0
    r = json.load(open(out))
    assert r["order"]["mode"] == r["commitment"]["readout_order"] == "abba" and sorted(r["commitment"]["block_reads"]) == ["1", "2", "3", "4"]
    assert r["commitment"]["reads"] == {BASE: dict(reads=1, starts=2, continued=0, finished=1), TRAINED: dict(reads=1, starts=2, continued=0, finished=1)}
    text = readout.text_table(r)
    assert "  committed order: abba; blocks, first start to finished: 1 test_base " in text and SECRET not in open(out).read()


# ---------------------------------------------------------------------------------------------- 7. the node script
def test_the_node_script_documents_the_variable_and_plays_ab_as_it_did():
    text = open(os.path.join(NODE, "train.sh")).read()
    head = text[:text.index("set -uo pipefail")]
    for said in ("#   READOUT_ORDER ", "ab    the base model on every instance (part test_base), then the final checkpoint (part test_trained)",
                 "abba  four blocks, in this order: base on the first half of TEST_SEEDS, trained on the first half, trained",
                 "ceil(n / 2)", "an odd count puts the extra seed into the first half", "the same in every cell of TEST_ARMS",
                 "test_trained/EVAL_DONE after block 3", "test_base/EVAL_DONE after block 4", "refused with exit code 2",
                 "2 per", "readout with ab, 4 with abba", "readout only:", "SIM_DIE_IN_PART=block<N>"):
        assert said in head, said
    assert 'READOUT_ORDER=${READOUT_ORDER:-ab}\ncase "$READOUT_ORDER" in ab|abba) ;; *)' in text
    stage = text[text.index('stage "4 readout'):]
    assert ('  if [ "$READOUT_ORDER" = ab ]; then\n    evaluate test_base disable "$R/run/ckpt_base" ""\n'
            '    evaluate test_trained auto "$R/run/ckpt_eval" "$MRGYM_CKPT_DEST"\n  else') in stage     # the two calls of every earlier job
    assert 'test_base)    evaluate test_base disable "$R/run/ckpt_base" "" "$block" "$last" ;;' in stage
    assert 'test_trained) evaluate test_trained auto "$R/run/ckpt_eval" "$MRGYM_CKPT_DEST" "$block" "$last" ;;' in stage
    skip = stage[stage.index('if [ -f "$R/remote/$1/BLOCK_${block}_DONE" ]; then'):stage.index("todo=$(")]      # a finished block is not played again
    assert 'log "$what: already evaluated"' in skip and '[ "${6:-0}" = 1 ] || return 0' in skip and skip.rstrip().endswith("return 0\n      fi")
    assert "launch_trainer" not in skip and "mrgym_verl.commit begin" not in skip
    assert '${FORCE_SECOND_READ:+--whole} --rows' in stage and '*) crashed "readout $what: the rows of the block could not be written' in stage
    end = stage[stage.index('date -u +%FT%TZ > "$R/remote/$1/BLOCK_${block}_DONE"'):]
    assert 0 < end.index('[ "${6:-0}" = 1 ] || return 0') < end.index('date -u +%FT%TZ > "$R/remote/$1/EVAL_DONE"')   # the part is finished after its last block
    assert '[ "$(grep -c "Resuming from" "$W/out/$1.log")" -gt "$loaded" ] || fail "readout $1: the evaluation did not load the checkpoint"' in stage
    assert text.index("mrgym_verl.order --order") < text.index("mrgym_verl.commit write") < text.index('stage "3 training')
    assert '--order "$READOUT_ORDER" > "$W/out/commit.txt" 2>&1; CRC=$?' in text and 'if [ "$CRC" = 4 ]; then' in text
    refusal = text[text.index('if [ "$CRC" = 4 ]; then'):text.index('[ "$CRC" = 0 ] || fail "commitment:')]
    assert "refuse_start" in refusal and "fail " not in refusal                      # no failure marker: the run goes on with its own order
    lib = open(os.path.join(NODE, "lib.sh")).read()
    body = lib.split("refuse_start() {", 1)[1].split("\n}\n", 1)[0]
    assert "FAILED.txt" not in body and "exit 2" in body
    loop = open(os.path.join(ADAPTER, "mrgym_verl", "agent_loop.py")).read()        # the trainer's loop copies the block of a row into line and record
    assert "where.update(order.fields(info))" in loop and "**{k: where[k] for k in order.FIELDS if k in where}" in loop
    assert "training = dict(where, attempt=" in loop


def test_the_node_script_refuses_an_order_it_does_not_know(tmp_path):
    env = dict(PATH=os.environ["PATH"], MRGYM_STUB="1", RUN_ID="r1", OUT_URI=str(tmp_path / "out"), REPO_SRC=ROOT, WORK_ROOT=str(tmp_path / "work"),
               MODEL_HF="stand-in/none", TRAIN_ARMS=f"{NOWRAP}:2", READOUT_ORDER="baab")
    p = subprocess.run(["bash", os.path.join(NODE, "train.sh")], env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 2 and "[boot] FATAL: READOUT_ORDER is ab or abba, not 'baab'" in p.stdout and not os.path.exists(tmp_path / "out")


# ---------------------------------------------------------------------------------------------- 8. the job
T1, TRANSMIT = "Scanner/T1Vial-v0", "Scanner/TransmitAdjust-v0"
TEST_ARMS, TEST_SEEDS, VAL_N = f"{T1}:2 {TRANSMIT}:2", "0-3", 2
EPISODES = 2 * 4 * VAL_N                                                               # cells x seeds x episodes per instance, in each part
BLOCK = EPISODES // 2                                                                  # ... and in each block of abba


class Job:
    """One run id of ``train.sh`` with the stand-ins. Every start gets an empty work disk: what a start knows of the earlier
    ones is what the mirror holds. The policy is fixed to the reference procedure, so the outcome of an episode is a
    function of its instance and two jobs read out the same numbers."""

    def __init__(self, tmp, run, key, **settings):
        self.tmp, self.run, self.starts, self.out = str(tmp), run, 0, os.path.join(str(tmp), "out", "runs", run)
        self.env = dict(PATH=os.environ["PATH"], HOME=os.environ.get("HOME", "/tmp"), MRGYM_STUB="1", STUB_SKIP_VENV="1", STUB_PYTHON=sys.executable,
                        RUN_ID=run, OUT_URI=os.path.join(self.tmp, "out"), REPO_SRC=ROOT, HOLD_S="0", HEARTBEAT_S="0", SYNC_EVERY="1", WATCH_EVERY="5",
                        OMP_NUM_THREADS="1", MODEL_HF="stand-in/none", GPU_MIB="144000", TRAIN_ARMS=f"{T1}:2", BASE_RATE="0.45", TEST_ARMS=TEST_ARMS,
                        UNTRAINED=TRANSMIT, TEST_SEEDS=TEST_SEEDS, SECRET_URI=key, TOTAL_STEPS="1", SAVE_FREQ="1", TEST_FREQ="1", PROMPTS_PER_STEP="1",
                        GROUP_SIZE="2", DEV_SEEDS="0-0", VAL_N=str(VAL_N), VAL_BEFORE_TRAIN="0", NO_REWARD_STEPS="9", HARNESS_STEPS="9", MIXED_MIN="0",
                        SUBMIT_MIN="0", COLLAPSE_STEPS="99", FUTILITY_FROM_STEP="99", MASTERED="1.01", MIN_ENVS="1", SIM_THETA0="20", SIM_IDLE_SHARE="0",
                        **settings)

    def start(self, die_in=None, after=0, expect=0, **more):
        self.starts += 1
        kill = dict(SIM_DIE_IN_PART=die_in, SIM_DIE_AFTER_EPISODES=str(after), SIM_DIE_WAIT_S="3") if die_in else {}
        env = {k: v for k, v in dict(self.env, WORK_ROOT=os.path.join(self.tmp, f"node{self.starts}_{self.run}"), **kill, **more).items() if v is not None}
        p = subprocess.run(["bash", os.path.join(NODE, "train.sh")], env=env, capture_output=True, text=True, timeout=600)
        if die_in:
            assert p.returncode != 0 and "SIM_DIE_AT=trainer: killing the job" in p.stdout, p.stdout[-3000:] + p.stderr[-2000:]
        else:
            assert p.returncode == expect, p.stdout[-3000:] + p.stderr[-2000:]
        return p.stdout

    def path(self, *names):
        return os.path.join(self.out, *names)

    def lines(self, part, block=None):
        rows = [r for r in stoprules.load(self.path("remote", part, "episodes.jsonl")) if r["phase"] == "test"]
        return rows if block is None else [r for r in rows if r.get("block") == block]

    def keys(self, part, block=None):
        return resume.episode_keys(self.lines(part, block))

    def reads(self):
        with open(self.path("remote", "commitment", "reads.jsonl"), encoding="utf-8") as f:
            return [json.loads(x) for x in f]

    def readout(self):
        with open(self.path("readout.json"), encoding="utf-8") as f:
            return json.load(f)


@pytest.fixture(scope="module")
def key(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("key") / "secret.key")
    subprocess.run([sys.executable, "-m", "mrgym.cli", "epoch", "keygen", "--out", path], check=True, capture_output=True, timeout=120)
    return path


def _expected(seeds=range(4)):
    return sorted(key for _, key in resume.expected(instances.parse_arms(TEST_ARMS), seeds, VAL_N))


def _same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == pytest.approx(b, rel=1e-9, abs=1e-12) if isinstance(a, float) and isinstance(b, float) else a == b


def test_a_job_with_abba_killed_inside_two_blocks_plays_every_episode_once_in_the_order_of_the_plan(tmp_path, key):
    job = Job(tmp_path, "x1", key, READOUT_ORDER="abba")
    out = job.start(die_in="block2", after=3)                                          # block 1 ends; killed inside block 2
    assert "readout order abba: 4 blocks" in out and "1 test_base 0-1 0; 2 test_trained 0-1 0; 3 test_trained 2-3 1; 4 test_base 2-3 1" in out
    assert f"test_base block 1: 0 of {BLOCK} episode(s) finished in 0 start(s), {BLOCK} to play" in out and "test_base block 1 of 4 (abba): start 1" in out
    second = len(job.lines(TRAINED))                                                   # what the mirror held when the job was killed
    assert sorted(job.keys(BASE)) == _expected(range(2)) and 1 <= second <= 3 and {r["block"] for r in job.lines(TRAINED)} == {2}
    assert os.path.exists(job.path("remote", BASE, "BLOCK_1_DONE")) and not os.path.exists(job.path("remote", BASE, "EVAL_DONE"))

    # a start of the same run id without the variable (ab): refused, nothing played, no failure marker
    out = job.start(expect=2, READOUT_ORDER=None)
    assert "REFUSED run id x1 committed to READOUT_ORDER=abba on " in out and "this start asks for ab" in out and "nothing was played, no marker was written" in out
    assert "=== TRAIN 3" not in out and "=== TRAIN 4" not in out and len(job.lines(TRAINED)) == second and len(job.lines(BASE)) == BLOCK
    assert not os.path.exists(job.path("FAILED.txt")) and not os.path.exists(job.path("DONE.txt")) and job.reads()[-1]["event"] == "refused"

    out = job.start(die_in="block3", after=3)                                          # a fresh node: block 2 continues and ends; killed inside block 3
    assert f"test_base block 1: {BLOCK} of {BLOCK} episode(s) finished in 1 start(s), 0 to play; evaluated" in out and "test_base block 1: already evaluated" in out
    assert f"test_trained block 2: {second} of {BLOCK} episode(s) finished in 1 start(s), {BLOCK - second} to play" in out
    assert (f"test_trained block 2 of 4 (abba): start 2 (the earlier start was interrupted): the read continues, {second} of {BLOCK} episode(s) are finished, "
            f"{BLOCK - second} to play") in out
    third = len(job.lines(TRAINED, 3))
    assert sorted(job.keys(TRAINED, 2)) == _expected(range(2)) and len(job.lines(TRAINED, 2)) == BLOCK and 1 <= third <= 3
    assert os.path.exists(job.path("remote", TRAINED, "BLOCK_2_DONE")) and not os.path.exists(job.path("remote", TRAINED, "EVAL_DONE"))
    assert not job.lines(BASE, 4) and len(job.lines(BASE)) == BLOCK                    # the finished block was not played again, the last one not yet

    out = job.start()                                                                  # block 3 continues, block 4, the readout
    assert f"test_trained block 3: {third} of {BLOCK} episode(s) finished in 1 start(s), {BLOCK - third} to play" in out and "TRAIN DONE" in out
    for part in (BASE, TRAINED):                                                       # exactly instances x VAL_N episodes, each once
        assert sorted(job.keys(part)) == _expected() and len(job.lines(part)) == EPISODES, part
        assert all(r["readout_order"] == "abba" and r["block"] == order.block_of("abba", part, r["seed"], range(4)) for r in job.lines(part)), part
        assert os.path.exists(job.path("remote", part, "EVAL_DONE"))
    assert sorted(f for part in (BASE, TRAINED) for f in os.listdir(job.path("remote", part)) if f.startswith("BLOCK_")) == [f"BLOCK_{n}_DONE" for n in (1, 2, 3, 4)]
    record = json.load(open(next(os.path.join(root, "record.json") for root, _, files in os.walk(job.path("remote", TRAINED)) if "record.json" in files)))
    assert record["training"]["readout_order"] == "abba" and record["training"]["block"] in (2, 3)        # the record of an episode names its block
    for part, step in ((BASE, 0), (TRAINED, 1)):                                       # one file per model: the base model at step 0, the checkpoint at its step,
        assert {r["step"] for r in job.lines(part)} == {step} and all(r.get("utc") for r in job.lines(part)), part     # every line with its time
    reads = [r for r in job.reads() if r["event"] != "refused"]
    assert [(r["part"], r.get("block"), r["event"], r.get("read")) for r in reads] == [
        (BASE, 1, "start", "first"), (BASE, 1, "block_done", None), (TRAINED, 2, "start", "first"), (TRAINED, 2, "start", "continued"),
        (TRAINED, 2, "block_done", None), (TRAINED, 3, "start", "first"), (TRAINED, 3, "start", "continued"), (TRAINED, 3, "block_done", None),
        (TRAINED, None, "done", None), (BASE, 4, "start", "first"), (BASE, 4, "block_done", None), (BASE, None, "done", None)]
    assert [r.get("episodes_to_play") for r in reads if r["event"] == "start"] == [BLOCK, BLOCK, BLOCK - second, BLOCK, BLOCK - third, BLOCK]
    mine = job.readout()
    c = mine["commitment"]
    assert c["readout_order"] == "abba" and c["refused"] == 1 and not c["forced"]     # one read of each part, in two blocks
    assert c["reads"] == {BASE: dict(reads=1, starts=2, continued=0, finished=1), TRAINED: dict(reads=1, starts=4, continued=2, finished=1)}
    assert {n: b["starts"] for n, b in c["block_reads"].items()} == {"1": 1, "2": 2, "3": 2, "4": 1}
    o = mine["order"]
    assert (o["mode"], o["in_order"], o["problems"], o["halves"]) == ("abba", True, [], dict(first="0-1", second="2-3")) and not mine["caveats"]
    assert [(b["block"], b["part"], b["episodes"]) for b in o["blocks"]] == [(1, BASE, BLOCK), (2, TRAINED, BLOCK), (3, TRAINED, BLOCK), (4, BASE, BLOCK)]
    ends = [(b["began"], b["last_line"]) for b in o["blocks"]]
    assert all(a[1] <= b[1] for a, b in zip(ends, ends[1:])) and all(b["began"] and b["last_line"] for b in o["blocks"])
    text = open(job.path("readout.txt")).read()
    assert "order: abba (four blocks in time: base, then trained, on the seeds 0-1; trained, then base, on the seeds 2-3)" in text
    assert "each block began after the block before it had ended: True" in text and "committed order: abba; blocks, first start to finished: 1 test_base" in text
    assert "starts: the trained part was started 4 times in block 2 (2 start(s)), block 3 (2 start(s))" in text and "starts: the base part" not in text

    # ---- the same settings with ab: killed inside the base part, a start with abba is refused, and it reads out the same numbers
    plain = Job(tmp_path, "x0", key)
    plain.start(die_in="test_base", after=4)
    out = plain.start(expect=2, READOUT_ORDER="abba")
    assert "REFUSED run id x0 committed to READOUT_ORDER=ab on " in out and "this start asks for abba" in out and "=== TRAIN 4" not in out
    assert not os.path.exists(plain.path("FAILED.txt")) and "readout_order" not in json.load(open(plain.path("remote", "commitment", "commitment.json")))
    plain.start()
    theirs = plain.readout()
    assert "order" not in theirs and "\norder: " not in open(plain.path("readout.txt")).read()
    for part in (BASE, TRAINED):                                                       # the two episode logs hold the same episodes as with abba
        assert sorted(plain.keys(part)) == sorted(job.keys(part)) == _expected()
        assert not any(set(order.FIELDS) & set(r) for r in plain.lines(part))          # and the lines of ab have the fields they always had
        assert not [f for f in os.listdir(plain.path("remote", part)) if f.startswith("BLOCK_")]
        fields = lambda j: {k for r in j.lines(part) for k in r}                       # noqa: E731,B023
        assert fields(job) == fields(plain) | set(order.FIELDS)                        # abba adds its two fields to a line and takes none away
        assert {r["step"] for r in plain.lines(part)} == {r["step"] for r in job.lines(part)}
        beside = lambda j: sorted(f for f in os.listdir(j.path("remote", part)) if not f.startswith("BLOCK_"))        # noqa: E731,B023
        assert beside(job) == beside(plain) == ["EVAL_DONE", "episodes.jsonl", "test"]  # the same folder, plus the markers of the blocks
    assert {(r["part"], r["event"]) for r in plain.reads()} == {(BASE, "start"), (BASE, "done"), (TRAINED, "start"), (TRAINED, "done"), (None, "refused")}
    played = lambda j, part: sorted((k, r["passed"], r["outcome"]) for k, r in zip(j.keys(part), j.lines(part)))       # noqa: E731
    for part in (BASE, TRAINED):
        assert played(job, part) == played(plain, part)
    assert _same(_without(mine, "parts", "commitment", "order"), _without(theirs, "parts", "commitment"))

    # ---- a readout-only run: the checkpoint of the finished training under a new run id, read out with abba
    only = Job(tmp_path, "x2", key, READOUT_ORDER="abba")
    os.makedirs(only.path("remote"))
    shutil.copy(plain.path("remote", "TRAIN_DONE"), only.path("remote", "TRAIN_DONE"))
    shutil.copytree(plain.path("remote", "ckpt"), only.path("remote", "ckpt"))
    out = only.start()
    assert "=== TRAIN 3" not in out and "=== TRAIN 4 readout" in out and "TRAIN DONE" in out and os.path.exists(only.path("DONE.txt"))
    for part in (BASE, TRAINED):
        assert sorted(only.keys(part)) == _expected() and len(only.lines(part)) == EPISODES and played(only, part) == played(plain, part)
    assert {r["step"] for r in only.lines(TRAINED)} == {1} and {r["step"] for r in only.lines(BASE)} == {0}     # the checkpoint of step 1, and the base model
    alone = only.readout()
    assert alone["order"]["mode"] == "abba" and alone["order"]["in_order"] is True and not alone["order"]["problems"]
    assert alone["commitment"]["reads"] == {BASE: dict(reads=1, starts=2, continued=0, finished=1), TRAINED: dict(reads=1, starts=2, continued=0, finished=1)}
    assert _same(_without(alone, "parts", "commitment", "order"), _without(theirs, "parts", "commitment"))

    # ---- the three runs read with one key file, and say so: the commitment, the readout and the records of the secret split name it
    name = commit.key_id({"MRGYM_SECRET_FILE": key})
    configs = lambda j, *sub: [json.load(open(os.path.join(root, "run_config.json")))["invocations"][0]                  # noqa: E731
                               for root, _, files in os.walk(j.path("remote", *sub)) if "run_config.json" in files]
    for j in (job, plain, only):
        assert json.load(open(j.path("remote", "commitment", "commitment.json")))["key_id"] == name == j.readout()["commitment"]["key_id"], j.run
        for part in (BASE, TRAINED):
            assert configs(j, part) and all(c["key_id"] == name for c in configs(j, part)), (j.run, part)
    assert configs(job, "records") and not any("key_id" in c for c in configs(job, "records"))     # the public splits of the training use no secret
