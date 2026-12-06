"""A readout part that continues after an interruption: which episodes are finished, and which are left to play.

    python -m mrgym_verl.resume --name test_base --episodes RUN/remote/test_base/episodes.jsonl \
        --arms "$TEST_ARMS" --seeds "$TEST_SEEDS" --val-n 2 [--per-cell] [--rows RUN/run/data/test_rest.parquet]

One part of the readout (``test_base``, ``test_trained``) plays every instance of the committed list ``VAL_N`` times: one
episode per (environment, level, seed, episode index). The agent loop appends a line to the part's ``episodes.jsonl``
when an episode ends, with the index as ``session``, and the file leaves the node with the mirror. A job that is
interrupted inside a part therefore leaves the episodes that had ended; the next start plays the others only.

``status``   counts, for a list and an episode log: episodes expected, finished, left; per cell; per start (attempt).
``--rows``   writes the dataset rows of the episodes that are left: one row per episode, each naming its index
             (``extra_info.episode``). The trainer plays such a file with one rollout per row (``VAL_N=1``) and the agent
             loop logs the row's index as the episode's ``session``. Prints ``all`` (nothing is finished: play the
             whole list as before), ``rest`` (the file was written) or ``none`` (nothing is left; no file). A log whose
             last line was cut by the kill gets its line end first: the next start appends to it.
``select``   the episodes of a part's log that a readout uses, one per episode of the list:

    one start in the log        its lines, as they are
    several starts, and one of  the lines of the newest such start. A part that was played again from its first episode
    them alone holds every      (an earlier version of the node script did so after every interruption, and a forced
    episode any start finished  second read does) is read as it was read then: its complete start, nothing of the others
    otherwise                   per episode the line that was written first, whichever start wrote it: the union of
                                the starts of one read that was continued

An episode that was running when the job was interrupted has no line and is played again from its first turn: of every
(instance, index) exactly one finished episode is used, and no instance is played more than ``VAL_N`` times to the end.

What a union is, and is not. The episodes that an interrupted start leaves are the ones that ended first. They are
episodes of the same instances under the same model and harness, but they were not drawn at random among the
episodes of the part: ``parts`` in the readout says how many lines of each start are used, so that a reader can see it.

Blocks (``READOUT_ORDER=abba``, ``mrgym_verl.order``). A part is then played in two blocks, each on one half of the
seeds, and every block is a start of its own. ``--order abba --block N`` asks about the block: the counts are those of
its episodes, and ``--rows`` always writes a file, because the trainer's ``test`` file holds the whole list: the
instances of the block when none of its episodes is finished or with ``--whole`` (``VAL_N`` episodes each; prints
``block``), else the episodes that are left (prints ``rest``); ``none`` when nothing is left. The rows name the block,
and so do the lines of the episodes played from them. ``select`` applies its rule inside each block, so a part played
once in two blocks is read as it is, and a block continued after an interruption is the union of its own starts.
"""
from __future__ import annotations

import argparse
import json
import os

from . import instances, order, stoprules

PHASE, SPLIT = "test", "test-iid"
ONE, COMPLETE, UNION = "one start", "newest complete start", "union of the starts"


def episode_keys(rows: list[dict]) -> list[tuple]:
    """Per line ``(env_id, level, split, seed, index)``. ``index`` is the line's ``session``; a log without it counts the
    lines of the instance inside each start (attempt) instead, in the order they were written."""
    seen: dict = {}
    out = []
    for r in rows:
        inst = (r.get("env_id"), r.get("level"), r.get("split"), r.get("seed"))
        index = r.get("session")
        if index is None:
            index = seen[(r.get("attempt"), inst)] = seen.get((r.get("attempt"), inst), -1) + 1
        out.append((*inst, index))
    return out


def select(rows: list[dict], phase: str = PHASE) -> tuple[list[dict], dict]:
    """``(the lines a readout uses, what was done)`` for the lines of ``phase``; the rule is in the module text. Lines of
    several trainer steps in one log are handled per step, as ``stoprules._newest_attempt`` does, and lines that name a
    block (``mrgym_verl.order``) per block of the step: ``what was done`` then also has ``blocks``, per block the starts
    that played it and its lines."""
    rows = [r for r in rows if r.get("phase") == phase]
    keys = episode_keys(rows)
    by_step: dict = {}
    for i, r in enumerate(rows):
        by_step.setdefault((r.get("step"), r.get("block")), []).append(i)
    keep, rules = set(), set()
    for idx in by_step.values():
        last: dict = {}                                                  # start -> its last line; in the order the starts appear
        for i in idx:
            last[rows[i].get("attempt")] = i
        if len(last) == 1:
            keep.update(idx)
            rules.add(ONE)
            continue
        everything = {keys[i] for i in idx}
        complete = [a for a in last if {keys[i] for i in idx if rows[i].get("attempt") == a} == everything]
        if complete:
            newest = max(complete, key=lambda a: last[a])
            keep.update(i for i in idx if rows[i].get("attempt") == newest)
            rules.add(COMPLETE)
        else:
            first: dict = {}
            for i in idx:
                first.setdefault(keys[i], i)
            keep.update(first.values())
            rules.add(UNION)
    starts: dict = {}
    for i, r in enumerate(rows):
        s = starts.setdefault(r.get("attempt"), dict(attempt=r.get("attempt"), finished=0, used=0))
        s["finished"] += 1
        s["used"] += i in keep
    rule = next(iter(rules)) if len(rules) == 1 else (" / ".join(sorted(rules)) or ONE)
    info = dict(rule=rule, starts=len(starts), episodes_used=len(keep), episodes_not_used=len(rows) - len(keep), by_start=list(starts.values()))
    if any(r.get("block") is not None for r in rows):                    # a part played in blocks: every block is a start of its own
        blocks: dict = {}
        for i, r in enumerate(rows):
            b = blocks.setdefault(r.get("block"), dict(block=r.get("block"), attempts=[], finished=0, used=0))
            if r.get("attempt") not in b["attempts"]:
                b["attempts"].append(r.get("attempt"))
            b["finished"] += 1
            b["used"] += i in keep
        info["blocks"] = [dict(block=b["block"], starts=len(b["attempts"]), finished=b["finished"], used=b["used"])
                          for b in sorted(blocks.values(), key=lambda b: (b["block"] is None, b["block"] or 0))]
    return [r for i, r in enumerate(rows) if i in keep], info


def describe(name: str, info: dict) -> str | None:
    """One sentence for a part whose log holds more than one start; None for a part that was played once, and for a part
    played in blocks (``info["blocks"]``) of which each was played once."""
    blocks = info.get("blocks")
    if info["starts"] < 2 or (blocks and all(b["starts"] < 2 for b in blocks)):
        return None
    per = ", ".join(f"{s['used']} of {s['finished']}" for s in info["by_start"])
    more = "" if not blocks else (" in " + ", ".join(f"block {b['block']} ({b['starts']} start(s))" for b in blocks))
    return (f"the {name} part was started {info['starts']} times{more}: {info['episodes_used']} episode(s) are used ({info['rule']}; per start, in "
            f"order: {per}), {info['episodes_not_used']} finished episode(s) are not used"
            + ("; the episodes kept from an interrupted start are those that ended first"
               if info["rule"] == UNION or (blocks and UNION in info["rule"]) else ""))


def expected(arms, seeds, val_n: int, phase: str = PHASE) -> list[tuple[dict, tuple]]:
    """``[(dataset row, episode key)]`` of the list: every instance of ``instances.static_rows`` with the indices 0 .. val_n - 1."""
    out = []
    for row in instances.static_rows(arms, sorted({int(s) for s in seeds}), SPLIT, phase):
        x = row["extra_info"]
        out += [(row, (x["env_id"], x["level"], x["split"], x["seed"], k)) for k in range(int(val_n))]
    return out


def status(arms, seeds, val_n: int, rows: list[dict], phase: str = PHASE, block_seeds=None) -> dict:
    """What the log holds of the list: ``expected``, ``finished`` (episodes of the list with a line), ``to_play``,
    ``starts`` (attempts in the log), ``lines``, ``outside_list`` (lines of no episode of the list), ``steps`` (trainer
    steps of the lines), ``cells`` (per cell: expected, finished) and ``missing`` (the pairs of ``expected`` without a line).
    ``block_seeds``: the seeds of one block of the list (``mrgym_verl.order``). Everything is then counted for the
    instances of these seeds only, on their lines only (the rows of ``missing`` are still rows of the list);
    ``outside_list`` stays the lines of no episode of the whole list."""
    rows = [r for r in rows if r.get("phase") == phase]
    keys = episode_keys(rows)
    want = expected(arms, seeds, val_n, phase)
    outside = len(set(keys) - {key for _, key in want})
    if block_seeds is not None:
        inside = {int(s) for s in block_seeds}
        want = [(row, key) for row, key in want if key[3] in inside]
        mine = [i for i, key in enumerate(keys) if key[3] in inside]
        rows, keys = [rows[i] for i in mine], [keys[i] for i in mine]
    have = set(keys)
    cells: dict = {}
    for _, key in want:
        c = cells.setdefault(f"{key[0]}/L{key[1]}", dict(expected=0, finished=0))
        c["expected"] += 1
        c["finished"] += key in have
    missing = [(row, key) for row, key in want if key not in have]
    return dict(expected=len(want), finished=len(want) - len(missing), to_play=len(missing), starts=len({r.get("attempt") for r in rows}),
                lines=len(rows), outside_list=outside, steps=sorted({r.get("step") for r in rows}, key=str), cells=cells, missing=missing)


def rest_rows(missing: list[tuple[dict, tuple]]) -> list[dict]:
    """One dataset row per episode that is left, in the order of the list; ``extra_info.episode`` is its index."""
    out = []
    for row, key in missing:
        out.append(dict(row, extra_info=dict(row["extra_info"], index=len(out), episode=int(key[-1]))))
    return out


def end_cut_line(path: str) -> bool:
    """A log whose last line was cut by a kill gets its line end, so that the first line of the next start is a line of
    its own and not the tail of the cut one (which no reader could parse). True when the file was changed."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            if f.tell() == 0:
                return False
            f.seek(-1, os.SEEK_END)
            if f.read(1) == b"\n":
                return False
    except OSError:
        return False
    with open(path, "ab") as f:
        f.write(b"\n")
    return True


def line(name: str, s: dict) -> str:
    """``test_base: 1611 of 3000 episode(s) finished in 1 start(s), 1389 to play``."""
    more = "".join([f"; {s['outside_list']} line(s) are of no episode of the list" if s["outside_list"] else "",
                    f"; the lines carry more than one trainer step ({', '.join(map(str, s['steps']))})" if len(s["steps"]) > 1 else ""])
    return f"{name}: {s['finished']} of {s['expected']} episode(s) finished in {s['starts']} start(s), {s['to_play']} to play{more}"


def block_rows(arms, seeds, order_name: str, number: int, missing: list[tuple[dict, tuple]] | None = None) -> list[dict]:
    """The dataset rows of one block (``mrgym_verl.order``), each naming the block: the rows of the list for the instances
    of its seeds, to be played ``VAL_N`` times each, or with ``missing`` (of ``status`` for the block) one row per episode
    that is left."""
    if missing is None:
        inside = set(order.block(order_name, number, seeds)["seeds"])
        data = [r for r in instances.static_rows(arms, sorted({int(s) for s in seeds}), SPLIT, PHASE) if r["extra_info"]["seed"] in inside]
        data = [dict(r, extra_info=dict(r["extra_info"], index=i)) for i, r in enumerate(data)]
    else:
        data = rest_rows(missing)
    return order.tag(data, order_name, number)


def main(argv=None) -> int:
    from mrgym.agents.runner import parse_seeds
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--episodes", required=True, help="episodes.jsonl of the part (a file that does not exist yet: nothing is finished)")
    ap.add_argument("--arms", required=True, help='the cells of the list, "ID:levels ID:levels" (TEST_ARMS)')
    ap.add_argument("--seeds", required=True, help="the seeds of the list (TEST_SEEDS)")
    ap.add_argument("--val-n", type=int, required=True, help="episodes per instance (VAL_N)")
    ap.add_argument("--name", default="part")
    ap.add_argument("--per-cell", action="store_true", help="one more line per cell")
    ap.add_argument("--rows", default=None, help="write the rows of the episodes that are left here (.parquet or .jsonl); prints all | rest | none, "
                                                 "and for a block: block | rest | none")
    ap.add_argument("--order", default=order.DEFAULT, help="READOUT_ORDER of the run (with --block)")
    ap.add_argument("--block", type=int, default=None, help="the block of the part that is asked about (READOUT_ORDER=abba): its episodes only")
    ap.add_argument("--whole", action="store_true", help="with --block and --rows: the rows of the whole block, whatever is finished (a forced read)")
    a = ap.parse_args(argv)
    cells, seeds, name, block = instances.parse_arms(a.arms), parse_seeds(a.seeds), a.name, None
    if a.block is not None:
        block = order.block(a.order, a.block, seeds)
        if a.name in (order.BASE, order.TRAINED) and a.name != block["part"]:
            raise SystemExit(f"block {a.block} of {a.order} is played by {block['part']}, not by {a.name}")
        name = f"{a.name} block {a.block}"
    s = status(cells, seeds, a.val_n, stoprules.load(a.episodes), block_seeds=None if block is None else block["seeds"])
    print(line(name, s))
    if a.per_cell:
        for cell, c in s["cells"].items():
            print(f"  {cell:<34} {c['finished']:>6} of {c['expected']} finished, {c['expected'] - c['finished']} to play")
    if a.rows:
        end_cut_line(a.episodes)                                             # the start that follows appends to this log
        whole = block is not None and (a.whole or s["finished"] == 0)
        if s["finished"] == 0 and block is None:
            print("all")
        elif s["to_play"] == 0 and not whole:
            print("none")
        else:
            os.makedirs(os.path.dirname(os.path.abspath(a.rows)), exist_ok=True)
            if block is None:
                data = rest_rows(s["missing"])
            else:
                data = block_rows(cells, seeds, a.order, a.block, None if whole else s["missing"])
            instances.write_rows(data, a.rows)
            with open(a.rows + ".json", "w", encoding="utf-8") as f:           # what the file is, beside it
                json.dump({k: s[k] for k in ("expected", "finished", "to_play", "starts", "cells")}
                          | ({} if block is None else dict(readout_order=a.order, block=a.block, rows="block" if whole else "rest")), f, indent=1)
            print("block" if whole else "rest")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
