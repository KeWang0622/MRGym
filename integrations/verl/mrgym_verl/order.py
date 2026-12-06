"""The order in time of the two models in the final readout (``READOUT_ORDER`` of ``node/train.sh``).

    python -m mrgym_verl.order --order abba --seeds "$TEST_SEEDS"        # the blocks, one line each

The readout compares the base model and the final checkpoint on the same held-out instances, paired. Each model is one
part of the readout with one episode log (``test_base``, ``test_trained``). What this module fixes is when the episodes
of the two parts are played:

    ab     two blocks: 1 the base model on every instance, 2 the final checkpoint on every instance. Every episode of
           the base model is over before the first episode of the checkpoint begins.
    abba   four blocks: 1 base on the first half of the seeds, 2 trained on the first half, 3 trained on the second
           half, 4 base on the second half. Of every instance of the first half the base model is played first, of every
           instance of the second half the checkpoint: whatever changes with the time of the job (the node, its load)
           reaches the two models in both orders.

The halves. The seeds of the list in ascending order, each once: the first ``ceil(n / 2)`` of them are the first half
and the other ``floor(n / 2)`` the second, so an odd count puts the extra seed into the first half. The split is by
seed alone and therefore the same in every cell: each (environment, level) of the list has its instances of the first
``ceil(n / 2)`` seeds in blocks 1 and 2 and those of the other seeds in blocks 3 and 4. ``abba`` needs two seeds.

A line of an episode log that was played in a block of ``abba`` names it (``readout_order``, ``block``); the lines of
``ab`` carry neither field, as they never did. ``section`` reads from the lines of the two parts which order they were
played in and when each block ran; the readout carries it.

The line of a block printed by the command: ``<block> <part> <seeds> <1 when the block is the last of its part, else 0>``.
"""
from __future__ import annotations

import argparse
import calendar
import time

DEFAULT = "ab"
ORDERS = ("ab", "abba")
BASE, TRAINED = "test_base", "test_trained"
FIELDS = ("readout_order", "block")                                        # what a line of a block carries beside the others


def halves(seeds) -> tuple[list[int], list[int]]:
    """``(first half, second half)`` of the seeds: ascending, each once, the first ``ceil(n / 2)`` and the rest."""
    seeds = sorted({int(s) for s in seeds})
    cut = (len(seeds) + 1) // 2
    return seeds[:cut], seeds[cut:]


def plan(order: str, seeds) -> list[dict]:
    """The blocks of a readout in the order they are played: ``block`` (from 1), ``part`` (``test_base`` |
    ``test_trained``), ``half`` (1 | 2; None when the block holds every seed), ``seeds``, ``last`` (the part has no later
    block). Raises ``ValueError`` for an order that is none of ``ORDERS`` and for ``abba`` on fewer than two seeds."""
    seeds = sorted({int(s) for s in seeds})
    if order not in ORDERS:
        raise ValueError(f"READOUT_ORDER is one of {', '.join(ORDERS)}; got {order!r}")
    if not seeds:
        raise ValueError("no seeds given")
    if order == "ab":
        return [dict(block=1, part=BASE, half=None, seeds=seeds, last=True), dict(block=2, part=TRAINED, half=None, seeds=seeds, last=True)]
    first, second = halves(seeds)
    if not second:
        raise ValueError("abba needs two seeds or more: with one seed there is no second half to play in the other order")
    return [dict(block=1, part=BASE, half=1, seeds=first, last=False), dict(block=2, part=TRAINED, half=1, seeds=first, last=False),
            dict(block=3, part=TRAINED, half=2, seeds=second, last=True), dict(block=4, part=BASE, half=2, seeds=second, last=True)]


def block(order: str, number: int, seeds) -> dict:
    """The block ``number`` of the plan; ``ValueError`` when the plan has none."""
    for b in plan(order, seeds):
        if b["block"] == int(number):
            return b
    raise ValueError(f"{order} has no block {number}")


def block_of(order: str, part: str, seed: int, seeds) -> int:
    """The block in which ``part`` plays the instances of ``seed``."""
    for b in plan(order, seeds):
        if b["part"] == part and int(seed) in b["seeds"]:
            return b["block"]
    raise ValueError(f"seed {seed} is in no block of {part}")


def tag(rows: list[dict], order: str, number: int) -> list[dict]:
    """Dataset rows that name the block they are played in (``extra_info.readout_order``, ``extra_info.block``): the
    agent loop copies both into the line and the record of the episode."""
    return [dict(r, extra_info=dict(r["extra_info"], readout_order=order, block=int(number))) for r in rows]


def fields(info: dict) -> dict:
    """``{readout_order, block}`` of a dataset row's ``extra_info`` that names a block; ``{}`` for any other row (a row
    file read as a table gives a column that some rows do not have as None or as not-a-number)."""
    number = info.get("block")
    if number is None or number != number:
        return {}
    return dict(readout_order=str(info.get("readout_order")), block=int(number))


# ------------------------------------------------------------------ what the lines of a readout say
def _seconds(utc) -> float | None:
    try:
        return float(calendar.timegm(time.strptime(str(utc), "%Y-%m-%dT%H:%M:%SZ")))
    except ValueError:
        return None


def _utc(seconds: float | None) -> str | None:
    return None if seconds is None else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


def _seeds_text(seeds) -> str:
    from mrgym.agents.runner import seeds_text
    return seeds_text(seeds)


def section(base: list[dict], trained: list[dict]) -> dict | None:
    """The order the lines of the two parts were played in, or None when no line names one (``ab``, and every log
    written before the variable existed).

    ``mode``      the order the lines name (``mixed`` when they name more than one)
    ``halves``    the seeds of the blocks 1 and 2, and of the blocks 3 and 4
    ``blocks``    per block, in the order of the plan: its part, the episodes and instances of it among the lines, and its
                  span on the clock of the node: ``began`` (the earliest begin of an episode: the time of its line minus
                  its duration), ``first_line`` and ``last_line`` (the first and the last episode that ended), ``minutes``
    ``in_order``  no episode of a block began before the last episode of the block before it had ended (None without times)
    ``problems``  what does not fit the plan: lines without a block, a block played by the wrong part, an instance whose
                  two models were not played in the two blocks of one half, blocks that overlap in time
    """
    lines = [(BASE, r) for r in base] + [(TRAINED, r) for r in trained]
    modes = sorted({str(r["readout_order"]) for _, r in lines if r.get("readout_order")})
    if not modes:
        return None
    mode, problems = (modes[0] if len(modes) == 1 else "mixed"), []
    if len(modes) > 1:
        problems.append(f"the lines name more than one order ({', '.join(modes)})")
    bare = sum(r.get("block") is None or not r.get("readout_order") for _, r in lines)
    if bare:
        problems.append(f"{bare} line(s) name no block")
    parts_of = {b["block"]: b["part"] for b in plan(mode, range(2))} if mode in ORDERS else {}
    seen: dict = {}
    where: dict = {}                                                       # instance -> part -> the blocks it was played in
    for part, r in lines:
        if r.get("block") is None:
            continue
        b = seen.setdefault(int(r["block"]), dict(parts=set(), episodes=0, instances=set(), seeds=set(), began=None, first=None, last=None))
        b["parts"].add(part)
        b["episodes"] += 1
        inst = (r.get("env_id"), r.get("level"), r.get("seed"))
        b["instances"].add(inst)
        b["seeds"].add(r.get("seed"))
        where.setdefault(inst, {}).setdefault(part, set()).add(int(r["block"]))
        end = _seconds(r.get("utc"))
        if end is not None:
            begin = end - float(r.get("wall_s") or 0.0)
            b["began"] = begin if b["began"] is None else min(b["began"], begin)
            b["first"] = end if b["first"] is None else min(b["first"], end)
            b["last"] = end if b["last"] is None else max(b["last"], end)
    blocks = []
    for number in sorted(seen):
        b = seen[number]
        part = parts_of.get(number)
        if part is None:
            problems.append(f"block {number} is no block of {mode}")
        elif b["parts"] != {part}:
            problems.append(f"block {number} is played by {part} in {mode}; its lines are in {', '.join(sorted(b['parts']))}")
        timed = b["began"] is not None
        blocks.append(dict(block=number, part=part or ", ".join(sorted(b["parts"])), episodes=b["episodes"], instances=len(b["instances"]),
                           seeds=_seeds_text(s for s in b["seeds"] if s is not None), began=_utc(b["began"]), first_line=_utc(b["first"]),
                           last_line=_utc(b["last"]), minutes=round((b["last"] - b["began"]) / 60.0, 2) if timed else None))
    missing = sorted(set(parts_of) - set(seen))
    if missing:
        problems.append(f"no line of block(s) {', '.join(map(str, missing))}")
    pairs = {(1, 2), (4, 3)}                                               # (block of the base model, block of the checkpoint) of one half
    odd = sum(1 for parts in where.values() if len(parts) == 2 and not (len(parts[BASE]) == len(parts[TRAINED]) == 1
                                                                     and (min(parts[BASE]), min(parts[TRAINED])) in pairs))
    if odd and mode == "abba":
        problems.append(f"{odd} instance(s) were not played by the two models in the two blocks of one half")
    in_order = None
    if blocks and all(b["began"] for b in blocks):
        spans = [(seen[b["block"]]["began"], seen[b["block"]]["last"]) for b in blocks]
        in_order = all(later[0] >= earlier[1] - 1.0 for earlier, later in zip(spans, spans[1:]))     # the times of the lines are whole seconds
        if not in_order:
            problems.append("the blocks overlap in time or ran in another order than their numbers")
    half = lambda numbers: _seeds_text(s for n in numbers if n in seen for s in seen[n]["seeds"] if s is not None)      # noqa: E731
    return dict(mode=mode, halves=dict(first=half((1, 2)), second=half((3, 4))) if mode == "abba" else None, blocks=blocks,
                in_order=in_order, problems=problems)


def text(s: dict | None) -> list[str]:
    """The lines of the readout's table for ``section``; none for a readout whose lines name no order."""
    if not s:
        return []
    name = {BASE: "base", TRAINED: "trained"}
    head = f"order: {s['mode']}"
    if s["mode"] == "abba" and s.get("halves"):
        head += (f" (four blocks in time: base, then trained, on the seeds {s['halves']['first'] or '-'}; trained, then base, on the seeds "
                 f"{s['halves']['second'] or '-'})")
    out = [head]
    for b in s["blocks"]:
        when = "no times in the lines" if b["began"] is None else f"{b['began']} to {b['last_line']} ({b['minutes']:g} min; first episode ended {b['first_line']})"
        out.append(f"  block {b['block']}  {name.get(b['part'], b['part']):<8} seeds {b['seeds']:<9} {b['episodes']:>5} episode(s), {b['instances']:>4} instance(s)  {when}")
    if s["in_order"] is not None:
        out.append(f"  each block began after the block before it had ended: {s['in_order']}")
    return out + [f"  order problem: {p}" for p in s["problems"]]


def main(argv=None) -> int:
    from mrgym.agents.runner import parse_seeds, seeds_text
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--order", default=DEFAULT, help=" | ".join(ORDERS))
    ap.add_argument("--seeds", required=True, help="the seeds of the list (TEST_SEEDS)")
    a = ap.parse_args(argv)
    try:
        blocks = plan(a.order, parse_seeds(a.seeds))
    except ValueError as e:
        print(e)
        return 2
    for b in blocks:
        print(b["block"], b["part"], seeds_text(b["seeds"]), int(b["last"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
