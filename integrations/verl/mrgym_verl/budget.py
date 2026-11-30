"""The actor's token budget per GPU and micro-batch (``TOKENS_PER_GPU``), from the node's memory and the episode length.

    python -m mrgym_verl.budget --prompt 8192 --response 49152 --gpus gpus.txt [--asked 59392]
        prints the number on standard output and the reasoning on standard error; exit 2 when the episode does not fit

The rule of the runs so far: one longest episode per GPU and micro-batch,

    TOKENS_PER_GPU = MAX_PROMPT_LEN + MAX_RESPONSE_LEN + 2048

It is derived, not typed: a recipe that lowers ``MAX_RESPONSE_LEN`` and keeps an old literal would hand the actor
micro-batches of more than one longest episode, on cards where one was all that was shown to fit. A value given in
the settings (``--asked``) is therefore used only when it is not larger than this one.

Whether that episode fits the card is an estimate (stand-alone numbers of ``Qwen3.8-27B`` with a rank-32 adapter, 8-way
sharded, gradient checkpointing; docs/experiments/prereg-27b.md section 5):

    tokens that fit = (memory the card reports - ACTOR_SHARD_MIB - RESERVE_MIB) / MIB_PER_TOKEN

``MIB_PER_TOKEN`` = 1.9 is the largest value under which the one run on 80 GB cards (``v07``: 34,816 tokens per GPU, 60
steps) fits; the arithmetic on the model's dimensions gives 1.36 to 2.35. It is an upper bound taken from one success,
not a measurement of the need. For another model, measure with ``train_smoke.sh`` and set ``MIB_PER_TOKEN``.

    card            memory.total (MiB)        response length    TOKENS_PER_GPU   estimated to hold   status
    H100  80 GB     81,559 (printed)          24,576             34,816           35,919              measured: run v07
    H200 141 GB     143,771 (printed)         49,152             59,392           68,662              measured: runs v09 to v19
    B200 180 GB     171,661 (180 GB nominal)  49,152             59,392           83,341              COMPUTED, NOT MEASURED

The first two memory values are what the nodes of those runs printed (``gpus.txt`` of the jobs). What a B200 node prints
was not available when this was written: the line uses the nominal 180 GB, and the job uses whatever the node prints.
The B200 line is this formula and nothing else: no run of this repository has trained on that card. Run
``train_smoke.sh`` there first; its report holds the peak memory per GPU.
"""
from __future__ import annotations

import argparse
import re
import sys

EXTRA_TOKENS = 2048              # room beside the longest episode in one micro-batch (the rule of the runs so far)
ACTOR_SHARD_MIB = 7.0 * 1024     # one of 8 shards of the 27B's weights (55.6 GB / 8)
RESERVE_MIB = 6.0 * 1024         # allocator, CUDA context, the adapter's optimizer
MIB_PER_TOKEN = 1.9              # see the module text
CARD_MIB = {"H100": 81559, "H200": 143771, "B200": int(180e9 / 2 ** 20)}   # memory.total: printed by the old nodes; B200: 180 GB nominal
MEASURED = {"H100": "run v07 (8,192 + 24,576 tokens)", "H200": "runs v09 to v19 (8,192 + 49,152 tokens)"}   # no entry: computed only


def one_episode(prompt_len: int, response_len: int) -> int:
    return int(prompt_len) + int(response_len) + EXTRA_TOKENS


def fits(gpu_mib: float, mib_per_token: float = MIB_PER_TOKEN) -> int:
    """Tokens of one micro-batch that the card is estimated to hold in the update."""
    return max(0, int((float(gpu_mib) - ACTOR_SHARD_MIB - RESERVE_MIB) / mib_per_token))


def gpu_memory(text: str) -> list[int]:
    """``memory.total`` of every GPU from ``nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader``
    (the file ``gpus.txt`` of a job), in MiB."""
    return [int(m.group(1)) for m in (re.search(r"(\d+)\s*MiB", line) for line in text.splitlines()) if m]


def tokens_per_gpu(prompt_len: int, response_len: int, gpu_mib: float | None = None, asked: int | None = None,
                   mib_per_token: float = MIB_PER_TOKEN) -> dict:
    """``{tokens, fits, ok, notes}``. ``gpu_mib``: the smallest ``memory.total`` of the node (None: not known, as in the
    simulation; the memory is then not checked). ``asked``: a ``TOKENS_PER_GPU`` of the settings, or None."""
    episode, notes = one_episode(prompt_len, response_len), []
    tokens = episode
    if asked is not None and int(asked) != episode:
        if int(asked) > episode:
            notes.append(f"TOKENS_PER_GPU={int(asked)} of the settings is more than one longest episode ({prompt_len} + {response_len} + {EXTRA_TOKENS} = "
                         f"{episode}): {episode} is used (a literal left over from a longer MAX_RESPONSE_LEN would oversize every micro-batch)")
        else:
            tokens = int(asked)
            notes.append(f"TOKENS_PER_GPU={tokens} of the settings is less than one longest episode ({episode}): used as given; "
                         f"an episode longer than it still forms a micro-batch of its own")
    cap = None if gpu_mib is None else fits(gpu_mib, mib_per_token)
    ok = cap is None or episode <= cap
    if cap is None:
        notes.append("the memory of the GPUs is not known here: the budget is not checked against it")
    else:
        card = next((name for name, mib in CARD_MIB.items() if abs(mib - gpu_mib) <= 0.08 * mib), None)
        status = (f"shown to fit by {MEASURED[card]}" if card in MEASURED and episode <= one_episode(8192, 24576 if card == "H100" else 49152)
                  else "COMPUTED, NOT MEASURED on this card and length: run train_smoke.sh first")
        notes.append(f"a card that reports {int(gpu_mib)} MiB{f' ({card})' if card else ''} is estimated to hold {cap} tokens per micro-batch "
                     f"({mib_per_token} MiB per token); one longest episode is {episode}: {status}")
        if not ok:
            most = cap - EXTRA_TOKENS - int(prompt_len)
            notes.append(f"one longest episode does not fit: lower MAX_RESPONSE_LEN to at most {most // 4096 * 4096} "
                         f"(or show with train_smoke.sh that it fits and set BUDGET_UNMEASURED_OK=1)")
    return dict(tokens=tokens, one_episode=episode, fits=cap, ok=ok, notes=notes)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prompt", type=int, required=True)
    ap.add_argument("--response", type=int, required=True)
    ap.add_argument("--gpus", default=None, help="file with the output of nvidia-smi --query-gpu=index,name,memory.total,... --format=csv,noheader")
    ap.add_argument("--gpu-mib", type=float, default=None, help="memory.total of the smallest card in MiB (instead of --gpus)")
    ap.add_argument("--asked", type=int, default=None, help="TOKENS_PER_GPU of the settings, when one is given")
    ap.add_argument("--mib-per-token", type=float, default=MIB_PER_TOKEN)
    a = ap.parse_args(argv)
    mib = a.gpu_mib
    if mib is None and a.gpus:
        try:
            with open(a.gpus, encoding="utf-8") as f:
                found = gpu_memory(f.read())
        except OSError:
            found = []
        mib = min(found) if found else None
    r = tokens_per_gpu(a.prompt, a.response, mib, a.asked, a.mib_per_token)
    for note in r["notes"]:
        print("[budget] " + note, file=sys.stderr)
    print(r["tokens"])
    return 0 if r["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
