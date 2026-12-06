"""The system message, the model settings and the derived values of the node scripts, as the block of docs/training.md that prints them.

    PYTHONPATH=integrations/verl python -m mrgym_verl.prompt                           the block
    PYTHONPATH=integrations/verl python -m mrgym_verl.prompt --write docs/training.md  rewrite it between its two markers
    PYTHONPATH=integrations/verl python -m mrgym_verl.prompt --check docs/training.md  exit 1 when the page differs

Nothing in the block is typed: the message is ``mrgym.agents.runner.SESSION_NOTE`` as ``runner.first_messages`` fills it
for a real episode, the settings are read from the recipe file, the server options from ``node/serve.sh`` and the
defaults of the calibration from ``node/calibrate.sh`` and ``mrgym calibrate``; the token budgets are computed by
``mrgym_verl.budget``, the futility numbers by ``mrgym_verl.stoprules`` on the stored episode logs.
tests/test_training_page.py compares the page with this function.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

import mrgym
from mrgym import calibrate
from mrgym.agents import runner

from . import budget, stoprules

START, END = "<!-- session-note: PYTHONPATH=integrations/verl python -m mrgym_verl.prompt -->", "<!-- /session-note -->"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECIPE = os.path.join(HERE, "qwen3.8-27b-nowrap.env")
EXAMPLE = ("Scanner/NoWrap-v1", 1)
RESULTS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "docs", "experiments", "27b", "results")


def recipe(path: str = RECIPE) -> dict:
    """``NAME=value`` lines of a recipe file (comments and quotes removed)."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$", line)
            if m:
                value = m.group(2).split(" #")[0].strip()
                out[m.group(1)] = value[1:-1] if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'" else value
    return out


def _served_with(effort: str = "off") -> str:
    """The chat-template switch ``node/serve.sh`` starts the servers with for a reasoning setting."""
    with open(os.path.join(HERE, "node", "serve.sh"), encoding="utf-8") as f:
        text = f.read()
    m = re.search(r"if \[ \"\$EFFORT\" = off \]; then TEMPLATE_KW='([^']+)'", text)
    if effort != "off" or not m:
        raise ValueError("node/serve.sh no longer sets the template switch for `off` the way this block reads it")
    # The parsers are options with a default (a model profile may name others); the block states the defaults.
    for flag in ("--enable-auto-tool-choice", '--tool-call-parser "$TOOL_PARSER"', "TOOL_PARSER=${SERVE_TOOL_PARSER:-qwen3_coder}",
                 '--reasoning-parser "$REASONING_PARSER"', "REASONING_PARSER=${SERVE_REASONING_PARSER-qwen3}", '--default-chat-template-kwargs "$TEMPLATE_KW"'):
        if flag not in text:
            raise ValueError(f"node/serve.sh no longer passes {flag}")
    return m.group(1)


def block() -> str:
    env_id, level = EXAMPLE
    env = mrgym.make(env_id, level=level, seed=0)
    obs, _ = env.reset()
    system, user = runner.first_messages(env, obs.text)
    assert user["content"] == obs.text                                   # the user message is the task text and nothing else
    env.close()
    r = recipe()
    kwargs = dict(kv.split("=", 1) for kv in r["CHAT_KWARGS"].split())
    if kwargs != {"enable_thinking": "False"} or r["REASONING"] != "off":
        raise ValueError("the recipe no longer switches thinking off: this block says it does")
    reply, cal_reply = int(r["MAX_TOKENS_PER_TURN"]), int(r["CAL_MAX_TOKENS"])
    first_seed, n, k = calibrate.FIRST_SEED, int(r["CAL_N"]), int(r["CAL_K"])
    cell_id, _, cell_levels = r["CAL_PLAN"].split()[0].partition(":")
    template = _served_with("off")
    settings = runner.model_settings(None, True, 1.0, reply)
    cut = runner.CUT_NOTE.format(limit=f" ({reply} tokens)")
    lines = [
        "The numbers of this page were measured with this system message (`mrgym.agents.runner.SESSION_NOTE`, filled in per",
        f"environment, here for `{env_id}`; the records name it by `session_note_sha256` = `{settings['session_note_sha256']}`):",
        "",
        "```text",
        system["content"].rstrip(),
        "```",
        "",
        "The user message is the task text of `env.reset()` and nothing else; the tools are `env.tools(\"openai\")`. After a reply",
        f"that was cut at the reply limit, the next user message starts with: \"{cut}\"",
        "",
        f"**Model settings** ([the recipe file](../integrations/verl/qwen3.8-27b-nowrap.env)): thinking off (`CHAT_KWARGS={r['CHAT_KWARGS']}` in",
        f"training, servers started with `{template}` for the calibration) · replies up to {reply:,} tokens",
        f"(`MAX_TOKENS_PER_TURN={reply}`, `CAL_MAX_TOKENS={cal_reply}`; the task text states the limit) · temperature 1.0, top-p 1.0 ·",
        f"at most {runner.MAX_CALLS_PER_TURN} tool calls per reply · no turn cap (the environment's tool-call limit ends an episode, and so do {runner.IDLE_TURNS} replies in a",
        f"row without a tool call) · tool-call format `{r['TOOL_FORMAT']}`.",
        "",
        f"**To reproduce a calibration row** (one cell: {n} instances x {k} episodes, public `train` split, seeds {first_seed}-{first_seed + n - 1}):",
        "",
        "```",
        "# serve the model with thinking off (what `integrations/verl/node/serve.sh off <model folder> policy` starts)",
        f"vllm serve {r['MODEL_HF']} --served-model-name {r['MODEL_NAME']} --enable-auto-tool-choice --tool-call-parser qwen3_coder \\",
        f"    --reasoning-parser qwen3 --default-chat-template-kwargs '{template}'",
        "# --reasoning is a label stored with the row: the server decides whether the model thinks",
        f"mrgym calibrate {cell_id} --levels {cell_levels.split(',')[0]} --model {r['MODEL_NAME']} --base-url http://HOST:8000/v1 \\",
        f"    --n {n} --episodes {k} --first-seed {first_seed} --max-tokens {cal_reply} --max-turns 0 --reasoning {r['REASONING']} --out runs/cal",
        "```",
        "",
        f"The row is the pass count of the {n * k} episodes with its interval over instances; sampling is at temperature 1.0, so a repeat",
        f"gives another count. This package serves `{mrgym.ENGINE_ID}`; a stored row names the engine it was measured on.",
    ]
    return "\n".join(lines + [""] + derived(r))


def derived(r: dict) -> list:
    """The values the node scripts derive: the token budget per card, and where the futility rule is tested."""
    prompt = int(r["MAX_PROMPT_LEN"])
    rows = [("H100", 24576, "measured: run `v07`"), ("H200", int(r["MAX_RESPONSE_LEN"]), "measured: run `v17`, this recipe"),
            ("B200", int(r["MAX_RESPONSE_LEN"]), "**computed, not measured**: no run has trained on this card")]
    lines = ["**The token budget of the update** (`TOKENS_PER_GPU`: one longest episode per GPU and micro-batch, derived by",
             "`mrgym_verl/budget.py`; a literal in a settings file is used only where it is not larger):", "",
             "| Card | `memory.total` | Response length | `TOKENS_PER_GPU` | Estimated to hold | Status |", "|---|---:|---:|---:|---:|---|"]
    for card, response, status in rows:
        b = budget.tokens_per_gpu(prompt, response, budget.CARD_MIB[card])
        if not b["ok"] or ("COMPUTED" in b["notes"][-1]) != (card == "B200"):
            raise ValueError(f"the budget of {card} is no longer what this table says")
        printed = "printed by the nodes of the runs" if card != "B200" else "180 GB nominal; a node of this type was not available"
        lines.append(f"| {card} | {budget.CARD_MIB[card]:,} MiB ({printed}) | {response:,} | {b['tokens']:,} | {b['fits']:,} | {status} |")
    lines += ["", f"The estimate uses {budget.MIB_PER_TOKEN} MiB per token, the largest value under which the run on 80 GB cards fits: a bound from one",
              "success, not a measurement of the need."]
    logs = {run: os.path.join(RESULTS, f"episodes_{run}.jsonl.gz") for run in ("v17", "v19")}
    if all(os.path.exists(path) for path in logs.values()):
        rep = {run: stoprules.futility_replay(stoprules.load(path), dict(total_steps=60)) for run, path in logs.items()}
        at = {run: {x["step"]: x for x in rep[run]["looks"]} for run in rep}
        if rep["v17"]["old"] is not None or rep["v19"]["old"] != 30 or rep["v17"]["new"] is not None or rep["v19"]["new"] is not None:
            raise ValueError("the futility replay of v17 and v19 is no longer what this paragraph says")
        upper = lambda run, cells: f"{at[run][30][cells]['upper']:+.3f}"   # noqa: E731
        curve = lambda steps: ", ".join(f"{100 * at['v17'][step]['trained']['diff']:+.1f}" for step in steps)   # noqa: E731
        lines += ["",
                  f"**Futility** is tested from step {stoprules.FUTILITY_FROM_STEP}, on the development instances of the training cells; it was tested from half the",
                  f"planned steps on every development cell. The rule stops a run whose upper bound of checkpoint minus base is below {stoprules.DEFAULTS['mde']}.",
                  f"At step 30 that bound was {upper('v17', 'pooled')} for `v17`, which learned ({upper('v17', 'trained')} on its training cells), and {upper('v19', 'pooled')} for `v19`, a",
                  f"run of another family, which the rule stopped there ({upper('v19', 'trained')} on its training cells). The development curve of `v17` on",
                  f"its training cells: {curve((10, 20, 30))} points at steps 10, 20, 30 and {curve((40, 50, 60))} at steps 40, 50, 60."]
    return lines


def replace(page: str) -> str:
    if START not in page or END not in page:
        raise ValueError(f"the page has no block between {START} and {END}")
    head, rest = page.split(START, 1)
    return head + START + "\n" + block() + "\n" + END + rest.split(END, 1)[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", default=None, metavar="PAGE")
    ap.add_argument("--check", default=None, metavar="PAGE")
    a = ap.parse_args(argv)
    path = a.write or a.check
    if not path:
        print(block())
        return 0
    with open(path, encoding="utf-8") as f:
        page = f.read()
    new = replace(page)
    if a.check:
        print(f"{path}: the block is {'current' if new == page else 'STALE (python -m mrgym_verl.prompt --write ' + path + ')'}")
        return 0 if new == page else 1
    with open(path, "w", encoding="utf-8") as f:
        f.write(new)
    print(f"{path}: written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
