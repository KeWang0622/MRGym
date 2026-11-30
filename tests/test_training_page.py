"""docs/training.md prints the system message, the model settings and the derived values of the scripts from the code."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = os.path.join(ROOT, "docs", "training.md")
ADAPTER = os.path.join(ROOT, "integrations", "verl")
if not (os.path.exists(PAGE) and os.path.isdir(ADAPTER)):
    pytest.skip("the tests are not running from a checkout of the repository", allow_module_level=True)
sys.path.insert(0, ADAPTER)

from mrgym_verl import budget, prompt, stoprules  # noqa: E402

import mrgym  # noqa: E402
from mrgym.agents import runner  # noqa: E402


@pytest.fixture(scope="module")
def page():
    with open(PAGE, encoding="utf-8") as f:
        return f.read()


def test_the_block_of_the_page_is_the_generated_one(page):
    """Before: the system message that produced the stored numbers was in ``runner.py`` only."""
    assert prompt.replace(page) == page, "docs/training.md is stale: PYTHONPATH=integrations/verl python -m mrgym_verl.prompt --write docs/training.md"
    block = page.split(prompt.START)[1].split(prompt.END)[0]
    env = mrgym.make("Scanner/NoWrap-v1", level=1, seed=0)
    obs, _ = env.reset()
    system = runner.first_messages(env, obs.text)[0]["content"]
    assert system.rstrip() in block and "{scanner_tools}" not in block and "`submit`" in system      # the message as an episode gets it
    assert runner.SESSION_NOTE.split("{")[0] in block                                                  # and it is the code's text
    assert runner.model_settings(None, True, 1.0, 2048)["session_note_sha256"] in block
    for said in ("thinking off (`CHAT_KWARGS=enable_thinking=False`", "replies up to 2,048 tokens", "temperature 1.0, top-p 1.0", "--default-chat-template-kwargs '{\"enable_thinking\":false}'",
                 "mrgym calibrate Scanner/NoWrap-v1 --levels 1 --model policy", "--n 8 --episodes 8 --first-seed 9000 --max-tokens 2048 --max-turns 0"):
        assert said in block, said


def test_the_settings_of_the_block_are_the_recipes_and_the_scripts(page):
    r = prompt.recipe()
    assert r["CHAT_KWARGS"] == "enable_thinking=False" and r["MAX_TOKENS_PER_TURN"] == "2048" == r["CAL_MAX_TOKENS"] and r["REASONING"] == "off"
    overrides = open(os.path.join(ADAPTER, "overrides.sh")).read()
    assert "rollout.temperature=1.0" in overrides and "rollout.top_p=1.0" in overrides and "val_kwargs.temperature=1.0" in overrides
    assert prompt._served_with("off") == '{"enable_thinking":false}'


def test_the_derived_values_of_the_block_are_computed(page):
    block = page.split(prompt.START)[1].split(prompt.END)[0]
    for card, response in (("H100", 24576), ("H200", 49152), ("B200", 49152)):
        b = budget.tokens_per_gpu(8192, response, budget.CARD_MIB[card])
        assert f"| {card} | {budget.CARD_MIB[card]:,} MiB" in block and f"| {response:,} | {b['tokens']:,} | {b['fits']:,} |" in block
    assert "| B200 |" in block and block.split("| B200 |")[1].split("\n")[0].rstrip().endswith("**computed, not measured**: no run has trained on this card |")
    assert f"**Futility** is tested from step {stoprules.FUTILITY_FROM_STEP}," in block
    assert "At step 30 that bound was +0.084 for `v17`, which learned (+0.127 on its training cells), and +0.045 for `v19`" in block
    assert "which the rule stopped there (+0.089 on its training cells)" in block


def test_the_page_names_the_smoke_the_rehearsal_and_the_work_disk(page):
    """Before: ``train_smoke.sh`` was in no document a newcomer reads, and a rehearsal with the real model name failed
    without a word about why."""
    text = page.split(prompt.START)[0] + page.split(prompt.END)[1]       # the hand-written part
    assert "make_main.sh train_smoke smoke.env smoke_job.sh" in text and "SMOKE PASS" in text and "gpu_mem_peak.txt" in text
    assert os.path.exists(os.path.join(ADAPTER, "node", "train_smoke.sh"))
    assert "env MRGYM_STUB=1 STUB_SKIP_VENV=1 STUB_PYTHON=$(which python) bash job.sh" in text and "`mix:<p>:<q>`" in text and "The model `policy` does not exist" in text
    stub = open(os.path.join(ROOT, "src", "mrgym", "agents", "stub_server.py")).read()
    assert 'raise BadRequest(f"The model `{model}` does not exist")' in stub                               # the text the page quotes
    assert "MRGYM_STUB=1 is for the local simulation, not for a job" in open(os.path.join(ADAPTER, "node", "make_main.sh")).read()
    assert "WORK_ROOT=<a folder on a local disk of the node>" in text and "--train-arms \"Scanner/NoWrap-v1:1,2\"" in text
    for gone in ("pick_root", "TOTAL_STEPS / 2"):                         # what the scripts no longer do is not described
        assert gone not in page


def test_the_command_checks_and_rewrites_the_page(tmp_path, capsys):
    copy = tmp_path / "training.md"
    copy.write_text(open(PAGE, encoding="utf-8").read().replace("thinking off (`CHAT_KWARGS", "thinking on (`CHAT_KWARGS"), encoding="utf-8")
    assert prompt.main(["--check", str(copy)]) == 1 and "STALE" in capsys.readouterr().out
    assert prompt.main(["--write", str(copy)]) == 0 and prompt.main(["--check", str(copy)]) == 0
    assert copy.read_text(encoding="utf-8") == open(PAGE, encoding="utf-8").read()
    assert prompt.main([]) == 0 and "You operate a virtual MR scanner" in capsys.readouterr().out
