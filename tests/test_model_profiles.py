"""Model profiles of the node scripts (``integrations/verl/node/models.json``), the serve smoke, and the sampler that
is sent with every request. No GPU, no model, no vLLM: servers are the stand-in of the simulation, and the command
line of a real server is the one ``serve.sh`` prints without starting it.

What is shown
  * the profile file keeps its rules: every value names a reference with a URL and the date it was read, or is listed
    as unverified
  * without a profile ``serve.sh`` builds the command line of the stored runs, argument for argument, and the reference
    profile builds the same one at every thinking level
  * every profile gives the command line that is written here for it; a profile or a thinking level that does not
    exist stops the job before anything is started
  * ``serve.sh`` refuses more ports than GPU groups in one line, before anything is stopped or started; with LoRA on
    it adds the adapter options to the same command line and starts no variant with speculative decoding, whoever
    named the chain
  * request parameters (the sampler) reach the endpoint, are written into every episode record, leave the harness id
    as it is, and cannot be mixed in one run folder; without them nothing changes in a record
  * the serve smoke passes on the stand-in, names the server's error text when the servers do not start or an episode
    is refused, leaves no failure marker, and passes when the same run id is started again
"""
import json
import os
import shlex
import subprocess
import sys

import pytest

import mrgym
from mrgym import calibrate
from mrgym.agents import runner

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERL = os.path.join(ROOT, "integrations", "verl")
NODE = os.path.join(VERL, "node")
sys.path.insert(0, VERL)

from mrgym_verl import mixstub, profiles, servesmoke  # noqa: E402

NOWRAP = "Scanner/NoWrap-v1"
PY = shlex.quote(sys.executable)
PROFILES = ("qwen3.8-27b", "qwen4-35b-a3b", "gemma-4-31b-it", "gemma-4-12b-it", "muse-glimmer-30b", "gpt-oss-120b", "qwen3.5-9b", "qwen3.5-122b-a10b")
# The command line of the stored runs for one server (serve.sh before there were profiles), without the three leading
# variables: what follows `vllm`.
STORED = ("serve {model} --served-model-name {name} --host 127.0.0.1 --port {port} --tensor-parallel-size 4 --max-model-len 262144 --max-num-seqs 32 "
          "--gpu-memory-utilization 0.90 --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 "
          "--mm-encoder-tp-mode data --default-chat-template-kwargs {kw}")
STORED_VARIANTS = {"full": ["--language-model-only", "--speculative-config", '{"method":"mtp","num_speculative_tokens":3}'],
                   "nomtp": ["--language-model-only"], "plain": []}
FIXED = ["--max-num-seqs", "32", "--gpu-memory-utilization", "0.90", "--enable-prefix-caching", "--enable-auto-tool-choice"]
# Per profile, at its default thinking level and default weights: (first variant, GPUs of the first server, servers, server
# environment, what follows `vllm serve <folder> --served-model-name <name> --host 127.0.0.1 --port 8000`).
EXPECTED = {
    "qwen3.8-27b": ("full", "0,1,2,3", 2, "vvenv", ["--tensor-parallel-size", "4", "--max-model-len", "262144", *FIXED,
                    "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3", "--mm-encoder-tp-mode", "data",
                    "--default-chat-template-kwargs", '{"reasoning_effort":"medium"}', *STORED_VARIANTS["full"]]),
    "qwen4-35b-a3b": ("full", "0", 2, "vvenv_nightly", ["--tensor-parallel-size", "1", "--max-model-len", "262144", *FIXED,
                      "--tool-call-parser", "qwen4", "--reasoning-parser", "qwen4", "--trust-remote-code", "--disable-flashinfer-autotune",
                      "--kv-cache-dtype", "nvfp4", "--attention-config.indexer_kv_dtype", "fp8",
                      "--default-chat-template-kwargs", '{"reasoning_effort":"high"}', "--language-model-only", "--speculative-config",
                      '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}']),
    "gemma-4-31b-it": ("plain", "0", 8, "vvenv", ["--tensor-parallel-size", "1", "--max-model-len", "262144", *FIXED,
                       "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4", "--limit-mm-per-prompt", '{"image":0,"audio":0}',
                       "--default-chat-template-kwargs", '{"enable_thinking":false}']),
    "gemma-4-12b-it": ("plain", "0", 8, "vvenv", ["--tensor-parallel-size", "1", "--max-model-len", "131072", *FIXED,
                       "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4", "--limit-mm-per-prompt", '{"image":0,"audio":0}',
                       "--default-chat-template-kwargs", '{"enable_thinking":false}']),
    "muse-glimmer-30b": ("plain", "0", 8, "vvenv", ["--tensor-parallel-size", "1", "--max-model-len", "131072", *FIXED,
                         "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer", "--generation-config", "auto",
                         "--default-chat-template-kwargs", '{"reasoning_strength":"high"}']),
    "gpt-oss-120b": ("plain", "0", 8, "vvenv", ["--tensor-parallel-size", "1", "--max-model-len", "131072", *FIXED,
                     "--tool-call-parser", "openai", "--reasoning-parser", "openai_gptoss"]),
    "qwen3.5-9b": ("textonly", "0", 8, "vvenv", ["--tensor-parallel-size", "1", "--max-model-len", "262144", *FIXED,
                   "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
                   "--default-chat-template-kwargs", '{"enable_thinking":true}', "--language-model-only"]),
    "qwen3.5-122b-a10b": ("textonly", "0,1,2,3", 2, "vvenv", ["--tensor-parallel-size", "4", "--max-model-len", "262144", *FIXED,
                          "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
                          "--default-chat-template-kwargs", '{"enable_thinking":true}', "--language-model-only"]),
}
# What is sent with every request at the profile's "off" level (or its lowest one) and at its default level.
SENT = {
    "qwen3.8-27b": (("off", 1.0, {"top_p": 0.95, "top_k": 20}), ("medium", 1.0, {"top_p": 0.95, "top_k": 20})),
    "qwen4-35b-a3b": (("off", 0.7, {"top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}), ("high", 1.0, {"top_p": 0.95, "top_k": 20})),
    "gemma-4-31b-it": (("off", 1.0, {"top_p": 0.95, "top_k": 64}), ("on", 1.0, {"top_p": 0.95, "top_k": 64})),
    "gemma-4-12b-it": (("off", 1.0, {"top_p": 0.95, "top_k": 64}), ("on", 1.0, {"top_p": 0.95, "top_k": 64})),
    "muse-glimmer-30b": (("low", 1.0, {"top_p": 0.95, "top_k": 64}), ("high", 1.0, {"top_p": 0.95, "top_k": 64})),
    "gpt-oss-120b": (("low", 1.0, {"reasoning_effort": "low"}), ("medium", 1.0, {"reasoning_effort": "medium"})),
    "qwen3.5-9b": (("off", 0.7, {"top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}), ("on", 1.0, {"top_p": 0.95, "top_k": 20, "presence_penalty": 1.5})),
    "qwen3.5-122b-a10b": (("off", 0.7, {"top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}), ("on", 1.0, {"top_p": 0.95, "top_k": 20, "presence_penalty": 1.5})),
}


def _bash(script: str, env: dict | None = None, timeout: int = 60):
    base = dict(PATH=os.environ["PATH"], HOME=os.environ.get("HOME", "/tmp"))
    return subprocess.run(["bash", "-c", script], env=dict(base, **(env or {})), capture_output=True, text=True, timeout=timeout)


def _printed(work, effort: str = "off", profile: str | None = None, level: str | None = None, name: str = "policy", model: str = "/models/M") -> list:
    """The lines ``serve.sh`` prints with SERVE_PRINT=1, each as ``(variant, GPUs, executable, arguments)``."""
    if profile:
        script = (f'eval "$({PY} {VERL}/mrgym_verl/profiles.py shell {profile} --reasoning "{level or ""}")" && QWEN_W={work} QWEN_TP=$VLLM_TP '
                  f'QWEN_MAXLEN=$VLLM_MAXLEN QWEN_PORTS="$SERVE_PORTS" QWEN_GPUS="$SERVE_GPUS" SERVE_VENV=WORK/$SERVE_VENV_NAME SERVE_PRINT=1 '
                  f'bash {NODE}/serve.sh "$REASONING" {model} {name}')
    else:
        script = f"QWEN_W={work} SERVE_PRINT=1 bash {NODE}/serve.sh {effort} {model} {name}"
    r = _bash(script)
    assert r.returncode == 0, r.stderr
    out = []
    for line in r.stdout.splitlines():
        words = shlex.split(line)
        assert words[0].startswith("variant=") and words[1].startswith("CUDA_VISIBLE_DEVICES=") and words[2:4] == ["VLLM_USE_RUST_FRONTEND=0", "VLLM_ALLOW_RUNTIME_LORA_UPDATING="]
        out.append((words[0][8:], words[1].split("=")[1], words[4], words[5:]))
    return out


def _stored(effort: str, variant: str, port: int, name: str = "policy", model: str = "/models/M") -> list:
    kw = '{"enable_thinking":false}' if effort == "off" else json.dumps({"reasoning_effort": effort}, separators=(",", ":"))
    return STORED.format(model=model, name=name, port=port, kw=shlex.quote(kw)).split(" ")[:-1] + [kw] + STORED_VARIANTS[variant]


# ------------------------------------------------------------------ the profile file
def test_the_profile_file_keeps_its_rules_and_names_its_sources():
    data = profiles.load()
    assert profiles.check(data) == []
    assert set(data["profiles"]) == set(PROFILES)
    for name, p in data["profiles"].items():
        for field, cited in p["sources"].items():
            for key in cited:
                ref = data["references"][key]
                assert ref["url"].startswith(("https://", "docs/")) and len(ref["read"]) == 10, (name, field, key)
        stated = json.dumps({k: v for k, v in p.items() if k not in ("unverified", "note", "sources")})
        assert ("unverified" not in stated) or p["unverified"], name          # an unverified value is listed in words
    broken = json.loads(json.dumps(data))
    del broken["profiles"]["qwen4-35b-a3b"]["sources"]["tool_call_parser"]
    broken["profiles"]["gpt-oss-120b"]["thinking"]["smoke"] = ["off"]
    broken["profiles"]["qwen3.5-9b"]["weights"]["bf16"]["gpus"] = ["0", "0", "2", "3", "4", "5", "6", "7"]
    found = "\n".join(profiles.check(broken))
    assert "qwen4-35b-a3b: tool_call_parser names no known reference" in found and "gpt-oss-120b: thinking.default and thinking.smoke" in found
    assert "qwen3.5-9b: weights.bf16: a GPU is given to two servers" in found


def test_the_table_lists_every_profile_and_what_is_unverified(capsys):
    assert profiles.main(["table"]) == 0
    table = capsys.readouterr().out
    for name in PROFILES:
        assert f"| `{name}` |" in table
    assert "(no release)" in table and "vllm==0.33.0 (from 0.17.0)" in table
    assert profiles.main(["check"]) == 0 and "8 profile(s) keep the rules" in capsys.readouterr().out


# ------------------------------------------------------------------ the server command line
@pytest.mark.parametrize("effort", ["off", "medium", "xhigh", "low"])
def test_without_a_profile_the_command_line_is_the_one_of_the_stored_runs(effort, tmp_path):
    lines = _printed(tmp_path, effort)
    assert [(v, g) for v, g, _, _ in lines] == [(v, g) for v in ("full", "nomtp", "plain") for g in ("0,1,2,3", "4,5,6,7")]
    for i, (variant, _gpus, exe, args) in enumerate(lines):
        assert exe == f"{tmp_path}/vvenv/bin/vllm" and args == _stored(effort, variant, 8000 + i % 2)
    assert not (tmp_path / "out" / "serve.status").exists()              # printing starts nothing and writes no status


@pytest.mark.parametrize("level", ["off", "low", "medium", "xhigh"])
def test_the_reference_profile_gives_the_command_line_of_the_stored_runs(level, tmp_path):
    with_profile = _printed(tmp_path, profile="qwen3.8-27b", level=level)
    without = _printed(tmp_path, level)
    assert [(v, g, a) for v, g, _, a in with_profile] == [(v, g, a) for v, g, _, a in without]
    assert with_profile[0][2] == "WORK/vvenv/bin/vllm"                    # the same environment folder as without a profile


def test_a_started_server_gets_the_printed_command_line(tmp_path):
    """serve.sh is run for real against an executable that only records how it was called (and tools that stop or look
    for processes are replaced by ones that do nothing): the recorded calls are the printed lines."""
    fake = tmp_path / "bin"
    fake.mkdir()
    for tool, code in (("pgrep", "exit 1"), ("sleep", "exit 0"), ("curl", "exit 7")):
        (fake / tool).write_text(f"#!/bin/bash\n{code}\n")
        (fake / tool).chmod(0o755)
    vllm = tmp_path / "w" / "vvenv" / "bin" / "vllm"
    vllm.parent.mkdir(parents=True)
    vllm.write_text('#!/bin/bash\n{ printf "%s|%s|%s" "$CUDA_VISIBLE_DEVICES" "$VLLM_USE_RUST_FRONTEND" "${VLLM_ALLOW_RUNTIME_LORA_UPDATING-unset}"; '
                    'printf " %q" "$@"; echo; } >> "$CALLS"\nexit 1\n')
    vllm.chmod(0o755)
    env = dict(PATH=f"{fake}:{os.environ['PATH']}", CALLS=str(tmp_path / "calls"), QWEN_W=str(tmp_path / "w"))
    r = subprocess.run(["bash", os.path.join(NODE, "serve.sh"), "off", "/models/M", "policy"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1                                              # the "server" exits at once: every variant is tried, then failed
    calls = sorted(shlex.split(x) for x in (tmp_path / "calls").read_text().splitlines())
    printed = sorted([f"{g}|0|"] + a for _, g, _, a in _printed(tmp_path / "w", "off"))
    assert calls == printed and len(calls) == 6
    status = (tmp_path / "w" / "out" / "serve.status").read_text()
    assert [x.split()[1] for x in status.splitlines() if x.startswith("launch ")] == ["variant=full", "variant=nomtp", "variant=plain"]
    assert status.rstrip().splitlines()[-1].startswith("failed ")


def test_more_ports_than_gpu_groups_is_refused_before_anything_is_stopped_or_started(tmp_path):
    """Every server needs a GPU group of its own. serve.sh is run with tools that record that they were called: a port
    list longer than the list of groups ends in one line and exit code 2, and none of the tools was called."""
    fake = tmp_path / "bin"
    fake.mkdir()
    for tool in ("pgrep", "sleep", "curl", "nohup"):
        (fake / tool).write_text(f'#!/bin/bash\necho {tool} >> "$CALLS"\nexit 1\n')
        (fake / tool).chmod(0o755)
    work = tmp_path / "w"
    env = dict(PATH=f"{fake}:{os.environ['PATH']}", CALLS=str(tmp_path / "calls"), QWEN_W=str(work))
    script = ["bash", os.path.join(NODE, "serve.sh"), "off", "/models/M", "policy"]
    why = "every server needs a GPU group of its own; give QWEN_GPUS one group per port, or fewer ports"
    three = f"3 port(s) (8000 8001 8002) for 2 GPU group(s) (0,1,2,3 4,5,6,7): {why}"
    r = subprocess.run(script, env=dict(env, QWEN_PORTS="8000 8001 8002", SERVE_PRINT="1"), capture_output=True, text=True, timeout=60)
    assert (r.returncode, r.stdout, r.stderr.splitlines()) == (2, "", [f"serve.sh: {three}"])
    assert not (work / "out" / "serve.status").exists()                   # printing writes no status
    r = subprocess.run(script, env=dict(env, QWEN_PORTS="8000 8001 8002"), capture_output=True, text=True, timeout=60)
    assert (r.returncode, r.stdout, r.stderr.splitlines()) == (2, "", [f"serve.sh: {three}"])
    status = (work / "out" / "serve.status").read_text().splitlines()
    assert len(status) == 1 and status[0].startswith("failed ") and status[0].endswith(three)
    r = subprocess.run(script, env=dict(env, QWEN_GPUS="0,1,2,3,4,5,6,7"), capture_output=True, text=True, timeout=60)      # the two default ports
    assert r.returncode == 2 and r.stderr.splitlines() == [f"serve.sh: 2 port(s) (8000 8001) for 1 GPU group(s) (0,1,2,3,4,5,6,7): {why}"]
    assert not (tmp_path / "calls").exists() and not list((work / "run").iterdir())
    # as many groups as ports, or more: the servers of the ports, each on its group
    for ports, gpus, want in (("8000", "", [("8000", "0,1,2,3")]), ("8000 8001 8002", "0,1 2,3 4,5 6,7", [("8000", "0,1"), ("8001", "2,3"), ("8002", "4,5")])):
        r = subprocess.run(script, env=dict(env, QWEN_PORTS=ports, SERVE_PRINT="1", **({"QWEN_GPUS": gpus} if gpus else {})), capture_output=True, text=True, timeout=60)
        assert r.returncode == 0 and r.stderr == "", r.stderr
        first = [shlex.split(x) for x in r.stdout.splitlines() if x.startswith("variant=full ")]
        assert [(x[x.index("--port") + 1], x[1].split("=")[1]) for x in first] == want


def _lora_lines(script: str) -> list:
    r = _bash(script)
    assert r.returncode == 0, r.stderr
    lines = [shlex.split(x) for x in r.stdout.splitlines()]
    assert lines and all(x[2:4] == ["VLLM_USE_RUST_FRONTEND=0", "VLLM_ALLOW_RUNTIME_LORA_UPDATING=True"] for x in lines)
    return lines


def test_with_lora_on_the_adapter_is_registered_and_no_variant_has_speculative_decoding(tmp_path):
    on = ["--enable-lora", "--max-lora-rank", "32", "--max-loras", "2", "--max-cpu-loras", "4"]
    named = ["--lora-modules", "trained=/w/adapter/peft"]
    base = f"QWEN_W={tmp_path} SERVE_PRINT=1"
    serve = f"bash {NODE}/serve.sh off /models/M policy"
    lines = _lora_lines(f"{base} QWEN_LORA_MODULES=trained=/w/adapter/peft {serve}")
    assert [x[0] for x in lines] == ["variant=nomtp"] * 2 + ["variant=plain"] * 2          # the default chain without its first variant
    for i, words in enumerate(lines):                                    # the command line of the base model, then the adapter
        assert words[5:] == _stored("off", words[0][8:], 8000 + i % 2) + on + named and "--speculative-config" not in words
    lines = _lora_lines(f"{base} QWEN_LORA_MODULES=trained=/w/adapter/peft QWEN_LORA_RANK=64 {serve}")
    assert all(x[-9:] == ["--enable-lora", "--max-lora-rank", "64"] + on[3:] + named for x in lines)
    lines = _lora_lines(f"{base} QWEN_LORA_ENABLE=1 {serve}")            # LoRA on for adapters loaded at run time: none is registered
    assert [x[0] for x in lines] == ["variant=nomtp"] * 2 + ["variant=plain"] * 2 and all(x[-7:] == on and "--lora-modules" not in x for x in lines)
    # the chain of a profile: its variants with speculative decoding are left out too
    for name in PROFILES:
        p = profiles.load()["profiles"][name]
        lines = _lora_lines(f'eval "$({PY} {VERL}/mrgym_verl/profiles.py shell {name})" && QWEN_W={tmp_path} QWEN_TP=$VLLM_TP QWEN_MAXLEN=$VLLM_MAXLEN '
                            f'QWEN_PORTS="$SERVE_PORTS" QWEN_GPUS="$SERVE_GPUS" SERVE_VENV=WORK/$SERVE_VENV_NAME SERVE_PRINT=1 '
                            f'QWEN_LORA_MODULES=trained=/w/adapter/peft bash {NODE}/serve.sh "$REASONING" /models/M policy')
        kept = [v["name"] for v in p["serve"]["variants"] if "--speculative-config" not in v["args"]]
        servers = len(p["weights"][p["weights"]["default"]]["gpus"])
        assert kept and [x[0][8:] for x in lines] == [v for v in kept for _ in range(servers)], name
        assert all("--speculative-config" not in x and x[-2:] == named for x in lines), name
    assert any("--speculative-config" in v["args"] for p in profiles.load()["profiles"].values() for v in p["serve"]["variants"])
    # a chain that holds nothing else is refused, in one line
    r = _bash(f"{base} QWEN_LORA_ENABLE=1 SERVE_VARIANTS=full {serve}")
    assert r.returncode == 2 and r.stdout == "" and len(r.stderr.splitlines()) == 1
    assert r.stderr.startswith('serve.sh: with LoRA on no variant with speculative decoding is started, and the chain "full" holds no other')
    # without LoRA the same chain is started as it is named
    assert [x[0] for x in _printed(tmp_path, "off")][:2] == ["full", "full"]


@pytest.mark.parametrize("name", PROFILES)
def test_the_command_line_of_a_profile(name, tmp_path):
    variant, gpus, servers, venv, tail = EXPECTED[name]
    p = profiles.load()["profiles"][name]
    folder = "WORK/models/" + p["hf_id"].split("/")[1]
    lines = _printed(tmp_path, profile=name, name=p["served_name"], model=folder)
    first = [x for x in lines if x[0] == variant]
    assert lines[0][0] == variant and len(first) == servers and len(lines) == servers * len(p["serve"]["variants"])
    assert [x[1] for x in first] == p["weights"][p["weights"]["default"]]["gpus"] and first[0][1] == gpus
    assert first[0][2] == f"WORK/{venv}/bin/vllm"
    assert first[0][3] == ["serve", folder, "--served-model-name", p["served_name"], "--host", "127.0.0.1", "--port", "8000"] + tail
    assert [x[3][7] for x in first] == [str(8000 + i) for i in range(servers)]
    assert ("--trust-remote-code" in tail) == p["trust_remote_code"]
    for level, temperature, params in SENT[name]:                         # what the client sends at that level
        r = profiles.resolve(name, level)
        assert (r["temperature"], r["params"]) == (temperature, params), level
    last = [x for x in lines if x[0] == p["serve"]["variants"][-1]["name"]][0][3]
    assert last == [a for a in first[0][3] if a not in p["serve"]["variants"][0]["args"]] or len(p["serve"]["variants"]) == 1


def test_a_profile_sets_only_what_the_job_left_unset(tmp_path):
    r = _bash(f'MODEL_NAME=mix:0.5:0.0 VLLM_TP=2 CAL_PARAMS= ; eval "$({PY} {VERL}/mrgym_verl/profiles.py shell qwen4-35b-a3b --reasoning off)"; '
              'echo "$MODEL_HF|$MODEL_NAME|$VLLM_TP|$REASONING|$CAL_TEMPERATURE|[$CAL_PARAMS]|$SERVE_TEMPLATE_KW|$SERVE_VENV_NAME|$PROFILE_SERVED_NAME"; '
              f'eval "$({PY} {VERL}/mrgym_verl/profiles.py level qwen4-35b-a3b low)"; echo "$REASONING|$CAL_TEMPERATURE|$CAL_PARAMS|$SERVE_TEMPLATE_KW"')
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ['Qwen/Qwen4-35B-A3B|mix:0.5:0.0|2|off|0.7|[]|{"enable_thinking":false}|vvenv_nightly|qwen4-35b-a3b',
                                     'low|1.0|{"top_p":0.95,"top_k":20}|{"reasoning_effort":"low"}']
    fp8 = profiles.resolve("qwen4-35b-a3b", weights="fp8")
    assert fp8["hf_id"] == "Qwen/Qwen4-35B-A3B-FP8" and profiles.resolve("gpt-oss-120b")["download_exclude"] == ["original/*", "metal/*"]
    with pytest.raises(profiles.ProfileError, match="no weight variant 'fp8'"):
        profiles.resolve("gemma-4-31b-it", weights="fp8")


def _stub_env(tmp_path, run_id: str, **more) -> dict:
    return dict(PATH=os.environ["PATH"], HOME=os.environ.get("HOME", "/tmp"), MRGYM_STUB="1", STUB_SKIP_VENV="1", STUB_PYTHON=sys.executable,
                RUN_ID=run_id, OUT_URI=str(tmp_path / "out"), REPO_SRC=ROOT, WORK_ROOT=str(tmp_path / "work"), HOLD_S="0", HEARTBEAT_S="0",
                SYNC_EVERY="1", SUMMARY_EVERY="0", OMP_NUM_THREADS="1", **more)


@pytest.mark.parametrize("script", ["calibrate.sh", "serve_smoke.sh"])
def test_a_profile_or_a_level_that_does_not_exist_stops_the_job_before_it_starts(script, tmp_path):
    for more, said in ((dict(MODEL_PROFILE="qwen5"), "no model profile 'qwen5'; profiles: gemma-4-12b-it"),
                       (dict(MODEL_PROFILE="qwen4-35b-a3b", REASONING="medium"), "has no thinking level 'medium'; levels: off, low, high, xhigh")):
        r = subprocess.run(["bash", os.path.join(NODE, script)], env=_stub_env(tmp_path, "x1", CAL_PLAN=f"{NOWRAP}:2", **more),
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 2 and said in r.stdout, r.stdout[-800:]
        assert not (tmp_path / "out").exists()                            # nothing was written: no marker, no log


def test_the_calibration_with_a_profile_prints_the_command_line_of_the_node_and_sends_the_sampler(tmp_path):
    env = _stub_env(tmp_path, "c1", MODEL_PROFILE="qwen4-35b-a3b", REASONING="off", MODEL_NAME="mix:0.5:0.0", CAL_PLAN=f"{NOWRAP}:2", CAL_N="1", CAL_K="2",
                    CAL_WORKERS="2", CAL_PROCS="1", SELFTEST="0")
    r = subprocess.run(["bash", os.path.join(NODE, "calibrate.sh")], env=env, capture_output=True, text=True, timeout=110)
    assert r.returncode == 0, r.stdout[-2500:]
    assert "model profile qwen4-35b-a3b: Qwen/Qwen4-35B-A3B as mix:0.5:0.0, weights bf16, thinking off, 2 server(s) x tensor parallel 1" in r.stdout
    assert ("on a node: uv venv -q -p 3.12 WORK/vvenv_nightly && uv pip install -q --python WORK/vvenv_nightly/bin/python vllm tiktoken "
            "huggingface_hub[cli] hf_transfer --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly") in r.stdout
    node = [shlex.split(x.split("on a node: ", 1)[1]) for x in r.stdout.splitlines() if "on a node: variant=" in x]
    assert len(node) == 6 and node[0][:2] == ["variant=full", "CUDA_VISIBLE_DEVICES=0"] and node[1][1] == "CUDA_VISIBLE_DEVICES=1"
    tail = EXPECTED["qwen4-35b-a3b"][4]
    off = [a if a != '{"reasoning_effort":"high"}' else '{"enable_thinking":false}' for a in tail]
    assert node[0][4:] == ["WORK/vvenv_nightly/bin/vllm", "serve", "WORK/models/Qwen4-35B-A3B", "--served-model-name", "qwen4-35b-a3b",
                           "--host", "127.0.0.1", "--port", "8000"] + off
    recs = calibrate.read_records(str(tmp_path / "out" / "runs" / "c1" / "records" / "cal"), NOWRAP, "mix:0.5:0.0")
    assert len(recs) == 2
    for rec in recs:
        assert rec["sampler"]["sent"] == {"temperature": 0.7, "max_tokens": 16384, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
        assert rec["params_requested"] == {"top_p": 0.8, "top_k": 20, "presence_penalty": 1.5} and rec["params_dropped"] == []


# ------------------------------------------------------------------ the sampler in the client
@pytest.fixture(scope="module")
def mix():
    httpd, url = mixstub.start(0, [(NOWRAP, 2)], {"train": [9000, 9001]})
    yield url
    httpd.shutdown()


def test_request_parameters_are_sent_recorded_and_leave_the_harness_as_it_is(mix, tmp_path):
    kw = dict(levels=[2], seeds=[9000], models=["mix:1.0:0.0"], base_url=mix, temperature=1.0, max_tokens=4096, quiet=True, backoff_s=0.01, max_retries=1)
    plain = runner.run(str(tmp_path / "plain"), [NOWRAP], **kw)["records"][0]
    sent = runner.run(str(tmp_path / "sent"), [NOWRAP], params={"top_p": 0.95, "top_k": 20}, **kw)["records"][0]
    assert plain["params_sent"] == {"temperature": 1.0, "max_tokens": 4096} and "params_requested" not in plain
    assert sent["params_sent"] == {"temperature": 1.0, "max_tokens": 4096, "top_p": 0.95, "top_k": 20} == sent["sampler"]["sent"]
    assert sent["params_requested"] == {"top_p": 0.95, "top_k": 20} and sent["params_dropped"] == []
    assert sent["settings"] == plain["settings"] and sent["harness_id"] == plain["harness_id"]      # the sampler is not the harness
    assert set(sent) - set(plain) == {"params_requested"}
    with open(tmp_path / "sent" / "run_config.json") as f:
        assert json.load(f)["invocations"][-1]["params_requested"] == {"top_p": 0.95, "top_k": 20}
    # a run folder holds one sampler: the same episode list with another one, or with none, is refused
    for other in ({"top_p": 0.8, "top_k": 20}, None):
        with pytest.raises(mrgym.Error, match="played with other request parameters"):
            runner.run(str(tmp_path / "sent"), [NOWRAP], params=other, **kw)
    with pytest.raises(mrgym.Error, match="played with other request parameters"):
        runner.run(str(tmp_path / "plain"), [NOWRAP], params={"top_k": 20}, **kw)
    assert runner.run(str(tmp_path / "sent"), [NOWRAP], params='{"top_k": 20, "top_p": 0.95}', **kw)["already_finished"] == 1
    for bad, said in (({"temperature": 0.5}, "set by the runner"), ("[1]", "must be a JSON object"), ("{top_k: 20}", "must be a JSON object")):
        with pytest.raises(mrgym.Error, match=said):
            runner.run(str(tmp_path / "bad"), [NOWRAP], params=bad, **kw)


def test_a_field_the_endpoint_refuses_is_dropped_and_named(tmp_path):
    from mrgym.agents import stub_server
    twins = stub_server.TWINS                                                     # one table per process: the stand-in of this module shares it
    httpd, url = stub_server.start(seeds=[0], env_ids=[NOWRAP], levels=[2])        # the package's stub takes standard fields only
    try:
        rec = runner.run(str(tmp_path / "r"), [NOWRAP], levels=[2], seeds=[0], models=["stub:reference"], base_url=url, temperature=1.0,
                         params={"top_k": 20, "top_p": 0.95}, quiet=True, backoff_s=0.01, max_retries=1)["records"][0]
    finally:
        httpd.shutdown()
        stub_server.TWINS = twins
    assert rec["status"] == "completed" and rec["params_dropped"] == ["top_k"] and rec["sampler"]["sent"] == {"temperature": 1.0, "top_p": 0.95}
    assert rec["params_requested"] == {"top_k": 20, "top_p": 0.95}
    facts = servesmoke.level_facts([rec])
    assert servesmoke.level_problem(facts) == "the server refused request field(s) ['top_k'] of the profile"


def test_calibrate_names_the_sampler_in_its_settings_and_only_when_one_was_sent(mix, tmp_path):
    kw = dict(levels=[2], n=1, episodes=1, max_turns=0, max_tokens=4096, workers=1, quiet=True, backoff_s=0.01, max_retries=1)
    plain = calibrate.run(NOWRAP, "mix:1.0:0.0", mix, str(tmp_path / "a"), **kw)
    sent = calibrate.run(NOWRAP, "mix:1.0:0.0", mix, str(tmp_path / "b"), params={"top_p": 0.95, "top_k": 20}, **kw)
    assert "params" not in plain["settings"] and sent["settings"]["params"] == {"top_p": 0.95, "top_k": 20}
    assert plain["run_id"] != sent["run_id"] and plain["calibration"][0]["n_episodes"] == sent["calibration"][0]["n_episodes"] == 1
    out = subprocess.run([sys.executable, "-m", "mrgym.cli", "calibrate", NOWRAP, "--model", "mix:1.0:0.0", "--base-url", mix, "--levels", "2", "--n", "1",
                          "--episodes", "1", "--max-turns", "0", "--max-tokens", "4096", "--params", '{"top_p": 0.95, "top_k": 20}', "--out", str(tmp_path / "b"),
                          "--json"], capture_output=True, text=True, timeout=60, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), OMP_NUM_THREADS="1"))
    assert json.loads(out.stdout)["settings"]["params"] == {"top_p": 0.95, "top_k": 20}, out.stderr[-500:]


# ------------------------------------------------------------------ the serve smoke
def test_the_smoke_shares_the_bootstrap_and_is_built_like_the_other_jobs(tmp_path):
    def block(name):
        with open(os.path.join(NODE, name)) as f:
            text = f.read()
        return text[text.index("# ---------------------------------------------------------------- bootstrap"):
                    text.index("# ---------------------------------------------------------------- end of bootstrap")]
    assert block("serve_smoke.sh") == block("calibrate.sh")
    envf = tmp_path / "smoke.env"
    envf.write_text("RUN_ID=s1\nOUT_URI=/data/out\nREPO_SRC=/data/repo\nWORK_ROOT=/data/work\nMODEL_PROFILE=gemma-4-12b-it\n")
    r = subprocess.run(["bash", os.path.join(NODE, "make_main.sh"), "serve_smoke", str(envf), str(tmp_path / "job.sh")], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and "5 parameter(s)" in r.stdout
    job = (tmp_path / "job.sh").read_text()
    assert "export MODEL_PROFILE=gemma-4-12b-it" in job and job.rstrip().endswith('episodes each"')
    r = subprocess.run(["bash", os.path.join(NODE, "serve_smoke.sh")], env=dict(PATH=os.environ["PATH"], MRGYM_STUB="1"), capture_output=True, text=True, timeout=30)
    assert r.returncode == 2 and "RUN_ID, OUT_URI and REPO_SRC are required" in r.stdout


def _smoke(tmp_path, run_id: str, **more):
    env = _stub_env(tmp_path, run_id, **dict(dict(MODEL_PROFILE="qwen4-35b-a3b", MODEL_NAME="mix:1.0:0.0", SMOKE_N="1", SMOKE_K="1", SMOKE_WORKERS="1"), **more))
    r = subprocess.run(["bash", os.path.join(NODE, "serve_smoke.sh")], env=env, capture_output=True, text=True, timeout=170)
    run = tmp_path / "out" / "runs" / run_id
    report = json.loads((run / "serve_smoke_report.json").read_text()) if (run / "serve_smoke_report.json").exists() else None
    return r, run, report


def test_the_serve_smoke_fails_cleanly_on_a_server_error_and_passes_on_a_second_start(tmp_path):
    planted = "RuntimeError: Model architectures ['Qwen4MoeForConditionalGeneration'] are not supported for now."
    r, run, report = _smoke(tmp_path, "s1", SIM_SERVE_ERROR=planted)
    assert r.returncode == 1, r.stdout[-1500:]
    verdict = f"SERVE SMOKE FAIL serve[off]: the servers did not start: {planted}"
    assert verdict in r.stdout.splitlines() and report["verdict"] == verdict[12:] and report["server_error"] == planted and report["levels"] == {}
    assert not (run / "FAILED.txt").exists() and not (run / "DONE.txt").exists()                # nothing blocks the next start
    assert (run / "serve_smoke_report.txt").read_text().rstrip().splitlines()[-1] == verdict
    assert planted in (run / "logs" / "vllm_8000.log").read_text()                               # the server's log left the node

    r, run, report = _smoke(tmp_path, "s1")                                                     # the same run id, the cause removed
    assert r.returncode == 0, r.stdout[-2500:]
    assert "SERVE SMOKE PASS" in r.stdout.splitlines() and (run / "DONE.txt").exists() and not (run / "FAILED.txt").exists()
    assert report["passed"] and report["verdict"] == "PASS" and list(report["levels"]) == ["off", "low"] and report["server_error"] is None
    off, low = report["levels"]["off"], report["levels"]["low"]
    assert off["template_kwargs"] == '{"enable_thinking":false}' and low["template_kwargs"] == '{"reasoning_effort":"low"}'
    assert off["sent"] == {"temperature": 0.7, "max_tokens": 16384, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
    assert low["sent"] == {"temperature": 1.0, "max_tokens": 16384, "top_p": 0.95, "top_k": 20}
    for lv in (off, low):
        assert lv["episodes"] == lv["completed"] == lv["passed"] == lv["round_trip_episodes"] == 3 and lv["endpoint_errors"] == 0
        assert lv["cells"] == ["Scanner/FrequencyAdjust-v0:1", "Scanner/NoiseSNR-v0:2", "Scanner/T2Decay-v0:2"]
        assert lv["calls_taken_as_written"] == 1.0 and lv["tool_calls"] > 6 and lv["cut_reply_episodes"] == 0 and lv["problem"] is None
        assert lv["completion_tokens"] > 0 and lv["tokens_per_second_per_stream"] > 0
    text = (run / "serve_smoke_report.txt").read_text()
    assert "taken as written 100.0 %" in text and "a call round-trips in 3 episode(s)" in text and text.rstrip().endswith("SERVE SMOKE PASS")
    assert r.stdout.count("on a node: variant=full") == 4                                       # the servers were started once per level
    assert len(list((run / "episodes").glob("*/*/episodes/*/*/*/*/*/record.json"))) == 6

    again = subprocess.run(["bash", os.path.join(NODE, "serve_smoke.sh")], env=_stub_env(tmp_path, "s1", MODEL_PROFILE="qwen4-35b-a3b"),
                           capture_output=True, text=True, timeout=60)
    assert again.returncode == 0 and "DONE.txt exists" in again.stdout                          # a smoke that passed is not repeated


def test_the_serve_smoke_names_the_endpoint_error_of_a_refused_episode(tmp_path):
    r, run, report = _smoke(tmp_path, "s2", MODEL_NAME="policy", SMOKE_LEVELS="low", SMOKE_CELLS="Scanner/T2Decay-v0:2")
    assert r.returncode == 1, r.stdout[-1500:]
    line = [x for x in r.stdout.splitlines() if x.startswith("SERVE SMOKE FAIL")]
    assert len(line) == 1 and line[0].startswith("SERVE SMOKE FAIL play[low]: 1 of 1 episode(s) ended with an endpoint error: HTTP 400:")
    assert "The model `policy` does not exist" in line[0]
    assert report["levels"]["low"]["problem"].startswith("1 of 1 episode(s) ended with an endpoint error") and not (run / "FAILED.txt").exists()


def test_what_a_level_fails_on():
    def rec(**kw):
        base = dict(status="completed", turns=4, passed=False, tokens_out=100, model_s=2.0, params_dropped=[],
                    interface=dict(calls=5, executed=5, shape=0, vocabulary=0))
        return dict(base, **kw)
    ok = servesmoke.level_facts([rec(passed=True), rec()])
    assert servesmoke.level_problem(ok) is None and ok["passed"] == 1 and ok["tokens_per_second_per_stream"] == 50.0 and ok["round_trip_episodes"] == 2
    assert servesmoke.level_problem(servesmoke.level_facts([])) == "no episode was played"
    none = servesmoke.level_facts([rec(turns=3, interface=dict(calls=0, executed=0, shape=0, vocabulary=0))])
    assert servesmoke.level_problem(none).startswith("tool-call parser mismatch: no call of the model reached a tool in 1 episode(s) (3 replies")
    one = servesmoke.level_facts([rec(turns=1)])
    assert servesmoke.level_problem(one) == "no tool result was followed by a further reply of the model"
    taxed = servesmoke.level_facts([rec(interface=dict(calls=10, executed=4, shape=5, vocabulary=1))])
    assert servesmoke.level_problem(taxed) == "calls taken as written: 40.0 % of 10 (floor 50 %)" and servesmoke.level_problem(taxed, 0.3) is None
    cut = servesmoke.level_facts([rec(interface=dict(calls=5, executed=5, shape=0, vocabulary=0, cut_replies=2))])
    assert cut["cut_reply_episodes"] == 1 and servesmoke.level_problem(cut) is None


def test_the_server_error_is_read_from_the_newest_server_log(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    assert servesmoke.server_error(str(tmp_path)) == ""
    (out / "serve.status").write_text("starting\nlaunch variant=full\nvariant=full failed\nfailed 2026-01-01T00:00:00Z\n")
    assert servesmoke.server_error(str(tmp_path)) == "failed 2026-01-01T00:00:00Z"
    (out / "vllm_8000_full.log").write_text("INFO loading\nTraceback (most recent call last):\n  File \"x.py\", line 3, in load\n"
                                            "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 GiB.\nINFO shutting down\n")
    assert servesmoke.server_error(str(tmp_path)) == "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 GiB."
