# Local simulation of the verl integration

The node scripts can be run end to end on a CPU-only machine, with no GPU, no model and no bucket. This shows that
the glue works: argument handling, the adapter's episode loop and reward, records, uploads, resume after a kill, stop
rules, the readout. **It shows nothing about any model**: the "model" is a stand-in that replays control policies of
the environments, and every pass rate it prints is a property of that stand-in.

```
bash integrations/verl/simulate.sh <empty work folder> <python with numpy and scipy> [calibrate|smoke|train|noreward ...]
```

At most two worker processes at a time, about 15 minutes for all four parts.

## 1. What stands in for what

| On a node | In the simulation (`MRGYM_STUB=1`) |
|---|---|
| vLLM serving the model | `mrgym_verl.mixstub`: the package's stub endpoint plus model ids `mix:<p>:<q>` that follow the reference policy with probability p, the no-scan answer otherwise, and never call a tool with probability q |
| `python -m verl.trainer.main_ppo` | `mrgym_verl.sim`: the same inputs and files; a one-parameter policy (p) updated by REINFORCE with verl's GRPO advantage on the real reward of real episodes |
| The output bucket | a directory; the same code (`mrgym_verl/store.py`) with another scheme |
| Building the environments with uv, downloading weights, the GPU check | skipped (the scripts say so in their log) |
| A preemption | `SIM_DIE_AT=calibrate` / `SIM_DIE_AT_STEP=N` / `SIM_DIE_IN_PART=test_base` with `SIM_DIE_AFTER_EPISODES=K` (inside a part of the readout, after K of its episodes; `SIM_DIE_IN_PART=block3` inside block 3 of a readout with `READOUT_ORDER=abba`): SIGKILL of the job and all its children, no marker, no final upload; then the work disk is deleted |
| A server whose engine stands still | `SIM_HANG_AFTER_S=N` of `calibrate.sh`: N seconds into the plan the first stand-in server stops answering completions; it keeps accepting connections and answering `/health` and `/v1/models` |

Not skipped: the bootstrap, the parameter handling, the run-id markers, the self-test of `calibrate.sh`, the package's
own `mrgym calibrate`, the mirror to the output folder, `launch.sh` (rows, hook configuration, restore), the adapter's
`Episode` loop and records, the stop-rule watcher, the secret file for the held-out split, the readout.

## 2. What the four parts play

| Part | What happens |
|---|---|
| `calibrate` | `calibrate.sh` is killed in the middle of its plan and started again on a fresh work disk: it plays only the missing episodes and writes `calibration_summary.md` and `train_arms.json` |
| `smoke` | `train_smoke.sh`: run A (steps, checkpoints), the checkpoint leaves the node, the disk is lost, run B restores it and evaluates; ends with `SMOKE PASS`. Then the same script with every first reply cut by the token limit: `SMOKE FAIL` names the cause |
| `train` | `train.sh` is killed after the rollouts of a step and started again on a fresh work disk: it restores `LATEST`, finishes, and reads out on the secret split (`readout.txt`) |
| `noreward` | `train.sh` on a policy that never passes: the no-reward rule stops it and the job writes `STOP.json` |

The readout in interleaved blocks (`READOUT_ORDER=abba` of `train.sh`) has no part in `simulate.sh` either. It is
rehearsed with the settings of the `train` part and that variable on the command line of `node/train.sh`; a second
start with `SIM_DIE_IN_PART=block2 SIM_DIE_AFTER_EPISODES=5 SIM_DIE_WAIT_S=3` on another `WORK_ROOT` is a job
preempted inside block 2. `tests/test_readout_order.py` runs such jobs. What it shows about a node: nothing about
the time one start of the trainer takes there, and nothing about the trainer's own reading of the row files.

The serve smoke and the model profiles have no part in `simulate.sh`; they run the same way:

```
env MRGYM_STUB=1 STUB_SKIP_VENV=1 STUB_PYTHON=<python> HOLD_S=0 HEARTBEAT_S=0 RUN_ID=s1 OUT_URI=<folder> REPO_SRC=. WORK_ROOT=<folder> \
    MODEL_PROFILE=qwen4-35b-a3b MODEL_NAME=mix:0.6:0.0 bash integrations/verl/node/serve_smoke.sh
```

With a profile the log prints, after `on a node:`, the install command and the server command lines a node would
run, one per fallback variant and server; the stand-in is served under the `mix:` name. `SIM_SERVE_ERROR="<text>"`
makes the servers fail to start with that text in their log: the smoke ends with `SERVE SMOKE FAIL serve[<level>]:
the servers did not start: <text>`, writes no marker, and passes when the same `RUN_ID` is started without it.
What this shows about a model: nothing. Whether a profile serves its model is what the smoke on a node is for.

The calibration of a trained adapter (`CAL_ADAPTER_URI` of `calibrate.sh`) runs the same way, with a stand-in adapter
folder:

```
python integrations/verl/mrgym_verl/lora.py fake --out <adapter folder>
env MRGYM_STUB=1 STUB_SKIP_VENV=1 STUB_PYTHON=<python> HOLD_S=0 HEARTBEAT_S=0 RUN_ID=a1 OUT_URI=<folder> REPO_SRC=. WORK_ROOT=<folder> \
    MODEL_HF=stand-in/none MODEL_NAME=mix:0.6:0.0 CAL_PLAN="Scanner/NoWrap-v1:2,3" CAL_N=4 CAL_K=4 \
    CAL_ADAPTER_URI=<adapter folder> bash integrations/verl/node/calibrate.sh
```

The stand-in server is started with `--serve-as trained=mix:0.6:0.0`: it lists and answers the name `trained` only, as
the policy of `MODEL_NAME` would, refuses every other model name as a server refuses a model it does not serve, and
counts the requests by the name they carried. The job checks that name in the self-test and on every port, plays the
plan under it, and prints the count (`requests by model name: {"trained": N}`); a request under another name fails the
run. The records are under `episodes/trained/`, and `run_config.json` beside them names the adapter (URI, step,
sha256). A second start with another adapter, with none, or on another base model is refused with exit code 2; so is
an adapter on the records of a base model. What this does not show: that a trainer checkpoint is read and converted
(`lora.py convert` needs torch; the tests run its steps on arrays with a stand-in for torch), and that a model server
loads the adapter and serves it under the name.

A calibration with a task addendum (`CAL_ADDENDUM_URI=<JSON file>` of `calibrate.sh`) runs the same way. The stand-in
server is started with the file (`--task-addendum`): it knows an instance by its first user message, which the
addendum changes for the cells it names. A second start with another file, or with none, is refused with exit code 2.

The watch of the servers during the plan of `calibrate.sh` is rehearsed with two or more stand-in servers and short
periods:

```
env MRGYM_STUB=1 STUB_SKIP_VENV=1 STUB_PYTHON=<python> HOLD_S=0 HEARTBEAT_S=0 RUN_ID=w1 OUT_URI=<folder> REPO_SRC=. WORK_ROOT=<folder> \
    MODEL_HF=stand-in/none MODEL_NAME=mix:0.6:0.0 CAL_PLAN="Scanner/NoWrap-v1:2,3" CAL_N=16 CAL_K=4 CAL_WORKERS=1 \
    STUB_SERVERS=2 WATCH_EVERY=5 WATCH_TIMEOUT=2 SIM_HANG_AFTER_S=8 bash integrations/verl/node/calibrate.sh
```

The first stand-in server fails two checks, the job marks `DROPPED the server on port <port>`, ends the two processes
that play on it, plays their episodes on the other server in the next pass and ends done; `run_config.json` of the
records names the port (`dropped_servers`). With `STUB_SERVERS=1` the job fails and its last line names the port. The
check is answered by the `mix:` models: a request without tools gets one word, without a random draw. A `stub:` model
answers it with an error (it knows no such episode), so a rehearsal with one sets `WATCH_EVERY=0` if its plan takes
longer than a watch period. What this does not show: that a model server whose engine stands still leaves the check
unanswered, that a busy one answers it in time, and that killing the processes of a server frees its GPUs.

## 3. The adapter with verl's own classes, on CPU

verl at the pinned commit imports in a CPU environment; its trainer cannot run a step there, because its rollout
engine needs a GPU build. What can run is every piece of verl that the adapter touches, around a scripted "server"
that returns token ids of scripted assistant turns:

```
PYTHONPATH=src:integrations/verl python -m mrgym_verl.dryrun --tokenizer <tokenizer files of the model> \
    --model-type qwen3_5 --overrides overrides.txt --cells "Scanner/NoWrap-v1:2 Scanner/SNRSpec-v0:1" \
    --seeds 100-101 --grad-step --ray --out <folder>
```

It checks that Hydra composes verl's config with the overrides of `overrides.sh`; that the masked tokens are exactly
the sampled tokens; that the token stream equals a from-scratch chat-template rendering of the final conversation;
that reward and record agree with a direct episode; that the curriculum hook serves one instance per group with
distinct seeds, also as a named Ray actor asked from worker processes; and that the checkpoint callback writes
`LATEST` after the copy. Its last line is `DRYRUN PASS` or `DRYRUN FAIL`. This is the "CPU gate" of the node
scripts; `tests/test_verl_adapter_verl.py` runs one cell of it when verl is installed.

With `--tokens-only` the same command writes `token_table.json`: per cell the length of the first prompt, of the tool
schemas and of an observation, without any model text. The table of the 27B plan is stored as
`docs/experiments/27b/token_table.json`.

## 4. Not simulated

- vLLM, the FSDP actor, weight sync between them, verl's trainer loop: therefore memory, throughput, and whether the
  agent loop receives the trainer's step number and group uid the way verl's source says. The runs on 8-GPU nodes
  answer these: [docs/experiments/results-27b.md](../../docs/experiments/results-27b.md).
- Building the Python environments with uv on a node and downloading weights.
- Uploads to a bucket: the simulation writes to a directory through the same class as the `s3://` branch of
  `mrgym_verl/store.py`.
