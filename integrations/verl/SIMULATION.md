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
| A preemption | `SIM_DIE_AT=calibrate` / `SIM_DIE_AT_STEP=N`: SIGKILL of the job and all its children, no marker, no final upload; then the work disk is deleted |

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
