# AGENTS.md

For an AI coding agent working in this repository. An agent *inside an episode* never sees this repository: it sees
the tools of one environment and nothing else.

MR Gym (`mrgym`) is a virtual MRI scanner used as a reinforcement-learning environment. A task hides an object in
the scanner; the agent scans it through tool calls within a scan-time budget and submits a measurement, a protocol
or a design; the scanner scores it on the hidden object: reward 1 or 0. It needs numpy and scipy, nothing else.

## Run one episode

```sh
python -m pip install -e .
mrgym demo                      # a scripted solution of Scanner/NoWrap-v1, every call printed
mrgym list                      # the registered ids, their status, their levels (practice or claim), the stored gate
```

```python
import mrgym
env = mrgym.make("Scanner/NoWrap-v1", level=1, seed=0)
obs, info = env.reset()                         # obs.text: the task and its limits
tools = env.tools("openai")                     # or "anthropic", "mcp"
obs, reward, terminated, truncated, info = env.step({"name": "scanner_info", "arguments": {}})
```

## The tool-call interface

- `env.step(call)` takes `{"name": ..., "arguments": {...}}`, an OpenAI tool call, an Anthropic `tool_use` block or
  an MCP `tools/call` request, and returns `(observation, reward, terminated, truncated, info)`.
- Scanner tools: `scanner_info`, `plan` (free dry run), `scan` (costs scan time), `read_regions`, `view`, `profile`,
  `status`, `calc`, and one terminal tool (`submit`; `finish` in the sandbox). Design tasks add `design`, `simulate`.
- Protocol parameters are flat arguments with units in their names: `{"sequence": "se", "tr_ms": 500, "te_ms": 15}`.
- A refused or malformed call is an observation with `is_error`, never an exception. It costs no scan time;
  `obs.data["error"]` names the parameter and a `fix`.
- `obs.text` is complete for a text-only model; `obs.data` is the same as JSON; `obs.status` holds the limits.
- The reward is 0 until the terminal tool, then 1.0 or 0.0. `info["score"]` has the checks (trainer side).
- Same seed, level and calls give the same observations and reward on the same engine (`mrgym.ENGINE_ID`).
- The manual the agent can read is [src/mrgym/scanner/datasheet.md](src/mrgym/scanner/datasheet.md); each task has a card under [envs/](envs/README.md).

## Add a task

A task is one folder `src/mrgym/envs/<name>/` with `spec.py` (registers the id), `task.py` (instance, statement,
score) and `controls.py` (a scripted reference that must pass, shortcuts that must fail). Start from
[examples/new_family/](examples/new_family/) and follow [docs/adding-a-task.md](docs/adding-a-task.md): its checklist
names every file a new id touches. While developing: `mrgym demo --id <id>`, `mrgym check <id>`,
`mrgym gate <id> --n 60 --workers 2`. Before a pull request: `python -m mrgym.compat.fingerprint --write --id <id>`,
`python tools/golden.py --write`, `python tools/generate.py`. For admission: `mrgym gate <id> --n 300 --write`.

## Run the checks

```sh
python -m pip install "pytest>=8" "ruff>=0.15"
make test                           # every test file in its own process (a single process grows past 6 GB)
python -m pytest -q tests/test_env.py          # one file
ruff check
mrgym validate                      # physics checks against formulas
python tools/generate.py --check    # generated pages and cards are current
python tools/check_links.py         # every relative link resolves
python tools/golden.py --check      # scan data and task snapshots are the stored ones
python -m mrgym.compat.fingerprint --check     # no reward of a registered id can have moved
mrgym check <id>                    # one id: contract, units, nothing hidden served, status against its stored gate
```

## Rules for changes

- **Ids are permanent.** A change that can move a reward registers the next `-vN`; the old id keeps its meaning
  ([docs/versioning.md](docs/versioning.md)). `python -m mrgym.compat.fingerprint --check` notices; `--write` on an
  id whose verifier changed marks its stored gate as stale until the gate is repeated.
- **Scan data moves only with the engine version.** `ENGINE_VERSION` in `src/mrgym/scanner/session.py` is bumped by
  hand when the same seed and protocol can give other data; `tools/golden.py --write` refuses otherwise.
- **Generated files are regenerated, not edited:** `envs/`, `docs/tasks.md`, `docs/physics/map.md`,
  `docs/physics/validation.md`, the marked blocks of `README.md` and `docs/getting-started.md`.
- **Every number in a page comes from a command or a stored result.** Do not type one.
- **The status of a task is what its stored gate says.** `kind` in `spec.py` is typed after the gate is stored and
  must equal its verdict (`mrgym check <id>` fails otherwise). A level whose text gives the method is declared as a
  practice level (`practice_levels`); the other levels are claim levels.
- **The core stays numpy and scipy.** No new dependency in `src/mrgym`.
- **No MRI Agent Bench material.** [MRI Agent Bench](https://github.com/KeWang0622/MRIAgentBench) is the held-out
  evaluation; no task, data, grader or canary of it may enter this repository
  (`tests/test_no_benchmark_content.py`). No local paths or working notes in code or pages (`tests/test_hygiene.py`).
- **Say what was not run.**
