# Contributing to MR Gym

Three kinds of change are useful: a scanner that is more faithful, a task that forces a decision on the scanner
([docs/adding-a-task.md](docs/adding-a-task.md)), and a policy that earns reward without measuring. The rules for
changes are in [AGENTS.md](AGENTS.md); they apply to people too.

## Set up and test

```sh
git clone https://github.com/KeWang0622/MRGym && cd MRGym
python -m pip install -e .                         # Python 3.10 or newer; numpy and scipy
python -m pip install "pytest>=8" "ruff>=0.15"     # add hypothesis and hypothesis-jsonschema for the property tests
python -m pytest -q tests/test_packaging.py tests/test_demo.py tests/test_front_page.py     # a first check: half a minute
make test                                          # every test file in its own process, 3 at a time (JOBS=3)
ls tests/test_*.py | xargs -P 3 -I{} python -m pytest -q -p no:cacheprovider {}      # the same without make
ruff check                                         # or: make lint
```

Run one file per process: a single `python -m pytest` over the whole suite grows past 6 GB of memory. The suite takes
about an hour of processor time (a dozen files take over a minute each) and needs no network, credentials or model.
Developed and tested on Linux x86_64 only. Bugs: [the issues](https://github.com/KeWang0622/MRGym/issues).

## The reference stack

Supported: Python 3.10 or newer with numpy 2.0 or newer and scipy 1.13 or newer, on Linux x86_64; the suite and the checks pass on the reference stack and on Python 3.12, numpy 2.5.5, scipy 1.18.1.
Reference: Python 3.10, numpy 2.2.6, scipy 1.15.3, x86_64 with AVX-512, the stack the stored digests (`tests/golden/`, `src/mrgym/compat/fingerprints.json`) were recorded on.

On the reference stack the digest tests and `python tools/golden.py --check` compare scan data bit for bit. On any
other stack the last bits of scan data differ, so the same tests and the same command compare the stored 8 x 8 block
fingerprints within the engine's replay tolerance (`session.REPLAY_RTOL`) instead; the header and the last lines of a
test run and the second line of `--check` say so, and a sha256 or a chain head that differs is counted and named
(`--check` on the second stack above names 3 of them and one chain head). Prices, statements, schemas, rewards and
verdicts are compared for equality on every stack. `--write` refuses another stack.

## Regenerate and check

```sh
python tools/generate.py            # envs/, docs/tasks.md, docs/physics/map.md, docs/physics/validation.md, the marked blocks
python tools/generate.py --check    # nothing drifted           (make check runs this and the next two)
python tools/check_links.py         # every relative link resolves
python docs/experiments/27b/report.py --check       # the training report is what its stored data gives
mrgym validate                      # physics checks; a scanner change comes with this table
mrgym check <id>                    # an id's contract, units and status against its stored gate result
python tools/golden.py --check      # scan data and task snapshots are the stored ones (`make figures` redraws assets/)
python -m mrgym.compat.fingerprint --check          # no reward of a registered id can have moved (a new id: --write --id <id>)
```

- Scan data may move only with `ENGINE_VERSION` (`src/mrgym/scanner/session.py`): bump it, then `tools/golden.py --write`.
- A change that can move a reward of a registered id needs the next `-vN` ([docs/versioning.md](docs/versioning.md)).
- A scoring change comes with rows in `tests/scoring/<family>.py` and with the table of `mrgym gate <id>`.

## Pull requests

One change per pull request, with the template filled in: can this change any reward or any scan data? Add a line
to [CHANGELOG.md](CHANGELOG.md) when a user could notice it, state the command behind every number, say what was not
run. No held-out seed, secret or episode config in the diff or the logs.

## Report a shortcut

A policy that earns reward without handling what the task is about is a result. If it works by reading the seed or
the hidden world, or by changing the budget or the log, report it privately:
[a security advisory](https://github.com/KeWang0622/MRGym/security/advisories/new). If it is a legitimate physical
shortcut, open an issue with the policy and its pass rate: it becomes a control policy of that task.
