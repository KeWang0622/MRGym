# Roadmap

What exists, what is known and not corrected, and what is not built. Only the first list is available; the rest are
plans, not promises. [The map](tasks.md) holds the same information item by item and is generated from the code.

## Available

- **The scanner** on engine 0.3.0 (`src/mrgym/scanner/`, [manual](../src/mrgym/scanner/datasheet.md)): a k-space
  engine, a console with timing, cost and limits, a scan log that replays. Six sequences on every console: `spgr`,
  `afi`, `se`, `ir`, `bssfp`, `epi`.
- **Sequences formed by the signal core** ([physics/core.md](physics/core.md)): `fse` (also with a preparation),
  `mese`, `megre`, `dwse`, `satrec`, on a console whose card lists them. Only `mese` is offered to an agent, by one
  candidate task (`Scanner/T2Echoes-v0`). No task offers the other four and `mrgym scan` refuses them; an ordinary
  console still answers a `b_value` with "there is no diffusion-weighted sequence".
- **Tasks with a score**: the table of the [README](../README.md), `mrgym list`, the cards under `envs/`. An admitted
  task is checked on 300 fresh objects per level (`mrgym gate <id>`, `mrgym check <id>`,
  [adding-a-task.md](adding-a-task.md)).
- **A design task**, `Scanner/RFPulse-v1`: the agent designs an RF pulse with `design` and `simulate`, images its
  profile on a scanner with hidden hardware errors, and is held to a lower bound on pulse duration
  ([physics/design.md](physics/design.md), section 4a: computer-assisted, with floating-point certificates).
- **Checks of the physics**: `mrgym validate`, `python -m mrgym.core.validate`, `python -m mrgym.design.validate`,
  and a comparison with public phantom data measured on real scanners ([physics.md](physics.md)).
- **Training**: a recipe and one result, a 27B model trained by reinforcement learning on two levels of one task,
  measured on engine 0.2.0 ([training.md](training.md)).
- **Around the episode**: `mrgym run-agent` (a model behind an OpenAI-compatible endpoint), `mrgym record` and
  `mrgym view`, `mrgym serve` (the scanner behind a process boundary).

Research libraries that no scan or task reaches (coupled spin systems and spectroscopy, RF fields from Maxwell's
equations, receive arrays and parallel imaging, volume worlds, fields in three dimensions) are not in this tree. They
are kept outside this repository until the scanner uses them.

## Known and not yet corrected

- Seven diffusion coefficients of the tissue table lie outside their sources ([physics/limits.md](physics/limits.md), block 3a).
- `se` and `ir` have ideal crushers: an integrator that keeps the stimulated echo gives -2 to +39 % of the served
  signal in the five cases compared (limits, block 8a). Transverse magnetisation carried from one repetition to the
  next is dephased, not formed.
- Differences from measurement that need an engine change: no temperature (the fat-water shift is the body's),
  receiver noise too high for a head array, console timing slower than product sequences, an ACR phantom that is too
  uniform and always centred; [physics/measured.md](physics/measured.md) lists every one.
- `Scanner/FatSuppress-v0` is not ready on engine 0.3.0: on the corrected physics spectral saturation cannot meet
  its threshold. A successor with other thresholds is not built.
- Whether a simplification can change a scored answer (`mrgym validate --perturb <id>`) has been measured for one
  task, `Scanner/NullTissue-v0`, and on engine 0.2.0; the other cards say "not measured".
- Scans of the core-served echo trains take several times as long to compute as the six console sequences
  (the timing table of [getting-started.md](getting-started.md#7-physics-checks-and-speed)).
- The proof code behind the duration bound of `Scanner/RFPulse-v1` was reviewed once, before its last three fixes,
  and not again.
- Scan data are reproduced bit for bit on the numerical stack the stored digests were recorded on
  ([CONTRIBUTING.md](../CONTRIBUTING.md#the-reference-stack)). On another stack the last bits differ and the checks
  compare within the replay tolerance; one other stack has been tried.

## Not built

Tasks

- A task in which the next scan must depend on the previous result. By the stored checks, a fixed list of scans
  with a fixed estimator passes within 25 points of the scripted solution on every level of every admitted task
  except level 3 of `Scanner/RFPulse-v1` (49.3 points below). Two more level 3s come close to the line: 23.7 points
  (`Scanner/ProtocolToSpec-v0`) and 22.7 (`Scanner/PhantomQA-v0`). `Scanner/NullTissue-v0` is not classified, and
  `Scanner/T2Echoes-v0` and `Scanner/FatSuppress-v0` have no check on this engine to classify them by.
- A request task: an objective and requirements, no method named.
- Design tasks beyond the RF pulse: the flip angles of an echo train, a diffusion-encoding waveform, a whole sequence.
- A lesion-contrast task. One was built and is not registered: on this engine a constant protocol passes a quarter
  to a half of its instances.
- More tasks on the core-served sequences. A diffusion-coefficient task and an echo-train protocol task were built
  and are not registered: the first reads 20 to 66 % high with its stated method since magnetisation is carried
  across TR, the second depends on a table the core has since rewritten.

Scanner

- More than one slice, more than one receive channel, 3D encoding, parallel imaging on the console.
- Flow, perfusion, contrast agents, chemical exchange in images, spectroscopy in the scanner, susceptibility mapping
  as a task, functional contrast.
- Eddy currents, nerve stimulation and acoustic noise as limits of the console.
- Field strengths other than 1.5 and 3 T.

Evidence

- Training on engine 0.3.0. The one training result was measured on engine 0.2.0 and on one task.
- Model runs beyond the untrained open-weight models of [experiments/baselines.md](experiments/baselines.md): a
  closed model, a person.
- Review by MR physicists outside the project.

Distribution

- A release tag and an upload to PyPI. The package installs from a checkout.
- A continuous-integration workflow in the repository.
- Adapters for other agent frameworks beyond the Gymnasium wrapper (`mrgym.compat.gymnasium`) and the verl trainer
  integration (`integrations/verl/`).
