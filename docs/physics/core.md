# The signal core: a sequence as a list of blocks

`mrgym.core` computes the signal of a pulse sequence written as a list of blocks. It is a library next to the scanner
engine and holds no state. The engine computes its six sequences (`spgr`, `afi`, `se`, `ir`, `bssfp`, `epi`) from
closed-form steady states; the core reproduces those six from block lists and holds eleven more. Five of them
(`fse`, `mese`, `megre`, `dwse`, `satrec`) are served by a console whose card lists them (section 11).

The sign conventions are those of the scanner ([conventions](../physics.md#conventions)) and of the design layer
([design.md](design.md)); section 8 lists them.

## 1. From the Bloch equation to two operators

In the frame that rotates at the transmitter frequency, two cases cover a sequence.

- **Between pulses** the transverse part Mxy = Mx + i My turns by 2π (Δf t + k · r) and decays with T2; Mz recovers
  towards M0 with T1. Both are exact for any gradient waveform.
- **During a pulse** relaxation is neglected and the pulse is a rotation, held as two complex numbers (a, b) with
  |a|² + |b|² = 1 (Cayley-Klein parameters, `design.rotation`); a slice-selective pulse is one rotation per
  position through the slice. A rotation acts as

      Mxy' = conj(a)² Mxy − b² conj(Mxy) + 2 conj(a) b Mz,     Mz' = (|a|² − |b|²) Mz − 2 Re(a b conj(Mxy)).

`core.bloch` applies these to an ensemble of isochromats and averages them at each sample. It is slow, and it is the
reference for the other two evaluators.

## 2. Extended phase graphs

A gradient lobe of n cycles gives the spin at x (in cycle lengths) the phase 2π n x, so the magnetisation of a voxel
is a Fourier series in x. Its coefficients F_k (transverse) and Z_k (longitudinal) are the states.

- A gradient of n cycles moves F_k to F_(k+n); Z does not move.
- Relaxation and off-resonance multiply F_k by exp(−t / T2) exp(2π i Δf t) and Z_k by exp(−t / T1); Z_0 recovers.
- A rotation mixes three numbers per order: F_k, conj(F_−k) and Z_k.
- The receiver sees F_0 for whole cycles, Σ_k F_k sinc(k) for a fraction of a cycle.
- Free diffusion: while a lobe moves the order from k to k + n, the transverse state decays by
  exp(−D (2π / L)² t (k² + 2 m1 k n + m2 n²)): L the cycle length, m1 and m2 the shape moments of the lobe
  (`blocks.lobe_shape`). The exponent is D times the b-value of the block (`blocks.b_increment`).

`core.epg` steps a block list on these states for all columns at once.

## 3. What each block does

A sequence is a tuple of blocks plus the length of one cycle of dephasing (`blocks.sequence`). It can be compared,
hashed and written to JSON (`blocks.to_data`, `from_data`, `digest`).

| Block | What it does |
|---|---|
| `rf(flip, phase)` | rotation about (cos p, sin p, 0) by flip × B1 scale |
| `rf(..., selective=Selective(tbw))` | the rotation of the console's windowed sinc at the position through the slice |
| `rf(ck=...)` (`rf_designed`) | the rotation of a pulse made with `mrgym.design`, per slice column |
| `rf(..., crushed=True)` | the pulse between a perfect crusher pair: Mxy' = −b² conj(Mxy) |
| `rf(energy_ut2_ms=E, offset_hz=Δ)` | two pools only: saturates Mz of the bound pool |
| `delay(ms)` | precession, T2 decay, T1 recovery, diffusion; with two pools the exchange |
| `gradient(cycles, ms, shape)` | phase 2π n x; with a duration also a delay and its diffusion |
| `spoil()` | Mxy = 0 |
| `crush()` | Mxy = 0 and Mz replaced by its mean over the voxel |
| `mz(factor)` | Mz × factor (inversion of efficiency e: −e; saturation: 1 − e) |
| `adc(label, phase, static_ms)` | mean of Mxy over the voxel × exp(−i phase) × exp(−\|static\| / T2') |
| `repeat(body, times, ...)` | the body `times` times; the RF phase of repetition j grows by Δ j + φ j (j + 1) / 2; tables set a flip angle or phase per repetition |

- `spoil`, `crush`, `mz` and the crushed pulse are idealisations: the model the engine serves. A real spoiler or
  crusher is a `gradient` (rows N5, N6, N13 compute the difference).
- `adc(static_ms=t)` applies T2' for the time the sampled pathway has dephased (TE at a gradient echo, 0 at a spin
  echo). Where pathways differ in that time, use an ensemble of off-resonances (`operators.lorentzian_spread`,
  row X8).
- Two pools: `operators.spins(..., pool="mt")` (a bound pool without transverse magnetisation) or `pool="cx"`
  (chemical exchange, Bloch-McConnell).

## 4. The steady state is a fixed point

One period of a periodic sequence maps the state s to M s + c. `core.periodic` assembles M as a sparse matrix and
solves (1 − M) s = c directly: no repetition is stepped.

- **RF spoiling.** With a quadratic phase φ j (j + 1) / 2 the state is periodic only in a frame that turns with the
  pulse phase and is translated along the spoiler axis by φ / n of a cycle per repetition (n = net dephasing per
  repetition). This needs every pulse at zero accumulated dephasing and n ≠ 0; `blocks.compile_ops(frame=True)`
  refuses anything else (row X3).
- **Truncation.** Orders above −ln(tol) T2 g / d are dropped for an interval of duration d with g cycles
  (`operators.auto_kmax`).
- **`method="reduced"`.** A period that ends with an ideal crusher has Mz alone at that point. It is stepped from
  Mz = 0 and from Mz = 1, which gives the fixed point and the samples (echo trains, prepared sequences; row X5).
- **`method="carry"`.** A period that ends with a real spoiler: the state at its start is restricted to a box of low
  orders, the period is stepped once from nothing and once from every coordinate of the box, and the fixed point is
  one small dense solve per column. `periodic.carry_orders` gives the box for a tolerance. Row N14b: with 8, 12,
  20, 36 orders the distance from the isochromat ensemble is 3e-5, 2e-7, 9e-11, 2e-16.

`periodic.approach` returns the transient from equilibrium (rows N15, N15b).

## 5. Three evaluators of one block list

| Module | Method | Use |
|---|---|---|
| `core.bloch` | isochromat ensemble; optional ensemble of off-resonances; optional Bloch-Torrey integration | the reference |
| `core.epg` | states stepped in time, all columns at once; diffusion; two pools | transients, single shots, echo trains |
| `core.periodic` | fixed point of one period | steady states |

They share the numbers of the operators (`core.operators`) and nothing else; the group `agreement` of section 9
compares them to 1e-10.

## 6. Sequences as data

`core.library` holds functions that return a block list from protocol-level parameters.

| Function | What it is | Model |
|---|---|---|
| `spgr` | RF-spoiled gradient echo | `spoiling="rf"`: one cycle per TR, quadratic RF phase (the engine's `spgr`); `"ideal"`: the Ernst formula |
| `afi` | dual-TR gradient echo | a table of flip angles on a raster of TR1 |
| `epi` | one excitation per TR | ideal spoiler |
| `se`, `ir` | spin echo; with an inversion | crushed refocusing pulse, ideal spoiler (the engine's model); or real crushers |
| `bssfp` | balanced SSFP | sample at TR / 2, linear phase cycle |
| `fse`, `mese` | echo train; multi-echo spin echo | constant or variable refocusing angles, real or ideal crushers, the end of the TR (`Tail`), an inversion or saturation first (`prep`) |
| `megre` | several gradient echoes | ideal spoiler |
| `spgr_lobe` | RF-spoiled gradient echo | a real spoiler lobe, any phase increment |
| `dess` | both echoes of one steady state | one cycle per TR |
| `mprage` | inversion, then a train of small pulses | ideal spoiler after each pulse |
| `t2prep`, `satrec` | T2 preparation; saturation recovery | exact pulses; a saturation efficiency |
| `dwse`, `steam` | Stejskal-Tanner spin echo; stimulated echo | trapezoid lobes with their shape moments |
| `mt_spgr` | gradient echo with a saturation pulse | two pools; the pulse acts on the bound pool |

    from mrgym.core import blocks as B, library, operators, periodic, epg

    seq = library.fse(tr_ms=3000, esp_ms=8, etl=16, refocus_deg=150, selective=B.Selective(tbw=4))
    zeta, weights = operators.slice_columns(4.0)                       # positions through the slice
    spins = operators.grid([dict(t1_ms=838, t2_ms=75), dict(t1_ms=4300, t2_ms=2000)], zeta)
    echoes = periodic.steady_state(seq, spins).signal                   # [echo, column]
    per_tissue = (echoes.reshape(16, 2, -1) * weights).sum(-1)          # integral over the slice
    first_tr = epg.run(seq, spins).signal                               # the first TR from equilibrium

A new sequence is a new function of this kind; `tests/test_core_validate.py` runs the example.
`library.served` maps a realised protocol of the console to its block list. `spgr`, `epi`, `se` and `ir` take
`sat=(q, delay_ms)`: the console's fat saturation of one resonance line, Mz × q that long before the excitation.

## 7. What the core leaves out

- Structure through the slice beyond independent columns; neighbouring slices.
- Motion of spins other than free diffusion: no flow, no bulk motion.
- Relaxation during a pulse, and the duration of a pulse in the timing.
- J coupling, and any spin system with more than one line per pool.
- Restricted or anisotropic diffusion; the bound pool does not diffuse.
- The direct effect of an off-resonance saturation pulse on free water.
- A spectrally selective saturation pulse as a pulse: fat saturation is the event Mz × q per line.
- Images: the core returns amplitudes; k-space, noise and reconstruction are in `scanner/kspace.py`.

What the scanner as a whole simplifies: [limits.md](limits.md).

## 8. Conventions

- **Rotation.** Right-handed by the angle φ about the unit axis n: a = cos(φ/2) − i n_z sin(φ/2),
  b = −i (n_x + i n_y) sin(φ/2). A hard pulse of flip angle α and phase p from equilibrium gives
  Mxy = −i exp(i p) sin α.
- **Precession.** A positive frequency gains positive phase. A gradient block of +n cycles gives the spin at +x the
  phase +2π n x and moves F_k to F_(k+n).
- **Sample.** `adc` multiplies by exp(−i receiver phase) and by a demodulation factor, +i by default: the signal of
  a pulse about x is real and positive, as the engine reports it.
- **Units.** ms, degrees, Hz, µT, cycles; diffusion coefficient in µm²/ms; cycle length in mm; b in s/mm².
- **Time.** A pulse takes no time.
- **Spin echoes.** Excitation about x, refocusing about y: the echo is positive.

Rows C1 to C3 compare these with `mrgym.design` and with `scanner/rf.py`.

## 9. Validation

    python -m mrgym.core.validate                 the table as text; exit status 1 if a row fails
    python -m mrgym.core.validate --markdown      the same as a Markdown table; a group name runs one group
    mrgym validate --group core                   the rows of the served sequences (J1 to J47)

`tests/test_core_validate.py` asserts that every row passes. A row names its quantity, its closed form or
independent method, the largest error and the tolerance.

| Group | What is compared |
|---|---|
| `agreement` | the three evaluators against each other on seeded random block lists; the conventions; diffusion against a grid integration of the Bloch-Torrey equation; T2' against an ensemble of off-resonances |
| `engine` | the six served sequences as block lists against the engine's own numbers, fat saturation included |
| `sequences` | every other sequence against two independent checks: a closed form, the isochromat ensemble, or separately written code; M rows: two pools |

<!-- validation table: begin -->
| Group | Rows | Number |
|---|---|---:|
| The evaluators against each other, and the conventions | C1 C2 C3 X1 X1b X2 X2b X2c X3 X4 X5 X6 X6b X6c X6d X7 X7b X7c X8 X8b X9 | 21 |
| The six served sequences against the engine | Q1 Q2 Q2b Q2c Q3 Q3b Q3c Q3d Q4 Q5 Q5b Q5c Q6 Q7 Q8 Q8b Q9 Q9b Q10 Q10b Q11 Q11b Q12 Q13 Q13b Q14 Q16 Q16b Q16c Q16d Q15 | 31 |
| Sequences beyond the six | N1 N1b N1c N2 N2b N3 N3b N4 N4b N5 N5b N5c N6 N6b N6c N7 N7b N8 N8b N9 N9b N10 N10b N11 N11b N11c N12 N12b N13 N13b N14 N14b N14c N15 N15b M1 M2 M2b M3 M3b M4 | 41 |
<!-- validation table: end -->

"Independent" means no code shared with the function under test. The references were written by the authors of the
code: the rows show that it computes the stated equations, not that they describe a scanner.

Group `engine` shows:

- For the hard pulse, and for `se` and `ir` through the slice, block list and engine agree to rounding.
- Where the engine interpolates over the flip angle (`spgr`, `afi`, every selective pulse), rows Q3b, Q4, Q5c and
  Q9b measure the difference; the core solves every column exactly.
- For `spgr` and `afi` the engine treats a slice column as a hard pulse of the column's flip angle, which equals the
  full rotation (Q3d). For `bssfp` that is an approximation: Q11b measures it, [limits.md](limits.md) declares it.

## 10. Speed

`python -m mrgym.core.validate --speed` prints seconds per sequence, stepped and solved periodically (machine
dependent). Sequences without a gradient between their pulses take hundredths of a second; an echo train grows
roughly with the square of its length; RF-spoiled sequences with a spoiler take about a second.

## 11. How the console uses the core

**One registry.** `scanner/console.py::REGISTRY` holds one entry per sequence: parameters, the timing rule, the
sampling plan, where the amplitude comes from (`serves`: "closed form" or "core") and the block list of a realised
protocol (`core.library.served`).

**The six stay closed forms.** Their block lists run in shadow: rows J1 to J6
of `mrgym validate --group core` solve each with `core.periodic` and compare with `Engine.amplitudes`.

**A console offers what its card lists.** `console.offered(exam)`: the six, plus the sequences named by the world
spec key `console_sequences` (a list or "all"). A card without the key is the console of the six. The tools
(`envs/scanner_env.py`) follow the card: the schemas of `plan` and `scan`, the topics of `scanner_info`, the
refusals. `Scanner/T2Echoes-v0` has such a console and lists `mese`. The agent's manual for these sequences is the
[supplement of the scanner manual](../../src/mrgym/scanner/datasheet_core.md).

**Amplitudes** (`scanner/served.py::table`), per tissue class on nodes of the transmit scale:

| Sequence | Block list | How it is solved | Rows |
|---|---|---|---|
| `fse`, `mese` | `library.fse` / `mese`: a 1 ms crusher either side of every refocusing pulse, one more as the spoiler of the repetition, diffusion across them, an ideal spoiler of what is transverse at the end | reduced to the refocusing flip angle (below), with the gratings that survive the repetition | J7 to J11, J19 to J24d, J44 to J46 |
| `dwse` | `library.dwse`: the lobes with their shape moments, a spoiler on a second axis | the same reduction, a train of one echo | J31 to J36, J15, J15b |
| `megre` | `library.spgr`; the readout stage reads the echoes | `core.periodic`: ideal spoiling in every slice column, the departure from it on 16 flip-angle nodes | J25 to J30 |
| `satrec` | `library.satrec`: saturation, one pulse, ideal spoilers | `core.periodic` on every slice column | J41 to J43 |

**An echo train reduces to one angle.** With equal delays and equal crushers either side of every refocusing pulse,
a refocusing rotation (a, b) acts as the hard pulse of flip angle θ = 2 asin|b|. The response of a train of n echoes
is a polynomial of degree ≤ n in cos θ, so n + 1 Chebyshev points give it exactly; the periodic state of a column is
one dense solve. Rows J8 (`periodic`, method carry), J9
(the isochromat ensemble), J20 (the phase graph of the design layer) and J46 (a prepared train) check it. A train
whose refocusing rotation changes from echo to echo is solved on every column instead.

**What is not carried.** The transverse magnetisation at the end of the repetition is set to zero
(`library.Tail(dephased=True)`): its return depends on the off-resonance of the voxel, which the amplitude does not
hold (row J24d; [limits.md](limits.md)). `served.carry_of` keeps a grating along z when
relaxation and diffusion leave at least `CARRY_TOL` = 1e-3 of it, up to 16 orders (rows J23b, J24b, J24c: the cut
costs at most 1e-3).

**Images whose amplitude changes from line to line** (`served.form_lines`). The amplitude table is factorised into
a few terms, one coefficient image each; the rank keeps the truncation under 0.05 standard deviations of the
receiver noise of one k-space sample at 64 averages. Rows J12 to J14 check the samples and the truncation, J16 and
J17 the T2 blurring of `fse`.

**Seconds per scan** are measured by `mrgym timing` and listed in one place, the table of
[getting-started.md](../getting-started.md#7-physics-checks-and-speed): an echo train costs several times a `se` scan.

An engine keeps the amplitude tables of its last 6 protocols: a scan that changes only the geometry does not solve
again. The console refuses, with the reason, `fse` and `mese` beyond 32 echoes or matrix 256 and `megre` beyond 16
echoes.

**In the library, not served, and what each would need.**

- `mprage`, `t2prep`: a timing rule, a sampling plan, and `form_lines` for a gradient echo.
- `ir` with an inversion that depends on T2 (a known difference of [measured.md](measured.md)): relaxation during
  a pulse.
- `mt_spgr`: a saturation pulse in the timing and the RF power, and its direct effect on free water
  (`tissue.mt_table` holds two-pool numbers; the console does not read them).
- `dess`, `spgr_lobe`: the flip-angle nodes of `megre`. `steam`: a timing rule and crushers on a second axis.
- The six on the core: every served number would move at 1e-12 or more; that needs a new engine version.
