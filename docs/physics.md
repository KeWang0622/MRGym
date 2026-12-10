# Physics

The virtual scanner computes a stated set of equations. This page says which, in what units and signs, how the code
is checked against them, what they leave out, and how the result compares with real scanners.

## What is modelled

| Piece | What it computes | Code (`src/mrgym/`) | Reference |
|---|---|---|---|
| Hidden world | one 2D slice on a fixed master grid: tissue classes (proton density, T1, T2, T2', diffusion coefficient); off-resonance, transmit and receive fields; system errors | `scanner/world.py`, `anatomy.py`, `tissue.py` | [scanner manual](../src/mrgym/scanner/datasheet.md); [limits](physics/limits.md), blocks 6, 10, 14, 15 |
| Signal models | `spgr`, `afi`, `se`, `ir`, `bssfp`, `epi` per tissue class at the actual flip angle; the RF-spoiled steady state by extended phase graphs | `scanner/signal.py`, `epg.py` | [validation](physics/validation.md), rows S |
| Slice selection | the console's windowed-sinc pulse, its rotation at every height through the slice, the signal summed over that profile | `scanner/rf.py` | validation, rows R; limits, block 1 |
| Image formation | the Fourier integral of the world for a 2D Cartesian readout or single-shot EPI: wrap-around, ringing, fat shift, off-resonance displacement, decay during the readout, noise, partial Fourier | `scanner/kspace.py` | validation, rows K; limits, blocks 5, 5a, 9 |
| Console | protocol in; realised protocol, timing, scan time, limits and header line out; never any signal | `scanner/console.py` | validation, rows C; limits, blocks 12, 13 |
| Core sequences | a sequence as a list of blocks, evaluated by an isochromat ensemble, by extended phase graphs and as the fixed point of one period; serves `fse`, `mese`, `megre`, `dwse`, `satrec` on a console whose card lists them | `core/`, `scanner/served.py` | [core](physics/core.md); limits, blocks 3a, 8, 8a, 8b |
| Design layer | RF pulses, gradient programs and block lists against hardware limits; a proven lower bound on pulse duration. The sequence `rfscan` plays a stored design | `design/`, `scanner/rfscan.py` | [design](physics/design.md) |
| Phantoms and QA | the ACR phantom and the NIST plate; the ACR tests measured on images of the scanner; the fault x test matrix of `mrgym qa acr` | `scanner/anatomy.py`, `qa.py` | [phantoms](physics/phantoms.md) |

Research libraries that no scan uses (coupled spins, RF fields, receive arrays, volume worlds, 3D fields) are kept
outside this repository until the scanner uses them.

## Conventions

Read this before comparing an image, a phase or a field map with another tool. Source comments and one validation row cite
this table as "conventions.md, section 5": the rows *Off-resonance*, *RF spoiling* and `bssfp` (phase and sign of the signal).

| Topic | Convention | Code |
|---|---|---|
| Units at the tools | times ms, scan time s, angles degrees, frequencies Hz, bandwidth Hz per pixel, lengths mm from the isocentre, phase rad in (-pi, pi]. Parameter names carry the unit (`tr_ms`, `flip_deg`). A relaxation time delivered in seconds is wrong by 1,000 | `scanner/console.py` |
| Units in `mrgym.design` | ms, µT (complex), mT/m, mm, Hz; k in cycles/mm; b in s/mm²; RF energy in µT²·ms | `design/units.py` |
| Gyromagnetic ratio | gamma / 2 pi = 42.577478518 MHz/T | `console.GAMMA_HZ_PER_T` |
| Fat | six peaks, the main one at -3.4 ppm from water | `tissue.FAT_PEAKS` |
| Axes | axial slice through the isocentre, B0 along z. Arrays are `[image, y, x]`. +x is the patient's left, +y posterior: displayed, +x points right and +y down | `scanner/anatomy.py` |
| Pixels | pixel `i` of an `n`-point axis is centred at `centre + (i - n // 2) x FOV / n` | `session.pixel_positions` |
| Field of view | `centre_y_mm`, `centre_x_mm` move it; `rotation_deg` turns it about its centre (rows run from +y towards +x). Regions are circles in patient coordinates | `session.pixel_grid` |
| Encoding | `S(k) = sum of m(r) exp(-2 pi i k·r)`, k in cycles/mm. `pe_dir` names the phase-encoded image axis. The readout is sampled at twice the matrix and band-filtered: it does not fold, the phase direction does | `scanner/kspace.py` |
| Off-resonance | Δf > 0 precesses faster than the reference and gains positive phase: a gradient echo carries `exp(+2 pi i Δf TE)`, a spin echo none at its centre. For a tool with the opposite sign, conjugate the phase image | `kspace.Engine.kspace` |
| Displacement | a spin at Δf appears `-ro_polarity x Δf / bandwidth_hz_per_px` pixels along the readout; in `epi`, `-pe_polarity x Δf x echo spacing x lines` pixels along phase | `scanner/kspace.py` |
| RF spoiling | pulse `j` has the phase `Φ j (j + 1) / 2`, Φ = `rf_phase_increment_deg`; `afi` counts raster positions of length TR1 | `scanner/epg.py` |
| `bssfp` | `phase_cycle_deg` is the RF phase advance per pulse; dark bands at Δf = (m + `phase_cycle_deg` / 360) / TR | `signal.bssfp` |
| Times | between centres of pulses and echoes, rounded up to a 0.01 ms raster: use the realised values. `afi`: `tr_ms` is TR1, TR2 = `tr_ratio` x TR1. `bssfp`: TE = TR / 2 | `scanner/console.py` |
| Flip angle, B1 | `flip_deg` is nominal, at the slice centre. B1 = actual / nominal angle: a smooth pattern times one transmit-gain error per session; the adiabatic inversion and the fat saturation do not scale with it | `kspace.Engine.b1` |
| Image scale | pixel = transverse magnetisation per unit M0 x proton density x `slice_mm` x receive profile, whatever the matrix, field of view or bandwidth | `kspace.Engine.recon` |
| Noise | per k-space sample, real and imaginary parts each with standard deviation `sigma0 x sqrt(2 x matrix x bandwidth / averages)` | `kspace.Engine.acquire_kspace` |
| T2* | `1 / T2* = 1 / T2 + 1 / T2'` | `signal.t2star_ms` |
| Core and design | rotations are right-handed, by φ about the unit axis n: `a = cos(φ/2) - i n_z sin(φ/2)`, `b = -i (n_x + i n_y) sin(φ/2)`. A hard pulse of angle α and phase p takes +z to `Mxy = -i exp(i p) sin α`. A gradient block of +n cycles gives the spin at x the phase `+2 pi n x` | `core/operators.py` |

## How it is checked

| Command | What it compares | Size |
|---|---|---|
| `mrgym validate` | the scanner against an analytic formula or a calculation written separately from the engine | 135 rows by `--group`: 18 `signal`, 15 `rf`, 37 `encoding`, 9 `console`, 56 `core` (the core behind the console). The test suite asserts that all pass |
| `python -m mrgym.core.validate` | the three evaluators against each other; the served sequences as block lists against the engine's numbers; the others against independent checks | prints the rows; summary in [core](physics/core.md) |
| `python -m mrgym.design.validate` | every function of the design layer against a closed form or an independent computation | prints the rows; summary in [design](physics/design.md) |
| `python tools/golden.py --check` | scan data and task snapshots against stored digests: data must not move under an unchanged engine version | `tests/golden/` |
| `python tools/external/run_all.py --check` | the scanner against things it shares no code with | [external](physics/external.md) |
| `python tools/measured/run_all.py --check` | public phantom sessions on real scanners against the engine | [below](#against-measured-data) |
| `mrgym validate --perturb <id>` | whether a simplification can change a scored answer: a task's reference policy re-scored under perturbed physics | the task's card |

Three external rungs. L1: the scanner's equations solved by separately written isochromat Bloch
integrators. L2: another group's code (stored values of the phase-graph simulator sycomore). L3: published
operating points and biases, and closed forms from the literature.

These establish that the scanner computes the equations it states, to the bounds listed; most references were
written by the same authors, and the rows say so. They do not establish that the equations describe a real scanner.
Not checked against anything external: the Nyquist-ghost model of `epi`, fat saturation, the diffusion model itself.

## What is simplified

The full list, with sizes where a command prints one: [limits](physics/limits.md). The numbers are its blocks.

- **Slice selection** (1): independent columns through the slice, one pulse shape.
- **Steady state** (2): every line is served at the periodic steady state; no transient.
- **Spoiling and diffusion** (3, 3a): instantaneous pulses; diffusion is free, isotropic, one coefficient per class.
- **One slice, one channel** (4, 5, 5a): an axial slice through the isocentre, one receive channel, white Gaussian
  noise; partial Fourier is reconstructed by homodyne detection.
- **Tissue** (6, 14): piecewise-constant classes, schematic anatomy; values that are not citation-grade.
- **Motion** (7): a line modulation of one tissue class.
- **Echo trains** (8, 8a, 8b): only on a console that lists them, and idealised; in `se` and `ir` what the crushers
  dephase is gone for good.
- **EPI** (9): single shot, flat-top sampling, a ghost from one constant gradient delay.
- **Fat saturation** (9a): a band with one efficiency, acting on the longitudinal magnetisation.
- **Fields** (10): schematic off-resonance, a closed-form transmit pattern, no automatic shim.
- **`bssfp`** (11): steady state only; fat is a single line inside it.
- **RF power and timing** (12, 13): the header's SAR is B1rms squared against a limit, not W/kg; minimum TE and TR
  come from a short list of lobes.
- **Noise level and system errors** (15) are choices, drawn per session.

Out of scope: magnetisation transfer and exchange in a served sequence, restricted or anisotropic diffusion, flow
and perfusion, eddy currents, parallel transmit, vendor pulses and filters.

## Against measured data

[Measured](physics/measured.md) puts public phantom sessions on real scanners next to the engine's model of the same
protocol: 9 scanners with the ACR phantom, 34 T1 maps of the NIST plate from the ISMRM 2020 challenge, 24
acquisitions of a fat-water phantom, a gel sphere, the NIST T2 plate from raw k-space. The rows compare region
signals, fitted values and image statistics. No image of the console's sequences has been compared pixel by pixel
with a scan of the same object, and no tissue in a body has been compared at all.

- **Where it agrees:** 37 of 37 rows with a tolerance pass, among them inversion-recovery T1 on the NIST plate,
  two-angle T1 on a 2D slice, T2 from a multi-echo spin echo, the echoes of the fat phantom, and diameter and
  ghosting of the ACR phantom. 19 of the 37 hold a signal or image of the engine against a measured or published
  number; the others test the shape of a curve (6), a table or declared value of the package (7), the analysis
  code (2) or the engine against itself (3): [what the rows compare](physics/measured.md#what-the-rows-compare).
- **Where it does not:** 23 rows are declared differences, numbers the engine is known to get wrong; the check
  fails when one grows. [Known differences](physics/measured.md#known-differences-from-measurement) says what would
  close each. Among them: no temperature; a default receiver noise too high for a 3 T head array; a console slower
  than product sequences (TE +7 to +66 %, TR +8 to +41 %); one receive channel, so the shading has the wrong sign
  for an array; phantoms too uniform, too well centred and too alike from system to system.

## References

The papers and data sets behind the models and the checks: [references](physics/references.md).
