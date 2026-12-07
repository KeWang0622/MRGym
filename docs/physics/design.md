# The design layer: pulses, gradient programs, block lists

`mrgym.design` simulates an RF pulse, a gradient program or a block list that somebody designed, and checks it
against hardware limits. It holds no state. Who uses it: the design tools and the `rfscan` sequence of
`Scanner/RFPulse-v1`, the signal core (`mrgym.core` takes its rotations and pulses from here;
[core.md](core.md)), and the console for its diffusion lobes. Conventions shared with the scanner:
[physics.md](../physics.md#conventions). Papers are named in the module docstrings.

## 1. What each module computes

Units at every interface (`units`): time ms (raster 0.01 ms), B1 µT (complex), gradient mT/m, slew T/m/s, position
mm, frequency Hz, k cycles/mm, b s/mm², RF energy µT² ms.

| Module | Computes |
|---|---|
| `rotation` | Cayley-Klein parameters (a, b) of any complex B1(t) under any gradient G(t), for arrays of positions, off-resonances and B1 scales. A raster sample is played as `split` (a hard sub-pulse between two halves of the precession, the engine's model) or `piecewise` (one rotation about the effective field). `bloch` adds T1 and T2 during the pulse |
| `pulses` | generators: windowed `sinc`; Shinnar-Le Roux (`slr`, `slr_flip`: excitation, refocusing, inversion, saturation); `minphase` (minimum-phase equiripple pulse for a flip-angle mask); `sech` (adiabatic inversion); `control_points` (at most 64 complex points); `verse` (variable-rate rescaling under peak-B1, gradient and slew limits). `Pulse.record`: duration, peak B1, energy, B1rms over a stated TR, flip angle, bandwidth, slice gradient, rephasing area |
| `profile` | figures of merit of a slice profile (width, ripples, transition, out-of-slice fraction, phase), a mask check that names the first violated band, the floors of section 4 |
| `bound` | the proven lower bound on the duration for a flip-angle mask (section 4a) and the pulse that reaches it |
| `hardware` | the transmit chain: what is played when a design meets a transmit scale, an amplifier, a late gradient and an off-resonance |
| `tool` | a design as an agent makes it: a generator call with a few numbers, each with a unit and a range; `facts`, `summary`, `simulate`. A refused value names the parameter and the nearest valid one |
| `sequence` | echo signals of a typed block list by a time-stepping extended phase graph with T1, T2 and diffusion |
| `gradients` | a program of at most 32 vertices per axis; moments 0 to 4, k(t), b-value and b-tensor, ∫G² dt; amplitude, slew and a stimulation figure per raster sample; the shortest trapezoid (closed form) and the shortest lobe with given moments (linear programme with a certificate) |
| `store` | immutable design records under the first 12 hexadecimal digits of the SHA-256 of their canonical form |

## 2. Conventions

- **Rotation.** Right-handed, by the angle φ about the unit axis n: `a = cos(φ/2) − i n_z sin(φ/2)`,
  `b = −i (n_x + i n_y) sin(φ/2)`. A real positive B1 turns +z towards −y, so `Mxy = −i sin(flip)`; a B1 of phase p
  turns about (cos p, sin p, 0). This is the convention of `scanner/rf.py`.
- **Precession and the sign of a gradient.** A spin with off-resonance Δf at position r under the gradient G gains
  the phase `+2π (γ G·r + Δf) t`. The sign of a gradient is the sign of the frequency it gives a spin at positive
  r, and `k(t) = γ ∫ G dt` enters the phase as `+2π k·r`.
- **Time zero.** A sample covers its own interval; the rotation runs from the start of the first sample to the end
  of the last. A rephasing lobe is a rotation about z by its area. Gradient programs start at t = 0 and moments are
  taken about a time the caller states.
- **Sequences.** A pulse of flip angle α and phase p gives `F_0 = −i exp(i p) sin α` from equilibrium. `readout`
  multiplies by +i by default, so that the signal of a pulse about x is real and positive, as the engine reports it.
- **Agreement with the engine.** Rows D4, D5, D5b and P1 compare rotations, sub-pulse weights, peak B1, energy and
  slice gradient with `scanner/rf.py` and `console.py` for every console pulse (the designed `sinc` that equals a
  console pulse of `slice_mm` has the thickness `slice_mm / rf.fwhm_factor(tbw)`); E6b to E9 and E11 compare the
  phase graph with the engine's signal models. The signs are pinned by D1 and `tests/test_design_rotation.py`.

## 3. Formed physics and declared models

Formed (they follow from the Bloch equations and Fourier analysis; section 5 checks the code against them): the RF
rotation; relaxation during a pulse by symmetric operator splitting; the Shinnar-Le Roux transform and its inverse;
the hyperbolic-secant solution; the extended phase graph with T1, T2 and free Gaussian diffusion; gradient moments,
k-space, b-tensor; amplitude and slew of a waveform; the closed-form trapezoid; the linear programme for a lobe.

Declared (a choice or a fit):

- **Stimulation figure** (`gradients.pns_percent`): the rectangular strength-duration law that IEC 60601-2-33 uses
  for whole-body gradients, as reproduced in the open literature; the standard itself was not read. A price for
  fast switching, not a safety statement.
- **Heating figure** (`gradients.heating`): ∫G² dt, proportional to the resistive loss of an ideal coil.
- **D∞** (`pulses.dinf`): an empirical fit for the transition width of an equiripple filter; `slr` starts from it
  and adjusts the transition until the filter meets both ripples (row P4).
- **Hardware limits** (`gradients.Hardware`): numbers of a record; `Hardware.console()` reads the virtual scanner's.
- **Ideal spoiler** (`sequence.spoil`): sets all transverse states to zero. A real spoiler is a `gradient` block.
- **The transmit chain** (`hardware.Chain`): a transmit scale; the amplifier law `a / (1 + (a / A)^6)^(1/6)` (Rapp's
  model of a solid-state amplifier, not a measurement); a delay of the slice gradient against the RF, taken per RF
  sample as the mean of the delayed gradient; an off-resonance. The verifier, the scan `rfscan` and the `simulate`
  tool all call `hardware.rotate`. `tests/test_rf_pulse.py` holds it against an integration of the Bloch equations
  by a general-purpose solver (2e-7 on Mxy and Mz).

## 4. The bounds

`profile.duration_bound_ms` is the larger of two floors for a pulse that turns every spin of a frequency band by at
least a given angle under a peak-B1 limit.

- **The hard-pulse floor.** A product of rotations cannot turn a vector further than the sum of their angles, so
  `duration ≥ flip / (2π γ s B1max)`, s the transmit scale. A theorem for one transmit channel, any gradient
  waveform, any off-resonance, the amplifier law (it only lowers B1) and both models of a sample; no relaxation.
- **The energy floor.** In the hard-pulse model under a constant gradient, Jensen's formula for the Shinnar-Le Roux
  polynomial A bounds the sum of `−ln cos(θ_j / 2)` from below by an integral over the profile, and the energy is
  at most `B1max² × duration` (docstring). It is not tight (row F5) and does not hold for a variable-rate pulse, for
  which the hard-pulse floor and `profile.variable_rate_floor_ms` apply.

A design that beats a floor means the floor or the simulator is wrong; rows F4 to F7 test this on every generator.

### What was tried for a tighter bound

For a chain played in the `piecewise` model no proven bound tighter than the hard-pulse floor is known. The first
design task (`Scanner/RFPulse-v0`, not in this repository) therefore compared the delivered duration with a stated
reference search and said so; `Scanner/RFPulse-v1` plays the `split` model, for which section 4a proves a bound.
The floor stays the line below which a delivered design is an engine defect.

| Candidate | Statement | Status |
|---|---|---|
| hard-pulse floor | flip angle ≤ 2π γ × transmit scale × B1 limit × duration | theorem; 3 to 18 times below the reference search on about 70 instances of the three levels |
| slope of the profile | for n hard sub-pulses under a constant gradient, \|dθ/dψ\| ≤ n − 1 (ψ the precession per sample; Bernstein-Szegő on −cos θ) | proven for the hard-pulse model; looser than the floor (0.06 ms against 0.10 ms for 30° over 5 mm, transition 0.2). `tests/test_design_hardware.py` checks the inequality; no code uses it |
| the mask as a linear programme | \|B\|² is linear in the autocorrelation of the sub-pulses | a certificate for one sample spacing only; section 4a adds the step that covers every gradient, for the `split` model |

## 4a. A proven bound on the duration for a flip-angle mask (`bound`)

`Scanner/RFPulse-v1` compares the duration of a delivered pulse with a bound, not with a reference. The statements
in full are in the docstring of `design/bound.py`; `tests/test_design_bound.py` holds the code against them. The code
of the proof was reviewed once, and three fixes made after that review were not reviewed again.

**The class.** `n` samples on one raster `dt`, played as hard sub-pulses (model `split`) under one constant slice
gradient `G ≤ G_max` that the design chooses. With `ψ = u z + 2π f dt`, `u = 2π γ G dt`, the rotation of a spin at
position `z` has `|b|² = P(ψ)`, a trigonometric polynomial of degree at most `n − 1` with `0 ≤ P ≤ 1`. A transmit
scale, an amplifier law, an off-resonance, and a gradient that is late by a constant time while its plateau outlasts
the pulse, do not leave the class. A variable-rate pulse and the `piecewise` model are not in it.

**The mask**, on the flip angle `θ = 2 asin √P`: `θ_lo ≤ θ ≤ θ_hi` for `|z| ≤ z_in`; `θ ≤ θ_out` for
`z_out ≤ |z| ≤ π/u` (half the repeat distance of the profile); free between. The verifier looks at finitely many
positions (`bound.positions`): in the slice a grid that contains `±z_in`, at most `2η / ((n − 1) u)` apart
(`η = 0.002` rad); outside a grid from `z_out` to `π/u`; and, for a pulse shorter than the bound, the positions of
the certificate of the cell that holds its `u`.

1. **One mask on the circle** (`Certificate`, `check`). `n + 1` points in the two bands and signed weights whose
   weighted sum of `P` is the same for every polynomial of degree `n − 1`, while the mask forces that sum lower: no
   polynomial meets the mask at those points. Rounding is charged against the margin; a certificate counts when
   more than `1e-9` is left.
2. **Every gradient** (`cover`). Below `u = (θ_lo − θ_out) / ((n − 1)(z_out − z_in))` the transition is impossible:
   `|dθ/dψ| ≤ n − 1` (Bernstein-Szegő, a classical theorem, tested numerically here). Above it the axis is covered
   by cells; the mask of a cell, weakened to the pass edge of its lowest `u` and the stop edge of its highest, is
   implied by the mask of every `u` in it, so one certificate holds for the cell.
3. **RF limits** (`gradient_cap`). Jensen's formula for the polynomial `A` bounds the sum of `−ln cos²(θ_j/2)` from
   below by an integral over the profile; the peak limit and the energy limit (`B1rms² × TR`) bound it from above.
   Both cap `u`.

**The bound** (`duration_bound`). `N*` is returned only when, for `N* − 1` samples, statements 1 to 3 leave no
gradient. A shorter pulse is a pulse of `N* − 1` samples with zeros appended, so it violates a limit or fails the
mask at a position the verifier evaluates. The limits and the raster enter `2e-7` wider than stated, so a pulse the
verifier lets through its limit checks is a pulse the theorem speaks about. **Not covered:** the refocusing
requirement of the task (it can only remove pulses; the built pulse meets it, row B6), relaxation during the pulse,
the `piecewise` model.

**How tight.** `python -m mrgym.design.bound` builds, for 54 specifications at 32 mT/m, the `minphase` pulse of exactly
`N*` samples and plays it on the verifier's positions: <!-- tightness: begin -->built / bound in samples: smallest 1.000, median 1.000, largest 1.000 (54 of 54 specifications reach the bound exactly; bounds of 33 to 105 samples, each with 6 to 21 certificates; refocused signal of the built pulses 0.993 to 0.999).<!-- tightness: end -->
The RF part is not tight: the built pulse has 1.2 to 1.7 times the energy the argument accounts for, so on a
scanner whose RF power limit binds, the shortest known pulse stands that much above the bound
(`envs/results/Scanner-RFPulse-v1.factors.json` holds the measured ratios).

**How long.** `equiripple_b` refuses a pulse whose free band is wider than `bound.MAX_FREE_BAND` = 6 spacings
`2π/n`. That width, `n u (z_out − z_in) / 2π`, is tbw × transition of the `minphase` call: the time-bandwidth product
of the transition. The shortest pulses of the masks of `Scanner/RFPulse-v1` have 1.1 to 1.4 of it. A pulse that is
longer at the same gradient fits the two bands ever more closely, until the arithmetic no longer resolves the fit.
From a product of about 3 on, `scipy.signal.remez` raises for a growing share of calls and `best` starts from
`numpy.linalg.lstsq` instead. The error of that start, in units of the tolerances, was 9e-6 at a product of 5, 3e-7
at 6, 1e-8 at 7 and 5e-10 at 8 (medians over 28 to 35 calls of up to 2000 samples; up to 400 at 8). From about 4 on
a growing share of calls is refused because the start shows no `n + 1` alternations ("no profile found"): every one
of the 218 calls tried above 5.5 and up to 7.1. From about 7.2 on the error of the start is rounding noise, which
differs in the last bits with the number of BLAS threads and with the build of the linear algebra library; the
exchange found its alternations in the noise or not, and levelled a polynomial that stayed between 0 and 1 in the
free band or not. Of twelve calls of 1000 to 2000 samples with products of 7.2 to 16.8, a process with one BLAS
thread built all twelve and the same package with two threads three; another numpy and scipy built six, and none
with two threads. Measured at 1, 2 and 4 threads on numpy 2.2.6 with scipy 1.15.3 and on numpy 2.5.5 with scipy
1.18.1: the six settings agreed on built or refused in all 806 calls tried up to a product of 7.1 (671 of them up
to 6), and in 61 of 130 above. The limit is formed from the arguments of the call and is the same everywhere
(`tests/test_minphase_free_band.py`). Below it the bytes of a built waveform are still not the same everywhere.
Of 1,357 calls with products up to 5.5, built on the two stacks at one and at two threads, 283 gave the same bytes
on all four. Where the exchange started from `remez` (1,050 calls) the waveforms differed by at most 3e-7 of the
peak. Where it started from the least-squares fit (307 calls) they differed by up to 3e-4: nine calls above 1e-5,
all of them pulses of 1,200 to 2,000 samples at a product of 3. A scan that played the pulse with the largest
difference replayed on the other stack within the replay tolerance, not bit for bit (fingerprint off by 8e-5 of
its largest block; the tolerance is 1e-4). (The package asks for one BLAS thread when it is imported; that reaches
numpy only when the package is imported before numpy.)

## 5. Validation

`python -m mrgym.design.validate` runs the rows below and exits with status 1 if one fails; `--markdown` prints each
with its quantity, its closed form or independent method, the largest error and the tolerance.
`tests/test_design_validate.py` asserts that all pass and that the rows listed here are the ones the command prints.
The references were written by the authors of the code: the rows show that the code computes the stated equations,
not that the equations describe a scanner.

<!-- validation table: begin -->
| Group | Rows | Number |
|---|---|---:|
| RF rotation | D1 D2 D3 D3b D4 D5 D5b D5c D6 D7 D7b D8 D8b D9 D10 D10o D10b D10bo D11 D12 D13 | 21 |
| Pulse generators | P1 P2 P2b P3 P3b P4 P5 P6 P6o P7 P7b P7c P8 P8b P9 P9b P9c P9d | 18 |
| Profile figures and bounds | F1 F2 F3 F4 F5 F6 F6b F7 | 8 |
| Sequences (extended phase graph) | E1 E2 E3 E4 E4b E4c E5 E6 E6b E7 E7b E8 E9 E10 E10b E11 E12 E13 | 18 |
| Gradient programs and limits | G1 G2 G2b G3 G4 G4b G5 G5b G6 G6b G7 G8 G9 G9b G9c G9d | 16 |
| The duration bound | B1 B2 B3 B4 B5 B6 B7 B8 B9 B10 B11 | 11 |
<!-- validation table: end -->

## 6. Limits

- **B1 inside a pulse** is one scale per isochromat: one transmit channel, no spatial pattern beyond that scale.
- **Gradients are ideal** apart from the one delay of the transmit chain: no eddy currents, no concomitant field,
  no amplifier bandwidth. A variable-rate pulse is therefore better here than on a system whose gradient cannot
  follow it.
- **Profiles are one-dimensional**, along the direction of the gradient.
- **One pool** in `sequence`: no magnetisation transfer, no exchange, no flow, no T2'; diffusion is free and
  Gaussian. The signal core adds a second pool and T2' ([core.md](core.md)).
- **Pulses in a sequence are instantaneous.** `sequence.rf_pulse` takes the rotation of a designed pulse; its
  duration is not added to the timing, and relaxation during it is available only through `rotation.bloch`.
  Rephasing lobes are rotations by their area: no time passes in them.
- **Equiripple Shinnar-Le Roux designs on a fine raster** can carry their largest B1 in the first and last samples;
  the record shows the peak.
- **Variable-rate rescaling with a slew limit** always meets the limits but is not always the fastest schedule
  (docstring); it does not design the ramps around the pulse.
- **Design ids** are stable against rounding noise, not against a value on a rounding boundary; they were not
  compared between machines.
- **The limits check** does not rotate logical axes to physical ones, and checks the slice-select gradient of a
  pulse without the ramps around it.
- **The transmit chain** is a declared model: one scale, one memoryless amplitude law, one delay. No phase
  distortion, no memory, no relaxation during the pulse.
- **Not done**: root-flipped and multiband pulses, a duration bound for the `piecewise` model or for variable-rate
  pulses, a time-optimal variable-rate design with gradient ramps, export to a sequence file.
