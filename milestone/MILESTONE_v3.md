# Milestone v3.1: Hunting the best ticket via Physics

*A 3-D wave simulation of the Concertgebouw Main Hall at every ticketed seat. Inspired by Fermioniq's Sofia.*

Concert: Klaus Mäkelä conducts Beethoven's Symphony No. 7, and Lisa Batiashvili plays Sibelius' Violin Concerto.
Royal Concertgebouw Orchestra, 27 and 28 January 2027.
Tickets: https://tix.concertgebouworkest.nl/en/buyingflow/tickets/51859/111543/

Status: frozen on 9 Dec 2026.

## What was done

- **Seats.** The orchestra's public seat-plan SVG and taken-seats list for event 111543 were parsed into 1,954
  ticketed seats, each with section, row, number, price zone and availability. The plan was read on 8 Dec 2026.
- **Hall.** The hall is a 44 × 28 × 17 m box with stage, risers, podium benches, side and rear balconies, organ
  case, and an absorbing layer for the seated audience. Heights are estimates.
- **Solver.** The pipeline goes SymPy → generated NVIDIA Warp kernels: staggered-grid acoustics with semi-implicit
  damping.
  - 9 instrument groups, one impulse response each.
  - Recorded at all 1,954 ear positions: pressure and, from v3.1 on, all three particle-velocity components.
- **Runs.**
  - The final run: 6.25 cm grid (85.8 M cells, simulated up to 686 Hz) on a Colab T4.
  - The grid-convergence run: 12.5 cm grid (343 Hz), same hall.
- **Metrics per seat:** G, C80, D50, LF, EDT, T20, colouration, section balance (MIX) and soloist balance (BAL).
  These feed a stated rank-based score, giving the best seat per price zone and a value frontier.

## v3.1: fixes after external review

A reviewer reported four problems in the published v3 page. Each was checked against the data before it was
fixed.

| # | Report | Checked | Cause found | Fix |
|---|---|---|---|---|
| 1 | LF > 1, with 70× jumps between neighbouring podium seats, which lifted row-0 seats into the top 10 | Confirmed: 69 seats with LF > 1; podium LF alternates 0.03 / 1.3 | Three causes. (a) Neighbouring seats' absorbing patches overwrote each other's floor height, so on the sloped podium some ear cells sat inside the σ = 2700 s⁻¹ layer, where velocity is crushed, and others did not. (b) The orchestra's damping box also covered the podium benches up to 1.3 m, above ear height. (c) "Lateral" was the hall's Y axis for every seat, which is wrong for side-facing and row-0 seats | Overlapping patches keep the lowest floor; the orchestra layer stays off the benches; vx, vy, vz are recorded, and LF uses each listener's own left–right axis (perpendicular to the line to the conductor). At 6.25 cm, no ear cell or adjacent velocity face is damped any more (before: 147 receivers) |
| 2 | The worst seat is a double-bass source collision, not an acoustic dead spot | Confirmed: the second bass point (9.2, 21.4) sat on the Podium R bench, 0.35 m from an ear | The bass section was placed on the podium bench | Basses moved to (13.4, 21.0) and (12.2, 18.0) on the orchestra floor, at least 3.9 m from any seat. The closest any source now comes to a seat is 1.9 m |
| 3 | The decay panel never draws the selected seat's curve | Confirmed: only the hall median was exported | — | Per-seat Schroeder curves are exported for every explorer seat and drawn solid |
| 4a | 2.23 s calibration versus 2.43 s seat median | Confirmed, and worse than reported | The calibration fitted T20 on 1.6 s records. The same method on the 2.4 s records gives 2.67 s (125 and 250 Hz octaves), so the model rings about 20 % longer than the real hall (2.2 s), not "about 1 % long" | Reported plainly. The absorption had already saturated, so σ cannot fix it; wall and ceiling absorption is the proper fix (future work) |
| 4b | 0.0e+0 in the gate table | Confirmed | The site builder rounded to 4 decimal places | 4 significant figures (5.8e-14, 8.8e-6, 2.5e-15; G3 was 2.2e-15 on the v3 geometry, 2.47e-15 on the v3.1 rerun) |
| 4c | Wavefront player re-reads mask pixels every frame; the plan's step at the stage front looks like an artefact | Confirmed | — | Mask pixels are cached once; a labelled stage-front line is drawn |

## Results (v3.1, 6.25 cm, final)

| Price | Best seat on sale (8 Dec 2026) | Percentile | Best seat in the zone (any status) |
|---|---|---|---|
| €174.90 | Zaal front R, row 10, seat 13 | 90th | Zaal front L, row 13, seat 29 (97th) |
| €130.90 | Zaal front R, row 10, seat 4 | 99th | Zaal front L, row 7, seat 21 (100th, best in the house) |
| €97.90 | Zaal front R, row 4, seat 16 | 94th | Zaal front L, row 4, seat 40 (99th) |
| €59 | Zaal rear L, row 30, seat 38 (only seat on sale) | 66th | Zaal front L, row 0, seat 115 (99th) |
| €29 | none on sale | – | Zaal front L, row 0, seat 107 (96th) |

- **Top seats.** All of the top 10 are front stalls (Zaal front L/R, rows 6–8) at €130.90.
- **Seat to avoid.** Podium R, row 6, seat 10: the double basses dominate, at G +5.7 dB. With the basses moved,
  this is now a genuine verdict and not a source collision.
- **Price buys little sound.** Price and score have a rank correlation of only 0.13.
  - Among the zones with seats on sale, the €130.90 zone has the best median score (0.32); the €174.90 zone's
    median is −0.10.
  - The €29 zone has the highest median of all (0.63), because it is mostly front-stalls rows 0–3 and
    rear-stalls row 0. None of its seats were on sale.
- **What v3.1 changed.** The score's rank correlation with v3 is 0.84.
- **LF.** v3 reached 1.78 (69 seats above 1). In v3.1, Beethoven LF is 0.04–0.99 with no seat above 1;
  Sibelius LF is 0.03–1.17, with two seats still above 1:
  - Podium L, row 14, seat 35: 1.02.
  - Rear balcony L, row 3, seat 83: 1.17.

  Both ear cells and their 26 neighbours are undamped air with no solid face, so this is not the v3 sampling
  bug. The likely cause is real wave physics: a broadband (unfiltered) LF from one dominant point source (the
  soloist) can exceed 1 where the pressure is near a node and the particle velocity is large. ISO 3382-1 LF is
  defined in octave bands (125–1000 Hz), which would suppress this; switching to it is listed for v4.
- **Reverberation.** Median T20 / EDT, 125–500 Hz: 2.66 / 1.47 s for Beethoven and 2.57 / 1.57 s for Sibelius.
  The real hall is 2.2 s, so the model rings about 20 % too long.
- **Row 0.** The row-0 side seats include a few very high scorers, caused by strong reflections off the
  estimated side-balcony front. They are probably restricted-view seats.

### Grid convergence (12.5 cm vs 6.25 cm, compared in the same 343 Hz band)

| Metric | G | C80 | LF | MIX | colouration | EDT | T20 | score |
|---|---|---|---|---|---|---|---|---|
| Rank correlation (Beethoven) | 0.95 | 0.97 | 0.92 | 0.81 | 0.89 | 0.98 | 0.98 | 0.74 |

- The combined score over both programmes agrees at 0.81.
- Overlap between the two grids: 55 % of the top 10 % of seats and 68 % of the bottom 10 %.
- **Converged:** the €130.90 best-on-sale seat (100th → 99th percentile) and the €174.90 seat (94th on both).
- **Not converged:** the €97.90 seat (74th → 95th) and the €59 seat (27th → 67th).
- **Conclusion:** zone verdicts are robust; exact seat picks inside the top tier are not grid-converged.

### Compute

| | |
|---|---|
| 6.25 cm run | 85.8 M cells, 25,347 steps per group, about 14.2 min per group on a T4, 131 min in all |
| 12.5 cm run | 12,673 steps, about 50 s per group |
| Sources | 9 groups, one impulse response each, recorded at 1,954 seats (p, vx, vy, vz) |


## Limits

- The hall's heights, the seating plan of the orchestra and the instruments' radiation are modelled, not
  measured. Sources are omnidirectional, which flatters seats behind and beside the orchestra.
- The simulated band ends at 686 Hz. Audio above that is extrapolated, and the music is an original sketch,
  not the scores.
- The model's mid-band reverberation is longer than the real hall's (see 4a above). Absorption is a single
  damping number on the audience, and it saturates.
- Availability is a snapshot from 8 Dec 2026. Nothing was bought or reserved. This is not advice to buy.
- Verification gates:
  - G2 (box modes) fails at 0.5 m by one dispersion-shifted peak and passes at 0.25 m. Both are reported.
  - G0, G1 and G3 pass.

## After the Sofia-team review (9 Dec 2026)

Done:
- Corrected three claims: Sibelius LF is above 1 at two seats, the €29 zone has the highest median, and G3 is
  2.47e-15.
- From v3.2, impulse responses are stored with one float16 scale per seat, so a far seat's decay tail keeps
  full precision. The v3.1 archives use the old single scale and still load.
- Seat audio decodes in every browser: the RIRs were 2,058 Hz WAVs, below the 3 kHz minimum browsers decode,
  and are now written at 8 kHz.

### v3.2 prototype: surface-impedance boundaries (done, CPU-verified; not yet used for the seat ranking)

**What changed**
- **One SymPy term.** `dsl3.py` adds `-rho c^2 beta p` to dp/dt, where beta = Σ_f Y_f / dx over each air cell's
  closed faces. This replaces the rigid v·n = 0 on those faces with v·n = Y p.
- **Same lowering, no hand-written stencil.** `lower3.py` passes the term through the same Crank–Nicolson split
  it already uses for sigma, so neither the stencil nor the source coefficient dt / (1 + rho c^2 beta dt / 2) is
  hand-coded.
- **Hall model.** `hall3.build(surface={wall, ceiling, audience})` makes the seated audience solid 1 m blocks
  with absorbing faces. No damping touches the air, and at 6.25 cm no ear cell touches an absorbing face
  (checked: 0 of 1,954).
- **Backward compatible.** `surface=None` gives the v3.1 model, with G3 identical to the last digit.
- **Cost:** one extra float32 grid, 343 MB on the GPU at 6.25 cm.

**New gates (`results/gates3.json`, all PASS)**

| Gate | Check | Result |
|---|---|---|
| G0b | Energy identity with the boundary term; the term equals the face flux Y p² | exact (SymPy) |
| G3b | Reciprocity with impedance walls and seat blocks, f64 | 4.2e-15 |
| G4 | Discrete energy balance every step: E(n+1) − E(n) = −dt Σ beta p̄² dV, real hall, 1,500 steps | residual 2.4e-16 (f64), 2.7e-8 (f32); energy never rises |
| G5 | Normal-incidence reflection in a duct vs R = (1 − ξ)/(1 + ξ), ξ = 0 … 4 | error ≤ 4e-4 at 2.5 cm, falling 4× per halving where R ≠ 0 |

G5 limitation: the impedance acts on the cell next to the face, half a cell from it. So the complex R has an
O(k dx) error, visible at the matched point (ξ = 1):

| Points per wavelength | 32 | 16 | 8 |
|---|---|---|---|
| \|R\| at ξ = 1 | 0.05 | 0.10 | 0.20 |

For low-loss walls (ξ = 0.05) the error stays below 0.01, even at 8 points per wavelength.

The old gates G0, G1 and G3 pass unchanged. G2 at 0.5 m still fails exactly as in v3.1 (spurious peak at
19.44 Hz; it passes at 0.25 m).

**Calibration on the 20 cm grid** (CPU, 2 s records, median over 280 seats, stage-wide source; only the 63 and
125 Hz octaves fit below fmax = 214 Hz):

| Absorption model | T20 63 Hz | T20 125 Hz |
|---|---|---|
| volumetric σ = 900 /s (v3.1 model) | 2.84 s | 3.21 s |
| volumetric σ = 2700 /s | 2.75 s | 2.99 s |
| volumetric σ = 8100 /s | **3.04 s** | **3.15 s** (more drag, *less* absorption) |
| impedance, ξ_wall 0.005, ξ_aud 0.3 | 2.79 s | 2.86 s |
| impedance, ξ_wall 0.005, ξ_aud 1.0 | 2.27 s | 2.63 s |
| impedance, ξ_wall 0.01, ξ_aud 0.3 | **2.24 s** | **2.20 s** |
| impedance, ξ_wall 0.01, ξ_aud 1.0 | 1.73 s | 2.08 s |

- The volumetric drag saturates and then reverses, as the Sofia-team review predicted (the slab impedance grows
  as √(σ/ω)).
- The impedance model brackets the published 2.2 s and hits it at ξ_wall = 0.01 (random-incidence α ≈ 0.07)
  and ξ_aud = 0.3 (α ≈ 0.84).

**Not done yet**
- The mid-band (500 Hz) check, which needs the 6.25 cm GPU run (`SURFACE='{"wall":0.01,"ceiling":0.01,"audience":0.3}'`
  passes through `gpu_pipeline.py` unchanged).
- The re-survey of all seats.
- Frequency-dependent admittances. ξ is real (frequency-independent) here, and a real hall's audience
  absorbs more at mid frequencies than at 63 Hz.

### v3.2 GPU run: impedance boundaries at 6.25 cm (Colab T4, 9 Dec 2026, commit 9da5af3)

**Calibration** (T20 at 63 / 125 / 250 Hz; 2 s records, stage-wide source, 280 seats):

| Trial (wall ξ / audience ξ) | 63 Hz | 125 Hz | 250 Hz | 125–250 Hz mean |
|---|---|---|---|---|
| 0.01 / 0.3 | 2.25 s | 2.15 s | 1.94 s | 2.05 s |
| 0.01 / 1.0 | 1.80 s | 2.13 s | 2.02 s | 2.07 s |
| **0.007 / 0.3 (used)** | 2.58 s | 2.44 s | 2.13 s | **2.28 s** |

- Above 100 Hz the audience admittance barely matters (α_rand 0.84–0.91 either way), so the wall admittance
  was the knob. It was adjusted once, as agreed; a guard required 2.2 ± 0.1 s.
- Interpolating would give wall ξ ≈ 0.0085. That was not run.
- The 500 Hz octave does not fit below fmax = 686 Hz at 6.25 cm.

**Survey**
- 9 groups, 145 min on the T4.
- Seat-median T20: 2.17 s (Beethoven) and 2.12 s (Sibelius), against v3.1's 2.66 / 2.57 s.
- LF: maximum 0.92 (Beethoven) and 0.75 (Sibelius). No seat is above 1.

**Grid convergence (12.5 vs 6.25 cm, same band)**

| | v3.1 | v3.2 |
|---|---|---|
| Score rank correlation | 0.81 | **0.91** |
| Top-decile overlap | 55 % | **78 %** |
| Bottom-decile overlap | 68 % | **74 %** |
| Colouration ("rough") correlation | 0.71 / 0.64 | **0.93 / 0.95** |

Surface absorption converges much better than the damping layer did.

**The ranking moved**
- Rank correlation with v3.1 is 0.58, and only 40 % of the top-decile seats are the same.
- Front-stalls rows 0–3 fell from the 67th to the 43rd median percentile. The €29 zone median went from 0.63 to
  −1.05.
- Best seats on sale, by price:

| Price | Best seat on sale | Percentile |
|---|---|---|
| €130.90 | Zaal front L row 9 seat 39 | top of the hall |
| €97.90 | Podium L row 14 seat 35 | 97th |
| €174.90 | Zaal front R row 18 seat 16 | |
| €59 | Zaal rear L row 30 seat 38 | unchanged |

- Price–score rank correlation: 0.13.
- The absorption model is the largest single sensitivity of the result found so far. The row-0 caveat still
  holds: the best €59 and €29 seats are again row-0 side seats.

**Outputs**
- Analysis, convergence and site build ran on Colab, because the tunnel ran at about 60 KB/s.
- The raw impulse archives (1.05 GB, 18 `.npz` files) were copied to Google Drive, downloaded, checked against
  their SHA-256 sums (29 of 29 files OK) and installed in `results/c3d_v32_*/`. They are git-ignored because of
  their size; the checksum lists are committed.
- A local re-run of the analysis from those archives reproduces the Colab verdict exactly: every seat score is
  identical, and so are the top 10 and the best seat per zone.
- `results/c3d_v32_dx0.0625/` and `results/c3d_v32_dx0.125/` hold the verdict, manifest, calibrations and logs.
- The convergence result is in `results/convergence_c3d_v32_dx0.125_vs_c3d_v32_dx0.0625.json`.

Planned for v4, in priority order:
1. **Surface-impedance boundaries:** done, including the 6.25 cm survey (v3.2). Left to do: frequency-dependent
   admittances, and keeping the raw impulse archives.
2. **A (2,4) staggered stencil**, with a G2 order and dispersion check, so top-tier seat rankings converge
   under refinement. Today, 8 points per wavelength gives about 2.6 % phase error.
3. **ISO 3382 octave-band LF.**
4. **Recorded velocity time-averaged to the pressure time level**, or the half-step stagger documented in the
   archive.
5. **Mesh geometry** (`wp.Mesh`) instead of hand-coded inequalities, with balcony-front and coffer scattering.
6. **GPU housekeeping:** a uint8 air mask, all 9 groups in one process, and differentiable calibration of the
   wall, ceiling and audience admittances.

## Film (v3.2)

`video/hunting_the_best_ticket_v32.mp4` (127 s, 1280 x 720, made by `scripts/make_video.py`) tells the study
in nine scenes. It opens with a real photograph of the Grote Zaal (Ellywa, CC BY-SA 4.0, Wikimedia Commons;
credited on screen and in `data/images/ATTRIBUTION.md`) and a page of model details. Everything after that is
simulation output from the v3.2 run:

- **Wavefronts:** the stored ear-height plan and long-section pressure slices of the soloist and timpani
  impulses (`impulse_0.npz` and `impulse_8.npz`), slowed down about 30 times. The click heard over them is
  the simulated impulse response at the best seat.
- **Score map:** all 1,954 seats coloured by score percentile.
- **Listening:** each seat page names the hall section in large type and shows the simulated ear-height
  wavefront over the plan, with that section highlighted and the seat ringed. The clips: the dry stems, then the Allegretto sketch from the best seat, the worst seat and the €59
  seat, then the violin line from the best seat and from Podium L row 14. All seat clips share one gain, so
  the level differences are the hall's.
- **Verdict:** the best seat on sale per price zone, the gates, and the limits.

The music is the project's own synthesised sketch (`sofia_acoustics/programme.py`), not a recording. A smaller
web copy is embedded in the results page (`web3/film.mp4`).

## Bundle contents

| File | What |
|---|---|
| `seats.csv` | Every seat: location, zone, price, availability, score, percentile, all metrics per programme |
| `best_per_budget.csv` | Best seat and best seat on sale per price zone |
| `results/` | verdict.json, manifest, calibration sweep, convergence check, logs |
| `site/` | The published page with the film; serve with `python -m http.server -d site` |
| `code/` | Solver package, scripts, Colab notebook, seat data |
| `SHA256SUMS` | Checksums of the bundle and of the impulse-response archives, which are kept out of the bundle |
