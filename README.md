# sofia-acoustics: Bach's two choirs in the Concertgebouw, solved as waves

A Sofia-style pipeline, after Fermioniq's
[From Prompt to Validated Solver](https://fermioniq.com/research-post.html?slug=from-prompt-to-validated-solver-sofia).
It runs **SymPy PDE → generated NVIDIA Warp kernels → verification gates → adjoint design → music you can hear**.
The subject is low-frequency sound in a plan model of the Grote Zaal of Amsterdam's Royal Concertgebouw.

**Headline study: _Hunting the best ticket via Physics_** — every one of the 1,954 real seats for Mäkelä / Batiashvili (27–28 Jan 2027), simulated in 3-D on a GPU, with real prices; [tickets](https://tix.concertgebouworkest.nl/en/buyingflow/tickets/51859/111543/).

## Share links

* Results page: https://xryptowolfe.github.io/concertgebouw-sofia/ (the v3.2 ticket study, with the film)
* Repository: https://github.com/xryptowolfe/concertgebouw-sofia
* Film and milestone bundle: https://github.com/xryptowolfe/concertgebouw-sofia/releases/tag/film-v32
  (`hunting_the_best_ticket_v32.mp4`, full quality, and `v3.2.zip`, the frozen v3.2 bundle)

The v1/v2 results page is `web/index.html` (serve with `python -m http.server -d web`); the v3 ticket study is `web3/index.html`, deployed to GitHub Pages by `.github/workflows/pages.yml`.
The film is made by `python scripts/make_video.py results/c3d_v32_dx0.0625 video/hunting_the_best_ticket_v32.mp4`.

## v3.2 prototype: impedance boundaries (Dec 2026)

- **What changed.** Walls, ceiling and the seated audience now absorb through a locally reacting surface
  impedance, v·n = Y p. It is one SymPy term in `dsl3.py`, lowered with the existing Crank–Nicolson split.
  It replaces the volumetric audience drag, which saturates.
- **Gates.** G0b (symbolic), G3b (reciprocity, 4.2e-15), G4 (per-step energy balance, 2.4e-16) and G5
  (reflection vs (1 − ξ)/(1 + ξ)) all pass.
- **Calibration on the 20 cm grid.** Volumetric σ stalls at 2.75–3.2 s and gets worse at σ = 8100. The
  impedance model reaches T20 2.24 / 2.20 s (63 / 125 Hz) with ξ_wall = 0.01 and ξ_audience = 0.3.
- **6.25 cm GPU survey (v3.2, now on the page).**
  - Wall ξ 0.007, audience ξ 0.3. Seat-median T20 is 2.17 / 2.12 s; LF stays at or below 0.92.
  - Grid convergence improved: score correlation 0.91 (v3.1 0.81) and top-decile overlap 78 % (v3.1 55 %).
  - The ranking moved against v3.1 (rank correlation 0.58).
  - Best seats on sale: €130.90 Zaal front L row 9 seat 39; €97.90 Podium L row 14 seat 35.
  - Details are in `milestone/MILESTONE_v3.md`.

## v3.1: corrected after review (current result)

An outside review of the published v3 page reported four faults. All four were confirmed in the data,
fixed, and the whole GPU survey was rerun at 6.25 cm (Colab T4, 9 groups × about 14 min) plus a 12.5 cm
convergence run. `milestone/MILESTONE_v3.md` has the full account.

| Fault | Cause | Fix |
|---|---|---|
| LF above 1 (69 seats); podium LF jumping 0.03 ↔ 1.8 between neighbours | Overlapping seat patches let a neighbour's higher floor lift the σ = 2700 layer over an ear on the sloped benches; the orchestra damping box also covered the benches; "lateral" was the hall's Y axis for every seat | Lowest floor wins; orchestra layer kept off the benches; vx, vy, vz recorded and LF taken along each listener's left–right axis (perpendicular to the line to the conductor). Beethoven LF now 0.04–0.99; Sibelius 0.03–1.17 with two seats above 1 (clean, undamped ear cells: broadband near-node physics, see the milestone report); no damped ear cell at 6.25 cm |
| "Seat to avoid" was a source collision (G +22 dB) | A double-bass point sat on the Podium R bench, 0.35 m from an ear | Basses moved onto the orchestra floor, ≥ 3.9 m from any seat |
| Decay panel drew only the hall median | Only the median was exported | Per-seat Schroeder curves for all explorer seats |
| Gate values shown as 0.0e+0 | Site JSON rounded to 4 decimals | 4 significant figures |

**Reverberation, corrected.** The v3 calibration fitted T20 on 1.6 s records; the same fit on the 2.4 s records
gives 2.67 s (125/250 Hz octaves). The model hall therefore rings about 20 % longer than the real 2.2 s, not
"about 1 % long" as v3 said: seat medians in the 125–500 Hz octaves are T20 2.66 s / EDT 1.47 s (Beethoven) and
2.57 s / 1.57 s (Sibelius). The absorption had already saturated, so wall and ceiling absorption is the fix for
a next version.

**Grid convergence** (`scripts/convergence3d.py`, 12.5 cm vs 6.25 cm cut to the same 343 Hz band): per-seat rank
correlation 0.95 (G), 0.97 (C80), 0.92 (LF), 0.81 (MIX), 0.98 (EDT, T20); combined score 0.81; 55 % of the
top-decile seats in common. Zone-level verdicts are robust; single-seat picks inside the top tier are not.

**Result (v3.1).** The front stalls, rows 6–8, win (top 10 all Zaal front L/R at €130.90); the worst seats are
Podium R row 6 beside the basses. Rank correlation with v3 is 0.84; price vs score is only 0.13.

| Price | Best seat on sale (8 Dec 2026) | Percentile |
|---|---|---|
| €174.90 | Zaal front R, row 10, seat 13 | 90th |
| €130.90 | Zaal front R, row 10, seat 4 | 99th |
| €97.90 | Zaal front R, row 4, seat 16 | 94th |
| €59 | Zaal rear L, row 30, seat 38 (the only one on sale) | 66th |
| €29 | none on sale | – |

Among zones with seats on sale, the €130.90 zone has the best median score (0.32 vs −0.10 for €174.90); the sold-out €29 zone has the highest median overall (0.63) because it is mostly front-stalls rows 0–3. Row-0 side seats (€29/€59) contain a few very high scorers because
of strong reflections off the estimated side-balcony front; they are probably restricted-view seats, which
the score cannot see.

Reproduce v3.1: as v3 below, with `OUT=results/c3d_v31_dx0.0625`, then
`python scripts/convergence3d.py results/c3d_v31_dx0.125 results/c3d_v31_dx0.0625` and
`python scripts/export_milestone.py results/c3d_v31_dx0.0625 milestone/v3.1`.

## v3: Hunting the best ticket (3-D, every real seat) — first version, superseded by v3.1


The subject is the real concert: Klaus Mäkelä conducts Beethoven's Seventh Symphony, and Lisa Batiashvili plays
Sibelius' Violin Concerto, with the Royal Concertgebouw Orchestra on 27 and 28 January 2027. The page is
`web3/index.html`; serve it with `python -m http.server -d web3`.

* **Real seats.** `scripts/parse_seatmap.py` reads the orchestra's public seat-plan SVG and its taken-seats list for
  event 111543 (Thu 28 Jan). That gives 1,954 seats, each with section, row, number, price zone
  (€174.90 / 130.90 / 97.90 / 59 / 29) and availability. 364 seats were on sale when the plan was read on
  8 Dec 2026. The data is a snapshot; nothing was bought or reserved.
* **3-D hall.** `sofia_acoustics/hall3.py` builds a 44 × 28 × 17 m box (published dimensions) with:
  * the stage and risers;
  * the podium benches behind the orchestra;
  * the side and rear balconies;
  * the organ case;
  * an absorbing audience layer around every occupied seat.

  Seat positions come straight from the SVG, mapped linearly onto the hall. Heights (stage, balconies, podium
  rake) are **estimates**, listed in `ESTIMATES`.
* **Solver.** `dsl3.py` → `lower3.py` → `solver3.py` is the same Sofia chain in 3-D: SymPy equations, an energy
  identity, a generated staggered-grid Warp kernel with semi-implicit damping, sparse sources, and recording at
  all 1,954 ear positions (pressure and lateral velocity).
* **Orchestra.** There are nine sources: the soloist, violins I/II, violas, cellos, basses, woodwinds, brass and
  timpani. They use assumed American seating, and each is an omnidirectional cloud. There is one impulse response
  per group, and the music is a sum of convolutions. The music is an **original** sketch: in the rhythm of
  Beethoven's Allegretto, and in the spirit of the concerto's opening (Sibelius is in copyright in the EU until
  the end of 2027).
* **Per-seat metrics** (`scripts/analyze3d.py`): G, C80, D50, LF (ρc·v_y lateral 5–80 ms / p² 0–80 ms), EDT, T20,
  colouration, section balance, and soloist balance. The **score** is a stated heuristic built from rank-based
  normal scores:
  * plus distance of G inside a 0 to +4 dB band;
  * plus LF;
  * minus |C80|;
  * minus colouration;
  * minus section imbalance;
  * plus soloist balance, for Sibelius.

  The page then finds the best available seat per price, a value frontier, and a per-section summary.

### Gates (`python scripts/run_gates3.py`, `scripts/gate2_fine.py`)

| Gate | Test | Result |
|---|---|---|
| G0 | Energy identity of the 3-D SymPy system | PASS (residual 0) |
| G1 | Discrete energy, real hall geometry, no absorption | PASS: 5.8e-14 (f64), 8.8e-6 (f32); forward Euler overflows |
| G2 (0.5 m) | Rigid 44 × 28 × 17 m box: every resolvable mode below 20 Hz within one bin; pure (2,1,1) mode on 1 / 0.5 / 0.25 m grids | **FAIL** by one peak: 24/24 modes found, but the (5,0,0) peak at 19.44 Hz sits 0.051 Hz from analytic against a 0.042 Hz bin. That shift is the scheme's numerical dispersion at about 34 cells per wavelength. Orders 2.00005 / 2.0012, matching the discrete dispersion relation to 3e-6 Hz |
| G2 (0.25 m) | Same test, finer grid | **PASS**: 24/24, maximum error 0.007 Hz, no spurious peaks |
| G3 | Reciprocity, stage desk ↔ rear balcony seat, f64 | PASS: 2.2e-15 (v3 geometry); 2.5e-15 on the v3.1 rerun |

The first G2 design was wrong: "≥ 20 peaks below 14 Hz" is impossible, since only 14 modes exist there, and the
2 m grid did not divide 17 m. Both test errors were fixed without touching the physics, and the change is
recorded in the JSON. The 0.5 m failure is left as a FAIL, not re-tuned.

### Calibration error and fix

The first calibration swept the audience damping σ from 3 to 25 s⁻¹. That was far too weak, because the audience
layer is only about 4.5 % of the volume. Its "T30" was an artefact of the record ending, not a decay. The GPU run
had started with σ = 4 when this was caught. It was stopped, and the calibration was replaced:
* T20 (−5 to −25 dB) is fitted on the first 85 % of the record, and refused if the fit runs into the end.
* The sweep is σ = 100 / 300 / 900 / 2700 s⁻¹, with a check that the trials bracket 2.2 s.

That run then restarted from scratch.

The corrected sweep did not bracket the target either. Averaged over the 125 and 250 Hz octaves (the bands this
grid resolves), T20 came out at:

| σ (s⁻¹) | T20 |
|---|---|
| 100 | no fit: still too long for the record |
| 300 | 2.68 s |
| 900 | 2.40 s |
| 2700 | 2.23 s |

The decay saturates, because a very strong thin layer starts to reflect instead of absorb. The impulses therefore
use σ = 2700, which gives T20 2.23 s, about 1.4 % above the published 2.2 s. This is reported, not hidden.
Adding wall and ceiling absorption is the better fix for a future run.

### GPU run

The run used Colab with an NVIDIA T4, through Warp 1.20, with the same generated kernels as on the CPU.
* **Grid and band:** 6.25 cm, 85.8 M cells, 25,347 steps per impulse, simulated up to 686 Hz. The T4 took about
  12.9 min per group, 123 min for all nine.
* **Results transfer:** the notebook served its results through a Cloudflare quick tunnel, and they were pulled
  with curl.
* **Disconnect:** the first Colab runtime disconnected after group 4 (the keep-alive cell had been interrupted).
  Groups 5–8 were rerun in a fresh runtime with the same code, σ and grid.
* **Decay times:** with σ = 2700, the median at the seats in the 125–500 Hz octaves is T20 2.43 s and EDT 1.38 s
  (Beethoven weighting). The broadband decay is longer, about 5.7 s, because a slow tail of the lowest room modes,
  below about 45 Hz, takes over. The page therefore quotes mid-frequency values, as halls are quoted.

### Result (v3, superseded)

The full GPU run ranks the front stalls (Zaal front L/R, rows 4–17) highest and the podium seats right beside the
basses lowest. A caveat: podium seats are still flattered, because the sources radiate in all directions.

Best seat on sale per price, when the plan was read:

| Price | Seat | Percentile |
|---|---|---|
| €174.90 | Zaal front R, row 17, seat 14 | 99th |
| €130.90 | Zaal front L, row 9, seat 40 | 99th |
| €97.90 | Zaal front R, row 4, seat 16 | 88th |
| €59 | Zaal rear L, row 30, seat 38 (the only one on sale) | 50th |
| €29 | none on sale | – |

Price and simulated sound are only weakly related, with a rank correlation of 0.14.

### Reproduce v3

```bash
python scripts/parse_seatmap.py                                # data/tickets/seats_111543.json
python scripts/run_gates3.py && python scripts/gate2_fine.py   # results/gates3.json, results/gate2_dx025.json
# on a CUDA machine (or the Colab notebook from scripts/make_colab_notebook.py):
DEVICE=cuda:0 DX=0.0625 SIGMA=2700 OUT=results/c3d_dx0.0625 python scripts/gpu_pipeline.py
python scripts/analyze3d.py results/c3d_dx0.0625              # verdict.json, web3/data/audio, rir
python scripts/build_web3.py results/c3d_dx0.0625             # web3/data/site.json + wavefront atlases
python -m http.server -d web3
```

## v2: the full programme at 1 kHz, and the best and worst seats

v1 solved only the bass, on a 12.5 cm grid valid to about 400 Hz. v2 adds a render pass, `scripts/render.py`, on a
**4 cm grid**: 1100 × 700 cells, at least 8 cells per wavelength up to **1.07 kHz**. The four pianos and both choirs are
all solved together in that band. One impulse is solved from each of the six sources (Chorus I/II, Pianos 1–4). Because
the acoustics are linear, any mix of the sources at any seat is a sum of those impulse responses.

| | |
|---|---|
| Survey | 6 sources × 32,338 steps (2.4 s), impulse responses at 81 listening seats + 728 candidate seats on a 1 m grid |
| Per-cell maps | ISO 3382-style energy windows over the whole floor: G, C80, D50 and lateral fraction LF (from particle velocity) |
| Music | both programmes played through the hall: 60 ms level maps for the animated hero |
| Tones | steady four-piano standing waves at C2 … C5 |
| Cost | 9 Warp CPU processes in parallel, about 15 min per source; unchanged on CUDA (below) |

**Seat score** (`scripts/analyze_seats.py`):
* score = z(G) + z(LF) − z(|C80|) − z(1/3-octave colouration), averaged over the two programmes;
* the picks are at least 4 m apart, and mirror images are counted as the same seat because the plan is symmetric.

It is a stated heuristic. Every term is shown on the page.

| | Seat (x, y) m | G Bach / pianos (dB) | C80 (dB) | LF | colouration (dB) |
|---|---|---|---|---|---|
| Sweet 1 | (19.5, 2.5) | +2.6 / +2.0 | +0.3 / −0.3 | 0.57 | 3.5 |
| Sweet 2 | (15.5, 26.5) | +1.9 / +1.8 | +1.7 / +0.1 | 0.90 | 4.2 |
| Sweet 3 | (15.5, 20.5) | +2.3 / +4.0 | +0.7 / +0.8 | 0.75 / 0.26 | 3.9 / 3.1 |
| Bad 1 | (42.5, 26.5) | −3.2 / −3.7 | +2.8 / +2.6 | 0.11 | 6.1 |
| Bad 2 | (42.5, 21.5) | −4.2 / −2.9 | −0.8 / +0.8 | 0.27 | 5.3 |
| Bad 3 | (42.5, 10.5) | −3.6 / −4.2 | +1.0 / −0.1 | 0.20 | 5.0 |

What the ranking says:
* **Sweet seats.** Front stalls near the side walls: strong lateral energy, near-neutral clarity, little colouration.
* **Bad seats.** The rear wall, 42.5 m back: about 6 dB quieter, little lateral energy, and strongly coloured by rear-wall modes.
* **Spread across the 81 seats.** Median EDT is 1.83 s (Bach) and 2.05 s (pianos). The G spread is about ±1.8 dB (10th–90th percentile).

**Listening.**
* Each featured seat has two clips: `wave`, the solved band only (≤ 1.07 kHz), and `full`, which adds a high band from 1 to 8 kHz.
* That high band is *extrapolated* from the same seat's simulated 0.5–1 kHz decay envelope. It is not solved, and it is labelled as such.
* The explorer convolves the dry stems with the 6-channel impulse response of any of 87 seats, live in the browser.

**A decay result that is not right.**
* Early decay matches the calibrated hall (EDT around 2 s).
* The late tail decays much more slowly: median T30 is about 5.4 s, a double-slope decay.
* In a flat 2-D plan, grazing and stage modes never pass through the absorbing audience. A ceiling and seat rake would damp them in the real hall.
* T30 is reported as a model artefact and not tuned away.

### Rendering at 4 kHz on an NVIDIA GPU

```bash
DEVICE=cuda:0 DX=0.0125 python scripts/render.py survey 0     # ... survey 5, music bach, music pianos, tones
python scripts/analyze_seats.py && python scripts/build_web.py
```
1.25 cm cells give 3520 × 2240 cells and about 3.2× more steps: roughly 32× the work of the 4 cm pass.

## v1: bass study and adjoint absorber design


| | |
|---|---|
| Verification | 4 / 4 gates pass (below) |
| Fine grid | 352 × 224 cells at 0.125 m, 77,568 air cells, valid to about 400 Hz |
| Bare-hall reverberation | T60 2.05 s on the 0.25 m calibration grid (40–160 Hz pulse); 2.32 s on the fine grid (40–400 Hz pulse) |
| Bass spread over 81 seats, bare hall | 1.97 dB standard deviation, 8.6 dB from dead spot (38 m, 16.75 m) to loudest seat (17 m, 8.5 m) |
| Adjoint absorber layout | removes 38 % (training) and 40 % (held-out) of the extra unevenness that a uniform layout of the same absorbers adds |

### The design result, stated plainly

Thirty wall panels share a fixed absorber budget, a mean strength of 0.5. The objective is the spatial variance of
bass level, in dB², over 81 seats. It uses the reverberant part of the response, from 80 ms on.

| Seat-level spread (dB) | Bare hall | Uniform panels | Adjoint panels |
|---|---:|---:|---:|
| Training: 0.25 m grid, 40–160 Hz pulse, 1.2 s | 1.745 | 1.947 | 1.871 |
| Held-out: 0.125 m grid, Bach sketch, 10.2 s | 1.969 | 2.130 | 2.065 |

* Every absorber layout tried here makes the bass **less** even than the bare hall.
* The adjoint finds the layout that loses least. The gain survives a different signal at twice the resolution.
* It is real but small. Absorbers are modelled as a damping rate in a 2-D plan, not as a product.
* The optimisation itself:
  * 60 Adam iterations with gradients from `wp.Tape` through 2,587 generated time steps;
  * the gradient is projected onto the budget surface (tangential) before each step, then the budget is restored exactly;
  * 172 s on one CPU core.

  A first attempt with a quadratic budget penalty drifted off the budget, and a second, with projection only, did not
  move at all. The gradient is almost entirely the "all panels together" direction. Both attempts are recorded in
  this README rather than hidden.

## Pipeline

```
dsl.py      dp/dt = -rho c^2 div v + S,  dv/dt = -(1/rho) grad p - sigma v;  energy identity checked symbolically
lower.py    staggered Yee/C grid, centred two-point differences, symbolic semi-implicit split of the damping,
            typed literal printing -> Warp kernels (float32 and float64 builds, hashed into generated/)
solver.py   in-place leapfrog for long runs; fresh arrays per step under wp.Tape for reverse-mode gradients
hall.py     plan of the Grote Zaal (44 x 28 m, rear chamfers, audience floor, choir tier, 30 wall panels, 81 seats)
verify.py   gates G0-G3
signals.py  synthesised sources (see Music)
```

## Verification gates (`python scripts/run_gates.py`)

| Gate | Test | Criterion | Result |
|---|---|---|---|
| G0 | Energy identity of the SymPy system | residual simplifies to 0 | 0 |
| G1 | Discrete energy, rigid hall with chamfers, no absorption | leapfrog \|ΔE\|/E < 1e-9 (f64), < 1e-4 (f32) over 20,000 steps; forward Euler grows > 100× | 2.7e-13 (f64), 5.2e-5 (f32); Euler overflows |
| G2a | Impulse in the bare 44 × 28 m box, spectrum at two seats | ≥ 15 peaks below 20 Hz, each within one bin (0.031 Hz) of f_mn = (c/2)√((m/Lx)² + (n/Ly)²) | 18 peaks, worst 0.015 Hz |
| G2b | Pure (3,2) mode on 1.0 / 0.5 / 0.25 m grids | order 2 ± 0.2; matches the scheme's own dispersion relation to 1e-4 Hz | orders 2.003, 2.001; matched to 4e-6 Hz |
| G3 | `wp.Tape` gradient of the design objective vs central FD, 30 parameters, float64 | relative error < 1e-3 on 3 random directions | 3.5e-9 |

The first G2 run failed. Hann-window sidelobes, and the sidelobe of the conserved mean pressure, were counted as
peaks. The fix was a Blackman–Harris window and excluding DC. The criterion itself was not changed.

## Music

* **Two choirs.** An original, simplified sketch that evokes the opening of Bach's *Matthäus-Passion* (BWV 244,
  public domain):
  * an E pedal in 12/8 under Chorus I;
  * Chorus II answering in short antiphonal calls from the other side of the stage.

  It is not a transcription.
* **Four pianos.** The stage layout of Simeon ten Holt's *Canto Ostinato*. That music is under copyright, so the
  sources play original broken chords.
* **Band limit.** v1 (bass study) low-passes all sources at 400 Hz. v2 solves to 1.07 kHz and adds a labelled,
  extrapolated high band for listening.

## Limits

* **2-D plan.** No balconies, ceiling, organ case or seating rake. Spreading is cylindrical, so distance losses are
  smaller than in the real hall.
* **Dimensions.** Interior dimensions come from published figures, not surveyed drawings.
* **Absorption is calibrated, not measured.** The bare-hall T60 is tuned to about 2 s, the order of the hall's
  published occupied value. The fine-grid T60 comes out at 2.32 s, and that difference is reported, not tuned away.
* **Frequency range.** Wave physics is solved up to 1.07 kHz in v2, and 400 Hz in v1. Above that the audio is extrapolated.
* **Late decay.** T30 of about 5.4 s against an EDT of about 2 s (see v2 above): a 2-D artefact.
* **Hardware.** Everything here ran on Warp's CPU backend: one core, about 74 M cell updates per second, 254 s for
  all scenes. The same kernels compile for CUDA unchanged.

## Reproduce

```bash
pip install -e .
python scripts/run_gates.py          # results/gates.json
python scripts/run_optimize.py       # results/optimize.json   (calibration + adjoint design)
python scripts/run_scenes.py         # results/scenes.json/.npz, web/data/audio/*.wav
sh scripts/render_all.sh             # results/render/*.npz  (1 kHz pass, 9 CPU processes)
python scripts/analyze_seats.py      # results/seats.json, web/data/rir/*.wav, web/data/audio/*.wav
python scripts/build_web.py          # web/data/site.json + JPEG/PNG atlases and ISO maps
python -m http.server -d web
```

Independent reimplementation of the Sofia workflow idea. Not affiliated with Fermioniq or the Royal Concertgebouw.
