# Milestone v3.1: Hunting the best ticket via Physics

*A 3-D wave simulation of the Concertgebouw Main Hall at every ticketed seat. Inspired by Fermioniq's Sofia.*

Concert: Klaus Mäkelä conducts Beethoven's Symphony No. 7, and Lisa Batiashvili plays Sibelius' Violin Concerto.
Royal Concertgebouw Orchestra, 27 and 28 January 2027.
Tickets: https://tix.concertgebouworkest.nl/en/buyingflow/tickets/51859/111543/

Status: frozen on @@DATE@@.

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
| 4b | 0.0e+0 in the gate table | Confirmed | The site builder rounded to 4 decimal places | 4 significant figures (5.8e-14, 8.8e-6, 2.2e-15) |
| 4c | Wavefront player re-reads mask pixels every frame; the plan's step at the stage front looks like an artefact | Confirmed | — | Mask pixels are cached once; a labelled stage-front line is drawn |

@@RESULTS@@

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

## Bundle contents

| File | What |
|---|---|
| `seats.csv` | Every seat: location, zone, price, availability, score, percentile, all metrics per programme |
| `best_per_budget.csv` | Best seat and best seat on sale per price zone |
| `results/` | verdict.json, manifest, calibration sweep, convergence check, logs |
| `site/` | The published page; serve with `python -m http.server -d site` |
| `code/` | Solver package, scripts, Colab notebook, seat data |
| `SHA256SUMS` | Checksums of the bundle and of the impulse-response archives, which are kept out of the bundle |
