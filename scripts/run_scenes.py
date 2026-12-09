"""Forward runs on the fine grid (dx = 0.125 m, 79k air cells, valid to about 400 Hz):

* bach_{bare,uniform,optimized}: two-choir sketch; seat recordings plus 'interference maps' (time-averaged p^2
  over windows of 90 ms). The optimised design was trained on a different signal on a 2x coarser grid, so
  this is a held-out check.
* impulse: slow-motion wavefronts from both choir positions (instantaneous pressure snapshots).
* pianos: four-source ostinato maps, plus steady pure-tone interference maps at four bass pitches.
Writes results/scenes.npz (big arrays) and results/scenes.json (numbers), and WAVs to web/data/audio/.
"""
import json
import os
import sys
import time

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sofia_acoustics import hall, solver, signals
from sofia_acoustics.objective import seat_level_objective
from sofia_acoustics.roomacoustics import schroeder_t60

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DX = float(os.environ.get("DX", 0.125))
AUD = os.path.join(ROOT, "web", "data", "audio")
os.makedirs(AUD, exist_ok=True)
FS_OUT = 22050


def wav(name, x, fs, gain):
    y = resample(x, int(len(x) * FS_OUT / fs))
    y = np.clip(y * gain, -1, 1)
    wavfile.write(os.path.join(AUD, name), FS_OUT, (y * 32767).astype(np.int16))


def main():
    t0 = time.time()
    opt = json.load(open(os.path.join(ROOT, "results", "optimize.json")))
    g = hall.build(DX, sigma_audience=opt["sigma_audience"])
    s = solver.Acoustic2D(g, smax=opt["smax"])
    dt = s.dt
    out, big = {"dx": DX, "dt": dt, "nx": g.nx, "ny": g.ny, "air_cells": int(g.am.sum()), "fs": 1 / dt}, {}
    big["am"] = g.am.astype(np.uint8)

    # ---------------------------------------------------------------- Bach, three wall designs
    music, events = signals.bach_sketch(dt, seconds=9.0)
    tail = int(1.2 / dt)
    amp = np.vstack([music, np.zeros((tail, 2))])
    n = len(amp)
    win = int(0.09 / dt)
    w2 = g.source_weights(hall.SOURCES["bach"])
    designs = {"bare": None, "uniform": np.zeros(hall.N_PANELS), "optimized": np.array(opt["theta"])}
    recs = {}
    out["bach"] = {"events": events, "window_s": win * dt, "designs": {}}
    for name, th in designs.items():
        t = time.time()
        s.set_theta(th)
        r = s.run(n, w2, amp, accumulate_windows=win, n0=int(0.08 / dt))
        J = seat_level_objective(r["e"])[0]
        recs[name] = r["rec"]
        big[f"bach_{name}_maps"] = np.array(r["maps"], dtype=np.float32)
        L = 10 * np.log10(r["e"])
        out["bach"]["designs"][name] = {"J": J, "std_db": float(np.sqrt(J)), "seat_db": (L - L.mean()).tolist(),
                                        "range_db": float(L.max() - L.min()), "wall_s": round(time.time() - t, 1)}
        print("bach", name, out["bach"]["designs"][name]["std_db"], round(time.time() - t, 1), "s", flush=True)
    # seats to listen at: the bare hall's deepest dead spot and its loudest seat
    Lb = np.array(out["bach"]["designs"]["bare"]["seat_db"])
    dead, hot = int(Lb.argmin()), int(Lb.argmax())
    out["bach"]["listen"] = {"dead": dead, "hot": hot, "seat_xy": [[float(hall.SEATS_X[k // 9]), float(hall.SEATS_Y[k % 9])] for k in (dead, hot)]}
    gain = 0.9 / max(np.abs(recs[d][:, [dead, hot]]).max() for d in recs)
    for d in recs:
        wav(f"bach_{d}_dead.wav", recs[d][:, dead], 1 / dt, gain)
        wav(f"bach_{d}_hot.wav", recs[d][:, hot], 1 / dt, gain)
    wav("bach_dry.wav", amp.sum(1), 1 / dt, 0.9 / np.abs(amp.sum(1)).max())

    # ---------------------------------------------------------------- impulse (slow motion) + T60
    s.set_theta(None)
    nimp = int(2.5 / dt)
    pulse = np.zeros((nimp, 2))
    pulse[:, 0] = pulse[:, 1] = signals.training_pulse(nimp, dt, 40.0, 400.0, t0=0.01)
    every = max(1, int(0.0012 / dt))
    snaps = list(range(0, int(0.32 / dt), every))
    r = s.run(nimp, w2, pulse, snapshots=snaps)
    big["impulse_snaps"] = np.array([r["snaps"][k] for k in snaps], dtype=np.float32)
    t60, per_seat = schroeder_t60(r["rec"], dt)
    out["impulse"] = {"snap_dt": every * dt, "n": len(snaps), "t60_median": t60, "t60_seats": per_seat}
    rir = r["rec"][:, hot]
    big["rir_hot"] = rir.astype(np.float32)
    print("impulse", t60, flush=True)

    # ---------------------------------------------------------------- four pianos
    w4 = g.source_weights(hall.SOURCES["four_pianos"])
    ost = signals.ostinato(dt, seconds=7.0)
    a4 = np.vstack([ost, np.zeros((tail, 4))])
    r = s.run(len(a4), w4, a4, accumulate_windows=win)
    big["pianos_maps"] = np.array(r["maps"], dtype=np.float32)
    wav("pianos_hot.wav", r["rec"][:, hot], 1 / dt, 0.9 / np.abs(r["rec"][:, hot]).max())
    wav("pianos_dry.wav", a4.sum(1), 1 / dt, 0.9 / np.abs(a4.sum(1)).max())
    tones = []
    for note in ("C2", "G2", "C3", "G3"):
        f = signals.hz(note)
        nt = int(1.6 / dt)
        tt = np.arange(nt) * dt
        a = np.repeat((np.sin(2 * np.pi * f * tt) * np.clip(tt / 0.05, 0, 1))[:, None], 4, 1)
        rr = s.run(nt, w4, a, accumulate_windows=int(0.4 / dt))
        big[f"tone_{note}"] = rr["maps"][-1].astype(np.float32)
        tones.append({"note": note, "f": f, "wavelength_m": solver.C / f})
        print("tone", note, flush=True)
    out["pianos"] = {"tones": tones, "window_s": win * dt}
    out["wall_s"] = round(time.time() - t0, 1)
    np.savez_compressed(os.path.join(ROOT, "results", "scenes.npz"), **big)
    json.dump(out, open(os.path.join(ROOT, "results", "scenes.json"), "w"), indent=1, default=float)
    print("done", out["wall_s"])


if __name__ == "__main__":
    main()
