"""High-band renders (default dx = 0.04 m: 1100 x 700 cells, >= 8 points per wavelength up to ~1.07 kHz).

  render.py survey K   impulse from source K (0,1 = Chorus I/II; 2-5 = pianos 1-4): impulse responses at the
                       81 listening seats and a 1 m grid of 728 candidate seats, ISO 3382-style energy-window
                       maps over the whole floor, and slow-motion wavefront snapshots.
  render.py music bach|pianos   the music itself through the hall: 60 ms level maps for the hero animation.
  render.py tones      steady four-piano standing waves at seven pitches.

Every mode runs unchanged on CUDA: DEVICE=cuda:0 DX=0.0125 python scripts/render.py survey 0 (4 kHz band).
Independent processes, so the CPU runs go in parallel (scripts/render_all.sh).
"""
import json
import os
import sys
import time

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sofia_acoustics import hall, signals, solver

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "render")
DX = float(os.environ.get("DX", 0.04))
DEV = os.environ.get("DEVICE", "cpu")
FMAX = float(os.environ.get("FMAX", 343.0 / (8 * DX)))       # 8 points per wavelength
SIGMA_AUD = json.load(open(os.path.join(ROOT, "results", "optimize.json")))["sigma_audience"]
SRC = hall.SOURCES["bach"] + hall.SOURCES["four_pianos"]
NAMES = ["Chorus I", "Chorus II", "Piano 1", "Piano 2", "Piano 3", "Piano 4"]
T_PULSE = 0.008


def candidates():
    xs, ys = np.arange(15.5, 43.0, 1.0), np.arange(1.5, 27.0, 1.0)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return np.stack([X.ravel(), Y.ravel()], 1)


def points():
    seats = np.stack(np.meshgrid(hall.SEATS_X, hall.SEATS_Y, indexing="ij"), -1).reshape(-1, 2)
    return np.vstack([seats, candidates()])


def setup(points_xy=None):
    g = hall.build(DX, sigma_audience=SIGMA_AUD, panels=False)
    if points_xy is not None:
        g.seats = (points_xy / DX).astype(int)
    s = solver.Acoustic2D(g, device=DEV)
    s.set_theta(None)
    return g, s


def down(a, f):
    nx, ny = a.shape[0] // f * f, a.shape[1] // f * f
    return a[:nx, :ny].reshape(nx // f, f, ny // f, f).mean((1, 3))


def stepper(g, s):
    T, dev = s.T, s.dev
    p = s.zeros((g.nx, g.ny))
    vx, vy = s.zeros((g.nx + 1, g.ny)), s.zeros((g.nx, g.ny + 1))
    args = (T(s.rho), T(s.c), T(s.dt), T(g.dx))

    def step(W, A, n):
        wp.launch(s.k.step_v, (g.nx + 1, g.ny + 1), [p, vx, vy, vx, vy, s.sx, s.sy, s.mx, s.my, *args], device=dev)
        wp.launch(s.k.step_p, (g.nx, g.ny), [vx, vy, p, p, s.am, W, A, n, *args], device=dev)
    return p, vx, vy, step


def survey(k):
    t_start = time.time()
    pts = points()
    g, s = setup(pts)
    dt, n = s.dt, int(float(os.environ.get("RIR_S", 2.4)) / s.dt)
    w = g.source_weights([SRC[k]], radius=1.2 * DX)
    pulse = signals.training_pulse(n, dt, 30.0, FMAX, t0=T_PULSE)
    W, A = s._a(w), s._a(pulse[:, None])
    xc, yc = g.cell_xy()
    t0 = s._a(np.hypot(xc - SRC[k][0], yc - SRC[k][1]) / s.c + T_PULSE)
    acc = s.zeros((5, g.nx, g.ny))
    rec = s.zeros((n, len(pts)))
    e = s.zeros(len(pts))
    p, vx, vy, step = stepper(g, s)
    every = max(1, int(round(0.002 / dt)))
    snaps = []
    for i in range(n):
        step(W, A, i)
        wp.launch(s.k.record, len(pts), [p, s.si, s.sj, rec, e, i, s.T(dt)], device=s.dev)
        wp.launch(s.k.windows, (g.nx, g.ny), [p, vx, vy, t0, s.T((i + 1) * dt), s.T(dt), acc], device=s.dev)
        if i % every == 0 and i * dt < 0.30:
            snaps.append(down(p.numpy(), 2).astype(np.float16))
        if i % 5000 == 0:
            print(f"src {k} step {i}/{n} {time.time() - t_start:.0f}s", flush=True)
    np.savez(os.path.join(OUT, f"survey_{k}.npz"), rec=rec.numpy().astype(np.float32), acc=acc.numpy(),
             snaps=np.array(snaps), pts=pts, dt=dt, snap_dt=every * dt, pulse=pulse.astype(np.float32),
             src=np.array(SRC[k]), am=g.am.astype(np.uint8), dx=DX, fmax=FMAX, wall_s=time.time() - t_start)
    print("done", k, time.time() - t_start, flush=True)


def music(scene):
    t_start = time.time()
    g, s = setup(np.stack(np.meshgrid(hall.SEATS_X, hall.SEATS_Y, indexing="ij"), -1).reshape(-1, 2))
    dt = s.dt
    fs = 1 / dt
    if scene == "bach":
        stems, _ = signals.bach_stems(fs, fmax=FMAX, seconds=9.0)
        pos = hall.SOURCES["bach"]
    else:
        stems = signals.piano_stems(fs, fmax=FMAX, seconds=7.0)
        pos = hall.SOURCES["four_pianos"]
    amp = np.vstack([stems, np.zeros((int(1.0 * fs), stems.shape[1]))])
    n = len(amp)
    W, A = s._a(g.source_weights(pos, radius=1.2 * DX)), s._a(amp)
    p, vx, vy, step = stepper(g, s)
    accm = s.zeros((g.nx, g.ny))
    win = int(round(0.06 / dt))
    maps = []
    for i in range(n):
        step(W, A, i)
        wp.launch(s.k.accumulate, (g.nx, g.ny), [p, accm], device=s.dev)
        if (i + 1) % win == 0:
            maps.append(down(accm.numpy() / win, 4).astype(np.float32))
            accm.zero_()
        if i % 10000 == 0:
            print(f"music {scene} step {i}/{n} {time.time() - t_start:.0f}s", flush=True)
    np.savez(os.path.join(OUT, f"music_{scene}.npz"), maps=np.array(maps), win_s=win * dt, dt=dt,
             am=down(g.am, 4), wall_s=time.time() - t_start)
    print("done music", scene, time.time() - t_start, flush=True)


def tones():
    t_start = time.time()
    g, s = setup()
    dt = s.dt
    W = s._a(g.source_weights(hall.SOURCES["four_pianos"], radius=1.2 * DX))
    res = {}
    for note in ("C2", "G2", "C3", "G3", "C4", "G4", "C5"):
        f = signals.hz(note)
        n = int(1.0 / dt)
        tt = np.arange(n) * dt
        A = s._a(np.repeat((np.sin(2 * np.pi * f * tt) * np.clip(tt / 0.05, 0, 1))[:, None], 4, 1))
        p, vx, vy, step = stepper(g, s)
        accm = s.zeros((g.nx, g.ny))
        n0 = n - int(0.25 / dt)
        for i in range(n):
            step(W, A, i)
            if i >= n0:
                wp.launch(s.k.accumulate, (g.nx, g.ny), [p, accm], device=s.dev)
        res[note] = down(accm.numpy(), 2).astype(np.float32)
        print("tone", note, time.time() - t_start, flush=True)
    np.savez(os.path.join(OUT, "tones.npz"), **res, am=down(g.am, 2), wall_s=time.time() - t_start)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    mode = sys.argv[1]
    if mode == "survey":
        survey(int(sys.argv[2]))
    elif mode == "music":
        music(sys.argv[2])
    else:
        tones()
