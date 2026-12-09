"""The 27/28 Jan 2027 concert, simulated in 3-D at every ticketed seat.

  concert3d.py calibrate S1 S2 ...   bare-hall decay with the audience damping set to each S (1/s); prints T30 per band
  concert3d.py calsurf XW XA [XA ...] (v3.2) same, with impedance boundaries: wall/ceiling xi = XW, audience xi = XA
  concert3d.py impulse G [G ...]     impulse response of instrument group G at all 1,954 seats (+ wavefront slices)

Environment: DX (m, default 0.25), DEVICE (cpu | cuda:0), SIGMA (audience damping, 1/s), RIR_S (s, default 2.4),
OUT (output folder, default results/c3d_dx<DX>). Same code on CPU and CUDA.
Outputs per group: impulse_G.npz with
  p, vx, vy, vz  (n_out, 1954) float16 (rho c v, cell-centred), multiplied back by 'scale' (one value per seat from v3.2,
                 a single scalar before), resampled to fs_out = 3 * fmax (fmax = c / (8 dx)), scaled by 'scale'
  slices (optional): ear-height plan and long section every 4 ms for 0.32 s, groups 0, 1, 8 only
"""
import json
import math
import os
import sys
import time

import numpy as np
import warp as wp
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sofia_acoustics import hall3, signals, solver3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DX = float(os.environ.get("DX", 0.25))
DEV = os.environ.get("DEVICE", "cpu")
FMAX = 343.0 / (8 * DX)
OUT = os.environ.get("OUT", os.path.join(ROOT, "results", f"c3d_dx{DX:g}"))
RIR_S = float(os.environ.get("RIR_S", 2.4))
T_PULSE = 0.006 if DX < 0.1 else 0.012
SLICE_GROUPS = (0, 1, 8)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def octave_t30(h, fs, bands):
    """Per octave band: EDT (0 to -10 dB) and T20 (-5 to -25 dB, x3) from the Schroeder decay, median over seats.
    The decay is integrated only over the first 85 % of the record and a fit is accepted only if it ends there,
    so a record that is too short gives None instead of a truncation artefact."""
    from scipy.signal import butter, sosfiltfilt
    out = {}
    for fc in bands:
        lo, hi = fc / math.sqrt(2), fc * math.sqrt(2)
        if hi > 0.45 * fs:
            continue
        x = sosfiltfilt(butter(4, [lo, hi], btype="band", fs=fs, output="sos"), h, axis=0)
        e = x[: int(0.85 * len(x))] ** 2
        edc = np.cumsum(e[::-1], 0)[::-1]
        L = 10 * np.log10(edc / edc[:1] + 1e-30)
        lim = int(0.9 * len(L))
        t20, edt = [], []
        for q in range(L.shape[1]):
            for lo_, hi_, store in ((-5, -25, t20), (0, -10, edt)):
                i0, i1 = np.argmax(L[:, q] <= lo_), np.argmax(L[:, q] <= hi_)
                if i1 > i0 + 2 and i1 < lim and L[i1, q] <= hi_:
                    sl = np.polyfit(np.arange(i0, i1) / fs, L[i0:i1, q], 1)[0]
                    store.append(-60.0 / sl)
        out[fc] = {"T20": float(np.median(t20)) if len(t20) > L.shape[1] // 2 else None,
                   "EDT": float(np.median(edt)) if len(edt) > L.shape[1] // 2 else None,
                   "n_fit": len(t20)}
    return out


SURFACE = json.loads(os.environ["SURFACE"]) if os.environ.get("SURFACE") else None   # v3.2: {"wall":..,"ceiling":..,"audience":..}


def setup(sigma, surface=None):
    surface = surface or SURFACE
    g = hall3.build(DX, sigma_audience=sigma, surface=surface)
    s = solver3.Acoustic3D(g, device=DEV)
    seats, ears, _ = hall3.load_seats()
    s.set_receivers(g.cell(ears))
    return g, s, seats, ears


def run_group(g, s, groups, n, pulse, slices=False):
    """groups: list of group indices fired together with the same pulse (one impulse response)."""
    s.reset()
    s.set_sources([g.source_cells(k) for k in groups])
    amp = s.arr(np.repeat(pulse[:, None], len(groups), 1))
    rp, rv = s.zeros((n, s.nrcv)), tuple(s.zeros((n, s.nrcv)) for _ in range(3))
    sl = []
    if slices:
        fk = s.arr(g.floor_k, wp.int32)
        jy = int(hall3.ORCH[0][0][1] / g.dx)
        plan, sec = s.zeros((g.nx, g.ny)), s.zeros((g.nx, g.nz))
        every = max(1, int(round(0.004 / s.dt)))
    t0 = time.time()
    for i in range(n):
        s.step(amp, i)
        s.record(rp, rv, i)
        if slices and i % every == 0 and i * s.dt < 0.32:
            wp.launch(s.k.slice_z, (g.nx, g.ny), [s.p, fk, plan], device=s.dev)
            wp.launch(s.k.slice_y, (g.nx, g.nz), [s.p, jy, sec], device=s.dev)
            sl.append((plan.numpy().astype(np.float16), sec.numpy().astype(np.float16)))
        if i % 2000 == 0:
            done = (i + 1) / n
            log(f"groups {groups} step {i}/{n}  {time.time() - t0:.0f}s  eta {(time.time() - t0) / done * (1 - done):.0f}s")
    wp.synchronize()
    return rp.numpy(), np.stack([a.numpy() for a in rv], -1), sl, time.time() - t0


def resample_out(x, dt, fs_out):
    from fractions import Fraction
    fr = Fraction(fs_out * dt).limit_denominator(200)
    y = resample_poly(x.astype(np.float64), fr.numerator, fr.denominator, axis=0)
    return y, fr.numerator / fr.denominator / dt


def calibrate(sigmas, surfaces=None):
    os.makedirs(OUT, exist_ok=True)
    res = {}
    for q, sgm in enumerate(sigmas):
        g, s, seats, ears = setup(sgm, surfaces[q] if surfaces else None)
        n = int(min(RIR_S, 2.0) / s.dt)
        pulse = signals.training_pulse(n, s.dt, 40.0, FMAX, t0=T_PULSE)
        # a spread of orchestra groups fired together: a broad, stage-wide source
        rp, rv, _, wall = run_group(g, s, [1, 4, 6, 8], n, pulse)
        tp = int(T_PULSE / s.dt) + 1
        sub = np.arange(0, s.nrcv, 7)
        h = rp[tp:, sub].astype(np.float64)
        bands = [f for f in (63, 125, 250, 500, 1000) if f * math.sqrt(2) < FMAX]
        key = json.dumps(surfaces[q]) if surfaces else str(sgm)
        res[key] = {"bands": octave_t30(h, 1 / s.dt, bands), "wall_s": wall, "steps": n}
        log("setting", key, res[key])
    tag = "surf_" + "_".join(f"w{v['wall']}a{v['audience']}" for v in surfaces) if surfaces else "_".join(map(str, sigmas))
    json.dump({"dx": DX, "fmax": FMAX, "surfaces": surfaces, "results": res}, open(os.path.join(OUT, f"calibrate_{tag}.json"), "w"), indent=1)


def impulse(groups):
    os.makedirs(OUT, exist_ok=True)
    sigma = float(os.environ["SIGMA"])
    g, s, seats, ears = setup(sigma)
    n = int(RIR_S / s.dt)
    pulse = signals.training_pulse(n, s.dt, 30.0, FMAX, t0=T_PULSE)
    fs_out = 3.0 * FMAX
    for k in groups:
        rp, rv, sl, wall = run_group(g, s, [k], n, pulse, slices=(k in SLICE_GROUPS))
        P, fs_o = resample_out(rp, s.dt, fs_out)
        V = np.stack([resample_out(rv[:, :, c], s.dt, fs_out)[0] for c in range(3)], -1)
        V *= 1.2 * 343.0                          # rho c v: pressure units, comparable with p
        Vy = V[:, :, 1]
        pulse_o, _ = resample_out(pulse[:, None], s.dt, fs_out)
        # per-seat scale (v3.2): a far seat starts 20-25 dB below a front-row seat, and with one global scale its
        # -25 dB decay tail would sit ~50 dB down, in float16 quantisation noise. scale[q] = max |p, rho c v| at seat q.
        sc = np.maximum(np.abs(P).max(0), np.abs(V).max((0, 2))).astype(np.float32)
        sc[sc == 0] = 1.0
        extra = {}
        if sl:
            extra = {"plan": np.array([a for a, _ in sl]), "section": np.array([b for _, b in sl]), "slice_dt": 0.004,
                     "floor_k": g.floor_k, "am_plan": np.take_along_axis(g.am, g.floor_k[:, :, None], 2)[:, :, 0],
                     "am_section": g.am[:, int(hall3.ORCH[0][0][1] / g.dx), :]}
        np.savez_compressed(os.path.join(OUT, f"impulse_{k}.npz"), p=(P / sc).astype(np.float16), vx=(V[:, :, 0] / sc).astype(np.float16), vy=(Vy / sc).astype(np.float16), vz=(V[:, :, 2] / sc).astype(np.float16),
                            scale=sc, fs=fs_o, dt_sim=s.dt, pulse=pulse_o[:, 0].astype(np.float32), t_pulse=T_PULSE,
                            dx=DX, fmax=FMAX, sigma=sigma, surface=json.dumps(SURFACE), group=k, wall_s=wall, steps=n, cells=g.nx * g.ny * g.nz,
                            device=DEV, **extra)
        log(f"saved group {k} ({hall3.GROUPS[k]}) wall {wall:.0f}s fs_out {fs_o:.1f}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "calibrate":
        calibrate([float(v) for v in sys.argv[2:]])
    elif mode == "calsurf":
        xw = float(sys.argv[2])
        xa = [float(v) for v in sys.argv[3:]]
        calibrate([0.0] * len(xa), [{"wall": xw, "ceiling": xw, "audience": a} for a in xa])
    else:
        impulse([int(v) for v in sys.argv[2:]])
