"""Calibrate reverberation, then design the 30 wall-panel absorbers with the adjoint.

1. Calibrate the audience damping so the bare hall's low-frequency T60 is about 2.0 s, the order of the
   published occupied reverberation time of the Concertgebouw.
2. Objective: spatial variance (dB^2) of the reverberant bass level over 81 seats (window 0.08-1.2 s, so
   the direct sound is excluded). Sources: the two Matthaus-Passion choir positions. Signal: 40-160 Hz pulse.
3. Design: panel strengths s_k = sigmoid(theta_k) in (0, 1), sigma = 40 s_k 1/s. Fixed absorber budget:
   mean(s) = 0.5 is enforced exactly, by projecting theta back onto the budget after every step.
   Baseline: the same budget spread uniformly.
4. Optimiser: Adam on the wp.Tape gradient.
"""
import json
import os
import sys
import time

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sofia_acoustics import hall, solver
from sofia_acoustics.objective import seat_level_objective
from sofia_acoustics.roomacoustics import schroeder_t60
from sofia_acoustics.signals import training_pulse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "optimize.json")
DX, SIM, T0 = 0.25, 1.2, 0.08
MU, BUDGET, ITERS, LR = 0.0, 0.5, int(os.environ.get("ITERS", 60)), 0.25


def project(theta, budget=BUDGET):
    lo, hi = -30.0, 30.0
    for _ in range(80):
        c = 0.5 * (lo + hi)
        if (1 / (1 + np.exp(-(theta + c)))).mean() > budget:
            hi = c
        else:
            lo = c
    return theta + 0.5 * (lo + hi)


def calibrate(target=2.0):
    sig = 11.5
    log = []
    for _ in range(3):
        g = hall.build(DX, sigma_audience=sig, panels=False)
        s = solver.Acoustic2D(g)
        n = int(3.0 / s.dt)
        amp = np.zeros((n, 2))
        amp[:, 0] = training_pulse(n, s.dt)
        r = s.run(n, g.source_weights(hall.SOURCES["bach"]), amp)
        t60, _ = schroeder_t60(r["rec"], s.dt)
        log.append({"sigma_audience": sig, "t60": t60})
        print("calibrate", log[-1], flush=True)
        if abs(t60 / target - 1) < 0.03:
            break
        sig *= t60 / target
    return sig, log


def main():
    t_start = time.time()
    sig_aud, cal = calibrate()
    g = hall.build(DX, sigma_audience=sig_aud)
    s = solver.Acoustic2D(g)
    n, n0 = int(SIM / s.dt), int(T0 / s.dt)
    w = g.source_weights(hall.SOURCES["bach"])
    amp = np.repeat(training_pulse(n, s.dt)[:, None], 2, 1)

    def evaluate(theta):
        s.set_theta(theta)
        e = s.run(n, w, amp, n0=n0)["e"]
        return seat_level_objective(e)[0], e

    J_bare, e_bare = evaluate(None)
    theta = np.zeros(hall.N_PANELS)
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    hist = []
    for it in range(ITERS):
        t = time.time()
        tape, e, th = s.seat_energy_tape(theta, n, w, amp, n0=n0)
        J, dJde = seat_level_objective(e.numpy())
        tape.backward(grads={e: wp.array(dJde.astype(np.float32), dtype=wp.float32)})
        gJ = th.grad.numpy().astype(np.float64)
        tape.reset()
        del tape
        sk = 1 / (1 + np.exp(-theta))
        pen = MU * (sk.mean() - BUDGET) ** 2
        gpen = 2 * MU * (sk.mean() - BUDGET) * sk * (1 - sk) / len(sk)
        nrm = sk * (1 - sk)                              # normal of the budget surface mean(s) = const
        grad = gJ - (gJ @ nrm) / (nrm @ nrm) * nrm       # tangential (budget-preserving) gradient
        hist.append({"it": it, "J": J, "std_db": float(np.sqrt(J)), "penalty": float(pen), "mean_s": float(sk.mean()),
                     "s": sk.tolist(), "grad_norm": float(np.linalg.norm(grad)), "grad_raw_norm": float(np.linalg.norm(gJ)), "s_wall": round(time.time() - t, 1)})
        print(f"it {it:2d} J={J:.4f} dB^2 std={np.sqrt(J):.3f} dB mean_s={sk.mean():.3f} |g|={np.linalg.norm(grad):.3g} {time.time()-t:.1f}s", flush=True)
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        theta = project(theta - LR * (m / (1 - 0.9 ** (it + 1))) / (np.sqrt(v / (1 - 0.999 ** (it + 1))) + 1e-8))
    J_uni, e_uni = evaluate(np.zeros(hall.N_PANELS))
    J_opt, e_opt = evaluate(theta)
    s_opt = 1 / (1 + np.exp(-theta))
    res = {"dx": DX, "sim_s": SIM, "window_s": [T0, SIM], "steps": n, "sigma_audience": sig_aud, "calibration": cal,
           "smax": s.smax, "budget": BUDGET, "mu": MU, "lr": LR, "iters": ITERS,
           "J": {"bare": J_bare, "uniform": J_uni, "optimized": J_opt},
           "std_db": {"bare": float(np.sqrt(J_bare)), "uniform": float(np.sqrt(J_uni)), "optimized": float(np.sqrt(J_opt))},
           "seat_level_db": {k: (10 * np.log10(e_) - 10 * np.log10(e_).mean()).tolist()
                             for k, e_ in (("bare", e_bare), ("uniform", e_uni), ("optimized", e_opt))},
           "theta": theta.tolist(), "s_opt": s_opt.tolist(), "history": hist,
           "panels": {"side_edges_x": hall.SIDE_PANELS.tolist(), "rear_edges_y": hall.REAR_PANELS.tolist(),
                      "depth": hall.PANEL_DEPTH},
           "wall_s": round(time.time() - t_start, 1)}
    json.dump(res, open(OUT, "w"), indent=1)
    print(res["std_db"], res["wall_s"])


if __name__ == "__main__":
    main()
