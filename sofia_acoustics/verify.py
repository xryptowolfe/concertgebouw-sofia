"""Sofia-style verification gates. Each gate states its criterion before it runs and reports raw numbers."""
import math
import time

import numpy as np
from scipy.signal import find_peaks

from . import dsl, hall, solver
from .objective import seat_level_objective

C = solver.C


def g0_symbolic():
    ok = dsl.check_energy_identity()
    return {"name": "Energy identity of the SymPy system (de/dt + div(p v) = -rho sigma |v|^2 + p S/(rho c^2))",
            "criterion": "SymPy simplifies the residual to exactly 0", "status": "PASS" if ok else "FAIL"}


def g1_energy(dx=0.25, steps=20000, euler_steps=3000):
    """Rigid-walled hall with its chamfers, no absorption, no source: discrete energy must be conserved."""
    t0 = time.time()
    g = hall.build(dx, sigma_audience=0.0, sigma_choir=0.0, panels=False)
    xc, yc = g.cell_xy()
    p0 = np.exp(-((xc - 20.0) ** 2 + (yc - 11.0) ** 2) / (2 * 1.0 ** 2)) * g.am
    w = np.zeros((1, g.nx, g.ny))
    out = {}
    for prec in ("f64", "f32"):
        s = solver.Acoustic2D(g, precision=prec)
        r = s.run(steps, w, None, p0=p0, energy_every=100)
        E = np.array([e for _, e in r["energy"]])
        out[prec] = {"steps": steps, "sim_s": steps * s.dt, "max_rel_drift": float(np.abs(E / E[0] - 1).max()),
                     "trace": [[int(n), float(e / E[0])] for n, e in r["energy"][::10]]}
    s = solver.Acoustic2D(g, precision="f64")
    r = s.run(euler_steps, w, None, p0=p0, scheme="euler", energy_every=50)
    Ee = np.array([e for _, e in r["energy"]])
    ok_lf = out["f64"]["max_rel_drift"] < 1e-9 and out["f32"]["max_rel_drift"] < 1e-4
    grow = float(Ee[-1] / Ee[0]) if np.isfinite(Ee[-1]) else float("inf")
    return {"name": "Discrete energy conservation, leapfrog vs forward Euler (rigid hall, no absorption)",
            "criterion": "leapfrog |dE|/E < 1e-9 (float64) and < 1e-4 (float32) over 20,000 steps; forward Euler grows > 100x",
            "status": "PASS" if ok_lf and grow > 100 else "FAIL",
            "leapfrog": out, "euler": {"steps": euler_steps, "growth": grow,
                                        "trace": [[int(n), float(e / Ee[0])] for n, e in r["energy"]]},
            "dx": dx, "wall_s": round(time.time() - t0, 1)}


def analytic_modes(Lx, Ly, fmax):
    m = [(c_m, c_n, C / 2 * math.hypot(c_m / Lx, c_n / Ly)) for c_m in range(40) for c_n in range(40)]
    return sorted([t for t in m if 0 < t[2] <= fmax], key=lambda t: t[2])


def g2_modes(dx=0.5, T=32.0, fmax=20.0):
    """Impulse in the bare 44 x 28 m rigid box; the spectrum at a microphone must show the room modes."""
    t0 = time.time()
    g = hall.build(dx, box=True)
    s = solver.Acoustic2D(g, precision="f64")
    n = int(T / s.dt)
    xc, yc = g.cell_xy()
    p0 = np.exp(-((xc - 3.3) ** 2 + (yc - 2.1) ** 2) / (2 * 0.6 ** 2))
    r = s.run(n, np.zeros((1, g.nx, g.ny)), None, p0=p0)
    sig = r["rec"][:, 0] + r["rec"][:, 80]           # two corner-ish seats, both see most modes
    nfft = 1 << (int(np.ceil(np.log2(len(sig)))) + 2)
    from scipy.signal.windows import blackmanharris
    spec = np.abs(np.fft.rfft((sig - sig.mean()) * blackmanharris(len(sig)), nfft))
    f = np.fft.rfftfreq(nfft, s.dt)
    band = (f <= fmax) & (f >= 1.0)   # the (0,0) 'mode' is the conserved mean pressure
    sb_, fb_ = spec[band], f[band]
    pk, _ = find_peaks(sb_, prominence=sb_.max() * 1e-3)
    # parabolic refinement
    fp = []
    for k in pk:
        a, b, c_ = np.log(sb_[k - 1] + 1e-30), np.log(sb_[k] + 1e-30), np.log(sb_[k + 1] + 1e-30)
        fp.append(fb_[k] + 0.5 * (a - c_) / (a - 2 * b + c_) * (f[1] - f[0]))
    fp = np.array(fp)
    modes = analytic_modes(hall.LX, hall.LY, fmax)
    fa = np.array([m[2] for m in modes])
    res = 1.0 / T
    match = [float(np.abs(fa - x).min()) for x in fp]
    ok_a = len(fp) >= 15 and max(match) < res
    # (b) order of accuracy from a single pure mode, three grids
    rows = []
    mm, nn = 3, 2
    f_exact = C / 2 * math.hypot(mm / hall.LX, nn / hall.LY)
    for h in (1.0, 0.5, 0.25):
        gb = hall.build(h, box=True)
        sb = solver.Acoustic2D(gb, precision="f64")
        X, Y = gb.cell_xy()
        p0 = np.cos(mm * np.pi * X / hall.LX) * np.cos(nn * np.pi * Y / hall.LY)
        nb = int(4.0 / sb.dt)
        rb = sb.run(nb, np.zeros((1, gb.nx, gb.ny)), None, p0=p0)
        u = rb["rec"][:, 0]
        z = np.where(np.diff(np.sign(u)) != 0)[0]
        tz = (z + u[z] / (u[z] - u[z + 1])) * sb.dt          # linear interpolation of zero crossings
        f_meas = 0.5 / np.mean(np.diff(tz))
        lam = C * sb.dt / h
        kx, ky = mm * np.pi / hall.LX, nn * np.pi / hall.LY
        f_disc = 2 / sb.dt * math.asin(lam * math.hypot(math.sin(kx * h / 2), math.sin(ky * h / 2))) / (2 * math.pi)
        rows.append({"dx": h, "f_measured": f_meas, "f_discrete_theory": f_disc, "f_exact": f_exact,
                     "err_vs_exact": abs(f_meas - f_exact), "meas_minus_discrete": f_meas - f_disc})
    e = [r_["err_vs_exact"] for r_ in rows]
    orders = [math.log(e[i] / e[i + 1], 2) for i in range(2)]
    ok_b = all(1.8 < o < 2.2 for o in orders) and max(abs(r_["meas_minus_discrete"]) for r_ in rows) < 1e-4
    return {"name": "Room modes of the rigid 44 x 28 m box vs f_mn = (c/2) sqrt((m/Lx)^2 + (n/Ly)^2)",
            "criterion": f"(a) >= 15 spectral peaks below {fmax:.0f} Hz, each within one FFT bin (Blackman-Harris window) ({res:.3f} Hz) of an analytic mode; "
                         "(b) pure (3,2) mode: frequency error converges at order 2 +/- 0.2 and matches the scheme's own dispersion relation to 1e-4 Hz",
            "status": "PASS" if ok_a and ok_b else "FAIL",
            "peaks": [{"f": float(x), "nearest_mode": list(modes[int(np.abs(fa - x).argmin())][:2]),
                       "f_mode": float(fa[int(np.abs(fa - x).argmin())]), "err": m_} for x, m_ in zip(fp, match)],
            "n_peaks": len(fp), "max_err_hz": float(max(match)), "bin_hz": res,
            "spectrum": {"f": f[band][::4].tolist(), "a": (spec[band][::4] / spec[band].max()).tolist()},
            "modes": [{"m": m[0], "n": m[1], "f": m[2]} for m in modes],
            "order_rows": rows, "observed_orders": orders, "dx": dx, "wall_s": round(time.time() - t0, 1)}


def g3_adjoint(dx=0.5, sim_s=0.4, ndir=3, h=1e-4, seed=0):
    """Reverse-mode gradient of the seat-level objective through every generated kernel vs central FD."""
    from .signals import training_pulse
    t0 = time.time()
    g = hall.build(dx)
    s = solver.Acoustic2D(g, precision="f64")
    n = int(sim_s / s.dt)
    w = g.source_weights(hall.SOURCES["bach"])
    amp = np.repeat(training_pulse(n, s.dt)[:, None], 2, 1)
    rng = np.random.default_rng(seed)
    th0 = rng.normal(0, 1, hall.N_PANELS)

    def J_of(th):
        s.set_theta(th)
        e = s.run(n, w, amp)["e"]
        return seat_level_objective(e)[0]

    tape, e, theta = s.seat_energy_tape(th0, n, w, amp)
    J, dJde = seat_level_objective(e.numpy())
    import warp as wp
    tape.backward(grads={e: wp.array(dJde, dtype=s.T)})
    grad = theta.grad.numpy().copy()
    rows = []
    for k in range(ndir):
        d = rng.normal(0, 1, hall.N_PANELS)
        d /= np.linalg.norm(d)
        fd = (J_of(th0 + h * d) - J_of(th0 - h * d)) / (2 * h)
        ad = float(grad @ d)
        rows.append({"adjoint": ad, "fd": fd, "rel_err": abs(ad - fd) / max(abs(fd), 1e-30)})
    worst = max(r_["rel_err"] for r_ in rows)
    return {"name": "Adjoint through the generated Warp kernels (wp.Tape) vs central finite differences",
            "criterion": "relative error of directional derivatives dJ/dtheta . d < 1e-3 for 3 random directions",
            "status": "PASS" if worst < 1e-3 else "FAIL", "J": J, "rows": rows, "worst_rel_err": worst,
            "steps": n, "n_params": hall.N_PANELS, "dx": dx, "wall_s": round(time.time() - t0, 1)}
