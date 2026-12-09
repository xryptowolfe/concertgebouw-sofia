"""Verification gates for the 3-D solver. Each gate states its criterion and reports raw numbers."""
import math
import time

import numpy as np
import warp as wp
from scipy.signal import find_peaks
from scipy.signal.windows import blackmanharris

from . import dsl3, hall3, solver3

C = solver3.C


def g0_symbolic():
    ok = dsl3.check_energy_identity()
    return {"name": "3-D energy identity of the SymPy system", "criterion": "residual simplifies to exactly 0",
            "status": "PASS" if ok else "FAIL"}


def _blob(g, c, r):
    X, Y, Z = np.meshgrid(*[(np.arange(n) + 0.5) * g.dx for n in (g.nx, g.ny, g.nz)], indexing="ij")
    return np.exp(-((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) / (2 * r * r)) * g.am


def g1_energy(dx=0.5, steps=4000, euler_steps=1500):
    """Real hall geometry (stage, risers, podium benches, balconies, organ), rigid, no absorption."""
    t0 = time.time()
    g = hall3.build(dx, sigma_audience=0.0, sigma_orchestra=0.0)
    p0 = _blob(g, (25.0, 12.0, 6.0), 1.2)
    out = {}
    for prec in ("f64", "f32"):
        s = solver3.Acoustic3D(g, precision=prec)
        s.reset(p0)
        vo = [s.zeros(f.shape) for f in (s.vx, s.vy, s.vz)]
        E = []
        for n in range(steps):
            rec = n % 50 == 0
            if rec:
                for o, f in zip(vo, (s.vx, s.vy, s.vz)):
                    wp.copy(o, f)
            wp.launch(s.k.step_v, (g.nx + 1, g.ny + 1, g.nz + 1), [s.p, s.vx, s.vy, s.vz, s.am, s.sig, *s.args], device=s.dev)
            if rec:
                E.append((n, s.energy(*vo)))
            wp.launch(s.k.step_p, (g.nx, g.ny, g.nz), [s.vx, s.vy, s.vz, s.p, s.am, s.bt, *s.args], device=s.dev)
        e = np.array([v for _, v in E])
        out[prec] = {"steps": steps, "sim_s": steps * s.dt, "max_rel_drift": float(np.abs(e / e[0] - 1).max()),
                     "trace": [[int(n), float(v / e[0])] for n, v in E[::4]]}
    # forward-Euler control: pressure advanced with the OLD velocity
    s = solver3.Acoustic3D(g, precision="f64")
    s.reset(p0)
    vo = [s.zeros(f.shape) for f in (s.vx, s.vy, s.vz)]
    Ee = []
    for n in range(euler_steps):
        for o, f in zip(vo, (s.vx, s.vy, s.vz)):
            wp.copy(o, f)
        if n % 50 == 0:
            P = s.p.numpy()
            Ee.append((n, float((P ** 2).sum() / (2 * 1.2 * C ** 2) + 0.5 * 1.2 * sum((f.numpy() ** 2).sum() for f in vo))))
        wp.launch(s.k.step_v, (g.nx + 1, g.ny + 1, g.nz + 1), [s.p, s.vx, s.vy, s.vz, s.am, s.sig, *s.args], device=s.dev)
        wp.launch(s.k.step_p, (g.nx, g.ny, g.nz), [*vo, s.p, s.am, s.bt, *s.args], device=s.dev)
    ee = np.array([v for _, v in Ee])
    grow = float(ee[-1] / ee[0]) if np.isfinite(ee[-1]) else float("inf")
    ok = out["f64"]["max_rel_drift"] < 1e-9 and out["f32"]["max_rel_drift"] < 1e-4 and grow > 100
    return {"name": "Discrete energy in the 3-D hall (stage, benches, balconies, organ), leapfrog vs forward Euler",
            "criterion": "leapfrog |dE|/E < 1e-9 (float64), < 1e-4 (float32) over 4,000 steps; forward Euler grows > 100x",
            "status": "PASS" if ok else "FAIL", "leapfrog": out,
            "euler": {"steps": euler_steps, "growth": grow, "trace": [[int(n), float(v / ee[0]) if np.isfinite(v) else None] for n, v in Ee]},
            "cells": int(g.nx * g.ny * g.nz), "dx": dx, "wall_s": round(time.time() - t0, 1)}


def modes3(fmax):
    L = (hall3.LX, hall3.LY, hall3.LZ)
    m = []
    for a in range(30):
        for b in range(30):
            for c in range(30):
                f = C / 2 * math.sqrt((a / L[0]) ** 2 + (b / L[1]) ** 2 + (c / L[2]) ** 2)
                if 0 < f <= fmax:
                    m.append((a, b, c, f))
    return sorted(m, key=lambda t: t[3])


def g2_modes(dx=0.5, T=24.0, fmax=20.0):
    """Rigid 44 x 28 x 17 m box: impulse spectrum vs f_lmn, then the order of accuracy of one pure mode."""
    t0 = time.time()
    g = hall3.build(dx, box=True)
    s = solver3.Acoustic3D(g, precision="f64")
    s.reset(_blob(g, (0.0, 0.0, 0.0), 0.8))                 # source in one corner
    rc = np.array([[g.nx - 1, g.ny - 1, g.nz - 1]])         # microphone in the opposite corner: every mode has an antinode there
    s.set_receivers(rc)
    n = int(T / s.dt)
    rp, rv = s.zeros((n, 1)), tuple(s.zeros((n, 1)) for _ in range(3))
    for i in range(n):
        s.step()
        s.record(rp, rv, i)
    sig = rp.numpy().sum(1)
    nfft = 1 << (int(np.ceil(np.log2(len(sig)))) + 2)
    spec = np.abs(np.fft.rfft((sig - sig.mean()) * blackmanharris(len(sig)), nfft))
    f = np.fft.rfftfreq(nfft, s.dt)
    band = (f >= 1.0) & (f <= fmax)
    sb, fb = spec[band], f[band]
    pk, _ = find_peaks(sb, prominence=sb.max() * 1e-3)
    fp = []
    for k in pk:
        a, b, c_ = np.log(sb[k - 1:k + 2] + 1e-30)
        fp.append(fb[k] + 0.5 * (a - c_) / (a - 2 * b + c_) * (f[1] - f[0]))
    fp = np.array(fp)
    md = modes3(fmax)
    fa = np.array([m[3] for m in md])
    match = [float(np.abs(fa - x).min()) for x in fp]
    res = 1.0 / T
    # resolvable analytic modes: further than 3 bins from every other mode frequency
    resolvable = [k for k in range(len(fa)) if np.all(np.abs(np.delete(fa, k) - fa[k]) > 3 * res) and fa[k] > 1.5]
    found = [k for k in resolvable if len(fp) and np.abs(fp - fa[k]).min() < res]
    spurious = [float(x) for x, m in zip(fp, match) if m >= res]
    ok_a = len(found) == len(resolvable) and not spurious
    rows = []
    L = (hall3.LX, hall3.LY, hall3.LZ)
    q = (2, 1, 1)
    f_exact = C / 2 * math.sqrt(sum((q[i] / L[i]) ** 2 for i in range(3)))
    for h in (1.0, 0.5, 0.25):
        gb = hall3.build(h, box=True)
        sb_ = solver3.Acoustic3D(gb, precision="f64")
        X, Y, Z = np.meshgrid(*[(np.arange(nn) + 0.5) * h for nn in (gb.nx, gb.ny, gb.nz)], indexing="ij")
        p0 = np.cos(q[0] * np.pi * X / L[0]) * np.cos(q[1] * np.pi * Y / L[1]) * np.cos(q[2] * np.pi * Z / L[2])
        sb_.reset(p0)
        sb_.set_receivers(np.array([[0, 0, 0]]))
        nb = int(3.0 / sb_.dt)
        rp1, rv1 = sb_.zeros((nb, 1)), tuple(sb_.zeros((nb, 1)) for _ in range(3))
        for i in range(nb):
            sb_.step()
            sb_.record(rp1, rv1, i)
        u = rp1.numpy()[:, 0]
        zc = np.where(np.diff(np.sign(u)) != 0)[0]
        tz = (zc + u[zc] / (u[zc] - u[zc + 1])) * sb_.dt
        f_meas = 0.5 / np.mean(np.diff(tz))
        lam = C * sb_.dt / h
        ks = [q[i] * np.pi / L[i] for i in range(3)]
        f_disc = 2 / sb_.dt * math.asin(lam * math.sqrt(sum(math.sin(k * h / 2) ** 2 for k in ks))) / (2 * math.pi)
        rows.append({"dx": h, "f_measured": f_meas, "f_discrete_theory": f_disc, "f_exact": f_exact,
                     "err_vs_exact": abs(f_meas - f_exact), "meas_minus_discrete": f_meas - f_disc})
    e = [r["err_vs_exact"] for r in rows]
    orders = [math.log(e[i] / e[i + 1], 2) for i in range(2)]
    ok_b = all(1.8 < o < 2.2 for o in orders) and max(abs(r["meas_minus_discrete"]) for r in rows) < 1e-4
    return {"name": "Modes of the rigid 44 x 28 x 17 m box vs f_lmn = (c/2) sqrt((l/Lx)^2 + (m/Ly)^2 + (n/Lz)^2)",
            "criterion": f"(a) corner-to-corner impulse: every resolvable analytic mode below {fmax:.0f} Hz (more than 3 bins from its neighbours) "
                         f"has a spectral peak within one FFT bin ({res:.3f} Hz), and no peak is more than one bin from an analytic mode; "
                         "(b) pure (2,1,1) mode on 1 / 0.5 / 0.25 m grids: order 2 +/- 0.2 and equal to the scheme's dispersion relation to 1e-4 Hz",
            "n_modes": len(fa), "n_resolvable": len(resolvable), "n_found": len(found), "spurious": spurious,
            "history": "First run: criterion '>= 20 peaks below 14 Hz' was impossible (only 14 modes exist below 14 Hz) and the "
                       "2 m grid did not divide the 17 m height; both test-design errors were fixed, the physics was not touched.",
            "status": "PASS" if ok_a and ok_b else "FAIL", "n_peaks": len(fp), "max_err_hz": float(max(match)),
            "bin_hz": res, "peaks": [{"f": float(x), "mode": list(md[int(np.abs(fa - x).argmin())][:3]),
                                       "f_mode": float(fa[int(np.abs(fa - x).argmin())]), "err": m} for x, m in zip(fp, match)],
            "spectrum": {"f": fb[::2].tolist(), "a": (sb[::2] / sb.max()).tolist()},
            "order_rows": rows, "observed_orders": orders, "wall_s": round(time.time() - t0, 1)}


def g3_reciprocity(dx=0.5, sim_s=1.0):
    """Swap source and listener in the absorbing 3-D hall: the impulse responses must be identical."""
    t0 = time.time()
    g = hall3.build(dx, sigma_audience=10.0)
    A = np.array([12.0, 10.0, float(hall3.stage_floor(12.0, 10.0)) + 1.0])     # a violin desk
    B = np.array([41.0, 20.0, hall3.BALC_Z + 1.6])                              # rear balcony seat
    s = solver3.Acoustic3D(g, precision="f64")
    n = int(sim_s / s.dt)
    from .signals import training_pulse
    amp = s.arr(training_pulse(n, s.dt, 20.0, 120.0)[:, None])
    h = []
    for src, rcv in ((A, B), (B, A)):
        s.reset()
        s.set_sources([(g.cell(src[None]), np.array([1.0 / g.dx ** 3]))])
        s.set_receivers(g.cell(rcv[None]))
        rp, rv = s.zeros((n, 1)), tuple(s.zeros((n, 1)) for _ in range(3))
        for i in range(n):
            s.step(amp, i)
            s.record(rp, rv, i)
        h.append(rp.numpy()[:, 0])
    err = float(np.abs(h[0] - h[1]).max() / np.abs(h[0]).max())
    return {"name": "Acoustic reciprocity in the absorbing 3-D hall (stage desk <-> rear balcony seat)",
            "criterion": "max |h_AB - h_BA| / max |h_AB| < 1e-10 (float64)", "status": "PASS" if err < 1e-10 else "FAIL",
            "rel_err": err, "steps": n, "trace_ab": h[0][::20].tolist(), "trace_ba": h[1][::20].tolist(),
            "dt20": 20 * s.dt, "wall_s": round(time.time() - t0, 1)}


# ---------------- v3.2: locally reacting surface impedance (dsl3 beta term) ----------------
SURF_TEST = {"wall": 0.05, "ceiling": 0.05, "audience": 0.5}


def g0b_boundary_symbolic():
    ok = dsl3.check_energy_identity() and dsl3.check_boundary_dissipation()
    return {"name": "Energy identity with the impedance term, and the term equals the face flux Y p^2",
            "criterion": "de/dt + div(pv) = -rho sigma |v|^2 - beta p^2 + pS/(rho c^2) exactly; -beta p^2 = -(Y p) p dx^2 / dx^3",
            "status": "PASS" if ok else "FAIL"}


def g4_impedance_energy(dx=0.5, steps=1500):
    """Real hall with impedance walls, ceiling and seat blocks, no sigma: the discrete energy must fall by exactly
    the Crank-Nicolson boundary loss each step, E(n+1) - E(n) = -dt sum beta ((p(n+1) + p(n)) / 2)^2 dV."""
    t0 = time.time()
    g = hall3.build(dx, surface=SURF_TEST)
    p0 = _blob(g, (25.0, 12.0, 6.0), 1.2)
    out = {}
    for prec in ("f64", "f32"):
        s = solver3.Acoustic3D(g, precision=prec)
        s.reset(p0)
        vo = [s.zeros(f.shape) for f in (s.vx, s.vy, s.vz)]
        bt = g.beta.astype(np.float64)
        E, D = [], []
        for n in range(steps):
            for o, f in zip(vo, (s.vx, s.vy, s.vz)):
                wp.copy(o, f)
            wp.launch(s.k.step_v, (g.nx + 1, g.ny + 1, g.nz + 1), [s.p, s.vx, s.vy, s.vz, s.am, s.sig, *s.args], device=s.dev)
            E.append(s.energy(*vo))
            pn = s.p.numpy().astype(np.float64)
            wp.launch(s.k.step_p, (g.nx, g.ny, g.nz), [s.vx, s.vy, s.vz, s.p, s.am, s.bt, *s.args], device=s.dev)
            pm = 0.5 * (s.p.numpy().astype(np.float64) + pn)
            D.append(s.dt * float((bt * pm * pm).sum()) * dx ** 3)
        E, D = np.array(E), np.array(D)
        res = np.abs(E[1:] - E[:-1] + D[:-1]) / E[0]
        out[prec] = {"max_balance_residual": float(res.max()), "energy_left": float(E[-1] / E[0]),
                     "monotone": bool(np.all(np.diff(E) <= 1e-15 * E[0] if prec == "f64" else np.diff(E) <= 1e-6 * E[0])),
                     "trace": E[::25].tolist()}
    ok = out["f64"]["max_balance_residual"] < 1e-12 and out["f32"]["max_balance_residual"] < 1e-5 and out["f64"]["monotone"] \
        and out["f64"]["energy_left"] < 0.9
    return {"name": "Discrete energy balance with impedance boundaries in the 3-D hall",
            "criterion": "every step |E(n+1) - E(n) + dt sum beta pbar^2 dV| / E0 < 1e-12 (float64), < 1e-5 (float32); energy never rises",
            "status": "PASS" if ok else "FAIL", "surface": SURF_TEST, "steps": steps, "dx": dx, **{k: v for k, v in out.items()},
            "wall_s": round(time.time() - t0, 1)}


def g3b_reciprocity_impedance(dx=0.5, sim_s=1.0):
    """g3 with impedance boundaries instead of volumetric drag."""
    t0 = time.time()
    g = hall3.build(dx, surface=SURF_TEST)
    A = np.array([12.0, 10.0, float(hall3.stage_floor(12.0, 10.0)) + 1.0])
    B = np.array([41.0, 20.0, hall3.BALC_Z + 1.6])
    s = solver3.Acoustic3D(g, precision="f64")
    n = int(sim_s / s.dt)
    from .signals import training_pulse
    amp = s.arr(training_pulse(n, s.dt, 20.0, 120.0)[:, None])
    h = []
    for src, rcv in ((A, B), (B, A)):
        s.reset()
        s.set_sources([(g.cell(src[None]), np.array([1.0 / g.dx ** 3]))])
        s.set_receivers(g.cell(rcv[None]))
        rp, rv = s.zeros((n, 1)), tuple(s.zeros((n, 1)) for _ in range(3))
        for i in range(n):
            s.step(amp, i)
            s.record(rp, rv, i)
        h.append(rp.numpy()[:, 0])
    err = float(np.abs(h[0] - h[1]).max() / np.abs(h[0]).max())
    return {"name": "Reciprocity with impedance boundaries (stage desk <-> rear balcony seat)",
            "criterion": "max |h_AB - h_BA| / max |h_AB| < 1e-10 (float64)", "status": "PASS" if err < 1e-10 else "FAIL",
            "rel_err": err, "steps": n, "wall_s": round(time.time() - t0, 1)}


def _duct_reflection(xi, dx, L=30.0, x0=15.0, xm=22.0, w=0.3, ppw=()):
    nx, ny, nz = int(round(L / dx)), 2, 2
    am = np.ones((nx, ny, nz), np.float32)
    beta = hall3.impedance_beta(am, np.zeros_like(am), (0.0, xi / hall3.RHO_C, 0, 0, 0, 0), dx)
    g = hall3.Grid3(dx, nx, ny, nz, am, np.zeros_like(am), np.zeros((nx, ny), np.int32), beta)
    s = solver3.Acoustic3D(g, precision="f64")
    X = (np.arange(nx) + 0.5) * dx
    s.reset(np.broadcast_to(np.exp(-(X - x0) ** 2 / (2 * w * w))[:, None, None], am.shape))
    s.set_receivers(np.array([[int(xm / dx), 0, 0]]))
    n = int((2 * L - x0 - xm + 3) / C / s.dt)
    rp, rv = s.zeros((n, 1)), tuple(s.zeros((n, 1)) for _ in range(3))
    for i in range(n):
        s.step()
        s.record(rp, rv, i)
    u = rp.numpy()[:, 0]
    t = (np.arange(n) + 1) * s.dt
    hw = 6 * w if not ppw else 2.5
    win = lambda d: np.abs(t * C - d) < hw
    inc, ref = u[win(xm - x0)], u[win(2 * L - x0 - xm)]
    r = np.sqrt((ref ** 2).sum() / (inc ** 2).sum()) * np.sign(ref[np.abs(ref).argmax()] * inc[np.abs(inc).argmax()])
    if not ppw:
        return float(r)
    nf = 1 << 14
    Fi, Fr = np.fft.rfft(inc, nf), np.fft.rfft(ref, nf)
    f = np.fft.rfftfreq(nf, s.dt)
    spec = {}
    for q in ppw:
        k = int(np.argmin(np.abs(f - C / (q * dx))))
        spec[q] = complex(Fr[k] / Fi[k])
    return float(r), spec


def g5_reflection(xis=(0.0, 0.05, 0.25, 0.5, 1.0, 2.0, 4.0)):
    """Plane wave in a rigid duct hitting an impedance end wall: R must equal (1 - xi) / (1 + xi).
    The impedance acts on the cell next to the face (half a cell from it), so the complex R carries an
    O(k dx) error: |R| converges at second order where R != 0 and at first order at the matched point."""
    t0 = time.time()
    rows = []
    PPW = (8, 12, 16, 32)
    _, rig = _duct_reflection(0.0, 0.025, w=0.08, ppw=PPW)       # same path, rigid end: removes propagation and windowing
    for xi in xis:
        th = (1 - xi) / (1 + xi)
        r1, r2 = _duct_reflection(xi, 0.05), _duct_reflection(xi, 0.025)
        _, sp_ = _duct_reflection(xi, 0.025, w=0.08, ppw=PPW)
        sp_ = {q: float(abs(sp_[q] / rig[q])) for q in PPW}
        rows.append({"xi": xi, "R_theory": th, "R_dx0.05": r1, "R_dx0.025": r2, "err_dx0.05": abs(r1 - th), "err_dx0.025": abs(r2 - th),
                     "absR_vs_ppw": sp_, "abs_err_8ppw": abs(sp_[8] - abs(th)), "abs_err_16ppw": abs(sp_[16] - abs(th))})
    ok = all(r["err_dx0.025"] < 0.02 for r in rows) and all(r["err_dx0.05"] / max(r["err_dx0.025"], 1e-14) > 1.8 for r in rows if r["xi"] > 0)
    return {"name": "Normal-incidence reflection from an impedance wall vs R = (1 - xi) / (1 + xi), xi = rho c / Z",
            "criterion": "pulse (width 0.3 m) in a rigid duct: |R - R_theory| < 0.02 on the 2.5 cm grid for every xi, and the error "
                         "falls at least first order (x1.8) from 5 cm to 2.5 cm; |R(f)| at 8 / 12 / 16 / 32 points per wavelength reported",
            "status": "PASS" if ok else "FAIL", "rows": rows, "wall_s": round(time.time() - t0, 1)}
