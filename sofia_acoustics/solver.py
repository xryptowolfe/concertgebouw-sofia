"""Time stepping with the generated kernels: a fast in-place path and a differentiable (wp.Tape) path."""
import math

import numpy as np
import warp as wp

from . import lower

wp.config.quiet = True
wp.init()

RHO, C = 1.2, 343.0


class Acoustic2D:
    def __init__(self, grid, precision="f32", device="cpu", cfl=0.9, rho=RHO, c=C, theta=None, smax=40.0):
        self.g, self.dev, self.prec = grid, device, precision
        self.k = lower.build(precision)
        self.T = wp.float64 if precision == "f64" else wp.float32
        self.npt = np.float64 if precision == "f64" else np.float32
        self.rho, self.c = rho, c
        self.dt = cfl * grid.dx / (c * math.sqrt(2.0))
        a = lambda v, **kw: wp.array(np.ascontiguousarray(v, dtype=self.npt), dtype=self.T, device=device, **kw)
        self._a = a
        self.am, self.mx, self.my = a(grid.am), a(grid.mx), a(grid.my)
        self.base_x, self.base_y = a(grid.sx), a(grid.sy)
        self.pid_x = wp.array(grid.pid_x, dtype=wp.int32, device=device)
        self.pid_y = wp.array(grid.pid_y, dtype=wp.int32, device=device)
        self.si = wp.array(grid.seats[:, 0].astype(np.int32), dtype=wp.int32, device=device)
        self.sj = wp.array(grid.seats[:, 1].astype(np.int32), dtype=wp.int32, device=device)
        self.smax = smax
        self.set_theta(theta)

    # ------------------------------------------------------------------ damping from panel parameters
    def set_theta(self, theta, requires_grad=False):
        from .hall import N_PANELS
        th = np.full(N_PANELS, -30.0) if theta is None else np.asarray(theta)   # -30: panels off
        self.theta = self._a(th, requires_grad=requires_grad)
        self.sx = self._a(np.zeros_like(self.g.sx), requires_grad=requires_grad)
        self.sy = self._a(np.zeros_like(self.g.sy), requires_grad=requires_grad)
        self._sigma()

    def _sigma(self):
        wp.launch(self.k.sigma_faces, self.g.sx.shape, [self.base_x, self.pid_x, self.theta, self.T(self.smax), self.sx], device=self.dev)
        wp.launch(self.k.sigma_faces, self.g.sy.shape, [self.base_y, self.pid_y, self.theta, self.T(self.smax), self.sy], device=self.dev)

    def zeros(self, shape, rg=False):
        return wp.zeros(shape, dtype=self.T, device=self.dev, requires_grad=rg)

    # ------------------------------------------------------------------ fast path
    def run(self, nsteps, w, amp, p0=None, scheme="leapfrog", accumulate_windows=None, snapshots=None,
            energy_every=0, n0=0):
        """In-place stepping. w: (nsrc, nx, ny) source weights; amp: (nsteps, nsrc) source strengths.
        scheme='euler' advances p with the OLD velocity (forward Euler), the unstable control for G1.
        accumulate_windows: steps per window -> list of time-integrated p^2 maps (interference maps).
        snapshots: iterable of step indices at which p is copied out."""
        g, T, dev = self.g, self.T, self.dev
        p = self._a(p0 if p0 is not None else np.zeros((g.nx, g.ny)))
        vx, vy = self.zeros((g.nx + 1, g.ny)), self.zeros((g.nx, g.ny + 1))
        vxo, vyo = self.zeros((g.nx + 1, g.ny)), self.zeros((g.nx, g.ny + 1))
        W = self._a(w)
        A = self._a(amp if amp is not None else np.zeros((nsteps, w.shape[0])))
        rec = self.zeros((nsteps, g.seats.shape[0]))
        e = self.zeros(g.seats.shape[0])
        acc = self.zeros((g.nx, g.ny)) if accumulate_windows else None
        maps, snaps, energy = [], {}, []
        snapshots = set(snapshots or [])
        args = (T(self.rho), T(self.c), T(self.dt), T(g.dx))
        dA = g.dx ** 2
        for n in range(nsteps):
            if scheme == "leapfrog":
                if energy_every:
                    wp.copy(vxo, vx); wp.copy(vyo, vy)
                wp.launch(self.k.step_v, (g.nx + 1, g.ny + 1), [p, vx, vy, vx, vy, self.sx, self.sy, self.mx, self.my, *args], device=dev)
                if energy_every and n % energy_every == 0:
                    # modified (staggered-in-time) energy, exactly conserved by leapfrog without damping
                    P = p.numpy().astype(np.float64)
                    e_n = (P ** 2).sum() / (2 * self.rho * self.c ** 2) * dA + 0.5 * self.rho * dA * (
                        (vxo.numpy() * vx.numpy()).sum() + (vyo.numpy() * vy.numpy()).sum())
                    energy.append((n, float(e_n)))
                wp.launch(self.k.step_p, (g.nx, g.ny), [vx, vy, p, p, self.am, W, A, n, *args], device=dev)
            else:
                if energy_every and n % energy_every == 0:
                    P = p.numpy().astype(np.float64)
                    e_n = (P ** 2).sum() / (2 * self.rho * self.c ** 2) * dA + 0.5 * self.rho * dA * (
                        (vx.numpy().astype(np.float64) ** 2).sum() + (vy.numpy().astype(np.float64) ** 2).sum())
                    energy.append((n, float(e_n)))
                wp.copy(vxo, vx); wp.copy(vyo, vy)
                wp.launch(self.k.step_v, (g.nx + 1, g.ny + 1), [p, vxo, vyo, vx, vy, self.sx, self.sy, self.mx, self.my, *args], device=dev)
                wp.launch(self.k.step_p, (g.nx, g.ny), [vxo, vyo, p, p, self.am, W, A, n, *args], device=dev)
            wp.launch(self.k.record, g.seats.shape[0], [p, self.si, self.sj, rec, e, n, T(self.dt if n >= n0 else 0.0)], device=dev)
            if acc is not None:
                wp.launch(self.k.accumulate, (g.nx, g.ny), [p, acc], device=dev)
                if (n + 1) % accumulate_windows == 0:
                    maps.append(acc.numpy() / accumulate_windows)
                    acc.zero_()
            if n in snapshots:
                snaps[n] = p.numpy().copy()
        return {"rec": rec.numpy(), "e": e.numpy(), "maps": maps, "snaps": snaps, "energy": energy,
                "p": p.numpy(), "dt": self.dt}

    # ------------------------------------------------------------------ differentiable path
    def seat_energy_tape(self, theta, nsteps, w, amp, n0=0):
        """Fresh arrays every step so wp.Tape can replay the run backwards. Returns (tape, e, theta)."""
        g, T, dev = self.g, self.T, self.dev
        self.set_theta(theta, requires_grad=True)
        W, A = self._a(w), self._a(amp)
        rec = self.zeros((nsteps, g.seats.shape[0]), rg=True)
        e = self.zeros(g.seats.shape[0], rg=True)
        args = (T(self.rho), T(self.c), T(self.dt), T(g.dx))
        tape = wp.Tape()
        with tape:
            self._sigma()
            p = self.zeros((g.nx, g.ny), True)
            vx, vy = self.zeros((g.nx + 1, g.ny), True), self.zeros((g.nx, g.ny + 1), True)
            for n in range(nsteps):
                vx2, vy2 = self.zeros((g.nx + 1, g.ny), True), self.zeros((g.nx, g.ny + 1), True)
                wp.launch(self.k.step_v, (g.nx + 1, g.ny + 1), [p, vx, vy, vx2, vy2, self.sx, self.sy, self.mx, self.my, *args], device=dev)
                p2 = self.zeros((g.nx, g.ny), True)
                wp.launch(self.k.step_p, (g.nx, g.ny), [vx2, vy2, p, p2, self.am, W, A, n, *args], device=dev)
                wp.launch(self.k.record, g.seats.shape[0], [p2, self.si, self.sj, rec, e, n, T(self.dt if n >= n0 else 0.0)], device=dev)
                p, vx, vy = p2, vx2, vy2
        return tape, e, self.theta
