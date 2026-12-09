"""3-D time stepping with the generated kernels (in-place leapfrog). Runs on 'cpu' or 'cuda:0' unchanged."""
import math

import numpy as np
import warp as wp

from . import lower3

wp.config.quiet = True
wp.init()
RHO, C = 1.2, 343.0


class Acoustic3D:
    def __init__(self, grid, precision="f32", device="cpu", cfl=0.9):
        self.g, self.dev = grid, device
        self.k = lower3.build(precision)
        self.T = wp.float64 if precision == "f64" else wp.float32
        self.npt = np.float64 if precision == "f64" else np.float32
        self.dt = cfl * grid.dx / (C * math.sqrt(3.0))
        self.args = (self.T(RHO), self.T(C), self.T(self.dt), self.T(grid.dx))
        a = self.arr
        self.am, self.sig = a(grid.am), a(grid.sig)
        self.bt = a(grid.beta if getattr(grid, 'beta', None) is not None else np.zeros_like(grid.am))
        g = grid
        self.p = self.zeros((g.nx, g.ny, g.nz))
        self.vx = self.zeros((g.nx + 1, g.ny, g.nz))
        self.vy = self.zeros((g.nx, g.ny + 1, g.nz))
        self.vz = self.zeros((g.nx, g.ny, g.nz + 1))

    def arr(self, v, dtype=None):
        if dtype is not None:
            return wp.array(np.ascontiguousarray(v), dtype=dtype, device=self.dev)
        return wp.array(np.ascontiguousarray(v, dtype=self.npt), dtype=self.T, device=self.dev)

    def zeros(self, shape):
        return wp.zeros(shape, dtype=self.T, device=self.dev)

    def reset(self, p0=None):
        for f in (self.vx, self.vy, self.vz):
            f.zero_()
        if p0 is None:
            self.p.zero_()
        else:
            wp.copy(self.p, self.arr(p0))

    def set_sources(self, groups):
        """groups: list of (cells (n,3) int, weights (n,)). Flattened into one sparse injection list."""
        ci, w, sid = [], [], []
        for q, (cells, wt) in enumerate(groups):
            ci.append(cells); w.append(wt); sid.append(np.full(len(wt), q, np.int32))
        ci = np.concatenate(ci); w = np.concatenate(w); sid = np.concatenate(sid)
        I = lambda v: self.arr(v.astype(np.int32), wp.int32)
        self.src = (I(ci[:, 0]), I(ci[:, 1]), I(ci[:, 2]), self.arr(w), I(sid))
        self.nsrc_cells = len(w)

    def set_receivers(self, cells):
        I = lambda v: self.arr(v.astype(np.int32), wp.int32)
        self.rcv = (I(cells[:, 0]), I(cells[:, 1]), I(cells[:, 2]))
        self.nrcv = len(cells)

    def step(self, amp=None, n=0):
        g, dev = self.g, self.dev
        wp.launch(self.k.step_v, (g.nx + 1, g.ny + 1, g.nz + 1), [self.p, self.vx, self.vy, self.vz, self.am, self.sig, *self.args], device=dev)
        wp.launch(self.k.step_p, (g.nx, g.ny, g.nz), [self.vx, self.vy, self.vz, self.p, self.am, self.bt, *self.args], device=dev)
        if amp is not None:
            wp.launch(self.k.inject, self.nsrc_cells, [self.p, self.bt, *self.src, amp, n, *self.args], device=dev)

    def record(self, rp, rv, n):
        """rp: pressure (n, nrcv); rv: (rvx, rvy, rvz), cell-centred particle velocity at each receiver."""
        wp.launch(self.k.record, self.nrcv, [self.p, self.vx, self.vy, self.vz, *self.rcv, rp, *rv, n], device=self.dev)

    def energy(self, vxo, vyo, vzo):
        """Staggered-in-time discrete energy (exactly conserved by leapfrog without damping), float64 on host."""
        P = self.p.numpy().astype(np.float64)
        dV = self.g.dx ** 3
        e = (P ** 2).sum() / (2 * RHO * C ** 2) * dV
        for o, f in ((vxo, self.vx), (vyo, self.vy), (vzo, self.vz)):
            e += 0.5 * RHO * dV * float((o.numpy().astype(np.float64) * f.numpy().astype(np.float64)).sum())
        return e
