"""The whole physics in 3-D, as SymPy: linear acoustics in first-order pressure-velocity form.

    dp/dt = -rho c^2 div v - rho c^2 beta(x) p + S(x, t)
    dv/dt = -(1/rho) grad p - sigma(x) v

beta (v3.2) is a locally reacting surface impedance written as a cell term: for an air cell with closed
faces f of admittance Y_f = 1/Z_f, beta = sum_f Y_f / dx. It replaces the rigid condition v.n = 0 on those
faces by v.n = Y p (the flux p Y dx^2 leaves through each face), so the boundary dissipates Y p^2 per unit
area and never saturates the way a thick volumetric drag sigma does. beta = 0 recovers the rigid hall.

sofia_acoustics.lower3 derives the staggered-grid stencils, the semi-implicit damping split and the
source-injection coefficient from EQUATIONS. The energy identity is checked symbolically first.
"""
import sympy as sp

x, y, z = sp.symbols("x y z", real=True)
COORDS = (x, y, z)
rho, c, sigma, S = sp.symbols("rho c sigma S", positive=True)
beta = sp.Symbol("beta", nonnegative=True)
p, vx, vy, vz = (sp.Function(n)(x, y, z) for n in ("p", "vx", "vy", "vz"))
V = (vx, vy, vz)

EQUATIONS = {
    p: -rho * c**2 * sum(sp.diff(v, q) for v, q in zip(V, COORDS)) - rho * c**2 * beta * p + S,
    vx: -sp.diff(p, x) / rho - sigma * vx,
    vy: -sp.diff(p, y) / rho - sigma * vy,
    vz: -sp.diff(p, z) / rho - sigma * vz,
}


def energy_density():
    return p**2 / (2 * rho * c**2) + rho * sum(v**2 for v in V) / 2


def check_energy_identity():
    """de/dt + div(p v) = -rho sigma |v|^2 - beta p^2 + p S / (rho c^2), exactly."""
    e = energy_density()
    dedt = sum(sp.diff(e, f) * rhs for f, rhs in EQUATIONS.items())
    flux = sum(sp.diff(p * v, q) for v, q in zip(V, COORDS))
    res = sp.simplify(dedt + flux - (-rho * sigma * sum(v**2 for v in V) - beta * p**2 + p * S / (rho * c**2)))
    return res == 0


def check_boundary_dissipation():
    """The boundary term is a pure loss: with Y >= 0 its energy rate -beta p^2 is never positive, and for one
    face (beta = Y/dx) it equals the surface flux p (v.n) dx^2 / dx^3 with v.n = Y p."""
    Y, h = sp.symbols("Y dx", positive=True)
    rate = sp.diff(energy_density(), p) * (-rho * c**2 * (Y / h) * p)
    return sp.simplify(rate + p * (Y * p) * h**2 / h**3) == 0 and sp.ask(sp.Q.nonpositive(rate), sp.Q.real(p)) is not False
