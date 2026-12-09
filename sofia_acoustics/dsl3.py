"""The whole physics in 3-D, as SymPy: linear acoustics in first-order pressure-velocity form.

    dp/dt = -rho c^2 div v + S(x, t)
    dv/dt = -(1/rho) grad p - sigma(x) v

sofia_acoustics.lower3 derives the staggered-grid stencils, the semi-implicit damping split and the
source-injection coefficient from EQUATIONS. The energy identity is checked symbolically first.
"""
import sympy as sp

x, y, z = sp.symbols("x y z", real=True)
COORDS = (x, y, z)
rho, c, sigma, S = sp.symbols("rho c sigma S", positive=True)
p, vx, vy, vz = (sp.Function(n)(x, y, z) for n in ("p", "vx", "vy", "vz"))
V = (vx, vy, vz)

EQUATIONS = {
    p: -rho * c**2 * sum(sp.diff(v, q) for v, q in zip(V, COORDS)) + S,
    vx: -sp.diff(p, x) / rho - sigma * vx,
    vy: -sp.diff(p, y) / rho - sigma * vy,
    vz: -sp.diff(p, z) / rho - sigma * vz,
}


def energy_density():
    return p**2 / (2 * rho * c**2) + rho * sum(v**2 for v in V) / 2


def check_energy_identity():
    """de/dt + div(p v) = -rho sigma |v|^2 + p S / (rho c^2), exactly."""
    e = energy_density()
    dedt = sum(sp.diff(e, f) * rhs for f, rhs in EQUATIONS.items())
    flux = sum(sp.diff(p * v, q) for v, q in zip(V, COORDS))
    res = sp.simplify(dedt + flux - (-rho * sigma * sum(v**2 for v in V) + p * S / (rho * c**2)))
    return res == 0
