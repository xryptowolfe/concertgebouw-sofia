"""The whole physics, as SymPy: 2-D linear acoustics in first-order pressure-velocity form.

    dp/dt = -rho c^2 div v + S(x, t)
    dv/dt = -(1/rho) grad p - sigma(x) v

Everything downstream (the staggered-grid stencils, the semi-implicit damping split, the Warp kernels)
is derived from EQUATIONS by sofia_acoustics.lower. The energy identity below is checked symbolically
before any kernel is generated.
"""
import sympy as sp

x, y = sp.symbols("x y", real=True)
rho, c, sigma, S = sp.symbols("rho c sigma S", positive=True)
p, vx, vy = (sp.Function(n)(x, y) for n in ("p", "vx", "vy"))

EQUATIONS = {
    p: -rho * c**2 * (sp.diff(vx, x) + sp.diff(vy, y)) + S,
    vx: -sp.diff(p, x) / rho - sigma * vx,
    vy: -sp.diff(p, y) / rho - sigma * vy,
}


def energy_density():
    return p**2 / (2 * rho * c**2) + rho * (vx**2 + vy**2) / 2


def check_energy_identity():
    """de/dt + div(p v) = -rho sigma |v|^2 + p S / (rho c^2), exactly, for the system above.

    This is the continuous statement that the discrete gate G1 tests: with sigma = 0 and S = 0 the only
    way energy can change is through the boundary flux p v.n, which rigid walls set to zero."""
    e = energy_density()
    dedt = sum(sp.diff(e, f) * rhs for f, rhs in EQUATIONS.items())
    flux_div = sp.diff(p * vx, x) + sp.diff(p * vy, y)
    residual = sp.simplify(dedt + flux_div - (-rho * sigma * (vx**2 + vy**2) + p * S / (rho * c**2)))
    return residual == 0
