"""Design objective: how unevenly the bass reaches the 81 listener seats."""
import numpy as np


def seat_level_objective(e):
    """J = spatial variance (dB^2) of the seat levels L_s = 10 log10 e_s, where e_s = integral of p^2 dt.

    Returns (J, dJ/de). Squared-dB variance is what a listener walking the floor hears as dead and hot spots;
    it is scale free, so it cannot be lowered just by making the room quieter."""
    e = np.asarray(e, dtype=np.float64)
    L = 10 * np.log10(e)
    d = L - L.mean()
    J = float((d ** 2).mean())
    dJdL = 2 * d / len(e)            # the mean's own derivative sums to zero against d
    dJde = dJdL * 10 / (np.log(10) * e)
    return J, dJde
