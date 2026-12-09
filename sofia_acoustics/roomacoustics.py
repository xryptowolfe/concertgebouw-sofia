import numpy as np


def schroeder_t60(rec, dt, lo=-5.0, hi=-25.0):
    """T60 from Schroeder backward integration of each seat's impulse response (T20 fit, x3)."""
    out = []
    for k in range(rec.shape[1]):
        e = rec[:, k].astype(np.float64) ** 2
        edc = np.cumsum(e[::-1])[::-1]
        L = 10 * np.log10(edc / edc[0] + 1e-30)
        i0, i1 = np.argmax(L <= lo), np.argmax(L <= hi)
        if i1 <= i0:
            continue
        t = np.arange(i0, i1) * dt
        slope = np.polyfit(t, L[i0:i1], 1)[0]
        out.append(-60.0 / slope)
    return float(np.median(out)), out
