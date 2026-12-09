"""Run the 3-D verification gates -> results/gates3.json."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sofia_acoustics import verify3


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


if __name__ == "__main__":
    res = {}
    for k, f in (("g0", verify3.g0_symbolic), ("g0b", verify3.g0b_boundary_symbolic), ("g1", verify3.g1_energy), ("g2", verify3.g2_modes),
                 ("g3", verify3.g3_reciprocity), ("g3b", verify3.g3b_reciprocity_impedance), ("g4", verify3.g4_impedance_energy),
                 ("g5", verify3.g5_reflection)):
        res[k] = f()
        r = res[k]
        print(k, r["status"], {kk: r[kk] for kk in ("max_err_hz", "n_peaks", "n_resolvable", "n_found", "spurious", "observed_orders", "rel_err", "max_balance_residual", "wall_s") if kk in r},
              {p: r["leapfrog"][p]["max_rel_drift"] for p in r.get("leapfrog", {})}, r.get("euler", {}).get("growth"), flush=True)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "gates3.json")
    json.dump(clean(res), open(out, "w"), allow_nan=False)
