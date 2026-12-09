"""Run every gate and write results/gates.json."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sofia_acoustics import verify

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
only = sys.argv[1:] or ["g0", "g1", "g2", "g3"]
path = os.path.join(ROOT, "results", "gates.json")
rep = json.load(open(path)) if os.path.exists(path) else {}
for name in only:
    t = time.time()
    r = getattr(verify, {"g0": "g0_symbolic", "g1": "g1_energy", "g2": "g2_modes", "g3": "g3_adjoint"}[name])()
    rep[name] = r
    print(name, r["status"], {k: v for k, v in r.items() if k in ("max_err_hz", "n_peaks", "observed_orders", "worst_rel_err")}, round(time.time() - t, 1), "s", flush=True)
    json.dump(rep, open(path, "w"), indent=1, default=float)
