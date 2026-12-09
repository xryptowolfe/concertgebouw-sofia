import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sofia_acoustics import verify3
from scripts.run_gates3 import clean
r = verify3.g2_modes(dx=0.25)
json.dump(clean(r), open("results/gate2_dx025.json", "w"), allow_nan=False)
print(r["status"], r["n_resolvable"], r["n_found"], r["spurious"], r["max_err_hz"])
