"""One-shot GPU pipeline: calibrate the audience absorption to the published 2.2 s, then simulate all 9 groups.

  DEVICE=cuda:0 DX=0.0625 python scripts/gpu_pipeline.py

1. Calibration: a stage-wide impulse (violins I, cellos, winds, timpani) for 1.6 s at 4 trial audience damping
   values; T20 is the median over every 7th seat, averaged over the 125, 250 (and 500) Hz octaves whose upper edge lies below fmax (125 and 250 Hz at 6.25 cm);
   the run stops if the trials do not bracket the target. log(T20) is
   interpolated in log(sigma) to hit 2.2 s (published occupied reverberation time of the Grote Zaal).
   v3.2: with SURF_WALL set, the walls and ceiling get that normalised admittance and the audience admittance is
   calibrated instead: trials SURF_AUDS (default "0.3 1.0"), 2.0 s records, log(T20) interpolated in log(xi_aud).
   If the trials do not bracket the target the closest trial is used and the manifest says so.
2. Impulse responses of the 9 groups at all 1,954 seats with that sigma (scripts/concert3d.py impulse).
Writes OUT/manifest.json after each stage so partial results are usable.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DX = float(os.environ.get("DX", 0.0625))
OUT = os.environ.setdefault("OUT", os.path.join(ROOT, "results", f"c3d_dx{DX:g}"))
TARGET = 2.2
SIGMAS = [float(v) for v in os.environ.get("SIGMAS", "100 300 900 2700").split()]


def run(args, env_extra=None):
    env = dict(os.environ, **(env_extra or {}))
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "concert3d.py"), *args], env=env, check=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    man = {"dx": DX, "target_T30": TARGET, "started": time.time(), "stage": "calibrate"}
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"))
    sig_env = os.environ.get("SIGMA")
    surface = None
    if os.environ.get("SURF_WALL"):
        xw = float(os.environ["SURF_WALL"])
        auds = [float(v) for v in os.environ.get("SURF_AUDS", "0.3 1.0").split()]
        tag = "surf_" + "_".join(f"w{xw}a{a}" for a in auds)
        if not os.path.exists(os.path.join(OUT, f"calibrate_{tag}.json")):
            run(["calsurf", str(xw), *map(str, auds)], {"RIR_S": "2.0"})
        cal = json.load(open(os.path.join(OUT, f"calibrate_{tag}.json")))
        t = []
        for a in auds:
            b = cal["results"][json.dumps({"wall": xw, "ceiling": xw, "audience": a})]["bands"]
            v = [b[k]["T20"] for k in ("125", "250", "500") if k in b and b[k]["T20"]]
            t.append(np.mean(v) if v else np.inf)
        t = np.array(t)
        ok = np.isfinite(t)
        if not ok.any():
            raise SystemExit(f"no calibration trial gave a T20 in the 125-500 Hz octaves (grid too coarse?): {auds}")
        ta, aa = t[ok], np.array(auds)[ok]
        bracket = bool(ok.sum() >= 2 and ta.min() <= TARGET <= ta.max())
        if bracket:
            o = np.argsort(ta)
            xa = float(np.exp(np.interp(np.log(TARGET), np.log(ta[o]), np.log(aa[o]))))
        else:
            xa = float(aa[np.argmin(np.abs(ta - TARGET))])
        surface = {"wall": xw, "ceiling": xw, "audience": round(xa, 4)}
        man["calibration"] = {"surface_trials": auds, "T20": t.tolist(), "bracketed": bracket, "surface": surface, "raw": cal}
        os.environ["SURFACE"] = json.dumps(surface)
        sigma = 0.0
    elif sig_env:
        sigma = float(sig_env)
        man["calibration"] = "given"
        if os.environ.get("SURFACE"):
            surface = json.loads(os.environ["SURFACE"])     # v3.2: fixed impedance setting (e.g. a convergence run)
    else:
        run(["calibrate", *map(str, SIGMAS)], {"RIR_S": "1.6"})
        cal = json.load(open(os.path.join(OUT, f"calibrate_{'_'.join(map(str, SIGMAS))}.json")))
        t = []
        for sg in SIGMAS:
            b = cal["results"][str(sg)]["bands"]
            v = [b[k]["T20"] for k in ("125", "250", "500") if k in b and b[k]["T20"]]
            t.append(np.mean(v) if v else np.inf)
        t = np.array(t)
        ok = np.isfinite(t)
        if ok.sum() < 2 or not (t[ok].min() <= TARGET <= t[ok].max()):
            raise SystemExit(f"calibration does not bracket {TARGET} s: sigmas {SIGMAS} -> T20 {t.tolist()}")
        t, sg = t[ok], np.array(SIGMAS)[ok]
        order = np.argsort(t)
        sigma = float(np.exp(np.interp(np.log(TARGET), np.log(t[order]), np.log(sg[order]))))
        man["calibration"] = {"sigmas": SIGMAS, "T20": t.tolist(), "sigma": sigma, "raw": cal}
    man["sigma"] = sigma
    man["surface"] = surface
    man["stage"] = "impulses"
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"))
    # CG_GROUPS (bash treats GROUPS as a special variable, so GROUPS= on a bash command line never arrives)
    groups = os.environ.get("CG_GROUPS", os.environ.get("GROUPS", "0 1 2 3 4 5 6 7 8")).split()
    for gidx in groups:
        if os.path.exists(os.path.join(OUT, f"impulse_{gidx}.npz")):
            continue
        run(["impulse", gidx], {"SIGMA": str(sigma)})
        man.setdefault("done", []).append(int(gidx))
        json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"))
    man["stage"] = "done"
    man["finished"] = time.time()
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"))
    print("@@DONE@@", json.dumps({"sigma": sigma, "surface": surface, "minutes": (man["finished"] - man["started"]) / 60}), flush=True)


if __name__ == "__main__":
    main()
