"""Grid-convergence check for the 3-D seat survey.

  python scripts/convergence3d.py results/c3d_dx0.125 results/c3d_dx0.0625

Runs the same analysis as analyze3d.py (no audio is written) on
  coarse      the coarse run as simulated (fmax = c / 8 dx)
  fine_band   the fine run cut to the coarse run's band: resampled to the coarse fs, so both see the same
              frequencies and only the grid differs  -> the convergence test proper
  fine        the fine run at its full band (the published result)
and reports rank agreement of every metric and of the score across seats, the overlap of the top/bottom
deciles, and where each published "best available per zone" seat lands in the other runs.
Output: results/convergence_<coarse>_vs_<fine>.json
"""
import json
import os
import sys
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze3d as A  # noqa: E402

A.write_audio = lambda *a, **k: None          # never touch web3/data from here


def band_limited_loader(fs_to, fmax_to):
    orig = A.load

    def load(run):
        Z, fs, P, V = orig(run)
        r = Fraction(fs_to / fs).limit_denominator(64)
        rs = lambda x: resample_poly(x, r.numerator, r.denominator, axis=0).astype(np.float32)
        Zd = []
        for z in Z:
            d = {k: z[k] for k in z.files}
            d["pulse"] = rs(d["pulse"].astype(np.float32))
            d["fmax"] = fmax_to
            d["fs"] = fs_to
            Zd.append(d)
        return Zd, fs_to, [rs(p) for p in P], [rs(v) for v in V]
    return load, orig


def run_analysis(run, loader=None):
    tmp = os.path.join(run, "_conv_tmp")
    os.makedirs(tmp, exist_ok=True)
    orig = A.load
    if loader:
        A.load = loader
    try:
        # main() writes verdict.json into its run folder: point it at a scratch copy of the path
        real_dump = json.dump
        captured = {}

        def grab(obj, fh, **kw):
            if getattr(fh, "name", "").endswith("verdict.json"):
                captured["v"] = obj
                return
            real_dump(obj, fh, **kw)
        json.dump = grab
        real_open = open

        def safe_open(path, mode="r", *a, **k):
            if str(path).endswith("verdict.json") and "w" in mode:
                return real_open(os.path.join(tmp, "verdict.json"), mode, *a, **k)
            return real_open(path, mode, *a, **k)
        A.open = safe_open
        A.main(run)
    finally:
        json.dump = real_dump
        A.load = orig
        if hasattr(A, "open"):
            del A.open
    return captured["v"]


def compare(a, b, seats):
    out = {"score_spearman": float(spearmanr(a["score"], b["score"])[0])}
    for p in a["programmes"]:
        pa, pb = a["programmes"][p], b["programmes"][p]
        out[p] = {k: float(spearmanr(np.array(pa[k], float), np.array(pb[k], float), nan_policy="omit")[0])
                  for k in ("G", "C80", "LF", "MIX", "rough", "EDT", "T20", "BAL", "score") if k in pa}
        out[p]["T20_median"] = [pa["T20_median"], pb["T20_median"]]
        out[p]["EDT_median"] = [pa["EDT_median"], pb["EDT_median"]]
    sa, sb = np.array(a["score"]), np.array(b["score"])
    n = len(sa) // 10
    ta, tb = set(np.argsort(-sa)[:n]), set(np.argsort(-sb)[:n])
    ba, bb = set(np.argsort(sa)[:n]), set(np.argsort(sb)[:n])
    out["top_decile_overlap"] = len(ta & tb) / n
    out["bottom_decile_overlap"] = len(ba & bb) / n
    pct = lambda s, q: float((s < s[q]).mean() * 100)
    out["best_available_percentiles"] = {
        z: {"seat": f"{seats[v['best_available']]['name']} row {seats[v['best_available']]['row']} seat {seats[v['best_available']]['seat']}",
            "pct_a": pct(sa, v["best_available"]), "pct_b": pct(sb, v["best_available"])}
        for z, v in b["zones"].items() if v["best_available"] is not None}
    return out


def main(coarse, fine):
    c = run_analysis(coarse)
    fs_c, fmax_c = c["fs"], c["fmax"]
    loader, _ = band_limited_loader(fs_c, fmax_c)
    fb = run_analysis(fine, loader)
    f = json.load(open(os.path.join(fine, "verdict.json")))
    seats = f["seats"]
    res = {"coarse": {"dx": c["dx"], "fmax": c["fmax"], "cells": c["cells"], "wall_s": c["wall_s"], "device": c["device"]},
           "fine": {"dx": f["dx"], "fmax": f["fmax"], "cells": f["cells"]},
           "grid (coarse vs fine cut to the same band)": compare(c, fb, seats),
           "band (fine cut vs fine full band)": compare(fb, f, seats),
           "end to end (coarse vs published fine)": compare(c, f, seats)}
    name = f"convergence_{os.path.basename(os.path.normpath(coarse))}_vs_{os.path.basename(os.path.normpath(fine))}.json"
    path = os.path.join(os.path.dirname(os.path.normpath(fine)), name)
    json.dump(res, open(path, "w"), indent=1)
    for k in ("grid (coarse vs fine cut to the same band)", "band (fine cut vs fine full band)", "end to end (coarse vs published fine)"):
        r = res[k]
        print(f"{k}: score rho {r['score_spearman']:.3f}  top-10% overlap {r['top_decile_overlap']:.2f}  "
              f"bottom-10% overlap {r['bottom_decile_overlap']:.2f}")
        for p in [q for q in r if isinstance(r[q], dict) and "G" in r[q]]:
            print("   ", p, {m: round(v, 2) if isinstance(v, float) else [round(x, 2) for x in v] for m, v in r[p].items()})
        print("    best available:", {z: (round(v["pct_a"]), round(v["pct_b"])) for z, v in r["best_available_percentiles"].items()})
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
