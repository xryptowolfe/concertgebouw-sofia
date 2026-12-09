"""Freeze the v3 study ("Hunting the best ticket") into a milestone bundle.

  python scripts/export_milestone.py results/c3d_dx0.0625 milestone/v3

Writes into the bundle folder:
  seats.csv              every ticketed seat: location, price zone, availability snapshot, score, percentile, all metrics
  best_per_budget.csv    best seat and best seat on sale in each price zone
  results/               verdict.json, manifest, calibration sweep, convergence check, pipeline log
  site/                  the published page (web3/), runnable with any static server
  code/                  solver package, scripts, Colab notebook, pyproject
  SHA256SUMS             checksums of the bundle and of the impulse-response archives (kept out of the bundle, 370 MB)
and a zip next to the folder.
"""
import csv
import glob
import hashlib
import json
import os
import shutil
import sys
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(run, dest):
    run, dest = os.path.abspath(run), os.path.abspath(dest)
    if os.path.exists(dest):
        shutil.rmtree(dest)
    os.makedirs(dest)
    v = json.load(open(os.path.join(run, "verdict.json")))
    seats, score = v["seats"], np.array(v["score"])
    pct = (np.argsort(np.argsort(score)) + 0.5) / len(score) * 100
    groups = ["Soloist (violin)"] + [None] * 8
    try:
        sys.path.insert(0, ROOT)
        from sofia_acoustics import hall3
        groups = list(hall3.GROUPS)
    except Exception:
        pass
    cols = ["id", "section", "kind", "row", "seat", "zone", "price_eur", "available_2026_12_08", "x_m", "y_m", "ear_z_m",
            "score", "percentile"]
    progs = list(v["programmes"])
    mets = ["G", "C80", "D50", "LF", "EDT", "T20", "rough", "MIX", "BAL", "DOM"]
    for p in progs:
        cols += [f"{p}_{m}" for m in mets if m in v["programmes"][p]] + [f"{p}_score"]
    with open(os.path.join(dest, "seats.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for q, s in enumerate(seats):
            row = [s["id"], s["name"], s["kind"], s["row"], s["seat"], s["zone"], s["price"], int(s["available"]),
                   s["X"], s["Y"], s["Z"], round(float(score[q]), 4), round(float(pct[q]), 1)]
            for p in progs:
                pr = v["programmes"][p]
                for m in mets:
                    if m in pr:
                        val = pr[m][q]
                        row.append(groups[int(val)] if m == "DOM" and val is not None else val)
                row.append(pr["score"][q])
            w.writerow(row)
    lab = lambda q: f"{seats[q]['name']} row {seats[q]['row']} seat {seats[q]['seat']}" if q is not None else ""
    with open(os.path.join(dest, "best_per_budget.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["zone", "price_eur", "seats", "on_sale", "best_seat", "best_percentile", "best_on_sale", "best_on_sale_percentile",
                    "zone_median_score"])
        for zn, b in sorted(v["zones"].items(), key=lambda kv: -kv[1]["price"]):
            ba = b["best_available"]
            w.writerow([zn, b["price"], b["n"], b["n_available"], lab(b["best"]), round(float(pct[b["best"]]), 1),
                        lab(ba), round(float(pct[ba]), 1) if ba is not None else "", round(b["median_score"], 3)])
    rd = os.path.join(dest, "results")
    os.makedirs(rd)
    for f in ["verdict.json", "manifest.json", "pipeline.log", "pipeline_5to8.log"] + [os.path.basename(x) for x in glob.glob(os.path.join(run, "calibrate_*.json"))]:
        if os.path.exists(os.path.join(run, f)):
            shutil.copy2(os.path.join(run, f), rd)
    for f in glob.glob(os.path.join(os.path.dirname(run), "convergence_*.json")):
        shutil.copy2(f, rd)
    for f in ("gates3.json", "gate2_dx025.json"):                 # verification gates
        if os.path.exists(os.path.join(os.path.dirname(run), f)):
            shutil.copy2(os.path.join(os.path.dirname(run), f), rd)
    shutil.copytree(os.path.join(ROOT, "web3"), os.path.join(dest, "site"))
    cd = os.path.join(dest, "code")
    shutil.copytree(os.path.join(ROOT, "sofia_acoustics"), os.path.join(cd, "sofia_acoustics"),
                    ignore=shutil.ignore_patterns("__pycache__", "generated"))
    shutil.copytree(os.path.join(ROOT, "scripts"), os.path.join(cd, "scripts"), ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(os.path.join(ROOT, "colab"), os.path.join(cd, "colab"))
    for f in ("pyproject.toml", "README.md"):
        shutil.copy2(os.path.join(ROOT, f), cd)
    for f in glob.glob(os.path.join(ROOT, "data", "tickets", "*.json")):
        os.makedirs(os.path.join(cd, "data", "tickets"), exist_ok=True)
        shutil.copy2(f, os.path.join(cd, "data", "tickets"))
    if os.path.exists(os.path.join(ROOT, "milestone", "MILESTONE_v3.md")):
        shutil.copy2(os.path.join(ROOT, "milestone", "MILESTONE_v3.md"), os.path.join(dest, "MILESTONE.md"))
    lines = []
    for dp, _, fs in os.walk(dest):
        for f in sorted(fs):
            p = os.path.join(dp, f)
            lines.append(f"{sha(p)}  {os.path.relpath(p, dest)}")
    lines.append("# impulse-response archives, not in the bundle (results/" + os.path.basename(run) + "/)")
    for p in sorted(glob.glob(os.path.join(run, "impulse_*.npz"))):
        lines.append(f"{sha(p)}  ../{os.path.relpath(p, os.path.dirname(dest))}")
    open(os.path.join(dest, "SHA256SUMS"), "w").write("\n".join(lines) + "\n")
    zp = dest.rstrip("/") + ".zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for dp, _, fs in os.walk(dest):
            for f in fs:
                p = os.path.join(dp, f)
                z.write(p, os.path.join(os.path.basename(dest), os.path.relpath(p, dest)))
    print("bundle", dest, "files", len(lines) - 10, "zip", zp, f"{os.path.getsize(zp) / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
