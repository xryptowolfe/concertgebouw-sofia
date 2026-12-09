"""Pack a 3-D run into web3/data: site.json (seat verdicts, geometry, gates, run facts) + wavefront atlases.

  python scripts/build_web3.py results/c3d_dx0.0625
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sofia_acoustics import hall3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "web3", "data")
COLS = 8


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(f"{float(o):.4g}") if np.isfinite(o) else None   # 4 significant figures: keeps 5.8e-14, not 0.0
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


def atlas(frames, name, quality=86):
    """frames (n, nx, ny) uint8, x along the hall -> image with the stage at the TOP (like the ticket map)."""
    n, a, b = frames.shape
    rows = (n + COLS - 1) // COLS
    im = np.zeros((rows * a, COLS * b), np.uint8)
    for k in range(n):
        r, c = divmod(k, COLS)
        im[r * a:(r + 1) * a, c * b:(c + 1) * b] = frames[k]
    Image.fromarray(im).save(os.path.join(OUT, name), quality=quality)
    return {"file": name, "n": int(n), "w": int(b), "h": int(a), "cols": COLS}


def signed(frames, mask):
    out = []
    for f in frames.astype(np.float32):
        a = np.abs(f[mask]).max() or 1.0
        out.append(np.clip(128 + 126 * np.sign(f) * np.sqrt(np.abs(f) / a), 0, 255))
    return np.array(out, np.uint8)


def main(run):
    os.makedirs(OUT, exist_ok=True)
    v = json.load(open(os.path.join(run, "verdict.json")))
    g3 = json.load(open(os.path.join(ROOT, "results", "gates3.json")))
    fine = os.path.join(ROOT, "results", "gate2_dx025.json")
    man = os.path.join(run, "manifest.json")
    fields = {}
    for k in (0, 1, 8):
        p = os.path.join(run, f"impulse_{k}.npz")
        zz = np.load(p)
        if "plan" not in zz.files:
            continue
        step = max(1, len(zz["plan"]) // 64)
        plan = zz["plan"][::step]                      # (n, nx, ny): x along hall
        sec = zz["section"][::step]                    # (n, nx, nz)
        mp, ms = zz["am_plan"] > 0.5, zz["am_section"] > 0.5
        ds = max(1, plan.shape[1] // 360)
        plan, sec, mp, ms = plan[:, ::ds, ::ds], sec[:, ::ds, ::ds], mp[::ds, ::ds], ms[::ds, ::ds]
        # plan: stage at top -> rows = x; section: x across, z up -> rows = z reversed
        fields[f"plan_{k}"] = {**atlas(signed(plan, mp), f"plan_{k}.jpg"), "dt": float(zz["slice_dt"]) * step}
        fields[f"sec_{k}"] = {**atlas(signed(sec, ms).transpose(0, 2, 1)[:, ::-1], f"sec_{k}.jpg"), "dt": float(zz["slice_dt"]) * step}
        if k == 0:
            Image.fromarray((mp * 255).astype(np.uint8)).save(os.path.join(OUT, "mask_plan.png"))
            Image.fromarray((ms.T[::-1] * 255).astype(np.uint8)).save(os.path.join(OUT, "mask_sec.png"))
    site = {
        "verdict": v,
        "capture": "seat plan and availability for Thu 28 Jan 2027, read from the public ticket page on 8 Dec 2026",
        "geometry": {"L": hall3.LX, "W": hall3.LY, "H": hall3.LZ, "groups": hall3.GROUPS,
                     "orch": {str(k): pts for k, pts in hall3.ORCH.items()}, "stage_front": hall3.STAGE_FRONT,
                     "svg": {"x0": hall3.SVG_X0, "y0": hall3.SVG_Y0, "w": hall3.SVG_W, "l": hall3.SVG_L},
                     "estimates": {"stage_h": hall3.STAGE_H, "balcony_z": hall3.BALC_Z, "podium_top": hall3.PODIUM_ZMAX},
                     # hall outline for the wavefront overlays
                     "outline": {"organ": hall3.ORGAN, "side_balc_y": hall3.SIDE_BALC_Y, "side_balc_x": hall3.SIDE_BALC_X,
                                 "rear_balc_x": hall3.REAR_BALC_X, "orch_y": hall3.ORCH_Y, "ear": hall3.EAR,
                                 "section_y": hall3.ORCH[0][0][1],
                                 "orch_z": {str(k): [round(float(hall3.stage_floor(x, y)) + hh, 2) for x, y, hh in pts] for k, pts in hall3.ORCH.items()}}},
        "fields": fields,
        "gates": {k: {kk: vv for kk, vv in g.items() if kk not in ("spectrum", "trace_ab", "trace_ba", "peaks")} for k, g in g3.items()},
        "gate2_fine": json.load(open(fine)) if os.path.exists(fine) else None,
        "manifest": json.load(open(man)) if os.path.exists(man) else None,
    }
    conv = sorted(glob.glob(os.path.join(os.path.dirname(os.path.normpath(run)), f"convergence_*_vs_{os.path.basename(os.path.normpath(run))}.json")))
    if conv:                                       # grid-convergence check: summary numbers only
        cj = json.load(open(conv[-1]))
        site["convergence"] = {"coarse": cj["coarse"], "fine": cj["fine"],
                               **{k.split(" (")[0]: {kk: vv for kk, vv in r.items()} for k, r in cj.items() if k not in ("coarse", "fine")}}
    if site["gate2_fine"]:
        site["gate2_fine"] = {k: vv for k, vv in site["gate2_fine"].items() if k not in ("spectrum", "peaks")}
    cals = [f for f in os.listdir(run) if f.startswith("calibrate_") and f.endswith(".json")]
    surf_cals = [f for f in cals if f.startswith("calibrate_surf_")]
    if site["manifest"] and site["manifest"].get("surface") and surf_cals:
        # v3.2: impedance boundaries; every 6.25 cm trial (wall / audience admittance) with its T20 per band
        trials = []
        for f in sorted(surf_cals):
            for key, r in json.load(open(os.path.join(run, f)))["results"].items():
                b = r["bands"]
                trials.append({"surface": json.loads(key), "T20": {k: b[k]["T20"] for k in b},
                               "T20_125_250": float(np.mean([b[k]["T20"] for k in ("125", "250") if k in b and b[k]["T20"]]))})
        site["manifest"]["calibration"] = {"trials": trials, "surface": site["manifest"]["surface"], "target": 2.2,
                                           "note": "one wall-admittance adjustment after two trials; mean T20 over 125 and 250 Hz"}
    elif site["manifest"] and site["manifest"].get("calibration") == "given" and cals:
        # sigma was fixed after a sweep that did not bracket the target: show that sweep
        c = json.load(open(os.path.join(run, cals[0])))["results"]
        sg = sorted(c, key=float)
        t20 = [np.mean([b["T20"] for k, b in c[x]["bands"].items() if k in ("125", "250", "500") and b["T20"]] or [np.nan]) for x in sg]
        site["manifest"]["calibration"] = {"sigmas": [float(x) for x in sg], "T20": t20, "sigma": site["manifest"].get("sigma"),
                                           "note": "sweep saturated above the 2.2 s target; strongest trial used"}
    if site["manifest"] and isinstance(site["manifest"].get("calibration"), dict):
        site["manifest"]["calibration"].pop("raw", None)
    json.dump(clean(site), open(os.path.join(OUT, "site.json"), "w"), allow_nan=False, separators=(",", ":"))
    tot = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(OUT) for f in fs)
    print("web3/data MB", round(tot / 1e6, 1))


if __name__ == "__main__":
    main(sys.argv[1])
