"""Pack results into web/data: site.json (numbers, geometry, seat data) and JPEG/PNG atlases of the fields."""
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sofia_acoustics import hall

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "web", "data")
RR = os.path.join(ROOT, "results", "render")
COLS = 8
RHO, C = 1.2, 343.0


def img(a):
    """(nx, ny) array with x along the hall -> image rows top = far side (y = Ly)."""
    return np.asarray(a).T[::-1]


def atlas(frames, name, quality=88):
    n, nx, ny = frames.shape
    rows = (n + COLS - 1) // COLS
    im = np.zeros((rows * ny, COLS * nx), np.uint8)
    for k in range(n):
        r, c = divmod(k, COLS)
        im[r * ny:(r + 1) * ny, c * nx:(c + 1) * nx] = img(frames[k])
    path = os.path.join(OUT, name)
    if name.endswith(".jpg"):
        Image.fromarray(im).save(path, quality=quality)
    else:
        Image.fromarray(im).save(path, optimize=True)
    return {"file": name, "n": int(n), "w": int(nx), "h": int(ny), "cols": COLS}


def mask_png(am, name):
    Image.fromarray((img(am > 0.5) * 255).astype(np.uint8)).save(os.path.join(OUT, name), optimize=True)
    return name


def db(maps, air, rng):
    ref = float(maps[:, air].max())
    L = 10 * np.log10(np.maximum(maps, 1e-30) / ref)
    return (np.clip((L + rng) / rng, 0, 1) * 255).astype(np.uint8)


def down(a, f):
    nx, ny = a.shape[-2] // f * f, a.shape[-1] // f * f
    a = a[..., :nx, :ny]
    return a.reshape(*a.shape[:-2], nx // f, f, ny // f, f).mean((-3, -1))


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


def main():
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):                       # drop the previous bass-only atlases
        if f.endswith((".png", ".jpg")):
            os.remove(os.path.join(OUT, f))
    gates = json.load(open(os.path.join(ROOT, "results", "gates.json")))
    opt = json.load(open(os.path.join(ROOT, "results", "optimize.json")))
    sc = json.load(open(os.path.join(ROOT, "results", "scenes.json")))
    seats = json.load(open(os.path.join(ROOT, "results", "seats.json")))
    fields = {}

    # music maps (0.16 m) for the hero and the ostinato
    for scene in ("bach", "pianos"):
        z = np.load(os.path.join(RR, f"music_{scene}.npz"))
        air = z["am"] > 0.5
        fields[f"music_{scene}"] = {**atlas(db(z["maps"], air, 35.0), f"music_{scene}.jpg"), "frame_dt": float(z["win_s"])}
    fields["mask16"] = mask_png(np.load(os.path.join(RR, "music_bach.npz"))["am"], "mask16.png")

    # wavefronts: both choirs together (linear superposition of the two surveys), 0.08 m, every 4 ms
    s0, s1 = (np.load(os.path.join(RR, f"survey_{k}.npz")) for k in (0, 1))
    snaps = (s0["snaps"].astype(np.float32) + s1["snaps"].astype(np.float32))[::2]
    am8 = down(s0["am"].astype(float), 2) > 0.5
    fr = []
    for f in snaps:
        a = np.abs(f[am8]).max() or 1.0
        fr.append(np.clip(128 + 126 * np.sign(f) * np.sqrt(np.abs(f) / a), 0, 255))
    fields["impulse"] = {**atlas(np.array(fr, np.uint8), "impulse.jpg", 85), "frame_dt": float(s0["snap_dt"]) * 2}
    fields["mask8"] = mask_png(am8, "mask8.png")

    # steady tones (0.08 m)
    tz = np.load(os.path.join(RR, "tones.npz"))
    notes = [n for n in ("C2", "G2", "C3", "G3", "C4", "G4", "C5") if n in tz.files]
    am_t = tz["am"] > 0.5
    fields["tones"] = atlas(np.array([db(tz[n][None], am_t, 30.0)[0] for n in notes]), "tones.jpg")
    fields["tones"]["notes"] = notes

    # ISO 3382-style maps over the whole floor (0.16 m), per programme
    S = [np.load(os.path.join(RR, f"survey_{k}.npz")) for k in range(6)]
    am16 = down(S[0]["am"].astype(float), 4) > 0.5
    aud = np.zeros_like(am16)
    i, j = np.meshgrid(np.arange(am16.shape[0]), np.arange(am16.shape[1]), indexing="ij")
    xc, yc = (i + 0.5) * 0.16, (j + 0.5) * 0.16
    a0 = hall.AUDIENCE
    aud = (xc > a0[0]) & (xc < a0[1]) & (yc > a0[2]) & (yc < a0[3]) & am16
    ranges = {"G": (-6.0, 6.0), "C80": (-8.0, 6.0), "D50": (0.0, 0.8), "LF": (0.0, 0.7)}
    maps_meta = {}
    for gname, srcs in (("bach", [0, 1]), ("pianos", [2, 3, 4, 5])):
        acc = down(sum(S[k]["acc"].astype(np.float64) for k in srcs), 4)
        E50, E80, Et, lat, vel = acc
        mm = {"G": 10 * np.log10(Et) - (10 * np.log10(Et[aud])).mean(),
              "C80": 10 * np.log10(E80 / np.maximum(Et - E80, 1e-30)),
              "D50": E50 / Et, "LF": lat * (RHO * C) ** 2 / E80}
        for k, v in mm.items():
            lo, hi = ranges[k]
            u = (np.clip((v - lo) / (hi - lo), 0, 1) * 254 + 1).astype(np.uint8)
            u[~am16] = 0
            name = f"map_{gname}_{k}.png"
            Image.fromarray(img(u)).save(os.path.join(OUT, name), optimize=True)
            vals = v[aud]
            maps_meta[f"{gname}_{k}"] = {"file": name, "lo": lo, "hi": hi, "p10": float(np.percentile(vals, 10)),
                                         "p50": float(np.percentile(vals, 50)), "p90": float(np.percentile(vals, 90))}
    fields["mask16b"] = mask_png(am16, "mask16b.png")

    g1 = gates["g1"]
    site = {
        "geometry": {"Lx": hall.LX, "Ly": hall.LY, "chamfer": hall.CHAMFER, "audience": hall.AUDIENCE,
                     "choir": hall.CHOIR, "seats_x": hall.SEATS_X.tolist(), "seats_y": hall.SEATS_Y.tolist(),
                     "sources": hall.SOURCES, "side_panels": hall.SIDE_PANELS.tolist(),
                     "rear_panels": hall.REAR_PANELS.tolist(), "panel_depth": hall.PANEL_DEPTH},
        "fields": fields, "maps": maps_meta,
        "seats": {k: seats[k] for k in ("fmax", "dx", "fs_sim", "points", "n81", "third_oct", "featured", "explorer",
                                         "score", "bach", "pianos", "rir", "t30_median", "wall_s")},
        "render": {"nx": int(S[0]["am"].shape[0]), "ny": int(S[0]["am"].shape[1]), "dt": float(S[0]["dt"]),
                   "air": int(S[0]["am"].sum()), "steps_survey": int(S[0]["rec"].shape[0]),
                   "wall_survey": [float(z["wall_s"]) for z in S],
                   "wall_music": {s_: float(np.load(os.path.join(RR, f"music_{s_}.npz"))["wall_s"]) for s_ in ("bach", "pianos")},
                   "wall_tones": float(tz["wall_s"])},
        "gates": {
            "g0": gates["g0"],
            "g1": {**{k: v for k, v in g1.items() if k not in ("leapfrog", "euler")},
                   "drift_f64": g1["leapfrog"]["f64"]["max_rel_drift"], "drift_f32": g1["leapfrog"]["f32"]["max_rel_drift"],
                   "trace_f64": g1["leapfrog"]["f64"]["trace"], "trace_f32": g1["leapfrog"]["f32"]["trace"],
                   "euler_trace": g1["euler"]["trace"], "euler_growth": g1["euler"]["growth"],
                   "steps": g1["leapfrog"]["f64"]["steps"], "sim_s": g1["leapfrog"]["f64"]["sim_s"]},
            "g2": gates["g2"], "g3": gates["g3"]},
        "optimize": {k: opt[k] for k in ("dx", "sim_s", "window_s", "steps", "sigma_audience", "calibration", "smax",
                                         "budget", "iters", "J", "std_db", "s_opt", "panels", "wall_s")},
        "opt_history": [{"it": h["it"], "std_db": h["std_db"]} for h in opt["history"]],
        "heldout": {k: {kk: v[kk] for kk in ("std_db", "range_db")} for k, v in sc["bach"]["designs"].items()},
    }
    json.dump(clean(site), open(os.path.join(OUT, "site.json"), "w"), allow_nan=False)
    tot = 0
    for root, _, files in os.walk(OUT):
        for f in files:
            tot += os.path.getsize(os.path.join(root, f))
    print("web/data total MB", round(tot / 1e6, 1))


if __name__ == "__main__":
    main()
