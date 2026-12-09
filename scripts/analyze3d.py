"""From the 3-D impulse responses to a ticket verdict for every seat.

  python scripts/analyze3d.py results/c3d_dx0.0625

For each programme (Beethoven: orchestra; Sibelius: soloist + orchestra) and each of the 1,954 seats:
  G      strength, dB re the hall median                       scored by distance from a preferred band, 0 to +4 dB
  MIX    section balance: spread (dB) of the orchestral groups' early levels, each re its hall median; a seat
         beside the timpani or the brass hears them far above the strings. less is better
  C80    clarity, early 0-80 ms / late (dB)                    near 0 dB preferred for this repertoire
  D50    definition 0-50 ms / all
  LF     early lateral fraction, (rho c v_lat)^2 5-80 ms / p^2 0-80 ms, v_lat along the listener's left-right axis
         (perpendicular to the line to the conductor)                  envelopment; more is better
  EDT, T20   decay times (s) from the programme-weighted energy decay in the 125-500 Hz octaves (T20: -5 to -25 dB on the first 85 % of the record)
  BAL    (Sibelius) soloist-to-orchestra balance, dB re the hall median    can you hear the violin?
  rough  standard deviation of the 1/3-octave response (dB), colouration; less is better
Energies of different instrument groups add (independent players); each group is weighted by its share of the
programme's stems (sofia_acoustics.programme). Score = z(Gfit) + z(LF) - z(|C80|) - z(rough) - z(MIX) [+ z(BAL) for Sibelius], Gfit = -max(0, |G - 2| - 2),
z = rank-based normal score over all seats; the overall score averages the two programmes. A stated heuristic: each term is shown.
"""
import json
import math
from fractions import Fraction
import os
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sofia_acoustics import hall3, programme

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = 343.0
FS_AUDIO = 22050
FS_RIR = 8000                # per-seat 9-channel impulse responses for in-browser convolution


def lateral_axes():
    """Per seat, the horizontal unit vector to the listener's left-right: perpendicular to the line from the ear
    to the conductor (a seated listener faces the orchestra, wherever the seat is)."""
    _, ears, _ = hall3.load_seats()
    f = np.array(hall3.CONDUCTOR)[None, :] - ears[:, :2]
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    return np.stack([-f[:, 1], f[:, 0]], 1)


def load(run):
    """V is the lateral particle velocity (rho c v . lateral axis). Runs from v3.1 on record vx, vy, vz; older
    runs recorded only vy, the hall's cross axis, which is lateral only for seats facing straight down the hall."""
    Z = [np.load(os.path.join(run, f"impulse_{k}.npz")) for k in range(9)]
    fs = float(Z[0]["fs"])
    tp = int(round(float(Z[0]["t_pulse"]) * fs))
    P = [z["p"][tp:].astype(np.float32) * np.asarray(z["scale"], np.float32) for z in Z]
    if "vx" in Z[0].files:
        ax = lateral_axes().astype(np.float32)
        V = [(z["vx"][tp:].astype(np.float32) * ax[:, 0] + z["vy"][tp:].astype(np.float32) * ax[:, 1]) * np.asarray(z["scale"], np.float32) for z in Z]
    else:
        V = [z["vy"][tp:].astype(np.float32) * np.asarray(z["scale"], np.float32) for z in Z]
    return Z, fs, P, V


def group_weights(stems):
    r = np.sqrt((stems.astype(np.float64) ** 2).mean(0))
    return r ** 2 / (r ** 2).sum()


def schroeder(e, fs, lo, hi):
    edc = np.cumsum(e[::-1], 0)[::-1]
    L = 10 * np.log10(edc / edc[:1] + 1e-30)
    out = np.full(e.shape[1], np.nan)
    for q in range(e.shape[1]):
        i0, i1 = np.argmax(L[:, q] <= lo), np.argmax(L[:, q] <= hi)
        if i1 > i0 + 2:
            out[q] = -60.0 / np.polyfit(np.arange(i0, i1) / fs, L[i0:i1, q], 1)[0]
    return out, L


def third_oct_levels(h, fs, pulse_spec_fn, fmax):
    fc = 1000 * 2 ** (np.arange(-14, 1) / 3)
    fc = fc[(fc * 2 ** (1 / 6) < fmax) & (fc > 35)]
    n = len(h)
    H = np.abs(np.fft.rfft(h, axis=0)) ** 2
    f = np.fft.rfftfreq(n, 1 / fs)
    eq = pulse_spec_fn(f)
    out = []
    for c in fc:
        b = (f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))
        out.append(10 * np.log10(H[b].sum(0) / eq[b].sum() + 1e-30))
    return fc, np.array(out)


def z(v):
    """Rank-based normal score: robust to the few seats right beside a source, whose raw values are extreme."""
    from scipy.stats import norm, rankdata
    v = np.asarray(v, float)
    r = rankdata(np.where(np.isfinite(v), v, np.nanmedian(v)))
    return norm.ppf((r - 0.5) / len(v))


def main(run):
    Z, fs, P, V = load(run)
    fmax = float(Z[0]["fmax"])
    seats, ears, zfl = hall3.load_seats()
    ns = len(seats)
    n = P[0].shape[0]
    t = np.arange(n) / fs
    # direct-sound arrival per group and seat (geometric, from the group's player positions)
    t0 = np.zeros((9, ns))
    for k in range(9):
        pts = np.array([(x, y, float(hall3.stage_floor(x, y)) + h) for x, y, h in hall3.ORCH[k]])
        d = np.linalg.norm(ears[:, None, :] - pts[None], axis=2).min(1)
        t0[k] = d / C
    pulse = Z[0]["pulse"].astype(np.float64)
    Ppulse = np.abs(np.fft.rfft(pulse, 4 * n)) ** 2
    fpul = np.fft.rfftfreq(4 * n, 1 / fs)
    pulse_spec = lambda f: np.interp(f, fpul, Ppulse) + 1e-30

    # per-group window energies
    E = {}
    for k in range(9):
        p2, v2 = P[k].astype(np.float64) ** 2, V[k].astype(np.float64) ** 2
        rel = t[:, None] - t0[k][None]
        w = lambda a, b: ((rel >= a) & (rel < b))
        E[k] = {"e50": (p2 * w(-0.003, 0.05)).sum(0), "e80": (p2 * w(-0.003, 0.08)).sum(0),
                "et": (p2 * w(-0.003, 99)).sum(0), "lat": (v2 * w(0.005, 0.08)).sum(0)}
    stems = {k: f() for k, f in programme.PROGRAMMES.items()}
    out = {"fmax": fmax, "dx": float(Z[0]["dx"]), "sigma": float(Z[0]["sigma"]), "fs": fs, "n_seats": ns,
           "wall_s": [float(zz["wall_s"]) for zz in Z], "cells": int(Z[0]["cells"]), "device": str(Z[0]["device"]),
           "steps": int(Z[0]["steps"]), "programmes": {}}
    Ls = {}
    for pname, st in stems.items():
        wg = group_weights(st)
        orch = [k for k in range(1, 9)]
        S = lambda key, ks: sum(wg[k] * E[k][key] for k in ks)
        Et, E80, E50, lat = S("et", range(9)), S("e80", range(9)), S("e50", range(9)), S("lat", range(9))
        G = 10 * np.log10(Et)
        G -= np.median(G)
        C80 = 10 * np.log10(E80 / np.maximum(Et - E80, 1e-30))
        D50 = E50 / Et
        LF = lat / E80
        # decay times in the 125-500 Hz octaves (88-707 Hz, clipped to the simulated band), as halls are quoted;
        # the broadband decay is dominated by a slow tail of the lowest room modes
        sos_mid = butter(4, [88.0, min(707.0, 0.95 * fmax)], btype="band", fs=fs, output="sos")
        e = sum(wg[k] * sosfiltfilt(sos_mid, P[k].astype(np.float64), axis=0) ** 2 for k in range(9) if wg[k] > 0)
        EDT, _ = schroeder(e, fs, 0, -10)
        T20, L = schroeder(e[: int(0.85 * len(e))], fs, -5, -25)
        h_mix = sum(math.sqrt(wg[k]) * P[k].astype(np.float64) for k in range(9))
        fc, lev = third_oct_levels(h_mix, fs, pulse_spec, fmax)
        rough = (lev - lev.mean(0)).std(0)
        lv = np.array([10 * np.log10(E[k]["e80"] + 1e-30) for k in orch])
        lv -= np.median(lv, 1, keepdims=True)
        wo = wg[orch] / wg[orch].sum()
        mu = (wo[:, None] * lv).sum(0)
        MIX = np.sqrt((wo[:, None] * (lv - mu) ** 2).sum(0))
        Gfit = -np.maximum(0, np.abs(G - 2.0) - 2.0)
        DOM = np.array(orch)[np.argmax(lv, 0)]              # the section most above its hall median at this seat
        m = {"G": G, "C80": C80, "D50": D50, "LF": LF, "EDT": EDT, "T20": T20, "rough": rough, "MIX": MIX}
        score = z(Gfit) + z(LF) - z(np.abs(C80)) - z(rough) - z(MIX)
        if wg[0] > 0.01:
            bal = 10 * np.log10(wg[0] * E[0]["e80"] / np.maximum(S("e80", orch), 1e-30))
            bal -= np.median(bal)
            m["BAL"] = bal
            score = score + z(bal)
        m["score"] = score
        m["DOM"] = DOM
        Ls[pname] = L[::max(1, int(fs / 100))]               # Schroeder decay at 100 points/s, for the explorer seats
        out["programmes"][pname] = {"weights": wg.tolist(), "third_oct_fc": fc.tolist(),
                                    **{k: np.round(v, 4).tolist() for k, v in m.items()},
                                    "edc_median": np.nanmedian(L, 1)[::max(1, int(fs / 100))].round(2).tolist(),
                                    "T20_median": float(np.nanmedian(T20)), "EDT_median": float(np.nanmedian(EDT))}
    score = np.mean([out["programmes"][p]["score"] for p in stems], 0)
    out["score"] = np.round(score, 4).tolist()
    price = np.array([s["price"] for s in seats], float)
    avail = np.array([s["available"] for s in seats])
    # best seat per price zone, overall and among the seats on sale when the map was read
    zones = sorted({s["zone"] for s in seats})
    best = {}
    for zn in zones:
        idx = np.array([q for q, s in enumerate(seats) if s["zone"] == zn])
        ia = idx[avail[idx]]
        best[str(zn)] = {"price": float(price[idx[0]]), "n": int(len(idx)), "n_available": int(len(ia)),
                         "best": int(idx[np.argmax(score[idx])]), "worst": int(idx[np.argmin(score[idx])]),
                         "best_available": int(ia[np.argmax(score[ia])]) if len(ia) else None,
                         "median_score": float(np.median(score[idx]))}
    # value frontier: seats no cheaper seat beats (all seats, and seats on sale)
    def frontier(mask):
        idx = np.where(mask)[0]
        idx = idx[np.lexsort((-score[idx], price[idx]))]
        fr, top = [], -1e9
        for q in idx:
            if score[q] > top + 1e-9:
                fr.append(int(q)); top = score[q]
        return fr
    out["zones"] = best
    out["frontier_all"] = frontier(np.ones(ns, bool))
    out["frontier_available"] = frontier(avail)
    order = np.argsort(-score)
    out["top10"] = order[:10].tolist()
    out["bottom10"] = order[-10:][::-1].tolist()
    # per-section summary
    secs = {}
    for q, s in enumerate(seats):
        secs.setdefault(s["name"], []).append(q)
    out["sections"] = {nm: {"n": len(ix), "score_median": float(np.median(score[ix])), "best": int(ix[np.argmax(score[ix])]),
                            "worst": int(ix[np.argmin(score[ix])]), "prices": sorted({float(price[q]) for q in ix})}
                       for nm, ix in secs.items()}
    out["seats"] = [{"id": s["id"], "name": s["name"], "kind": s["kind"], "row": s["row"], "seat": s["seat"], "zone": s["zone"], "price": s["price"],
                     "available": s["available"], "x": s["x"], "y": s["y"], "X": round(float(ears[q, 0]), 2),
                     "Y": round(float(ears[q, 1]), 2), "Z": round(float(ears[q, 2]), 2)} for q, s in enumerate(seats)]
    # listening set: headline seats get full-band clips, the explorer set gets 9-channel RIRs
    head = [out["top10"][0], out["bottom10"][0]] + [b["best_available"] for b in best.values() if b["best_available"] is not None]
    head = list(dict.fromkeys(head))
    expl = list(head)
    for nm, v in out["sections"].items():
        ix = np.array(secs[nm])
        med = int(ix[np.argsort(score[ix])[len(ix) // 2]])
        expl += [v["best"], med, v["worst"]]
    expl += out["frontier_available"]
    expl = list(dict.fromkeys(expl))
    out["headline"], out["explorer"] = head, expl
    for p in stems:                                          # per-seat energy decay curves (dB, 10 ms steps, to -40 dB)
        Lp = Ls[p]
        out["programmes"][p]["edc_seats"] = {str(q): np.maximum(Lp[:, q], -40.0).round(1)[: int(np.argmax(Lp[:, q] <= -40.0)) + 1 or None].tolist()
                                             for q in expl}
    write_audio(run, out, P, fs, fmax, stems, head, expl)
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
    json.dump(clean(out), open(os.path.join(run, "verdict.json"), "w"), allow_nan=False)
    print("dx", out["dx"], "fmax", round(fmax), "sigma", out["sigma"])
    for p in stems:
        pr = out["programmes"][p]
        print(p, "T20 med", round(pr["T20_median"], 2), "EDT med", round(pr["EDT_median"], 2))
    for q in out["top10"][:5] + out["bottom10"][:3]:
        s = seats[q]
        print(f"{s['name']:15s} row {s['row']:>3} seat {s['seat']:>3}  EUR {s['price']:6.2f}  avail {s['available']}  score {score[q]:+.2f}")
    print("best available per zone:", {k: (v["price"], seats[v["best_available"]]["name"], seats[v["best_available"]]["row"],
                                         seats[v["best_available"]]["seat"], round(score[v["best_available"]], 2)) for k, v in best.items() if v["best_available"] is not None})
    print("frontier (available):", [(seats[q]["price"], seats[q]["name"], seats[q]["row"], seats[q]["seat"], round(score[q], 2)) for q in out["frontier_available"]])


def full_band(h, fs, fmax, nfull):
    """Wave-solved band + a high band EXTRAPOLATED from the seat's own top-octave envelope (labelled as such)."""
    lo = resample_poly(h, FS_AUDIO, int(round(fs))) if abs(fs - round(fs)) < 1e-6 else np.interp(
        np.arange(int(len(h) * FS_AUDIO / fs)) / FS_AUDIO, np.arange(len(h)) / fs, h)
    lo = np.pad(lo, (0, max(0, nfull - len(lo))))[:nfull]
    lo = sosfiltfilt(butter(8, 0.95 * fmax, fs=FS_AUDIO, output="sos"), lo)
    top = sosfiltfilt(butter(4, [fmax / 2, 0.95 * fmax], btype="band", fs=FS_AUDIO, output="sos"), lo)
    from scipy.signal import hilbert
    envl = np.abs(hilbert(top))
    envl = np.convolve(envl, np.ones(64) / 64, "same")
    rng = np.random.default_rng(0)
    hi = np.zeros(nfull)
    edges = [fmax, 2000, 4000, 8000, 10000]
    for a, b in zip(edges[:-1], edges[1:]):
        if a >= b:
            continue
        nz = sosfiltfilt(butter(4, [a, b], btype="band", fs=FS_AUDIO, output="sos"), rng.normal(0, 1, nfull))
        tt = np.arange(nfull) / FS_AUDIO
        extra_decay = np.exp(-tt * 0.6 * math.log2(max(b, 1) / fmax))
        hi += nz * envl * extra_decay * (fmax / a) ** 0.5
    return lo + hi


def write_audio(run, out, P, fs, fmax, stems, head, expl):
    web = os.path.join(ROOT, "web3", "data")
    for d in ("rir", "audio"):
        os.makedirs(os.path.join(web, d), exist_ok=True)
        for f in os.listdir(os.path.join(web, d)):          # no stale seats from an earlier run
            if f.endswith(".wav"):
                os.remove(os.path.join(web, d, f))
    # common gain so that level differences between seats are real
    peak = max(float(np.abs(P[k][:, expl]).max()) for k in range(9))
    for q in expl:
        H = np.stack([P[k][:, q] for k in range(9)], 1) / peak
        # browsers decode WAV only at 3 kHz and up (the simulation rate is 3 x fmax, ~2 kHz): resample to 8 kHz
        r = Fraction(FS_RIR / fs).limit_denominator(1000)
        H = resample_poly(H.astype(np.float64), r.numerator, r.denominator, axis=0)
        wavfile.write(os.path.join(web, "rir", f"seat_{q}.wav"), FS_RIR, np.clip(H * 32767 * 0.98, -32767, 32767).astype(np.int16))
    for pname, st in stems.items():
        for k in range(9):
            wavfile.write(os.path.join(web, "audio", f"stem_{pname}_{k}.wav"), FS_AUDIO,
                          (st[:, k] / (np.abs(st).max() + 1e-9) * 32767 * 0.9).astype(np.int16))
        dry = st.sum(1)
        wavfile.write(os.path.join(web, "audio", f"dry_{pname}.wav"), FS_AUDIO, (dry / np.abs(dry).max() * 0.9 * 32767).astype(np.int16))
    nfull = int(2.2 * FS_AUDIO)
    from scipy.signal import fftconvolve
    mixes = {}
    for pname, st in stems.items():
        for q in head:
            y = sum(fftconvolve(st[:, k].astype(np.float64), full_band(P[k][:, q].astype(np.float64), fs, fmax, nfull))
                    for k in range(9) if np.any(st[:, k]))
            mixes[(pname, q)] = y
    g = 0.9 / max(np.abs(y).max() for y in mixes.values())
    for (pname, q), y in mixes.items():
        wavfile.write(os.path.join(web, "audio", f"{pname}_seat{q}.wav"), FS_AUDIO, (y * g * 32767).astype(np.int16))


if __name__ == "__main__":
    main(sys.argv[1])
