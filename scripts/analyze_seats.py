"""Seat acoustics from the 1 kHz survey: ISO 3382-style parameters at every candidate seat, a transparent seat
score, the sweet and bad seats, and full-band audio at those seats.

Parameters (per seat, energies summed over the sources of a programme: Bach = 2 choirs, pianos = 4 pianos):
  G      strength relative to the hall mean (dB)              more is better, up to a point
  C80    clarity, early (0-80 ms) / late energy (dB)          preferred about -2 to +2 dB for this music
  D50    definition, 0-50 ms / total                          reported, not scored (tracks C80)
  LF     early lateral fraction, (rho c v_lat)^2 / p^2, 5-80 / 0-80 ms     more = more spatial envelopment
  EDT    early decay time, Schroeder 0 to -10 dB, x6 (s)
  T30    reverberation time, -5 to -35 dB, x2 (s)
  rough  standard deviation of the 1/3-octave response, 50-1000 Hz (dB)   modal colouration; less is better
Score = z(G) + z(LF) - z(|C80 - 0|) - z(rough), z over the candidate seats. A heuristic, stated as one.

Full-band audio = wave-solved impulse response below ~1 kHz + a high band EXTRAPOLATED from the simulated
0.5-1 kHz energy envelope of the same seat (octaves 1-8 kHz, -3 dB/octave, slightly faster decay per octave as
in real halls). The high band is not solved; it is labelled as extrapolated wherever it is used.
"""
import json
import os
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, hilbert, resample, sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sofia_acoustics import hall, signals

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results", "render")
WEB = os.path.join(ROOT, "web", "data")
AUD = os.path.join(WEB, "audio")
RIRD = os.path.join(WEB, "rir")
FS = 22050
RHO, C = 1.2, 343.0
GROUPS = {"bach": [0, 1], "pianos": [2, 3, 4, 5]}


def bp(x, fs, lo, hi):
    return sosfiltfilt(butter(4, [lo, hi], btype="band", fs=fs, output="sos"), x, axis=0)


def schroeder(e, dt, lo, hi):
    edc = np.cumsum(e[::-1])[::-1]
    L = 10 * np.log10(edc / edc[0] + 1e-30)
    i0, i1 = np.argmax(L <= lo), np.argmax(L <= hi)
    if i1 <= i0 + 2:
        return float("nan"), L
    t = np.arange(i0, i1) * dt
    return float(-60.0 / np.polyfit(t, L[i0:i1], 1)[0]), L


def third_octaves(fmax):
    fc = 1000 * 2 ** (np.arange(-13, 1) / 3)          # 50 Hz ... 1 kHz
    return fc[fc * 2 ** (1 / 6) < fmax]


def main():
    os.makedirs(AUD, exist_ok=True)
    os.makedirs(RIRD, exist_ok=True)
    S = [np.load(os.path.join(R, f"survey_{k}.npz")) for k in range(6)]
    dt, pts, fmax = float(S[0]["dt"]), S[0]["pts"], float(S[0]["fmax"])
    fs_sim = 1 / dt
    n81 = len(hall.SEATS_X) * len(hall.SEATS_Y)
    tp = int(round(0.008 / dt))
    # impulse responses: remove the pulse delay (the pulse is a zero-phase band-limited impulse centred at 8 ms)
    H = [z["rec"][tp:].astype(np.float64) for z in S]          # (n, npts) per source
    n = H[0].shape[0]
    fc = third_octaves(fmax)
    # pulse spectrum, to equalise the 1/3-octave responses
    P = np.abs(np.fft.rfft(S[0]["pulse"].astype(np.float64)))
    fr = np.fft.rfftfreq(len(S[0]["pulse"]), dt)
    out = {"fmax": fmax, "dx": float(S[0]["dx"]), "fs_sim": fs_sim, "points": pts.tolist(), "n81": n81, "third_oct": fc.tolist(),
           "wall_s": [float(z["wall_s"]) for z in S]}
    metrics = {}
    for gname, srcs in GROUPS.items():
        m = {k: np.zeros(len(pts)) for k in ("G", "C80", "D50", "LF", "EDT", "T30", "rough", "Etot")}
        spec_all = np.zeros((len(pts), len(fc)))
        edc_all = []
        for q in range(len(pts)):
            x, y = pts[q]
            e = np.zeros(n)
            E50 = E80 = Et = 0.0
            spec = np.zeros(len(fr))
            for k in srcs:
                h = H[k][:, q]
                td = int(round(np.hypot(x - S[k]["src"][0], y - S[k]["src"][1]) / C / dt))
                i0 = max(0, td - int(0.0025 / dt))
                ee = h * h
                e += ee
                E50 += ee[i0:td + int(0.05 / dt)].sum()
                E80 += ee[i0:td + int(0.08 / dt)].sum()
                Et += ee[i0:].sum()
                hf = np.abs(np.fft.rfft(h, len(S[0]["pulse"]))) ** 2
                spec += hf
            m["Etot"][q] = Et
            m["C80"][q] = 10 * np.log10(E80 / max(Et - E80, 1e-30))
            m["D50"][q] = E50 / Et
            m["EDT"][q], L = schroeder(e, dt, 0.0, -10.0)
            m["T30"][q], _ = schroeder(e, dt, -5.0, -35.0)
            # LF from the energy-window maps (cell of the seat), summed over sources
            i, j = int(x / S[0]["dx"]), int(y / S[0]["dx"])
            lat = sum(S[k]["acc"][3, i, j] for k in srcs) * (RHO * C) ** 2
            om = sum(S[k]["acc"][1, i, j] for k in srcs)
            m["LF"][q] = lat / om
            eq = spec / np.maximum(P ** 2, P.max() ** 2 * 1e-6)
            band = [eq[(fr >= f / 2 ** (1 / 6)) & (fr < f * 2 ** (1 / 6))].mean() for f in fc]
            spec_all[q] = 10 * np.log10(band)
            m["rough"][q] = float(np.std(spec_all[q] - spec_all[q].mean()))
            if q < n81:
                idx = np.unique(np.geomspace(1, len(L) - 1, 90).astype(int))
                edc_all.append([[float(t * dt), float(L[t])] for t in idx if L[t] > -60])
        Lt = 10 * np.log10(m["Etot"])
        m["G"] = Lt - Lt[:n81].mean()
        cand = slice(n81, None)
        z = lambda v: (v - v[cand].mean()) / v[cand].std()
        m["score"] = z(m["G"]) + z(m["LF"]) - z(np.abs(m["C80"])) - z(m["rough"])
        metrics[gname] = {"m": m, "spec": spec_all, "edc": edc_all}
    score = 0.5 * (metrics["bach"]["m"]["score"] + metrics["pianos"]["m"]["score"])

    def pick(order, kmax=3, sep=4.0):
        chosen = []
        for q in order:
            if q < n81:
                continue
            mir = np.array([pts[q][0], hall.LY - pts[q][1]])        # the plan is mirror-symmetric about y = Ly/2
            if all(min(np.hypot(*(pts[q] - pts[c])), np.hypot(*(mir - pts[c]))) >= sep for c in chosen):
                chosen.append(int(q))
            if len(chosen) == kmax:
                break
        return chosen
    sweet, bad = pick(np.argsort(-score)), pick(np.argsort(score))
    featured = sweet + bad
    out["featured"] = [{"q": q, "kind": "sweet" if q in sweet else "bad", "rank": (sweet + bad).index(q) % 3 + 1,
                        "xy": pts[q].tolist(), "score": float(score[q])} for q in featured]
    explorer = list(range(n81)) + featured
    out["explorer"] = explorer
    out["score"] = score.tolist()
    for gname in GROUPS:
        m = metrics[gname]["m"]
        out[gname] = {k: [float(v) for v in m[k]] for k in ("G", "C80", "D50", "LF", "EDT", "T30", "rough", "score")}
        out[gname]["spec_explorer"] = metrics[gname]["spec"][explorer].round(2).tolist()
        out[gname]["edc81"] = metrics[gname]["edc"]
        out[gname]["edc_featured"] = []
    # EDC for featured seats too
    for gname, srcs in GROUPS.items():
        for q in featured:
            e = sum(H[k][:, q] ** 2 for k in srcs)
            _, L = schroeder(e, dt, 0, -10)
            idx = np.unique(np.geomspace(1, len(L) - 1, 90).astype(int))
            out[gname]["edc_featured"].append([[float(t * dt), float(L[t])] for t in idx if L[t] > -60])
    out["t30_median"] = {g: float(np.nanmedian(np.array(out[g]["T30"])[:n81])) for g in GROUPS}

    # ------------------------------------------------ explorer impulse responses: one 6-channel WAV per seat
    dec, nr = 3, int(2.2 / dt)
    gain = 0.95 / max(np.abs(Hk[:nr, explorer]).max() for Hk in H)
    for e_i, q in enumerate(explorer):
        ch = np.stack([sosfiltfilt(butter(8, 0.9 * fs_sim / dec / 2, fs=fs_sim, output="sos"), Hk[:nr, q])[::dec] for Hk in H], 1)
        wavfile.write(os.path.join(RIRD, f"seat_{e_i}.wav"), int(round(fs_sim / dec)), (np.clip(ch * gain, -1, 1) * 32767).astype(np.int16))
    out["rir"] = {"fs": int(round(fs_sim / dec)), "seconds": 2.2, "channels": ["Chorus I", "Chorus II", "Piano 1", "Piano 2", "Piano 3", "Piano 4"]}

    # ------------------------------------------------ dry stems (full band) and full-band featured-seat audio
    bach, _ = signals.bach_stems(FS, seconds=9.0)
    pno = signals.piano_stems(FS, seconds=7.0)
    stems = {"bach": bach, "pianos": pno}
    for gname, st in stems.items():
        for k in range(st.shape[1]):
            wavfile.write(os.path.join(AUD, f"stem_{gname}_{k}.wav"), FS, (st[:, k] * 0.95 * 32767).astype(np.int16))
        mix = st.sum(1)
        wavfile.write(os.path.join(AUD, f"dry_{gname}.wav"), FS, (mix / np.abs(mix).max() * 0.9 * 32767).astype(np.int16))

    rng = np.random.default_rng(7)
    nfull = int(2.4 * FS)

    def full_rir(h, hi=True):
        lo = resample(h, int(len(h) * FS / fs_sim))[:nfull]
        lo = np.pad(lo, (0, nfull - len(lo)))
        lo = sosfiltfilt(butter(8, 0.97 * fmax, fs=FS, output="sos"), lo)
        if not hi:
            return lo
        ref = bp(h, fs_sim, 500.0, 0.97 * fmax)
        env = np.abs(hilbert(ref)) ** 2
        k = int(0.003 * fs_sim)
        env = np.convolve(env, np.ones(k) / k, "same")
        env = np.interp(np.arange(nfull) / FS, np.arange(len(env)) * dt, env)
        t = np.arange(nfull) / FS
        out_hi = np.zeros(nfull)
        for b, (f1, f2, T60) in enumerate([(fmax, 2000.0, 1.95), (2000.0, 4000.0, 1.75), (4000.0, 8000.0, 1.4)]):
            nz = bp(rng.standard_normal(nfull), FS, f1, min(f2, 0.45 * FS))
            nz /= np.sqrt(np.mean(nz ** 2))
            extra = np.exp(-0.5 * 13.8 * max(0.0, 1 / T60 - 1 / 2.05) * t)
            out_hi += 10 ** (-0.3 * (b + 1) / 2) * np.sqrt(env) * nz * extra
        return lo + out_hi

    gains = {}
    out["featured_audio"] = []
    for gname, srcs in GROUPS.items():
        st = stems[gname]
        wets = {}
        for q in featured + [explorer[0]]:
            for hi in (True, False):
                y = sum(fftconvolve(st[:, j], full_rir(H[k][:, q], hi))[: len(st) + int(1.5 * FS)] for j, k in enumerate(srcs))
                wets[(q, hi)] = y
        g = 0.9 / max(np.abs(v).max() for v in wets.values())
        gains[gname] = g
        for (q, hi), y in wets.items():
            if q in featured:
                name = f"{gname}_seat{featured.index(q)}_{'full' if hi else 'wave'}.wav"
                wavfile.write(os.path.join(AUD, name), FS, (np.clip(y * g, -1, 1) * 32767).astype(np.int16))
        out["featured_audio"].append(gname)
    json.dump(out, open(os.path.join(ROOT, "results", "seats.json"), "w"), default=float)
    print("sweet", [pts[q].tolist() for q in sweet], "bad", [pts[q].tolist() for q in bad])
    for q in featured:
        print(pts[q], {g: {k: round(out[g][k][q], 2) for k in ("G", "C80", "LF", "EDT", "T30", "rough")} for g in GROUPS}, round(score[q], 2))


if __name__ == "__main__":
    main()
