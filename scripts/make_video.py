"""A short film of the study: "Hunting the best ticket via Physics" (v3.2).

  python scripts/make_video.py results/c3d_v32_dx0.0625 video/hunting_the_best_ticket_v32.mp4

Everything shown is simulation output: the wavefront slices stored in impulse_0/8.npz, the seat verdict, the
nine-channel impulse responses and the auralised clips written by analyze3d.py (web3/data). The music is the
project's own synthesised sketch (sofia_acoustics.programme), not a recording. 1280 x 720, 30 fps, H.264 + AAC.
"""
import json
import os
import subprocess
import sys
import wave

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sofia_acoustics import hall3  # noqa: E402

W, H, FPS, FS = 1280, 720, 30, 22050
BG, INK, GILT, DIM, WINE = "#120a0c", "#f1e9e4", "#d6a648", "#8c7b78", "#5b1a24"
WAVE = LinearSegmentedColormap.from_list("wave", ["#9cc3ff", "#3f6fb5", "#14090b", "#d9822b", "#ffd28a"])
SCORE = LinearSegmentedColormap.from_list("score", ["#3a2a6a", "#7a3b7d", "#c4584f", "#e8a33d", "#fff1a8"])
PHOTO = "20170205_Rondleiding_Concertgebouw_Amsterdam_-_orgel_grote_zaal.jpg"
PHOTO_CREDIT = "Photo: Ellywa, CC BY-SA 4.0, via Wikimedia Commons (organ end of the Grote Zaal, 2017)"
SERIF = {"family": "DejaVu Serif", "weight": "bold"}
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.facecolor": BG, "figure.facecolor": BG})


def read_wav(p):
    with wave.open(p) as w:
        fs, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        x = np.frombuffer(w.readframes(n), np.int16).astype(np.float64).reshape(-1, ch) / 32768.0
    return fs, x


def to_fs(x, fs):
    if fs == FS:
        return x
    from fractions import Fraction
    r = Fraction(FS, fs).limit_denominator(1000)
    return resample_poly(x, r.numerator, r.denominator, axis=0)


def fade(x, a=0.25, b=0.4):
    n = len(x)
    e = np.ones(n)
    na, nb = min(int(a * FS), n // 2), min(int(b * FS), n // 2)
    e[:na] = np.linspace(0, 1, na)
    e[n - nb:] = np.linspace(1, 0, nb)
    return x * e


class Film:
    def __init__(self, run):
        self.v = json.load(open(os.path.join(run, "verdict.json")))
        self.S = self.v["seats"]
        sc = np.array(self.v["score"])
        self.pct = (np.argsort(np.argsort(sc)) + 0.5) / len(sc) * 100
        self.X = np.array([s["X"] for s in self.S])
        self.Y = np.array([s["Y"] for s in self.S])
        self.Z = np.array([s["Z"] for s in self.S])
        self.kind = np.array([s["kind"] for s in self.S])
        self.fields = {}
        for k in (0, 1, 8):
            z = np.load(os.path.join(run, f"impulse_{k}.npz"))
            self.fields[k] = (z["plan"].astype(np.float32), z["section"].astype(np.float32),
                              z["am_plan"] > 0.5, z["am_section"] > 0.5, float(z["slice_dt"]))
        self.web = os.path.join(ROOT, "web3", "data")
        from PIL import Image
        self.photo = np.asarray(Image.open(os.path.join(ROOT, "data", "images", PHOTO)).convert("RGB"))
        self.fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        self.audio = np.zeros(int(180 * FS))
        self.segments = []

    # ---------------- audio ----------------
    def put(self, t0, x, gain=1.0):
        i = int(t0 * FS)
        n = min(len(x), len(self.audio) - i)
        self.audio[i:i + n] += gain * x[:n]

    def clip(self, name, t_from, dur):
        fs, x = read_wav(os.path.join(self.web, "audio", name))
        x = to_fs(x[:, 0], fs)
        return fade(x[int(t_from * FS):int((t_from + dur) * FS)])

    def rir(self, q, ch):
        fs, x = read_wav(os.path.join(self.web, "rir", f"seat_{q}.wav"))
        return to_fs(x[:, ch], fs)

    # ---------------- drawing helpers ----------------
    def label(self, s):
        return f"{s['name']} · row {s['row']} · seat {s['seat']}"

    def caption(self, txt, y=0.06, size=15, color=DIM):
        self.fig.text(0.5, y, txt, ha="center", va="center", fontsize=size, color=color)

    def corner(self, txt):
        self.fig.text(0.985, 0.97, txt, ha="right", va="top", fontsize=10, color=DIM)

    def title(self, txt, y=0.9, size=30, color=INK):
        self.fig.text(0.5, y, txt, ha="center", va="center", fontsize=size, color=color, **SERIF)

    def seat_map(self, ax, colour=None, highlight=None, reveal=1.0, alpha=0.9, t=0.0):
        ax.set_facecolor(BG)
        ax.set_xlim(-0.5, hall3.LY + 0.5)
        ax.set_ylim(hall3.LX + 0.5, -0.5)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(plt.Rectangle((0, 0), hall3.LY, hall3.LX, fill=False, ec="#4a3a3d", lw=1.2))
        o = hall3.ORGAN
        ax.add_patch(plt.Rectangle((o[2], o[0]), o[3] - o[2], o[1] - o[0], color="#3a2a2d"))
        ax.plot([0, hall3.LY], [hall3.STAGE_FRONT] * 2, color=GILT, lw=1, ls=(0, (4, 3)), alpha=0.8)
        ax.text(hall3.LY / 2, 1.2, "organ", ha="center", va="top", fontsize=8, color=DIM)
        ax.text(hall3.LY / 2, hall3.STAGE_FRONT - 0.6, "stage", ha="center", va="bottom", fontsize=8, color=GILT)
        show = self.X <= hall3.STAGE_FRONT - 4 + reveal * (hall3.LX + 4 - hall3.STAGE_FRONT + 4) if reveal < 1 else np.ones(len(self.X), bool)
        balc = np.isin(self.kind, ["side balcony", "rear balcony"])
        c = SCORE(self.pct / 100) if colour == "score" else np.array([[0.55, 0.48, 0.47, 1.0]] * len(self.X))
        for m, mk in ((show & ~balc, "o"), (show & balc, "s")):
            ax.scatter(self.Y[m], self.X[m], s=7 if mk == "o" else 6, c=c[m], marker=mk, lw=0, alpha=alpha)
        for k, pts in hall3.ORCH.items():
            for (x, y, _) in pts:
                ax.scatter([y], [x], s=14, c=GILT, lw=0, alpha=0.9)
        if highlight is not None:
            q = highlight
            r = 1.2 + 0.5 * np.sin(2 * np.pi * 1.2 * t)
            ax.scatter([self.Y[q]], [self.X[q]], s=60, c=GILT, edgecolors=BG, lw=1, zorder=5)
            ax.add_patch(plt.Circle((self.Y[q], self.X[q]), r, fill=False, ec=GILT, lw=1.6, zorder=5))

    def field(self, arr, mask, i_f):
        i0 = int(np.floor(i_f))
        i1 = min(i0 + 1, len(arr) - 1)
        a = i_f - i0
        f = (1 - a) * arr[i0] + a * arr[i1]
        amp = np.abs(f[mask]).max() or 1.0
        g = np.sign(f) * np.sqrt(np.abs(f) / amp)
        rgba = WAVE((np.clip(g, -1, 1) + 1) / 2)
        rgba[~mask] = (0.24, 0.17, 0.18, 1.0)
        return rgba

    # ---------------- scenes ----------------
    def s_title(self, t, d):
        a = min(1, t / 1.2) * min(1, (d - t) / 0.6)
        self.fig.text(0.5, 0.60, "HUNTING THE BEST TICKET", ha="center", fontsize=46, color=INK, alpha=a, **SERIF)
        self.fig.text(0.5, 0.49, "via Physics", ha="center", fontsize=40, color=GILT, alpha=a, style="italic", **SERIF)
        self.fig.text(0.5, 0.38, "Inspired by Fermioniq's Sofia", ha="center", fontsize=16, color=DIM, alpha=a)
        self.fig.text(0.5, 0.22, "Concertgebouw, Grote Zaal  ·  1,954 seats  ·  one wave equation", ha="center",
                      fontsize=15, color=INK, alpha=0.8 * a)
        self.fig.text(0.5, 0.17, "Beethoven-style Allegretto sketch & a solo-violin line in D minor (original, synthesised)",
                      ha="center", fontsize=11, color=DIM, alpha=0.8 * a)

    def s_hall(self, t, d):
        a = min(1, t / 1.0) * min(1, (d - t) / 0.6)
        h, w, _ = self.photo.shape
        z = 1.0 + 0.08 * t / d                                  # slow push-in
        cw, ch = w / z, h / z
        x0, y0 = (w - cw) / 2, (h - ch) * 0.35
        ax = self.fig.add_axes([0, 0, 1, 1])
        ax.imshow(self.photo, extent=[0, w, h, 0], alpha=a)
        ax.set_xlim(x0, x0 + cw), ax.set_ylim(y0 + cw * 720 / 1280, y0)
        ax.axis("off")
        sh = self.fig.add_axes([0, 0, 1, 0.30])
        g = np.zeros((64, 1, 4))
        g[..., :3] = [18 / 255, 10 / 255, 12 / 255]
        g[:, 0, 3] = np.linspace(0.0, 0.92, 64) * a          # transparent at the top, dark at the bottom
        sh.imshow(g, aspect="auto", extent=[0, 1, 0, 1], origin="upper")
        sh.set_xlim(0, 1), sh.set_ylim(0, 1)
        sh.axis("off")
        self.fig.text(0.05, 0.17, "The real hall", fontsize=34, color=INK, alpha=a, **SERIF)
        self.fig.text(0.05, 0.10, "Concertgebouw, Amsterdam · Grote Zaal, opened 1888 · a shoebox famous for its sound",
                      fontsize=15, color=GILT, alpha=a)
        self.fig.text(0.05, 0.045, PHOTO_CREDIT, fontsize=10, color=DIM, alpha=a)

    def s_model(self, t, d):
        self.title("The model", 0.91, 28)
        b = [("Hall", "44 × 28 × 17 m shoebox with stage, organ, raked benches, side and rear balconies"),
             ("Grid", "6.25 cm cells, 85.8 million of them · sound simulated up to 686 Hz"),
             ("Sources", "9 runs: the solo violin and 8 orchestral groups in their stage places"),
             ("Listeners", "all 1,954 ticketed seats from the orchestra's seat plan, ears 1.15 m above each seat"),
             ("Absorption", "walls and ceiling ξ = 0.007 (α ≈ 0.05) · seated audience ξ = 0.3 (α ≈ 0.84)"),
             ("Calibration", "reverberation fitted to the hall's published 2.2 s (125 and 250 Hz octaves)"),
             ("Compute", "25,347 time steps (2.4 s of sound) per run · about 14 minutes each on one Colab T4"),
             ("Per seat", "strength, clarity, envelopment, decay, colouration, section balance, soloist carry")]
        for i, (k, v) in enumerate(b):
            ai = np.clip((t - 0.4 - 0.55 * i) / 0.5, 0, 1) * min(1, (d - t) / 0.5)
            y = 0.79 - 0.085 * i
            self.fig.text(0.08, y, "•", fontsize=20, color=GILT, alpha=ai, va="center")
            self.fig.text(0.105, y, k, fontsize=16, color=GILT, alpha=ai, va="center", **SERIF)
            self.fig.text(0.255, y, v, fontsize=15, color=INK, alpha=ai, va="center")
        self.corner("v3.2 · surface-impedance boundaries")

    def wave_panel(self, ax, k, t, q):
        """Looping ear-height wavefront of source k, with the listener's section and seat marked."""
        plan, _, mp, _, sdt = self.fields[k]
        loop = 4.0
        i_f = 2.0 + (len(plan) - 3.0) * ((t % loop) / loop)       # skip the empty first frames
        ax.imshow(self.field(plan, mp, i_f), extent=[0, hall3.LY, hall3.LX, 0], interpolation="bilinear")
        sec = np.array([s_["name"] == self.S[q]["name"] for s_ in self.S])
        ax.scatter(self.Y[~sec], self.X[~sec], s=1.0, c="#f1e9e4", alpha=0.25, lw=0)
        ax.scatter(self.Y[sec], self.X[sec], s=5, c="#fff1a8", alpha=0.9, lw=0)
        for (x, y, _) in hall3.ORCH[k]:
            ax.scatter([y], [x], s=40, c=GILT, edgecolors=BG, lw=1)
        r = 1.2 + 0.5 * np.sin(2 * np.pi * 1.2 * t)
        ax.scatter([self.Y[q]], [self.X[q]], s=60, c=GILT, edgecolors=BG, lw=1, zorder=5)
        ax.add_patch(plt.Circle((self.Y[q], self.X[q]), r, fill=False, ec=GILT, lw=1.8, zorder=5))
        ax.plot([0, hall3.LY], [hall3.STAGE_FRONT] * 2, color=GILT, lw=0.8, ls=(0, (4, 3)))
        ax.set_xlim(0, hall3.LY), ax.set_ylim(hall3.LX, 0), ax.axis("off")
        ms_t = i_f * sdt * 1000
        ax.text(0.98, 0.015, f"{ms_t:3.0f} ms", transform=ax.transAxes, ha="right", va="bottom", fontsize=12,
                color=GILT, family="DejaVu Sans Mono")
        src = {0: "solo violin", 1: "first violins", 8: "timpani"}[k]
        ax.text(0.5, -0.015, f"simulated wavefront from the {src}, ear height, slowed ~12x", transform=ax.transAxes,
                ha="center", va="top", fontsize=9, color=DIM)

    def s_physics(self, t, d):
        a = min(1, t / 0.6) * min(1, (d - t) / 0.5)
        self.title("The physics, written once", 0.86, 28)
        lines = [("∂p/∂t = −ρc² ∇·v  −  ρc² β p", INK, 30), ("∂v/∂t = −∇p / ρ", INK, 30),
                 ("β: walls, ceiling and the seated audience absorb at their surfaces  (v·n = Y p)", GILT, 14)]
        for i, (s, c, fs) in enumerate(lines):
            ai = np.clip((t - 0.6 - 0.9 * i) / 0.6, 0, 1) * a
            self.fig.text(0.5, 0.66 - 0.11 * i, s, ha="center", fontsize=fs, color=c, alpha=ai, family="DejaVu Serif")
        steps = ["SymPy", "energy identity", "Yee-grid stencils", "NVIDIA Warp kernels", "85.8 M cells · Colab T4"]
        for i, s in enumerate(steps):
            ai = np.clip((t - 3.0 - 0.45 * i) / 0.4, 0, 1) * a
            x = 0.11 + 0.195 * i
            self.fig.text(x, 0.26, s, ha="center", fontsize=12, color=INK, alpha=ai,
                          bbox=dict(boxstyle="round,pad=0.5", fc="#24171a", ec=GILT if i == 4 else "#4a3a3d", alpha=ai))
            if i:
                self.fig.text(x - 0.0975, 0.26, "→", ha="center", fontsize=14, color=GILT, alpha=ai)
        self.caption("8 verification gates: energy, reciprocity, room modes, reflection from an absorbing wall", 0.12, 12)

    def s_waves(self, t, d, k, name):
        plan, sec, mp, ms, sdt = self.fields[k]
        i_f = min(len(plan) - 1.0, (len(plan) - 1) * min(1, t / (d - 1.0)))
        ms_t = i_f * sdt * 1000
        self.title(f"A click from the {name}", 0.93, 24)
        ax = self.fig.add_axes([0.04, 0.08, 0.30, 0.78])
        ax.imshow(self.field(plan, mp, i_f), extent=[0, hall3.LY, hall3.LX, 0], interpolation="bilinear")
        balc = np.isin(self.kind, ["side balcony", "rear balcony"])
        ax.scatter(self.Y[~balc], self.X[~balc], s=1.2, c="#f1e9e4", alpha=0.35, lw=0)
        ax.scatter(self.Y[balc], self.X[balc], s=1.2, c="#f1e9e4", alpha=0.18, lw=0)
        ax.plot([0, hall3.LY], [hall3.STAGE_FRONT] * 2, color=GILT, lw=0.8, ls=(0, (4, 3)))
        for (x, y, _) in hall3.ORCH[k]:
            ax.scatter([y], [x], s=40, c=GILT, edgecolors=BG, lw=1)
        ax.set_xlim(0, hall3.LY), ax.set_ylim(hall3.LX, 0), ax.axis("off")
        ax.text(0.5, -0.02, "plan at ear height · stage at the top", transform=ax.transAxes, ha="center", va="top", fontsize=10, color=DIM)
        ax2 = self.fig.add_axes([0.37, 0.30, 0.60, 0.50])
        ax2.imshow(self.field(sec, ms, i_f).transpose(1, 0, 2)[::-1], extent=[0, hall3.LX, 0, hall3.LZ], interpolation="bilinear")
        ys = hall3.ORCH[0][0][1]
        m = np.abs(self.Y - ys) < 2.5
        ax2.scatter(self.X[m], self.Z[m] + hall3.EAR, s=2, c="#f1e9e4", alpha=0.45, lw=0)
        ax2.set_xlim(0, hall3.LX), ax2.set_ylim(0, hall3.LZ), ax2.axis("off")
        ax2.text(0.5, -0.03, "long section · stage on the left · ceiling at the top", transform=ax2.transAxes, ha="center", va="top", fontsize=10, color=DIM)
        self.fig.text(0.67, 0.2, f"{ms_t:5.0f} ms", ha="center", fontsize=34, color=GILT, family="DejaVu Sans Mono")
        self.fig.text(0.67, 0.13, "after the click  ·  slowed about 30 times  ·  sound: that seat's simulated response",
                      ha="center", fontsize=11, color=DIM)
        self.corner("v3.2 · 6.25 cm grid")

    def s_map(self, t, d):
        self.title("Every seat, scored", 0.93, 26)
        ax = self.fig.add_axes([0.05, 0.05, 0.42, 0.82])
        self.seat_map(ax, "score", reveal=min(1, t / (d * 0.6)))
        x0 = 0.55
        lines = [("1,954 ticketed seats, one impulse response per orchestral group at each", INK, 13),
                 ("strength · clarity · envelopment · colouration · section balance · soloist carry", DIM, 11),
                 ("", INK, 8),
                 ("Calibrated to the hall's published 2.2 s:", INK, 13),
                 (f"seat-median T20  {self.v['programmes']['beethoven']['T20_median']:.2f} s", GILT, 22),
                 ("", INK, 8),
                 ("Same answer on a grid twice as coarse:", INK, 13),
                 ("score rank correlation 0.91  ·  top-tenth overlap 78 %", GILT, 15)]
        for i, (s, c, fs) in enumerate(lines):
            ai = np.clip((t - 1.0 - 0.5 * i) / 0.5, 0, 1)
            self.fig.text(x0, 0.76 - 0.075 * i, s, fontsize=fs, color=c, alpha=ai)
        cax = self.fig.add_axes([0.55, 0.12, 0.35, 0.025])
        cax.imshow(np.linspace(0, 1, 256)[None], cmap=SCORE, aspect="auto")
        cax.set_xticks([0, 255]), cax.set_xticklabels(["worst", "best"], color=DIM, fontsize=10), cax.set_yticks([])
        for s_ in cax.spines.values():
            s_.set_visible(False)

    def s_listen(self, t, d, q, piece, clip):
        if q is None:
            self.title("Listen from the seats", 0.93, 24)
            ax = self.fig.add_axes([0.03, 0.04, 0.38, 0.82])
            self.seat_map(ax, None, alpha=0.35)
        else:
            self.fig.text(0.22, 0.93, self.S[q]["name"].upper(), ha="center", va="center", fontsize=26, color=GILT, **SERIF)
            self.fig.text(0.22, 0.875, "section of the hall, highlighted", ha="center", fontsize=10, color=DIM)
            self.fig.text(0.72, 0.93, "Listen from this seat", ha="center", va="center", fontsize=22, color=INK, **SERIF)
            ax = self.fig.add_axes([0.06, 0.06, 0.32, 0.78])
            self.wave_panel(ax, 0 if piece == "sibelius" else 1, t, q)
        x0 = 0.47
        if q is None:
            self.fig.text(x0, 0.78, "No hall at all", fontsize=26, color=INK, **SERIF)
            self.fig.text(x0, 0.72, "the nine dry instrument stems, mixed", fontsize=14, color=DIM)
        else:
            s = self.S[q]
            pr = self.v["programmes"][piece]
            self.fig.text(x0, 0.80, self.label(s), fontsize=21, color=INK, **SERIF)
            av = "on sale" if s["available"] else "sold"
            self.fig.text(x0, 0.74, f"€ {s['price']:.2f}  ·  {av}  ·  {self.pct[q]:.0f}th percentile in the hall",
                          fontsize=15, color=GILT)
            mets = [("strength G", f"{pr['G'][q]:+.1f} dB"), ("clarity C80", f"{pr['C80'][q]:+.1f} dB"),
                    ("envelopment LF", f"{pr['LF'][q]:.2f}"), ("early decay EDT", f"{pr['EDT'][q]:.2f} s")]
            for i, (a, b) in enumerate(mets):
                self.fig.text(x0 + 0.125 * i, 0.655, b, fontsize=16, color=INK, family="DejaVu Sans Mono")
                self.fig.text(x0 + 0.125 * i, 0.625, a, fontsize=10, color=DIM)
        self.fig.text(x0, 0.53, {"beethoven": "Allegretto sketch (Beethoven-style)", "sibelius": "Solo violin in D minor"}[piece],
                      fontsize=13, color=DIM, style="italic")
        axw = self.fig.add_axes([x0, 0.25, 0.50, 0.25])
        n = len(clip)
        hop = max(1, n // 900)
        env = np.sqrt(np.convolve(clip ** 2, np.ones(hop) / hop, "same"))[::hop]
        tt = np.arange(len(env)) * hop / FS
        k = int(t * FS / hop)
        axw.fill_between(tt, -env, env, color="#4a3a3d", lw=0)
        axw.fill_between(tt[:k], -env[:k], env[:k], color=GILT, lw=0)
        axw.axvline(t, color=INK, lw=1)
        axw.set_xlim(0, n / FS), axw.set_ylim(-0.6, 0.6), axw.axis("off")
        self.fig.text(x0, 0.19, "same music · same orchestra · same gain for every seat: only the seat changes",
                      fontsize=11, color=DIM)
        self.fig.text(x0, 0.15, "simulated to 686 Hz; the sparkle above it is an extrapolated band", fontsize=10, color=DIM)

    def s_verdict(self, t, d):
        self.title("The best ticket for every budget", 0.90, 26)
        rows = []
        for z, zz in sorted(self.v["zones"].items(), key=lambda kv: -kv[1]["price"]):
            b = zz.get("best_available")
            if b is not None:
                rows.append((f"€ {zz['price']:.2f}", self.label(self.S[b]), f"{self.pct[b]:.0f}th"))
        for i, (p, l, c) in enumerate(rows):
            ai = np.clip((t - 0.4 - 0.5 * i) / 0.5, 0, 1)
            y = 0.74 - 0.085 * i
            self.fig.text(0.17, y, p, fontsize=20, color=GILT, alpha=ai, family="DejaVu Sans Mono")
            self.fig.text(0.34, y, l, fontsize=18, color=INK, alpha=ai)
            self.fig.text(0.84, y, c, fontsize=16, color=DIM, alpha=ai, ha="right")
        ai = np.clip((t - 3.5) / 0.6, 0, 1)
        self.fig.text(0.5, 0.33, "price and sound: rank correlation 0.13", ha="center", fontsize=17, color=INK, alpha=ai)
        self.fig.text(0.5, 0.26, "7 of 8 gates pass  ·  G2 (room modes) shows one spurious peak at 19.44 Hz on a 0.5 m grid, passes at 0.25 m",
                      ha="center", fontsize=12, color=DIM, alpha=ai)
        self.fig.text(0.5, 0.21, "the ranking depends on how the audience absorbs: a model of the hall, not a measurement",
                      ha="center", fontsize=12, color=DIM, alpha=ai)
        self.fig.text(0.5, 0.11, "availability read once on 8 Dec 2026 · nothing here buys a ticket", ha="center",
                      fontsize=10, color=DIM, alpha=ai)

    def s_end(self, t, d):
        a = min(1, t / 0.8) * min(1, (d - t) / 1.0)
        self.fig.text(0.5, 0.58, "Hunting the best ticket", ha="center", fontsize=34, color=INK, alpha=a, **SERIF)
        self.fig.text(0.5, 0.50, "via Physics", ha="center", fontsize=28, color=GILT, alpha=a, style="italic", **SERIF)
        self.fig.text(0.5, 0.36, "github.com/xryptowolfe/concertgebouw-sofia", ha="center", fontsize=16, color=INK, alpha=a)
        self.fig.text(0.5, 0.30, "code · gates · seat data · this film's script (scripts/make_video.py)", ha="center",
                      fontsize=12, color=DIM, alpha=a)
        self.fig.text(0.5, 0.16, "Inspired by Fermioniq's Sofia", ha="center", fontsize=12, color=DIM, alpha=a)

    # ---------------- timeline ----------------
    def build(self):
        best, worst, cheap, pod = 477, 162, 1718, 10
        seg = []
        T = 0.0

        def add(d, fn, *a):
            nonlocal T
            seg.append((T, d, fn, a))
            T += d
            return T - d

        t = add(6.5, self.s_title)
        add(7.0, self.s_hall)
        self.put(0.3, fade(to_fs(read_wav(os.path.join(self.web, "audio", "dry_sibelius.wav"))[1][:, 0], FS)[: int(13.0 * FS)], 1.5, 2.5), 0.55)
        t = add(9.5, self.s_model)
        bed = self.clip("sibelius_seat1062.wav", 0.0, 13.0)
        self.put(t + 0.2, fade(bed, 1.5, 3.0), 0.3 / np.abs(bed).max())
        t = add(7.0, self.s_physics)
        bed2 = self.clip("sibelius_seat497.wav", 4.0, 7.5)
        self.put(t - 0.8, fade(bed2, 1.5, 2.0), 0.3 / np.abs(bed2).max())
        t = add(11.0, self.s_waves, 0, "solo violin")
        for dt_ in (0.4, 3.0, 5.6, 8.2):
            self.put(t + dt_, fade(self.rir(best, 0)[: int(2.6 * FS)], 0.005, 0.6), 0.9)
        t = add(7.5, self.s_waves, 8, "timpani")
        for dt_ in (0.4, 3.3):
            self.put(t + dt_, fade(self.rir(best, 8)[: int(3.0 * FS)], 0.005, 0.8), 0.9)
        t = add(9.0, self.s_map)
        # under the score map: the solo violin as heard from the best seat, quietly
        self.put(t + 0.3, fade(self.clip(f"sibelius_seat{best}.wav", 0.0, 9.0), 1.2, 1.5), 0.35 / np.abs(self.clip(f"sibelius_seat{best}.wav", 0.0, 9.0)).max())
        listen = [(None, "beethoven", "dry_beethoven.wav", 7.0), (best, "beethoven", f"beethoven_seat{best}.wav", 10.0),
                  (worst, "beethoven", f"beethoven_seat{worst}.wav", 10.0), (cheap, "beethoven", f"beethoven_seat{cheap}.wav", 10.0),
                  (best, "sibelius", f"sibelius_seat{best}.wav", 8.0), (pod, "sibelius", f"sibelius_seat{pod}.wav", 8.0)]
        clips = [self.clip(f, 0.0, d) for (_, _, f, d) in listen]
        # dry stems have their own level; the seat clips share one gain, so their level differences are real
        gseat = 0.85 / max(np.abs(c).max() for c, (q, *_r) in zip(clips, listen) if q is not None)
        gdry = 0.6 / np.abs(clips[0]).max()
        for (q, piece, f, d), c in zip(listen, clips):
            t = add(d, self.s_listen, q, piece, c)
            self.put(t, c, gdry if q is None else gseat)
        t = add(11.0, self.s_verdict)
        tail = self.clip(f"beethoven_seat{best}.wav", 10.0, 14.0)
        self.put(t, fade(tail, 1.0, 4.0), 0.5 * gseat)
        add(5.5, self.s_end)
        self.segments, self.total = seg, T

    def render(self, out):
        self.build()
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        wav = out[:-4] + "_audio.wav"
        a = self.audio[: int(self.total * FS)]
        a = a / max(1.0, np.abs(a).max() / 0.95)
        with wave.open(wav, "w") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(FS)
            w.writeframes((a * 32767).astype(np.int16).tobytes())
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
               "-i", wav, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "medium",
               "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", out]
        pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        nfr = int(self.total * FPS)
        for i in range(nfr):
            tg = i / FPS
            for (t0, d, fn, args) in self.segments:
                if t0 <= tg < t0 + d:
                    break
            self.fig.clf()
            fn(tg - t0, d, *args)
            self.fig.canvas.draw()
            pr.stdin.write(self.fig.canvas.buffer_rgba().tobytes())
            if i % 300 == 0:
                print(f"frame {i}/{nfr}", flush=True)
        pr.stdin.close()
        pr.wait()
        os.remove(wav)
        print("wrote", out, f"{self.total:.1f} s", f"{os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    Film(sys.argv[1]).render(sys.argv[2])
