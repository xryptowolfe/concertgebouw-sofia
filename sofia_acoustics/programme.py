"""Synthesised stems, one per instrument group, for the two works on the 27/28 Jan 2027 programme.

* 'beethoven': an ORIGINAL sketch in the rhythm of the Allegretto of Beethoven's Seventh (long, short-short, long,
  long) in A minor, built up from the low strings as that movement is. Not a transcription.
* 'sibelius': an ORIGINAL solo-violin line in D minor over muted, shimmering divided violins, in the spirit of the
  opening of Sibelius' Violin Concerto. Sibelius' music is in copyright in the EU until the end of 2027; none of
  his notes are used.
Groups follow hall3.GROUPS: 0 soloist, 1 vln I, 2 vln II, 3 violas, 4 cellos, 5 basses, 6 winds, 7 brass, 8 timpani.
"""
import numpy as np

A4 = 440.0
NOTE = {"C": -9, "C#": -8, "Db": -8, "D": -7, "D#": -6, "Eb": -6, "E": -5, "F": -4, "F#": -3, "Gb": -3, "G": -2,
        "G#": -1, "Ab": -1, "A": 0, "A#": 1, "Bb": 1, "B": 2}


def hz(n):
    name, octv = n[:-1], int(n[-1])
    return A4 * 2 ** ((NOTE[name] + 12 * (octv - 4)) / 12)


def env(n, fs, att, rel, sustain=1.0):
    e = np.ones(n) * sustain
    a, r = max(1, int(att * fs)), max(1, int(rel * fs))
    e[:a] = np.linspace(0, 1, a) ** 1.5 * sustain
    e[-r:] *= np.linspace(1, 0, r) ** 2
    return e


def bowed(f, dur, fs, voices=6, bright=1.0, vib=5.5, vib_depth=0.004, att=0.06, rng=None, trem=0.0):
    rng = rng or np.random.default_rng(0)
    n = int(dur * fs)
    t = np.arange(n) / fs
    y = np.zeros(n)
    for v in range(voices):
        det = 1 + rng.normal(0, 0.0025) if voices > 1 else 1.0
        ph = 2 * np.pi * np.cumsum(f * det * (1 + vib_depth * np.sin(2 * np.pi * (vib + rng.normal(0, 0.4)) * t + rng.uniform(0, 6)))) / fs
        for h in range(1, 14):
            if f * h > fs / 2.2:
                break
            amp = (1.0 / h) * np.exp(-(h - 1) * 0.18 / bright) * (1.25 if h in (2, 3) else 1.0)
            y += amp * np.sin(h * ph + rng.uniform(0, 6))
    y /= voices
    e = env(n, fs, att, min(0.12, dur / 3))
    if trem:
        e *= 0.65 + 0.35 * np.sign(np.sin(2 * np.pi * trem * t))
    return y * e


def reed(f, dur, fs, bright=1.0):
    n = int(dur * fs)
    t = np.arange(n) / fs
    ph = 2 * np.pi * f * t * (1 + 0.002 * np.sin(2 * np.pi * 5 * t))
    y = sum((1 / h ** 1.2) * (1.0 if h % 2 else 0.45) * np.sin(h * ph) for h in range(1, 10) if f * h < fs / 2.2)
    return y * env(n, fs, 0.04, min(0.1, dur / 3))


def brass(f, dur, fs):
    n = int(dur * fs)
    t = np.arange(n) / fs
    ph = 2 * np.pi * f * t
    bright = np.clip(t / 0.08, 0, 1)
    y = sum((1 / h) * (0.4 + 0.6 * bright) ** (h / 3) * np.sin(h * ph) for h in range(1, 12) if f * h < fs / 2.2)
    return y * env(n, fs, 0.05, min(0.15, dur / 3))


def timp(f, dur, fs):
    n = int(dur * fs)
    t = np.arange(n) / fs
    parts = [(1.0, 1.0), (1.5, 0.5), (1.98, 0.35), (2.44, 0.2)]
    y = sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-t * (2.5 + 2 * r)) for r, a in parts)
    y += 0.3 * np.random.default_rng(1).normal(0, 1, n) * np.exp(-t * 60)
    return y


def place(buf, x, t0, fs):
    i = int(t0 * fs)
    m = min(len(x), len(buf) - i)
    if m > 0:
        buf[i:i + m] += x[:m]


def beethoven(fs=22050, bpm=92.0):
    """Eight bars of the long-short-short-long-long rhythm, low strings first, then the violins, winds, horns."""
    q = 60 / bpm
    rhythm = [(0, q), (q, q / 2), (1.5 * q, q / 2), (2 * q, q), (3 * q, q)]     # 2/4 pairs of bars: 4 beats
    # harmony per 4-beat cell: (bass, tenor, alto, top) in A minor; original voicings
    chords = [("A2", "E3", "A3", "C4"), ("A2", "E3", "A3", "C4"), ("G#2", "E3", "B3", "D4"), ("A2", "E3", "A3", "C4"),
              ("F2", "C3", "A3", "C4"), ("D2", "D3", "A3", "F4"), ("E2", "B2", "G#3", "E4"), ("A2", "E3", "A3", "C4")]
    T = len(chords) * 4 * q + 1.5
    out = np.zeros((int(T * fs), 9))
    rng = np.random.default_rng(7)
    for c, ch in enumerate(chords):
        base = c * 4 * q
        for (t, d) in rhythm:
            dd = d * 0.88
            place(out[:, 3], bowed(hz(ch[2]) / 2 * 2, dd, fs, voices=6, rng=rng), base + t, fs)          # violas: alto
            place(out[:, 4], bowed(hz(ch[1]), dd, fs, voices=6, bright=0.8, rng=rng), base + t, fs)      # cellos: tenor
            place(out[:, 5], bowed(hz(ch[0]) / 2, dd, fs, voices=4, bright=0.6, rng=rng), base + t, fs)  # basses
            if c >= 2:
                place(out[:, 2], bowed(hz(ch[3]), dd, fs, voices=8, rng=rng) * (0.6 if c < 4 else 1.0), base + t, fs)
            if c >= 4:
                place(out[:, 1], bowed(hz(ch[3]) * 2, dd, fs, voices=8, bright=1.1, rng=rng), base + t, fs)
        if c >= 4:
            place(out[:, 6], reed(hz(ch[2]) * 2, 4 * q * 0.95, fs) + 0.7 * reed(hz(ch[3]) * 2, 4 * q * 0.95, fs), base, fs)
            place(out[:, 7], brass(hz(ch[1]), 4 * q * 0.9, fs) * 0.8, base, fs)
        if c in (0, 4, 7):
            place(out[:, 8], timp(hz("A2"), 1.2, fs), base, fs)
        if c == 6:
            place(out[:, 8], timp(hz("E2"), 1.2, fs), base, fs)
    return _norm(out, {1: 1.0, 2: 0.9, 3: 0.8, 4: 0.85, 5: 0.7, 6: 0.45, 7: 0.45, 8: 0.6})


def sibelius(fs=22050):
    """Muted violins shimmer on D minor; an original solo line rises over them; low strings enter later."""
    T = 11.0
    out = np.zeros((int(T * fs), 9))
    rng = np.random.default_rng(3)
    # divided violins, very soft, fast bowed tremolo
    for grp, notes in ((1, ("A4", "D5")), (2, ("F4", "A4"))):
        for nn in notes:
            place(out[:, grp], bowed(hz(nn), T - 0.5, fs, voices=8, bright=0.7, vib_depth=0.002, att=1.2, rng=rng, trem=11.0), 0.0, fs)
    # solo line (original): long held notes and a rising turn
    line = [("D5", 1.6), ("E5", 0.4), ("F5", 1.2), ("E5", 0.4), ("D5", 0.4), ("A4", 1.4), ("C5", 0.5), ("D5", 0.5),
            ("F5", 0.5), ("A5", 1.6), ("G5", 0.5), ("F5", 1.4)]
    t = 1.2
    for nn, d in line:
        place(out[:, 0], bowed(hz(nn), d * 1.02, fs, voices=1, bright=1.3, vib=5.8, vib_depth=0.006, att=0.09, rng=rng), t, fs)
        t += d
    # violas / cellos / basses enter softly, then a horn chord and a timpani roll
    place(out[:, 3], bowed(hz("D4"), 5.0, fs, voices=6, att=0.8, rng=rng), 5.5, fs)
    place(out[:, 4], bowed(hz("A2"), 5.0, fs, voices=6, bright=0.8, att=0.8, rng=rng), 5.5, fs)
    place(out[:, 5], bowed(hz("D2"), 4.5, fs, voices=4, bright=0.6, att=1.0, rng=rng), 6.0, fs)
    place(out[:, 6], reed(hz("F4"), 3.5, fs) + reed(hz("A4"), 3.5, fs), 7.0, fs)
    place(out[:, 7], brass(hz("D3"), 3.0, fs) + brass(hz("A3"), 3.0, fs) * 0.7, 7.5, fs)
    for k in range(40):
        place(out[:, 8], timp(hz("D2"), 0.3, fs) * (0.2 + 0.02 * k), 8.0 + k * 0.06, fs)
    return _norm(out, {0: 1.0, 1: 0.18, 2: 0.16, 3: 0.4, 4: 0.45, 5: 0.35, 6: 0.3, 7: 0.3, 8: 0.35})


def _norm(out, gains):
    """Per-group levels: each stem scaled to the given RMS relative to the loudest group (a mixing choice)."""
    for k in range(out.shape[1]):
        r = np.sqrt(np.mean(out[:, k] ** 2))
        out[:, k] = out[:, k] / r * gains.get(k, 0.0) * 0.1 if r > 0 else 0
    return out.astype(np.float32)


PROGRAMMES = {"beethoven": beethoven, "sibelius": sibelius}
