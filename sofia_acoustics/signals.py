"""Source signals. All music here is synthesised from scratch in the low register the wave model resolves.

* bach_sketch: an original, simplified sketch that evokes the opening of J. S. Bach's Matthaus-Passion
  (BWV 244, public domain): a pounding E pedal in 12/8 under Chorus I, with Chorus II answering in short
  antiphonal calls. It is NOT a transcription of the score.
* ostinato: four sources playing slowly shifting broken chords. Canto Ostinato (Simeon ten Holt, 1979) is
  still under copyright, so its notes are not used. The four-piano stage layout is the only borrowing.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt


def hz(note):
    names = {"C": -9, "C#": -8, "D": -7, "D#": -6, "E": -5, "F": -4, "F#": -3, "G": -2, "G#": -1, "A": 0, "A#": 1, "B": 2}
    n, o = note[:-1], int(note[-1])
    return 440.0 * 2 ** ((names[n] + 12 * (o - 4)) / 12)


def _tone(f, t, dur, attack=0.02, decay=1.5, partials=(1.0, 0.45, 0.25, 0.12), fmax=420.0):
    env = np.clip(t / attack, 0, 1) * np.exp(-t / decay) * (t < dur) * np.clip((dur - t) / 0.03, 0, 1)
    y = np.zeros_like(t)
    for k, a in enumerate(partials, 1):
        if k * f < fmax:
            y += a * np.sin(2 * np.pi * k * f * t)
    return env * y


def lowpass(x, fs, fc):
    return sosfiltfilt(butter(6, fc, fs=fs, output="sos"), x, axis=0)


def training_pulse(n, dt, f_lo=40.0, f_hi=160.0, t0=0.03):
    """Broadband bass pulse (band-passed Gaussian), used to train the wall design."""
    t = np.arange(n) * dt
    x = np.exp(-((t - t0) / 0.004) ** 2)
    sos = butter(4, [f_lo, f_hi], btype="band", fs=1 / dt, output="sos")
    y = sosfiltfilt(sos, x)
    return y / np.abs(y).max()


def bach_sketch(dt, seconds=6.0, eighth=0.36):
    """Two-source signal (Chorus I, Chorus II). Returns (n, 2) array and a list of note events."""
    n = int(seconds / dt)
    t = np.arange(n) * dt
    out = np.zeros((n, 2))
    events = []
    # harmony over the E pedal: e minor, a minor/E, B7/E, e minor (one dotted half per chord)
    chords = [["E3", "G3", "B3"], ["E3", "A3", "C4"], ["D#3", "F#3", "A3", "B3"], ["E3", "G3", "B3"]]
    bar = 6 * eighth
    for b, ch in enumerate(chords):
        tb = b * bar
        for k in range(6):                                   # pounding E2 pedal, Chorus I continuo
            ts = tb + k * eighth
            out[:, 0] += 0.9 * _tone(hz("E2"), t - ts, eighth * 0.9, decay=0.4) * (t >= ts)
            events.append({"t": ts, "src": 0, "note": "E2"})
        for nt in ch:                                        # Chorus I sustains the harmony
            out[:, 0] += 0.35 * _tone(hz(nt), t - tb, bar * 0.98, attack=0.08, decay=4.0) * (t >= tb)
        events.append({"t": tb, "src": 0, "note": "/".join(ch)})
        for k in (2, 5):                                     # Chorus II answers: short antiphonal calls
            ts = tb + k * eighth
            for nt in ch[-2:]:
                out[:, 1] += 0.55 * _tone(hz(nt) / 2 if hz(nt) > 200 else hz(nt), t - ts, eighth * 0.8, decay=0.5) * (t >= ts)
            events.append({"t": ts, "src": 1, "note": "/".join(ch[-2:])})
    out = lowpass(out, 1 / dt, 400.0)
    return out / np.abs(out).max(), events


def ostinato(dt, seconds=6.0, pulse=0.18):
    """Four sources, each repeating a short broken-chord cell; cells shift one note every bar (original)."""
    n = int(seconds / dt)
    t = np.arange(n) * dt
    out = np.zeros((n, 4))
    cells = [["C3", "G3", "E3", "G3"], ["E3", "C3", "G3", "C3"], ["G2", "D3", "B2", "D3"], ["C3", "E3", "A2", "E3"]]
    shifts = {1: (0, "A2"), 2: (2, "F3"), 3: (1, "D3")}
    nbar = int(seconds / (pulse * 8)) + 1
    for src in range(4):
        cell = list(cells[src])
        for b in range(nbar):
            if b in shifts and src == shifts[b][0]:
                cell[1] = shifts[b][1]
            for k in range(8):
                ts = (b * 8 + k) * pulse + 0.045 * src           # pianos slightly out of phase
                if ts >= seconds:
                    break
                out[:, src] += 0.5 * _tone(hz(cell[k % 4]), t - ts, pulse * 1.6, attack=0.005, decay=0.6) * (t >= ts)
    out = lowpass(out, 1 / dt, 400.0)
    return out / np.abs(out).max()


# ---------------------------------------------------------------------------------------------- full-band stems
def piano_note(f, t, dur, vel=1.0, fmax=11000.0, B=3.5e-4):
    """Additive piano: inharmonic partials f_n = n f sqrt(1 + B n^2), brighter and faster-decaying upper partials,
    a short hammer thump. Original synthesis, no samples."""
    y = np.zeros_like(t)
    on = t >= 0
    tt = np.where(on, t, 0.0)
    tau1 = 2.8 * (261.6 / f) ** 0.6
    for n in range(1, 40):
        fn = n * f * np.sqrt(1 + B * n * n)
        if fn >= fmax:
            break
        a = vel * n ** -0.9 * (1.0 + 0.6 * vel * (n > 3))
        tau = tau1 / (1 + 0.35 * (n - 1))
        y += a * np.sin(2 * np.pi * fn * tt + 0.3 * n) * np.exp(-tt / tau)
    damp = np.clip((dur - tt) / 0.08, 0, 1) * 0.85 + 0.15 * np.exp(-np.maximum(tt - dur, 0) / 0.15)
    att = np.clip(tt / 0.002, 0, 1)
    return y * att * damp * on


def ensemble_note(f, t, dur, fmax=11000.0, attack=0.08, bright=1.0, seed=0):
    """Chorus/strings-like voice: three slightly detuned sawtooth-like voices with vibrato, soft attack."""
    rng = np.random.default_rng(seed)
    y = np.zeros_like(t)
    on = (t >= 0) & (t < dur + 0.25)
    tt = np.where(on, t, 0.0)
    env = np.clip(tt / attack, 0, 1) * np.clip((dur + 0.25 - tt) / 0.25, 0, 1) * on
    for d in (-0.004, 0.0, 0.0045):
        vib = 1 + 0.004 * np.sin(2 * np.pi * (5.2 + rng.uniform(-.3, .3)) * tt + rng.uniform(0, 6))
        ph = 2 * np.pi * f * (1 + d) * np.cumsum(vib) * (t[1] - t[0])
        for n in range(1, 30):
            if n * f >= fmax:
                break
            # vowel-like formant emphasis near 600 Hz and 1.1 kHz
            form = 1 + 1.5 * np.exp(-((n * f - 600) / 250) ** 2) + 0.8 * np.exp(-((n * f - 1100) / 300) ** 2)
            y += bright * form * n ** -1.1 * np.sin(n * ph)
    return y * env


def _band(x, fs, fmax):
    return lowpass(x, fs, min(fmax, 0.45 * fs))


def bach_stems(fs, fmax=11000.0, seconds=9.0, eighth=0.36):
    """Two stems (Chorus I + continuo pedal, Chorus II). Original sketch after the opening of BWV 244 in 12/8:
    E pedal, four chords in close voicing up to the soprano, Chorus II answering an octave higher."""
    n = int(seconds * fs)
    t = np.arange(n) / fs
    out = np.zeros((n, 2))
    events = []
    chords = [["E3", "B3", "E4", "G4"], ["E3", "A3", "C4", "E4"], ["D#3", "A3", "B3", "F#4"], ["E3", "G3", "B3", "E4"]]
    sop = [["B4", "C5", "B4"], ["C5", "B4", "A4"], ["F#4", "A4", "B4"], ["G4", "F#4", "E4"]]
    bar = 6 * eighth
    for b, ch in enumerate(chords):
        tb = b * bar
        for k in range(6):
            ts = tb + k * eighth
            out[:, 0] += 0.8 * piano_note(hz("E2"), t - ts, eighth * 0.85, vel=0.9, fmax=fmax) * 0.6
            out[:, 0] += 0.35 * ensemble_note(hz("E2"), t - ts, eighth * 0.8, fmax=fmax, attack=0.02, seed=k)
        for m, nt in enumerate(ch):
            out[:, 0] += 0.22 * ensemble_note(hz(nt), t - tb, bar * 0.95, fmax=fmax, seed=10 * b + m)
        for m, nt in enumerate(sop[b]):
            out[:, 0] += 0.25 * ensemble_note(hz(nt), t - tb - 2 * m * eighth, 2 * eighth * 0.95, fmax=fmax, seed=50 + 3 * b + m)
        events.append({"t": tb, "src": 0, "note": "/".join(ch)})
        for k in (2, 5):
            ts = tb + k * eighth
            for m, nt in enumerate(ch[-2:]):
                out[:, 1] += 0.4 * ensemble_note(hz(nt) * 2 if hz(nt) < 400 else hz(nt), t - ts, eighth * 0.7, fmax=fmax, attack=0.03, seed=90 + k + m)
            events.append({"t": ts, "src": 1, "note": "/".join(ch[-2:])})
    out = _band(out, fs, fmax)
    return out / np.abs(out).max(), events


def piano_stems(fs, fmax=11000.0, seconds=7.0, pulse=0.18):
    """Four piano stems: each repeats a broken-chord cell in the middle register; one note shifts per bar."""
    n = int(seconds * fs)
    t = np.arange(n) / fs
    out = np.zeros((n, 4))
    cells = [["C4", "G4", "E5", "G4"], ["E4", "C5", "G4", "C5"], ["G3", "D4", "B4", "D4"], ["C3", "E4", "A4", "E4"]]
    shifts = {1: (0, "A4"), 2: (2, "F4"), 3: (1, "D5"), 4: (3, "F3")}
    nbar = int(seconds / (pulse * 8)) + 1
    for src in range(4):
        cell = list(cells[src])
        for b in range(nbar):
            if b in shifts and src == shifts[b][0]:
                cell[1] = shifts[b][1]
            for k in range(8):
                ts = (b * 8 + k) * pulse + 0.045 * src
                if ts >= seconds - 0.2:
                    break
                vel = 0.75 + 0.25 * (k % 4 == 0)
                out[:, src] += piano_note(hz(cell[k % 4]), t - ts, pulse * 1.8, vel=vel, fmax=fmax)
    out = _band(out, fs, fmax)
    return out / np.abs(out).max()
