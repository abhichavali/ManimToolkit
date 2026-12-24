"""Sound(...): a step that is heard instead of seen, pinned to words like any animation. Speech is always on top of it."""
import hashlib
import inspect
import math
import os
import wave

import numpy as np

from .anim import Anim
from .mob import CLOCK, TAU, ValueTracker, linear

__all__ = ["Sound", "Clicks"]
SR = 24000


class Sound(Anim):
    """What to hear, for run_time seconds (or "a -> b"):
    Sound(440)                       a tone, in Hz; Sound([262, 330, 392]) a chord
    Sound(f), f a ValueTracker, or Sound(lambda: 220 * 2 ** x())   a pitch that follows the picture (a list of them, too)
    Sound(lambda t: np.sin(TAU * 440 * t))   the wave itself, t in seconds since it began (an array), values about -1..1
    Sound(array, rate=44100), Sound("clip.wav")   a recording
    volume: a number, a tracker or a function of nothing, or a list with one for each pitch."""
    rate_func = staticmethod(linear)

    def __init__(self, what, volume=1.0, rate=SR, **kw):
        super().__init__(**kw)
        self.what, self.volume, self.rate = what, volume, rate
        if isinstance(what, str):
            with wave.open(os.path.expanduser(what)) as w:
                if w.getsampwidth() != 2:
                    raise ValueError(f"{what}: 16-bit WAV files only")
                x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels()).mean(1) / 32768
                self.what, self.rate = x, w.getframerate()
        elif isinstance(what, (int, float)) and not 15 <= what <= 12000:
            raise ValueError(f"Sound({what}): a pitch in Hz, between 15 and 12000")
        if isinstance(self.what, np.ndarray) and self.own is None:
            self.own = self.run_time = len(self.what) / self.rate

    def run(self, sc, t0, T):
        sc.sounds.append((t0, T, self))

    def samples(self, sc, t0, T):
        n = max(1, int(T * SR))
        t = np.arange(n) / SR
        coarse = np.linspace(0, T, max(2, int(T * 200) + 1))    # trackers are read 200 times a second

        def track(f):
            """A number, tracker or function of nothing, as one value for each sample."""
            if isinstance(f, (int, float)):
                return float(f)
            was = CLOCK.t, CLOCK.scene
            out = []
            try:
                for c in coarse:
                    CLOCK.t, CLOCK.scene = min(t0 + float(c), sc.duration - 1e-6), sc
                    out.append(float(f()))
            finally:
                CLOCK.t, CLOCK.scene = was
            return np.interp(t, coarse, out)
        w = self.what
        if isinstance(w, np.ndarray):
            x = np.interp(t * self.rate, np.arange(len(w)), w, right=0.0) * track(self.volume)
        elif _takes_time(w):
            x = np.broadcast_to(np.asarray(w(t), float), (n,)) * track(self.volume)
        else:
            tones = list(w) if isinstance(w, (list, tuple, np.ndarray)) else [w]
            loud = list(self.volume) if isinstance(self.volume, (list, tuple)) else [self.volume] * len(tones)
            x = np.zeros(n)
            for f, v in zip(tones, loud):
                hz = np.broadcast_to(track(f), (n,))
                p = np.cumsum(hz) / SR * TAU
                x += track(v) * (np.sin(p) + 0.12 * np.sin(2 * p) + 0.05 * np.sin(3 * p)) * (hz > 15) * (hz < SR / 2) \
                    * (150 / np.clip(hz, 150, None)) ** 0.35    # a little warmth, and high notes no louder to the ear than low ones
            x /= max(1.0, len(tones) ** 0.7)
        fade = min(0.03, T / 4)                                 # no click at the ends
        return x * np.clip(np.minimum(t, T - t) / fade, 0, 1)


class Clicks(Sound):
    """A click at each of these times, in seconds from the step's start: collisions, counts, arrivals. With clock=tracker the
    times are the tracker's values: it clicks as the tracker passes each one, however it moves. volume: a number or a list."""

    def __init__(self, times, clock=None, pitch=1600, volume=1.0, **kw):
        Anim.__init__(self, **kw)
        self.times, self.clock, self.pitch, self.volume = np.sort(np.asarray(times, float).ravel()), clock, pitch, volume
        if self.own is None and clock is None and len(self.times):
            self.own = self.run_time = float(self.times[-1]) + 0.1

    def samples(self, sc, t0, T):
        at, c = self.times, self.clock
        if c is not None:
            s, was, v = np.linspace(0, T, max(2, int(T * 240) + 1)), (CLOCK.t, CLOCK.scene), []
            try:
                for a in s:
                    CLOCK.t, CLOCK.scene = min(t0 + float(a), sc.duration - 1e-6), sc
                    v.append(float(c()))
            finally:
                CLOCK.t, CLOCK.scene = was
            v = np.array(v)
            hits = []
            for k, x in enumerate(self.times):
                i = np.flatnonzero((v[:-1] - x) * (v[1:] - x) <= 0)
                i = i[v[i] != v[i + 1]]
                hits += [(s[j] + (s[j + 1] - s[j]) * (x - v[j]) / (v[j + 1] - v[j]), k) for j in i]
        else:
            hits = [(a, k) for k, a in enumerate(at) if 0 <= a <= T]
        u = np.arange(int(0.05 * SR)) / SR
        one = np.exp(-u * 110) * np.sin(TAU * self.pitch * u) + 0.5 * np.exp(-u * 60) * np.sin(TAU * self.pitch * 0.31 * u)
        x = np.zeros(int(T * SR) + len(one) + 1)
        vol = np.broadcast_to(np.asarray(self.volume, float), (max(1, len(self.times)),))
        for a, k in hits:
            i = int(a * SR)
            x[i:i + len(one)] += one * vol[k]
        return np.tanh(x)                                       # thousands of clicks turn into a hum, not a bang


def _takes_time(f):
    if isinstance(f, ValueTracker) or not callable(f):
        return False
    try:
        return any(p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in inspect.signature(f).parameters.values())
    except (TypeError, ValueError):
        return True


def clips(sc):
    """[(start, seconds, wav path)] of a finished scene's sounds, ready to be added to the voice: softer while it speaks."""
    if getattr(sc, "_sound_clips", None) is None:
        out = []
        folder = os.path.join(os.path.expanduser(os.environ.get("LTK_CACHE", "~/.cache/ltk")), "sound")
        for t0, T, s in sc.sounds:
            T = min(T, sc.duration - t0)
            if T <= 0:
                continue
            x = np.nan_to_num(np.asarray(s.samples(sc, t0, T), float))
            t = t0 + np.arange(len(x)) / SR
            talk = np.zeros(len(x))
            for b in sc.beats:
                if b.t1 > t0 and b.t0 < t0 + T:
                    talk = np.maximum(talk, np.clip(np.minimum((t - b.t0) / 0.2 + 1, (b.t1 - t) / 0.4 + 1), 0, 1))
            x = np.clip(x * 0.3 * (1 - 0.72 * talk), -0.8, 0.8)
            data = (x * 32767).astype("<i2").tobytes()
            path = os.path.join(folder, hashlib.sha1(data).hexdigest()[:20] + ".wav")
            if not os.path.exists(path):
                os.makedirs(folder, exist_ok=True)
                tmp = f"{path}.{os.getpid()}"
                with wave.open(tmp, "wb") as w:
                    w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
                    w.writeframes(data)
                os.replace(tmp, path)
            out.append((t0, len(x) / SR, path))
        sc._sound_clips = out
    return sc._sound_clips
