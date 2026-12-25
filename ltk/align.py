"""Where each letter of a known text is spoken in a recording of it.

    letters, doubt = align(wav, "Now flip the list.")   # 24 kHz mono -> [(index in the text, start, end), ...] in seconds

Phonon gives audio and no word times, so this finds them: a small network (168,000 numbers, `assets/align.npz`) scores every
10 ms of sound against every letter in its context, and the best path through the text, in order, gives each letter its place.
It was trained for LTK on Phonon's own speech in 30 voices, and tested on recordings it had never heard (docs/INTERNALS.md).
"""
from __future__ import annotations

import os

SR, HOP = 24000, 240
SYMBOLS = " ,.?!^'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"  # numbered from 1; capitals: letters said by name
_net = None


def _load():
    global _net
    if _net is None:
        import numpy as np
        with np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "align.npz")) as z:
            _net = {k: z[k].astype(np.float32) for k in z.files}
    return _net


def _symbols(text):
    """The symbols of the text, and for each its index there (-1: a gap between words, or the silence at the start)."""
    out, own, at = ["^"], [-1], 0
    words = text.split()
    for n, w in enumerate(words):
        at = text.index(w, at)
        letters = [(c, at + k) for k, c in enumerate(w.replace("é", "e")) if c == "'" or c.isascii() and c.isalpha()]
        at += len(w)
        if [c for c, _ in letters] == ["e", "y", "e"]:  # the letter i as voice.py spells it: one sound, as in "time"
            letters = [("I", letters[0][1])]
        s = "".join(c for c, _ in letters)
        named = s.isupper() and len(s) > 1 or len(s) == 1 and s not in "aAI'"
        out += [c.upper() if named else c.lower() for c, _ in letters]
        own += [i for _, i in letters]
        out.append(next((c for c in reversed(w) if c in ",.?!"), " " if n < len(words) - 1 else "."))
        own.append(-1)
    return out, own


def _features(wav):
    """Log mel spectrum, one row for each 10 ms, less the recording's own mean spectrum."""
    import numpy as np
    n = len(wav) // HOP
    hz = 700 * (10 ** (np.linspace(*2595 * np.log10(1 + np.array([80, 10000]) / 700), 42) / 2595) - 1)[:, None]
    f = np.arange(257) * SR / 512
    bank = np.maximum(0, np.minimum((f - hz[:-2]) / (hz[1:-1] - hz[:-2]), (hz[2:] - f) / (hz[2:] - hz[1:-1]))).astype(np.float32)
    x = np.lib.stride_tricks.sliding_window_view(np.pad(wav, (120, 480)), 480)[::HOP][:n] * np.hanning(480).astype(np.float32)
    y = np.log((np.abs(np.fft.rfft(x, 512)) ** 2) @ bank.T + 1e-9)
    y = np.maximum(y, np.percentile(y.max(1), 95) - 14)
    return ((y - y.mean(0)) / 3).astype(np.float32)


def _scores(x, ids):
    """How well each row of sound fits each symbol."""
    import numpy as np
    from scipy.special import erf
    net = _load()

    def layer(x, name, bend=True):
        w = net[name + ".weight"]
        k = w.shape[2]
        y = np.pad(x, ((k // 2, k // 2), (0, 0)))
        y = sum(y[j:j + len(x)] @ w[:, :, j].T for j in range(k)) + net[name + ".bias"]
        return 0.5 * y * (1 + erf(y * np.float32(0.5 ** 0.5))) if bend else y

    sound = layer(layer(layer(x, "a1"), "a2"), "a3", False)
    text = layer(layer(net["e.weight"][ids], "t1"), "t2")
    return sound @ layer(text, "t3", False).T / 8 + layer(text, "b", False)[:, 0]


def _quiet(x):
    """Which rows lie in a silence of 80 ms or more: no letter sounds there."""
    import numpy as np
    level = x.mean(1) * 3
    quiet = level < np.percentile(level, 2) + 1.5
    for a, b in np.flatnonzero(np.diff(np.concatenate([[0], quiet, [0]]))).reshape(-1, 2):
        if b - a < 8:
            quiet[a:b] = False
    return quiet


def _path(s, gap):
    """The symbol of each row on the best way through all of them in order; one with `gap` may be left out."""
    import numpy as np
    rows, n = s.shape
    step, low = np.zeros((rows, n), np.int8), -1e9
    over = np.zeros(n, bool)
    over[2:] = gap[1:-1]
    best = np.full(n, low)
    best[0] = s[0, 0]
    for t in range(1, rows):
        one = np.concatenate([[low], best[:-1]])
        two = np.where(over, np.concatenate([[low, low], best[:-2]])[:n], low)
        top = np.maximum(np.maximum(best, one), two)
        step[t] = np.where(best == top, 0, np.where(one == top, 1, 2))
        best = top + s[t]
    out, j = np.zeros(rows, int), n - 1
    for t in range(rows - 1, -1, -1):
        out[t] = j
        j -= int(step[t, j])
    return out


def align(wav, text):
    """[(index in `text`, start, end)] for each letter that is spoken, in order, and a doubt: how much better the sound of
    some 0.2 s would fit elsewhere in the text. Over 5, words are probably repeated, missing or wrong.
    `text` is what the voice was given to read."""
    import numpy as np
    symbols, own = _symbols(text)
    x = _features(np.asarray(wav, np.float32))
    if len(x) < len(symbols):
        raise RuntimeError(f"align: {len(wav) / SR:.2f} s of sound is too short for {text!r}")
    fit = _scores(x, np.array([SYMBOLS.index(c) + 1 for c in symbols]))
    quiet = _quiet(x)
    fit -= 3 * quiet[:, None] * np.array([c.isalpha() for c in symbols])
    at = _path(fit, np.array([c == " " for c in symbols]))
    lost = np.where(quiet, 0, fit.max(1) - fit[np.arange(len(at)), at])
    doubt = float(np.convolve(lost, np.ones(20) / 20, "valid").max()) if len(lost) >= 20 else 0.0
    first, last = np.searchsorted(at, range(len(own))), np.searchsorted(at, range(len(own)), "right")
    return [(i, float(first[k]) * HOP / SR, float(last[k]) * HOP / SR) for k, i in enumerate(own) if i >= 0], doubt
