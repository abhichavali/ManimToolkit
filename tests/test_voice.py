"""python tests/test_voice.py [name ...]   A stand-in engine checks timing and pauses; test_real needs the model and skips without it."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import warnings
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE = os.environ.get("LTK_VOICE_PY") or os.path.join(HERE, "..", "ltk", "voice.py")
spec = importlib.util.spec_from_file_location("ltk_voice_under_test", MODULE)
V = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = V
spec.loader.exec_module(V)
V.CACHE_DIR = tempfile.mkdtemp(prefix="ltk-voice-")  # the real models, an empty clip cache


def said(text):
    return " ".join(t.say for t in V._tokens(text) if t.say)


def stand_in(text, voice, seed):
    """A tone for each word, with the engine's habits: punctuation kept on words, hyphens split, capitals spelled out."""
    import numpy as np
    out, words, n = [np.zeros(480, np.float32)], [], 480
    for w in text.split():
        for part in (list(w.strip(".,?!")) if w.isupper() and len(w) > 1 else w.split("-")):
            k = int(V.SR * (0.09 + 0.045 * len(part)))
            x = 0.3 * np.sin(np.arange(k) * 2 * np.pi * 180 / V.SR) * np.minimum(1, np.minimum(np.arange(k), np.arange(k)[::-1]) / 200)
            words.append((part, n / V.SR, (n + k) / V.SR))
            out.append(x.astype(np.float32))
            gap = 6000 if part[-1] in ".?!" else 2400 if part[-1] in ",;:" else 0
            out.append(np.zeros(gap, np.float32))
            n += k + gap
    return np.concatenate(out), words


def with_stand_in(fn):
    def run():
        real, V._infer = V._infer, stand_in
        cache, V.CACHE_DIR = V.CACHE_DIR, tempfile.mkdtemp(prefix="ltk-voice-")  # its clips are not the real voice's
        try:
            fn()
        finally:
            V._infer, V.CACHE_DIR = real, cache
    run.__name__ = fn.__name__
    return run


def test_import_is_light():
    code = ("import sys, time, importlib.util as u; s = u.spec_from_file_location('v', sys.argv[1]); m = u.module_from_spec(s);"
            "sys.modules['v'] = m; t = time.process_time(); s.loader.exec_module(m); m.estimate('Flip the list.'); m.cached('x');"
            "print(time.process_time() - t, [x for x in ('neutts', 'huggingface_hub', 'numpy') if x in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code, MODULE], capture_output=True, text=True, check=True).stdout
    secs, mods = out.split(" ", 1)
    assert mods.strip() == "[]", mods
    assert float(secs) < 0.15, secs  # CPU time, with slack for a busy machine


def test_reading():
    for text, want in {
        "2x + 1 = 10,000": "two X plus one equals ten thousand", "O(N log N)": "O of N log N", "f(x)": "f of x",
        "x² and x^3 and 2^n": "x squared and x cubed and two to the n", "e^{iπ} = -1": "e to the i pi equals minus one",
        "N/2, N-1, and/or": "N over two N minus one and or", "1/2 or 3/4": "one half or three quarters",
        "in 1965, 2048 or 2000": "in nineteen sixty five twenty forty eight or two thousand", "50% of 3.14": "fifty percent of three point one four",
        "the k-th 2x2 matrix": "the kth two by two matrix", "10–20, 3-4-5": "ten to twenty three four five",
        "sin(x), the sin": "sine of x the sin", "Δx → 0": "delta x goes to zero", "n! ways": "n factorial ways", "$5": "five dollars",
    }.items():
        assert said(text) == want, (text, said(text))


def test_spans_and_markers():
    text = "So [Cooley](Kooley) — and “Tukey”… [pause 0.8] flip the even-odd\n\nlist, don't stop. [pause 1]"
    clip = V.estimate(text)
    assert [w.text for w in clip.words] == ["So", "Cooley", "and", "Tukey", "flip", "the", "even", "odd", "list", "don't", "stop"]
    assert all(text[w.i0:w.i1] == w.text for w in clip.words)
    assert clip.draft and clip.path is None
    assert abs(clip.dur - V.estimate(text.replace("[pause 1]", "")).dur - 1) < 0.01
    ws = clip.words
    assert ws[4].start - ws[3].end > 0.8 and all(a.end <= b.start + 1e-6 for a, b in zip(ws, ws[1:]))
    assert V.estimate("").dur == 0 and V.estimate("[pause 2]").dur == 2


def test_warns_about_unspeakable():
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        assert said("mixed 数 and 🙂 ok") == "mixed and ok"
    assert "数" in str(got[0].message) and "🙂" in str(got[0].message)


def test_what_the_model_reads():
    for text, want in {
        "So [Cooley](Kooley) — and “Tukey”…  flip (or not) it": "So Kooley, and Tukey... flip, or not, it.",
        "NumPy's FFT, iff x² < 4!": "num pie's FFT, if and only if x squared is less than four!",
        "Why?\n\n— Because": "Why? Because.",
    }.items():
        s, own = V._script(V._tokens(text))
        assert s == want and len(own) == len(s), (text, s)
    with warnings.catch_warnings(record=True) as got:  # phonemes from an older script: a warning, and the word itself
        warnings.simplefilter("always")
        clip = V.estimate("[Cooley](/kˈuli/) and [Tukey](/tˈuki/)")
    assert [w.text for w in clip.words] == ["Cooley", "and", "Tukey"]
    assert said("[Cooley](/kˈuli/) x") == "Cooley x"
    V.LEXICON["foo"] = "bar"
    k = V._key("a foo", V.VOICE, 1.0)
    V.LEXICON["foo"] = "baz"
    assert V._key("a foo", V.VOICE, 1.0) != k  # a changed pronunciation is a new clip
    del V.LEXICON["foo"]
    for text in ("Word " * 400, "One, two. " * 90, "Hi."):
        toks = V._tokens(text)
        cs = V._chunks(toks)
        assert sorted(i for c in cs for i in c if toks[i].say) == [i for i, x in enumerate(toks) if x.say]
        assert all(len(V._script([toks[i] for i in c])[0]) < 330 for c in cs)


def test_align():
    s, own = V._script(V._tokens("The FFT is twenty-one times better"))
    words = [("the", 0, .1), ("F", .1, .2), ("F", .2, .3), ("T", .3, .4), ("is", .4, .5), ("twenty", .5, .7), ("one", .7, .8), ("tymes", .8, 1.0), ("better.", 1.0, 1.3)]
    at = list(V._align(s, own, words).values())
    want = [(0, .1), (.1, .4), (.4, .5), (.5, .7), (.7, .8), (.8, 1.0), (1.0, 1.3)]
    assert len(at) == len(want) and all(abs(a - c) < 0.05 and abs(b - d) < 0.05 for (a, b), (c, d) in zip(at, want)), at


def check_clip(text):
    import numpy as np
    clip = V.cached(text)
    with wave.open(clip.path) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (24000, 1, 2)
        x = np.frombuffer(f.readframes(f.getnframes()), "<i2") / 32768
    assert abs(len(x) / 24000 - clip.dur) < 0.001 and 0.1 < abs(x).max() <= V.PEAK + 0.01
    ws = clip.words
    assert [w.text for w in ws] == [w.text for w in V.estimate(text).words] == "Now flip the list So 2x is even right".split()
    assert all(a.start < a.end <= b.start + 1e-6 for a, b in zip(ws, ws[1:])) and ws[-1].end <= clip.dur
    env = V._env(x)
    gap = env[int(ws[3].end * 200) + 4:int(ws[4].start * 200) - 4]
    assert len(gap) > 1.3 * 200 and np.percentile(gap, 80) < -45, (len(gap), gap.max())    # 0.62 + 0.8 s, silent but for a breath
    for w in (ws[0], ws[4], ws[8]):                                           # words after a pause: on the sound
        q = int(w.start * 200)
        assert env[q + 1:q + 18].max() > -35 and env[max(0, q - 12):q - 2].max() < -35, (w, env[q - 12:q + 18].round())
    assert ws[0].start < 0.2 and clip.dur - ws[-1].end < 0.25
    return clip


TEXT = "Now flip the list. [pause 0.8] So 2x is even, right?"


@with_stand_in
def test_synth():
    seen = []
    clip, again = V.synth_many([TEXT, TEXT], progress=lambda i, n, c: seen.append((i, n)))
    assert seen == [(1, 2), (2, 2)] and clip.path == again.path and not clip.draft
    assert V.cached(TEXT) == clip and V.synth(TEXT) == clip and V._tts is None  # a hit needs no model
    assert V.cached(TEXT, speed=1.25) is None
    check_clip(TEXT)
    fast = V.synth(TEXT, speed=1.25)
    spoken = lambda c: sum(w.end - w.start for w in c.words)
    assert abs(spoken(clip) / spoken(fast) - 1.25) < 0.06, spoken(clip) / spoken(fast)


@with_stand_in
def test_retries():
    good, tried = V._infer, []

    def flaky(text, voice, seed):                # the first take drags one word for four seconds
        tried.append(seed)
        wav, words = good(text, voice, seed)
        return (wav, [(w, a, b + 4 * (i == 2)) for i, (w, a, b) in enumerate(words)]) if len(tried) == 1 else (wav, words)
    V._infer = flaky
    clip = V.synth("Every other pair of numbers swaps places here.")
    assert tried == list(V.SEEDS[:2]) and all(w.end - w.start < 1 for w in clip.words), tried


def test_real():
    if not V.ready():
        return print("skipped: the model isn't on this computer")
    V.synth(TEXT)
    V.unload()
    clip = check_clip(TEXT)
    os.remove(clip.path)
    again = V.synth(TEXT)
    V.unload()
    off = max(abs(a.start - b.start) for a, b in zip(again.words, clip.words))  # the same line comes out the same, but for
    assert len(again.words) == len(clip.words) and off < 0.03, off              # rounding when the other processor speaks it
    assert abs(V.estimate(TEXT).dur / clip.dur - 1) < 0.15, (V.estimate(TEXT).dur, clip.dur)
    print(json.dumps([[w.text, w.start, w.end] for w in clip.words]), clip.dur)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (not sys.argv[1:] or name in sys.argv[1:]):
            fn()
            print("ok", name)
