"""The preview server, end to end: a real video file, real frames, real edits. Run: python tests/test_preview.py"""
import contextlib
import http.client
import io
import json
import os
import sys
import tempfile
import threading
import time
import wave

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from PIL import Image  # noqa: E402

from ltk import preview, voice  # noqa: E402

VIDEO = '''from ltk import *
import helper

@scene
def first(s):
    sq = Square(side_length=2, color=WHITE, fill_opacity=1)
    s.add(sq)
    s.say("Now [Cooley](/kˈuli/) flips it. [pause 0.5] Good.", {"flips": sq.animate.shift(3 * RIGHT)})
    s.wait(1)

@scene
def second(s):
    s.add(Circle(radius=helper.R, color=RED, fill_opacity=1))
    s.wait(4)
'''


def get(port, path, headers=None, method="GET"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request(method, path, headers=headers or {})
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, r.headers, body


class Page:
    """The browser's end of /events."""

    def __init__(self, port):
        self.c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        self.c.request("GET", "/events")
        self.r = self.c.getresponse()
        assert self.r.headers["Content-Type"] == "text/event-stream"

    def until(self, ok):
        while True:
            line = self.r.readline()
            assert line, "event stream ended"
            if line.startswith(b"data: ") and ok(s := json.loads(line[6:])):
                return s


def write(path, text):
    with open(path + "~", "w") as f:
        f.write(text)
    os.replace(path + "~", path)


@contextlib.contextmanager
def watching(video=VIDEO, helper="R = 2\n"):
    with tempfile.TemporaryDirectory() as d:
        d = os.path.realpath(d)
        old, voice.CACHE_DIR, os.environ["LTK_CACHE"] = voice.CACHE_DIR, os.path.join(d, "cache", "voice"), os.path.join(d, "cache")
        write(os.path.join(d, "helper.py"), helper)
        write(os.path.join(d, "v.py"), video)
        s = preview.Server(os.path.join(d, "v.py"))
        try:
            yield d, s, Page(s.port)
        finally:
            procs = [w.proc for w in (s.show.worker, s.show.loading) if w]
            s.close()
            assert all(p.poll() is not None for p in procs), "a drawing process outlived the server"
            voice.CACHE_DIR = old
            del os.environ["LTK_CACHE"]


def picture(port, t, w=320, **headers):
    code, h, body = get(port, f"/frame?t={t}&w={w}", headers)
    assert code == 200, (code, body[:300])
    return np.asarray(Image.open(io.BytesIO(body))).astype(int)


def test_frames_and_video():
    with watching() as (d, s, page):
        st = page.until(lambda s: not s["loading"])
        assert st["errors"] == [] and st["v"] and st["path"].endswith("v.py")
        v = json.loads(get(s.port, "/video.json")[2])
        assert [x["name"] for x in v["scenes"]] == ["first", "second"] and v["v"] == st["v"]
        text = v["scenes"][0]["beats"][0]["text"]
        assert "".join(p if isinstance(p, str) else p[0] for p in text).split() == "Now Cooley flips it. Good.".split()
        assert [p[0] for p in text if not isinstance(p, str)] == ["Now", "Cooley", "flips", "it", "Good"]
        assert v["silent"] == 1 and "clip" not in v["scenes"][0]["beats"][0]
        a = picture(s.port, 0)
        assert a.shape == (180, 320, 3) and a[90, 160].min() > 200 and a[90, 250].max() < 40
        b = picture(s.port, v["scenes"][1]["start"] + 1)
        assert b[90, 160, 0] > 200 and b[90, 160, 2] < 150  # red
        assert picture(s.port, 1e9).shape == picture(s.port, -5).shape  # clamped, not an error
        code, h, _ = get(s.port, f"/frame?t=0&w=960&v={v['v']}")
        assert code == 200 and "immutable" in h["Cache-Control"] and float(h["X-Ms"]) > 0
        assert get(s.port, "/frame?t=0&v=old")[0] == 204
        for bad in ("t=nan", "t=x", "t=0&w=x", "t=inf"):
            assert get(s.port, "/frame?" + bad)[0] == 400, bad


def test_stale_requests_are_dropped():
    with watching() as (d, s, page):
        page.until(lambda s: not s["loading"])
        real, gate, drawn = s.show.worker.draw, threading.Event(), []
        s.show.worker.draw = lambda t, w: (gate.wait(20), drawn.append(t), real(t, w))[-1]
        got = {}

        def ask(i, epoch):
            got[i] = get(s.port, f"/frame?t={i / 10}&w=160", {"X-Client": "a", "X-Epoch": str(epoch)})[0]
        ts = []
        for i in range(8):  # eight scrub positions while the first is still being drawn
            ts.append(threading.Thread(target=ask, args=(i, i + 1)))
            ts[-1].start()
            time.sleep(0.05)
        gate.set()
        [t.join() for t in ts]
        assert got[0] == 200 and got[7] == 200 and all(got[i] == 204 for i in range(1, 7)), got
        assert drawn == [0.0, 0.7]
        assert get(s.port, "/frame?t=1&w=160", {"X-Client": "a", "X-Epoch": "3"})[0] == 204  # late arrival
        assert get(s.port, "/frame?t=1&w=160", {"X-Client": "b", "X-Epoch": "3"})[0] == 200  # another page
        same = [threading.Thread(target=ask, args=(i, 20)) for i in range(4)]  # playback: one epoch, all wanted
        [t.start() for t in same]
        [t.join() for t in same]
        assert all(got[i] == 200 for i in range(4))


def test_audio_and_new_narration():
    with watching() as (d, s, page):
        st = page.until(lambda s: not s["loading"])
        code, h, body = get(s.port, "/audio.wav")
        with wave.open(io.BytesIO(body)) as w:
            assert w.getframerate() == 24000 and abs(w.getnframes() / 24000 - s.show.video["duration"] - 0.5) < 0.01
        assert code == 200 and h["Accept-Ranges"] == "bytes" and not any(body[44:])  # draft lines are silent
        # the narration appears on disk: the preview picks it up by itself
        text = "Now [Cooley](/kˈuli/) flips it. [pause 0.5] Good."
        tone = 0.3 * np.sin(np.arange(24000 * 2) / 10)
        est = voice.estimate(text)
        voice._write(text, voice._key(text, voice.VOICE, 1.0), tone, est.words, voice.VOICE, 1.0)
        page.until(lambda x: x["v"] and x["v"] != st["v"])
        assert s.show.video["silent"] == 0
        _, _, body = get(s.port, "/audio.wav")
        n = len(body)
        pcm = np.frombuffer(body[44:], "<i2")
        assert abs(pcm[:48000] / 32767 - tone).max() < 1e-3 and not pcm[48000:].any()
        for rng, a, b in (("bytes=0-9", 0, 10), ("bytes=40-60", 40, 61), ("bytes=1001-90000", 1001, 90001), ("bytes=95000-", 95000, n),
                          ("bytes=-7", n - 7, n), (f"bytes=50-{n * 2}", 50, n)):
            code, h, part = get(s.port, "/audio.wav", {"Range": rng})
            assert code == 206 and part == body[a:b] and h["Content-Range"] == f"bytes {a}-{b - 1}/{n}", rng
        assert get(s.port, "/audio.wav", {"Range": f"bytes={n}-"})[0] == 416
        code, h, part = get(s.port, "/audio.wav", method="HEAD")
        assert code == 200 and int(h["Content-Length"]) == n and part == b""


def test_hot_reload():
    with watching() as (d, s, page):
        v = page.until(lambda s: not s["loading"])["v"]
        x = json.loads(get(s.port, "/video.json")[2])["scenes"][1]["start"] + 1
        assert picture(s.port, x)[90, 160 + 30, 0] > 200
        # a syntax error: reported with its line, and the old version still draws
        write(os.path.join(d, "v.py"), VIDEO.replace("s.wait(4)", "s.wait(4"))
        e = page.until(lambda s: s["errors"] and not s["loading"])
        assert e["v"] == v and e["errors"][0]["type"] == "SyntaxError"
        assert e["errors"][0]["file"] == "v.py" and e["errors"][0]["line"] == 14, e["errors"]
        assert picture(s.port, x)[90, 160, 0] > 200
        # an error in one scene
        write(os.path.join(d, "v.py"), VIDEO.replace("s.wait(4)", "s.wait(1)\n    s.play(FadeOut(nope))"))
        e = page.until(lambda s: s["errors"] and s["errors"][0]["type"] != "SyntaxError" and not s["loading"])
        err = e["errors"][0]
        assert (err["type"], err["scene"], err["line"]) == ("NameError", "second", 15) and "nope" in err["message"], err
        assert [15, "    s.play(FadeOut(nope))"] in err["code"] and e["v"] == v
        # an endless loop does not hang anything, and the next edit replaces it
        write(os.path.join(d, "v.py"), VIDEO.replace("s.wait(4)", "while True: pass"))
        page.until(lambda s: s["loading"])
        time.sleep(1)  # until the new process has read the file
        assert s.show.loading and picture(s.port, x)[90, 160, 0] > 200
        write(os.path.join(d, "v.py"), VIDEO)
        ok = page.until(lambda s: not s["loading"] and not s["errors"])
        assert ok["v"] != v
        # an edit to a module it imports
        assert picture(s.port, x)[90, 160 + 30, 0] > 200
        write(os.path.join(d, "helper.py"), "R = 1\n")
        ok2 = page.until(lambda s: not s["loading"] and s["v"] != ok["v"])
        assert ok2["errors"] == [] and picture(s.port, x)[90, 160 + 30, 0] < 40
        # a file it does not use
        write(os.path.join(d, "other.py"), "1/0\n")
        time.sleep(1.2)
        assert s.show.state()["v"] == ok2["v"] and not s.show.loading


def test_errors_while_drawing_and_crashes():
    bad = VIDEO.replace("s.wait(4)", "x = ValueTracker(0)\n    s.add(live(lambda: Dot(radius=1 / 0 if 0.4 < x() < 0.6 else 1)))\n"
                        "    s.play(x.to(1), run_time=2)")
    with watching(bad) as (d, s, page):
        page.until(lambda s: not s["loading"])
        x = json.loads(get(s.port, "/video.json")[2])["scenes"][1]["start"] + 1
        code, _, body = get(s.port, f"/frame?t={x}&w=320")
        e = json.loads(body)
        assert code == 500 and e["type"] == "ZeroDivisionError" and e["line"] == 15 and e["scene"] == "second" and e["at"] == 1, e
        assert picture(s.port, 0)[90, 160].min() > 200  # still alive
        # the drawing process dies: a new one takes over
        v = s.show.v
        s.show.worker.proc.kill()
        assert get(s.port, "/frame?t=0&w=320")[0] == 204
        page.until(lambda s: s["v"] != v and not s["loading"])
        assert picture(s.port, 0)[90, 160].min() > 200


def test_first_load_fails():
    with watching("import nothing_like_this  # a ltk scene\n") as (d, s, page):
        e = page.until(lambda s: not s["loading"])
        assert e["v"] is None and e["errors"][0]["type"] == "ModuleNotFoundError" and e["errors"][0]["line"] == 1
        assert get(s.port, "/video.json")[0] == 503 and get(s.port, "/frame?t=0")[0] == 503 and get(s.port, "/audio.wav")[0] == 503
        assert get(s.port, "/")[0] == 200
        write(os.path.join(d, "v.py"), "import sys  # a ltk scene\nsys.exit(3)\n")
        e = page.until(lambda s: not s["loading"] and s["errors"][0]["type"] != "ModuleNotFoundError")
        assert e["errors"][0]["type"] == "SystemExit" and e["errors"][0]["line"] == 2
        write(os.path.join(d, "v.py"), "open('ran', 'w')\n")  # not a video: refused without being run
        e = page.until(lambda s: not s["loading"] and s["errors"][0]["type"] != "SystemExit")
        assert "isn't an LTK video" in json.dumps(e["errors"][0]) and not os.path.exists("ran") and not os.path.exists(os.path.join(d, "ran"))
        write(os.path.join(d, "v.py"), VIDEO)
        page.until(lambda s: s["v"] and not s["errors"])


def test_only_its_own_routes():
    with watching() as (d, s, page):
        assert s.server_address[0] == "127.0.0.1"
        page.until(lambda s: not s["loading"])
        code, h, body = get(s.port, "/")
        assert code == 200 and b"<canvas" in body and b"http://" not in body.replace(b"http://127.0.0.1", b"") and b"https://" not in body
        for p in ("/v.py", "/../v.py", "/..%2f..%2fetc/passwd", "//etc/passwd", "/assets/preview.html", "/frame/../v.py", "/%2e%2e/v.py"):
            assert get(s.port, p)[0] == 404, p
        assert get(s.port, "/", {"Host": "evil.example"})[0] == 403
        assert get(s.port, "/", {"Host": f"localhost:{s.port}"})[0] == 200
        assert get(s.port, "/reload", method="POST")[0] == 404  # what another site could send
        v = s.show.v
        assert get(s.port, "/reload", {"X-Client": "a"}, "POST")[0] == 204
        page.until(lambda s: s["v"] != v and not s["loading"])
        assert preview._watched_at(s.port) == os.path.join(d, "v.py")


if __name__ == "__main__":
    want = sys.argv[1:]
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (not want or any(w in name for w in want)):
            t = time.time()
            fn()
            print(f"ok {name} ({time.time() - t:.1f} s)", flush=True)
