"""python tests/test_site.py: web copies, the site build, YouTube, guides and the chat server, offline and in seconds
(tiny videos made here; YouTube and the Anthropic API are faked). The chat answer itself needs the anthropic package."""
import contextlib
import http.server
import importlib.util
import io
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from fractions import Fraction
from pathlib import Path

for k in [k for k in os.environ if k.startswith("ANTHROPIC_")]:
    del os.environ[k]
tmp = Path(tempfile.mkdtemp())
os.environ["HOME"] = str(tmp / "home")  # no ~/.anthropic_api_key here: chat starts off
(tmp / "home").mkdir()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import av  # noqa: E402
import numpy as np  # noqa: E402
from ltk import site  # noqa: E402

(tmp / "proj/out").mkdir(parents=True)
os.chdir(tmp / "proj")


def movie(name, secs=3, noise=False, **meta):
    """A small out/<name>.mp4 with sound, and the .json, .vtt and .jpg `ltk render` writes with it."""
    rng = np.random.default_rng(0)
    with av.open(f"out/{name}.mp4", "w") as o:
        v = o.add_stream("libx264", rate=60, options={"crf": "18", "preset": "ultrafast"})
        cc = v.codec_context
        cc.width, cc.height, cc.pix_fmt = 320, 180, "yuv420p"
        a = o.add_stream("aac", rate=48000, layout="mono")
        for i in range(secs * 60):
            img = np.zeros((180, 320, 3), np.uint8)
            img[60:120, i % 260:i % 260 + 60] = (88, 196, 221)
            if noise:
                img[:] = rng.integers(0, 255, img.shape, np.uint8)
            f = av.VideoFrame.from_ndarray(img)
            f.pts, f.time_base = i, Fraction(1, 60)
            o.mux(v.encode(f))
        tone = (np.sin(np.arange(secs * 48000) * .05) * .2).astype(np.float32)[None]
        f = av.AudioFrame.from_ndarray(tone, "fltp", "mono")
        f.sample_rate, f.pts, f.time_base = 48000, 0, Fraction(1, 48000)
        o.mux(a.encode(f))
        o.mux(v.encode(None))
        o.mux(a.encode(None))
    Path(f"out/{name}.jpg").write_bytes(b"\xff\xd8 poster")
    Path(f"out/{name}.vtt").write_text("WEBVTT\n\n00:00:01.000 --> 00:00:02.500\nOne two.\n")
    json.dump({"title": name, "duration": secs, "file": f"{name}.mp4", "chapters": [{"title": "Hook", "t": 0}],
               "checkpoints": [], "transcript": [{"t0": 1.0, "t1": 2.5, "text": "One two."}], "poster": f"{name}.jpg", **meta},
              open(f"out/{name}.json", "w"))


def said(fn, *a, **k):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        fn(*a, **k)
    return out.getvalue()


def refused(fn, *a):
    try:
        said(fn, *a)
    except SystemExit as e:
        return str(e)
    raise AssertionError(f"{fn.__name__}{a} was accepted")


def page_data(folder="web"):
    page = Path(folder, "index.html").read_text()
    return page, json.loads(re.search(r'id="data">(.*?)</script>', page, re.S)[1].replace("<\\/", "</"))


# web copies: a small video is copied with its index first; a big one is re-encoded under the limit, sound and length kept
movie("ep01", title="Newton's method: fast", checkpoints=[{"id": "1.1", "prompt": "Find the root", "t": 2.0}])
movie("ep02", noise=True)
assert "(copied)" in said(site.web_copy, "ep01")
b = Path("web/ep01.mp4").read_bytes()
assert 0 < b.index(b"moov") < b.index(b"mdat")
full = Path("out/ep02.mp4").stat().st_size
limit = full * 60 / 3 / 1e6 / 4  # MB a minute: a quarter of what it is now
out = said(site.web_copy, "ep02", limit)
assert Path("web/ep02.mp4").stat().st_size < full / 4 and "OVER" not in out, out
with av.open("web/ep02.mp4") as c:
    v = c.streams.video[0]
    assert abs(c.duration / 1e6 - 3) < .15 and v.codec_context.name == "h264" and c.streams.audio, c.duration
    assert abs(sum(1 for _ in c.decode(video=0)) - 3 * v.average_rate) <= 1
assert "render the video first" in refused(site.web_copy, "nope")
print("web copies ok")

# the page: data, titles, copies in another folder, publish plan, player script parses, no re-encoding the second time
out = said(site.build_site, title="Series Name: a <subtitle>", out="../pub")
page, data = page_data("../pub")
v0 = data["videos"][0]
assert "<title>Series Name</title>" in page and data["heading"] == "Series Name: a <subtitle>" and "<subtitle>" not in data["html"]
assert v0["cues"] == [[1.0, 2.5, "One two."]] and v0["chapters"] == [{"t": 0, "label": "Hook"}] and v0["kind"] == "episode", v0
assert {p.name for p in Path("../pub").iterdir()} == {"index.html", *(f"ep0{n}.{x}" for n in (1, 2) for x in ("mp4", "jpg", "strip.jpg"))}
assert v0["strip"] == "ep01.strip.jpg" and "{{" not in page and not re.search(r"/\*(FONTS|THEMES|LOOK)\*/", page) and page.count("@font-face") == 3
css, js = ((site.ASSETS / f).read_text() for f in ("themes.css", "themes.js"))  # every theme in the menu is in the styles, and is dark
looks = dict(re.findall(r'\[data-look="(\w+)"\] \{ --paper: (#\w+)', css))
assert [n.lower() for n in re.findall(r"'([A-Z]\w+)'", js.split("];")[0])] == list(looks) and len(looks) > 3, looks
assert all(int(c[1], 16) < 5 and int(c[len(c) // 2], 16) < 5 for c in looks.values()), looks  # little red, little green
assert 'batch 1: {"ep01.mp4"' in out and "chat: off" in out and "sample" not in out and "chat" not in data, out
assert "web/ep0" not in out, out  # both web copies were up to date
if importlib.util.find_spec("py_mini_racer"):
    from py_mini_racer import MiniRacer
    for code in re.findall(r"<script>(.*?)</script>", page, re.S):
        MiniRacer().eval(f"new Function({json.dumps(code)})")
os.environ["ANTHROPIC_API_KEY"] = "sk-test-env"
out = said(site.build_site, ["ep01"])
page, data = page_data()
assert data["chat"] == {"model": "claude-sonnet-5-6"} and data["heading"] == "Newton's method: fast" and "sk-test" not in page + out
assert 'capabilities={"sample": {}}' in out and "key found in $ANTHROPIC_API_KEY" in out, out
del os.environ["ANTHROPIC_API_KEY"]
print("site ok")

# youtube: refused videos are never saved; an embedded one ships no file, until it is rendered again
ID = "M7lc1UVf-VE"
for url in (ID, f"https://youtu.be/{ID}?si=x", f"https://www.youtube.com/watch?v={ID}&t=3", f"https://youtube.com/shorts/{ID}"):
    assert site.YT_ID.search(url)[1] == ID, url
assert not site.YT_ID.search("https://example.com/short")


def refuse(url, timeout=None):
    raise urllib.error.HTTPError(url, 401, "Unauthorized", None, None)


real, urllib.request.urlopen = urllib.request.urlopen, refuse
assert "Allow embedding" in refused(site.youtube, {"ep01": ID}) and not Path("web/youtube.json").exists()
urllib.request.urlopen = lambda url, timeout=None: None
assert "no such video" in refused(site.youtube, {"ep09": ID})
assert f"https://youtu.be/{ID}" in said(site.youtube, {"ep01": f"https://youtu.be/{ID}"})
urllib.request.urlopen = real
out = said(site.build_site)
vids = page_data()[1]["videos"]
assert vids[0]["youtube"] == ID and "file" not in vids[0] and vids[1]["file"] == "ep02.mp4", vids
assert "artifacts refuse" in out and "batch 1" not in out, out  # no publish plan for a page an artifact can't play
with open("out/ep01.mp4", "ab") as f:
    f.write(b"\0" * 8)
out = said(site.build_site)
assert "rendered again" in out and page_data()[1]["videos"][0]["file"] == "ep01.mp4", out
assert "its own file" in said(site.youtube, {"ep01": ""}) and "batch 1" in said(site.build_site)
print("youtube ok")

# guide: times from the videos, math without LaTeX, warnings, and each problem inside its video's checkpoint
assert "wrote guide.md" in said(site.guide) and "GUIDE" in said(site.guide)
Path("guide.md").write_text("""# Newton
Work it **first**.

## Checkpoint 1.1: The root
Solve $x^2 = 2$ for \\$5:

- by hand
- by `code`

Box: 5cm

Hint: Square it.

Solution: $$x = \\sqrt{2}$$

## Checkpoint 9.9: Extra
Nothing.

## After
1. More.
""")
out = said(site.guide)
assert "GUIDE checkpoint 9.9 is in guide.md but not" in out and "9.9 has no Solution" in out and "1.1" not in out, out
html = Path("web/guide.html").read_text()
assert "video 0:02" in html and "height:5cm" in html and "<b>first</b>" in html and "for $5:" in html and html.count("<svg") > 2
assert html.index("Your answer") < html.index("<h2>After") < html.index("<h2>Hints") < html.index("<h2>Solutions")
out = said(site.build_site)
g = page_data()[1]["videos"][0]["guide"]
assert g["file"] == "guide.html" and list(g["checkpoints"]) == ["1.1"] and "<svg" in g["checkpoints"]["1.1"]["html"], g
assert "Square it" not in g["checkpoints"]["1.1"]["html"] and '{"downloads": true}' in out, out
print("guide ok")

# several projects as tabs, one with a quiz
quiz = {"title": "Quick quiz", "questions": [{"id": "q1", "ch": 1, "topic": "t", "q": "?", "choices": ["a", "b"], "answer": 0,
                                              "why": "w", "ep": "calc-ep01"}]}
Path("quiz.json").write_text(json.dumps(quiz))
(tmp / "hub.json").write_text(json.dumps({"title": "Finals", "subjects": [
    {"slug": "calc", "name": "Calculus", "dir": str(tmp / "proj"), "files": [{"title": "Sheet", "src": "guide.md"}]},
    {"slug": "chem", "name": "Chemistry", "dir": str(tmp / "none")}]}))
out = said(site.build_site, subjects=str(tmp / "hub.json"))
data = page_data(tmp / "site")[1]
assert [v["stem"] for v in data["videos"]] == ["calc-ep01", "calc-ep02"] and data["subjects"][0]["quiz"] == quiz, data["subjects"]
assert (tmp / "site/calc/ep01.mp4").exists() and (tmp / "site/calc/guide.md").exists() and "Chemistry: no videos" in out, out
said(site.build_site)
assert page_data()[1]["quiz"] == quiz
mathy = {"questions": [{**quiz["questions"][0], "q": r"Is $x^2$ worth $5 or $10?", "choices": ["$x^2$", r"\$3"], "why": r"$\frac{1}{2}$"}]}
Path("quiz.json").write_text(json.dumps(mathy))
said(site.build_site)
got = page_data()[1]["quiz"]
q0 = got["questions"][0]
assert q0["q"] == "Is [[math0]] worth $5 or $10?" and q0["choices"] == ["[[math0]]", "$3"] and q0["why"] == "[[math1]]", q0
assert len(got["math"]) == 2 and all("<svg" in x for x in got["math"].values())
print("subjects ok")


# serve: ranges, no dotfiles (however they are spelled), and chat only with a key, from this page, in the right shape
class Mock(http.server.BaseHTTPRequestHandler):
    """The Messages API: streams a fixed answer and records each request."""
    answer, seen = ["The error squares ", "each step [2:09] ≈."], []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.append(({k.lower(): v for k, v in self.headers.items()}, body))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        text = {"type": "text_delta"}
        for kind, d in [
            ("message_start", {"message": {"id": "msg_1", "type": "message", "role": "assistant", "model": body["model"], "content": [],
                                           "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 0}}}),
            ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
            *(("content_block_delta", {"index": 0, "delta": {**text, "text": t}}) for t in self.answer),
            ("content_block_stop", {"index": 0}),
            ("message_delta", {"delta": {"stop_reason": "max_tokens", "stop_sequence": None}, "usage": {"output_tokens": 9}}),
            ("message_stop", {}),
        ]:
            self.wfile.write(f"event: {kind}\ndata: {json.dumps({'type': kind, **d})}\n\n".encode())


def start(srv):
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def get(url, body=None, **headers):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, body and json.dumps(body).encode(), headers)) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


sdk = bool(importlib.util.find_spec("anthropic"))
ask = {"system": "TRANSCRIPT\n[0:01] One two.", "messages": [{"role": "user", "content": "Why?"}]}
Path("web/.anthropic_api_key").write_text("sk-test-file\n")
os.environ["ANTHROPIC_WORKSPACE_ID"] = "wrkspc_test"
api, os.environ["ANTHROPIC_BASE_URL"] = start(http.server.ThreadingHTTPServer(("127.0.0.1", 0), Mock))
log = io.StringIO()
with contextlib.redirect_stdout(log):
    srv, base = start(site.server("web", 0, quiet=True))
assert "sk-test" not in log.getvalue() and ("chat on" in log.getvalue()) == sdk, log.getvalue()
mp4 = Path("web/ep01.mp4").read_bytes()
assert get(base + "/ep01.mp4", Range="bytes=10-19") == (206, mp4[10:20]) and get(base + "/ep01.mp4", Range="bytes=-5")[1] == mp4[-5:]
assert get(base + "/ep01.mp4")[1] == mp4 and get(base + "/")[0] == 200
for p in ("/.anthropic_api_key", "/%2eanthropic_api_key", "/x/../.anthropic_api_key", "/x/%2e%2e/%2Eanthropic_api_key"):
    assert get(base + p)[0] == 404 and get(base + p, Range="bytes=0-99")[0] == 404, p
if sdk:
    assert json.loads(get(base + "/api/chat")[1]) == {"enabled": True, "model": "claude-sonnet-5-6"}
    status, text = get(base + "/api/chat", ask, Origin=base)
    assert (status, text.decode()) == (200, "".join(Mock.answer) + "\n\n(The answer was cut off at its length limit.)"), text
    headers, body = Mock.seen[-1]
    key = headers.get("x-api-key") or headers.get("authorization", "").removeprefix("Bearer ")
    assert key == "sk-test-file" and headers["anthropic-workspace-id"] == "wrkspc_test", headers
    assert "server-side-fallback-2026-07-01" in headers["anthropic-beta"] and body["fallbacks"] == "default", headers
    assert body["model"] == "claude-sonnet-5-6" and body["stream"] and body["output_config"] == {"effort": "low"}, body
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"} and body["messages"] == ask["messages"], body
    assert get(base + "/api/chat", {"system": "x", "messages": [{"role": "assistant", "content": "hi"}]})[0] == 400
    assert get(base + "/api/chat", ask, Origin="https://evil.example")[0] == 403
    assert get(base + "/api/chat", ask, Host="evil.example:80")[0] == 403 and len(Mock.seen) == 1
srv.shutdown()
Path("web/.anthropic_api_key").unlink()
with contextlib.redirect_stdout(io.StringIO()):
    srv, base = start(site.server("web", 0, quiet=True))
assert json.loads(get(base + "/api/chat")[1])["enabled"] is False and get(base + "/api/chat", ask)[0] == 403
srv.shutdown()
api.shutdown()
os.chdir("/")
shutil.rmtree(tmp)
print("serve ok" if sdk else "serve ok (chat answer not tested: pip install anthropic)")
