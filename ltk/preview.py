"""`ltk watch video.py`: play and scrub a video in the browser without rendering it.

Any frame is a pure function of time, so the page asks for the frames it needs and they are drawn on demand.
Each version of the file is loaded and drawn in its own process, on that process's main thread (one GL context, one
CLOCK, no stale modules). An edit starts a second process; the old one keeps drawing until the new one is ready, so a
syntax error, an endless loop or a GPU crash in the video never takes the page down.

    /             the player (assets/preview.html)
    /events       Server-Sent Events: {path, v, loading, errors, partial} on every change (/state: the same, once)
    /video.json   scenes, beats and words of the version on show
    /frame?t=&w=  one JPEG; t in video seconds. X-Client + X-Epoch headers: a newer epoch drops the older requests
    /audio.wav    the narration of the whole video, mixed on the fly, with Range support
"""
import collections
import functools
import http.client
import http.server
import json
import os
import queue
import re
import struct
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SR = 24000
HEAD = ">cfI"  # worker -> server: kind, milliseconds, length of the body that follows


# ---------------------------------------------------------------- the process that loads one version and draws it

def _own(file, home):
    """Is this a file the person wrote (not the toolkit, not a library)?"""
    f = os.path.abspath(file)
    return (f.startswith(home + os.sep) and not f.startswith(HERE + os.sep)
            and not re.search(r"/(site-packages|\.venv|venv|\.ltk|\.git|node_modules)/", f))


def _explain(exc, home, scene=None, at=None):
    """An exception as the page shows it: where in the person's file, the lines around it, the traceback."""
    fr = [f for f in traceback.extract_tb(exc.__traceback__) if _own(f.filename, home)]
    file, line = (fr[-1].filename, fr[-1].lineno) if fr else (None, 0)
    if isinstance(exc, SyntaxError) and exc.filename:
        file, line = exc.filename, exc.lineno or 0
    code = []
    if file and line:
        try:
            with open(file, encoding="utf-8", errors="replace") as f:
                src = f.read().splitlines()
            code = [[n, src[n - 1]] for n in range(max(1, line - 2), min(len(src), line + 2) + 1)]
        except OSError:
            pass
    tb = exc.__traceback__
    while tb and not _own(tb.tb_frame.f_code.co_filename, home):
        tb = tb.tb_next
    return dict(type=type(exc).__name__, message=str(exc.msg if isinstance(exc, SyntaxError) else exc), scene=scene, at=at,
                file=os.path.relpath(file, home) if file else None, line=line, code=code,
                trace="".join(traceback.format_exception(type(exc), exc, tb) if tb else traceback.format_exception_only(exc))[-6000:])


def _pieces(text, words):
    """The line as the viewer would read it: plain strings, and [string, start, end] for each spoken word."""
    from .voice import shown
    show = lambda a, b: shown(text, a, b)
    out, at = [], 0
    for w in words:
        if w.i0 > at:
            out.append(show(at, w.i0))
        if w.i1 > max(at, w.i0):
            out.append([show(max(at, w.i0), w.i1), round(w.start, 3), round(w.end, 3)])
            at = w.i1
    out.append(show(at, len(text)))
    return [p for p in out if p]


def _describe(v):
    from . import sound, voice
    scenes, drafts = [], []
    for s in v.scenes:
        beats = []
        for b in s.beats:
            if not b.clip.path:
                drafts.append(os.path.join(voice.CACHE_DIR, voice._key(b.clip.text, voice.VOICE, 1.0) + ".wav"))
            beats.append(dict(t0=round(b.t0, 3), t1=round(b.t1, 3), text=_pieces(b.text, b.clip.words), clip=b.clip.path))
        scenes.append(dict(name=s.name, title=s.title, start=s.start, duration=s.duration, sounds=[(t, d, p) for t, d, p in sound.clips(s)] if s.sounds else [], beats=beats))
    return dict(title=v.title, duration=v.duration, scenes=scenes, drafts=drafts)


def _worker(rfd, wfd, path):
    out, jobs, home = os.fdopen(wfd, "wb"), queue.SimpleQueue(), os.path.dirname(path)

    def listen():
        with os.fdopen(rfd) as f:
            for line in f:
                jobs.put(json.loads(line))
        os._exit(0)  # the server is gone, or is done with this version

    def send(kind, body, ms=0.0):
        out.write(struct.pack(HEAD, kind, ms, len(body)) + body)
        out.flush()

    threading.Thread(target=listen, daemon=True).start()
    read, on = {path}, [True]

    def hook(event, args):  # every file of theirs that the video opens (modules, data, pictures) is worth watching
        if on and event == "open" and isinstance(args[0], str) and not (isinstance(args[1], str) and "w" in args[1]):
            f = os.path.abspath(args[0])
            if f.endswith(".pyc") and "__pycache__" in f:
                import importlib.util
                f = importlib.util.source_from_cache(f)
            if _own(f, home):
                read.add(f)

    video, errors = None, []
    try:
        import skia

        from .render import still
        from .scene import SceneError, load
        opens = skia.Image.open  # reads in C++, where the hook does not see it
        skia.Image.open = lambda f, *a, **k: (hook("open", (f, "r")), opens(f, *a, **k))[1]
        sys.dont_write_bytecode = True  # .pyc files are matched by whole seconds: two quick edits would look the same
        sys.addaudithook(hook)
        try:
            v = load(path)
            errors = [_explain(e.exc, home, e.name) for e in v.errors]
            if v.scenes:
                video = _describe(v)
            elif not errors:
                errors = [dict(type="No scenes", message="Mark a function with @scene to make it a scene.", trace="",
                               scene=None, at=None, file=os.path.basename(path), line=0, code=[])]
        except SceneError as e:
            errors = [_explain(e.exc, home)]
    except BaseException as e:  # noqa: BLE001 - sys.exit() in a video file must not look like a crash
        errors = [_explain(e, home)]
    on.clear()
    send(b"L", json.dumps(dict(video=video, errors=errors, files=sorted(read))).encode())
    if not video:
        return
    import io

    import numpy as np
    from PIL import Image
    last, jpeg = None, b""
    while True:
        j = jobs.get()
        t0 = time.perf_counter()
        try:
            a = np.ascontiguousarray(still(v, min(max(j["t"], 0.0), v.duration - 1e-3), width=j["w"]))
            if not np.array_equal(a, last):  # while the picture holds still, so does its JPEG
                f = io.BytesIO()
                # full-resolution colour for thin coloured lines, unless the frame is large
                Image.fromarray(a).save(f, "JPEG", quality=88, subsampling=0 if j["w"] <= 1280 else 2)
                last, jpeg = a, f.getvalue()
            send(b"F", jpeg, 1000 * (time.perf_counter() - t0))
        except Exception as e:  # noqa: BLE001 - e.g. a live() lambda that fails at this moment
            s, u = v.locate(j["t"])
            send(b"X", json.dumps(_explain(e, home, s.name, round(u, 2))).encode())


class Worker:
    """The server's end of one version."""
    BOOT = ("import sys; sys.path[0] = sys.argv[1]; from ltk.preview import _worker; "
            "_worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])")

    def __init__(self, path):
        r1, w1 = os.pipe()
        r2, w2 = os.pipe()
        self.proc = subprocess.Popen([sys.executable, "-c", self.BOOT, ROOT, str(r1), str(w2), path], pass_fds=(r1, w2),
                                     stdin=subprocess.DEVNULL, start_new_session=True)
        os.close(r1)
        os.close(w2)
        self.tx, self.rx = os.fdopen(w1, "wb", 0), os.fdopen(r2, "rb")

    def recv(self):
        head = self.rx.read(struct.calcsize(HEAD))
        if len(head) < struct.calcsize(HEAD):
            raise EOFError
        kind, ms, n = struct.unpack(HEAD, head)
        body = self.rx.read(n)
        if len(body) < n:
            raise EOFError
        return kind, ms, body

    def draw(self, t, w):
        self.tx.write(json.dumps(dict(t=t, w=w)).encode() + b"\n")
        return self.recv()

    def kill(self):
        self.proc.kill()
        return self.proc.wait()


# ---------------------------------------------------------------- narration

@functools.lru_cache(maxsize=6)
def _pcm(path):
    import numpy as np
    with wave.open(path) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels()).mean(1)
        if w.getframerate() != SR:
            n = int(len(x) * SR / w.getframerate())
            x = np.interp(np.arange(n) * w.getframerate() / SR, np.arange(len(x)), x)
    return x.astype(np.int32)


class Mix:
    """The whole narration as a WAV file that is never built: any byte range is mixed from the clips when asked for."""

    def __init__(self, video):
        self.n = int((video["duration"] + 0.5) * SR)
        self.size = 44 + 2 * self.n
        self.head = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", self.size - 8, b"WAVE", b"fmt ", 16, 1, 1, SR, 2 * SR, 2, 16,
                                b"data", 2 * self.n)
        self.clips = [(int((s["start"] + b["t0"]) * SR), int((b["t1"] - b["t0"]) * SR) + SR, b["clip"])
                      for s in video["scenes"] for b in s["beats"] if b["clip"]]
        self.clips += [(int((s["start"] + t) * SR), int(d * SR) + 1, p) for s in video["scenes"] for t, d, p in s.pop("sounds", ())]

    def read(self, a, b):
        """Bytes [a, b)."""
        import numpy as np
        if a < 44:
            return self.head[a:b] + (self.read(44, b) if b > 44 else b"")
        i, j = (a - 44) // 2, (b - 44 + 1) // 2
        out = np.zeros(j - i, np.int32)
        for at, n, path in self.clips:
            if at < j and at + n > i:
                try:
                    x = _pcm(path)
                except (OSError, EOFError, wave.Error):
                    continue
                lo, hi = max(i, at), min(j, at + len(x))
                if hi > lo:
                    out[lo - i:hi - i] += x[lo - at:hi - at]
        odd = (a - 44) % 2
        return np.clip(out, -32768, 32767).astype("<i2").tobytes()[odd:odd + b - a]


# ---------------------------------------------------------------- the server

class Job:
    def __init__(self, t, w, client, epoch):
        self.t, self.w, self.client, self.epoch = t, w, client, epoch
        self.ready, self.reply = threading.Event(), (b"-", 0.0, b"")  # "-": dropped, nobody wants it any more

    def finish(self, *reply):
        self.reply = reply or self.reply
        self.ready.set()


class Preview:
    """One watched file: the version on show, the one being loaded, the queue of frames, and the watcher."""

    def __init__(self, path, log=None):
        self.path, self.home, self.log = os.path.abspath(path), os.path.dirname(os.path.abspath(path)), log
        self.cv, self.news, self.quit = threading.Condition(), threading.Condition(), threading.Event()
        self.worker = self.loading = self.video = self.mix = self.v = None
        self.errors, self.partial, self.deps, self.drafts = [], False, {self.path}, []
        self.jobs, self.epochs = [], collections.OrderedDict()
        self.seq, self.pages, self.crashed = 0, 0, 0.0
        stamp = self._stamp()
        self.reload()
        threading.Thread(target=self._draw, daemon=True, name="render").start()
        threading.Thread(target=self._watch, args=(stamp,), daemon=True, name="watch").start()

    # ---- versions
    def reload(self):
        with self.cv:
            if self.quit.is_set():
                return
            old, w = self.loading, Worker(self.path)
            self.loading = w
        if old:
            old.kill()
        self._tell()
        threading.Thread(target=self._loaded, args=(w,), daemon=True).start()

    def _loaded(self, w):
        t0 = time.time()
        try:
            msg = json.loads(w.recv()[2])
        except EOFError:
            msg = dict(video=None, files=[], errors=[_crash(w.kill(), "loading the file")])
        with self.cv:
            if self.loading is not w:  # a newer edit took over
                old = w
            else:
                self.loading, self.errors, old = None, msg["errors"], w
                self.deps = {self.path, *msg["files"]}
                # a version with errors is only better than nothing, or than another one with errors
                if msg["video"] and (not self.errors or self.partial or not self.worker):
                    old, self.worker, self.video = self.worker, w, msg["video"]
                    self.partial, self.mix, self.v = bool(self.errors), Mix(self.video), f"{time.time_ns():x}"
                    self.drafts = [p for p in self.video.pop("drafts") if not os.path.exists(p)]
                    self.video["v"] = self.v
                    self.video["silent"] = sum(not b.pop("clip") for s in self.video["scenes"] for b in s["beats"])
                self._drop(lambda j: not self.worker)
                self.cv.notify_all()
                if self.log:
                    self.log(msg, time.time() - t0)
        if old:
            old.kill()
        self._tell()

    def state(self):
        with self.cv:
            return dict(path=self.path, v=self.v, loading=bool(self.loading), errors=self.errors, partial=self.partial)

    def _tell(self):
        with self.news:
            self.seq += 1
            self.news.notify_all()

    # ---- frames
    def frame(self, t, w, v=None, client=None, epoch=0):
        """(kind, ms, body): b"F" a JPEG, b"X" an error as JSON, b"-" dropped as stale, b"0" nothing to draw from."""
        with self.cv:
            if not self.worker and not self.loading:
                return b"0", 0.0, b""
            if v and v != self.v:
                return b"-", 0.0, b""
            if client:
                if epoch < self.epochs.get(client, 0):
                    return b"-", 0.0, b""
                self.epochs[client] = epoch
                self.epochs.move_to_end(client)
                while len(self.epochs) > 64:
                    self.epochs.popitem(last=False)
                self._drop(lambda j: j.client == client and j.epoch < epoch)
            job = Job(t, w, client, epoch)
            self.jobs.append(job)
            self.cv.notify_all()
        if not job.ready.wait(60):
            with self.cv:
                self._drop(lambda j: j is job)
        return job.reply

    def _drop(self, which):
        for j in [j for j in self.jobs if which(j)]:
            self.jobs.remove(j)
            j.finish()

    def _draw(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.quit.is_set() or (self.jobs and self.worker))
                if self.quit.is_set():
                    return self._drop(lambda j: True)
                job, w = self.jobs.pop(0), self.worker
            try:
                job.finish(*w.draw(job.t, job.w))
            except (EOFError, OSError):
                job.finish()
                with self.cv:
                    if self.worker is not w or self.quit.is_set():  # replaced while drawing
                        continue
                    self.worker = None
                    self.errors = [_crash(w.kill(), f"drawing t = {job.t:.2f} s")]
                    again, self.crashed = time.time() - self.crashed > 10, time.time()
                    if not again:
                        self._drop(lambda j: True)
                self._tell()
                if again:
                    self.reload()

    # ---- changes on disk
    def _stamp(self):
        """{file: (mtime, size)} for the video, the .py files beside it, and whatever else it read."""
        files = set(self.deps)
        try:
            files.update(e.path for e in os.scandir(self.home) if e.name.endswith(".py") and not e.name.startswith("."))
        except OSError:
            pass
        out = {}
        for f in files:
            try:
                s = os.stat(f)
                out[f] = s.st_mtime_ns, s.st_size
            except OSError:
                out[f] = None
        return out

    def _watch(self, last):
        voiced = 0, 0.0
        while not self.quit.wait(0.35 if self.pages else 1.0):
            now = self._stamp()
            if now != last:
                while not self.quit.wait(0.06):  # let the writer finish
                    prev, now = now, self._stamp()
                    if now == prev:
                        break
                beside = lambda f: f.endswith(".py") and os.path.dirname(f) == self.home
                diff = {f for f in now if now[f] != last.get(f) and (f in last or beside(f))} | (last.keys() - now.keys())
                last = now
                # a file nothing imports only matters if it might be the missing piece
                if diff and (self.loading or self.errors or diff & self.deps):
                    self.reload()
                    continue
            if self.drafts and not self.loading:  # someone is synthesizing the narration: pick it up when it settles
                n = sum(map(os.path.exists, self.drafts))
                if n != voiced[0]:
                    voiced = n, time.time()
                if n and (n == len(self.drafts) or time.time() - voiced[1] > 3):
                    voiced = 0, 0.0
                    self.reload()

    def close(self):
        self.quit.set()
        with self.cv:
            ws = [w for w in (self.worker, self.loading) if w]
            self.worker = self.loading = None
            self.cv.notify_all()
        self._tell()
        for w in ws:
            w.kill()


def _crash(code, doing):
    how = f"signal {-code}" if code and code < 0 else f"exit code {code}"
    return dict(type="Crash", message=f"The preview process stopped ({how}) while {doing}.", scene=None, at=None, file=None,
                line=0, code=[], trace="")


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 120
    show = None  # the Preview

    def log_message(self, *a):
        pass

    def reply(self, code, body=b"", kind="text/plain; charset=utf-8", cache="no-store", **headers):
        self.send_response_only(code)
        for k, v in {"Content-Type": kind, "Content-Length": len(body), "Cache-Control": cache,
                     "X-Content-Type-Options": "nosniff", **headers}.items():
            self.send_header(k.replace("_", "-"), str(v))
        self._headers_buffer.append(b"\r\n")
        if self.command != "HEAD":
            self._headers_buffer.append(body)
        self.flush_headers()  # headers and body in one packet

    def json(self, x, code=200):
        self.reply(code, json.dumps(x, ensure_ascii=False).encode(), "application/json")

    def local(self):
        """Refuse other names for this machine: a web page could point its own domain at 127.0.0.1."""
        host = re.sub(r":\d+$", "", self.headers.get("Host", ""))
        if host in ("127.0.0.1", "localhost", "[::1]"):
            return True
        self.reply(403, b"localhost only")
        return False

    def do_GET(self):
        if not self.local():
            return
        url = urllib.parse.urlsplit(self.path)
        q = dict(urllib.parse.parse_qsl(url.query))
        go = {"/": self.page, "/events": self.events, "/state": lambda q: self.json(self.show.state()), "/video.json": self.video,
              "/frame": self.frame, "/audio.wav": self.audio}.get(url.path)
        if go:
            go(q)
        else:
            self.reply(404, b"not found")

    do_HEAD = do_GET

    def do_POST(self):
        n = self.headers.get("Content-Length", "0")
        self.rfile.read(min(int(n) if n.isdigit() else 0, 1 << 16))
        if not self.local():
            return
        if self.path != "/reload" or not self.headers.get("X-Client"):  # a header other sites cannot send
            return self.reply(404, b"not found")
        self.show.reload()
        self.reply(204)

    def page(self, q):
        with open(os.path.join(HERE, "assets", "preview.html"), "rb") as f:
            self.reply(200, f.read(), "text/html; charset=utf-8", Content_Security_Policy=
                       "default-src 'self' blob: data:; script-src 'unsafe-inline'; style-src 'unsafe-inline'")

    def video(self, q):
        with self.show.cv:
            v = self.show.video
        self.json(v) if v else self.json(dict(error="nothing loaded yet"), 503)

    def frame(self, q):
        try:
            t, w = float(q.get("t", 0)), int(q.get("w", 960))
            epoch = int(self.headers.get("X-Epoch", 0))
            if t != t or abs(t) == float("inf"):
                raise ValueError
        except ValueError:
            return self.reply(400, b"/frame?t=seconds&w=pixels")
        w = min(1920, max(160, w)) // 16 * 16
        kind, ms, body = self.show.frame(t, w, q.get("v"), self.headers.get("X-Client"), epoch)
        if kind == b"F":
            # a version's frames never change, so the browser's own cache makes going back over them free
            self.reply(200, body, "image/jpeg", "private, max-age=86400, immutable" if q.get("v") else "no-store", X_Ms=f"{ms:.1f}")
        elif kind == b"X":
            self.reply(500, body, "application/json")
        else:
            self.reply(204 if kind == b"-" else 503)

    def audio(self, q):
        with self.show.cv:
            mix = self.show.mix
        if not mix:
            return self.reply(503)
        a, b, code = 0, mix.size, 200
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
        if m and (m[1] or m[2]):
            if m[1]:
                a, b = int(m[1]), min(mix.size, int(m[2]) + 1 if m[2] else mix.size)
            else:
                a = max(0, mix.size - int(m[2]))
            if a >= b:
                return self.reply(416, Content_Range=f"bytes */{mix.size}")
            code = 206
        self.send_response_only(code)
        for k, v in {"Content-Type": "audio/wav", "Content-Length": b - a, "Accept-Ranges": "bytes", "Cache-Control": "no-store",
                     **({"Content-Range": f"bytes {a}-{b - 1}/{mix.size}"} if code == 206 else {})}.items():
            self.send_header(k, str(v))
        self.end_headers()
        if self.command != "HEAD":
            for i in range(a, b, 1 << 17):
                self.wfile.write(mix.read(i, min(b, i + (1 << 17))))

    def events(self, q):
        self.send_response_only(200)
        for k, v in (("Content-Type", "text/event-stream"), ("Cache-Control", "no-store"), ("Connection", "close")):
            self.send_header(k, v)
        self.end_headers()
        self.close_connection = True
        if self.command == "HEAD":
            return
        p, seen = self.show, -1
        with p.news:
            p.pages += 1
        try:
            while not p.quit.is_set():
                with p.news:
                    fresh = p.news.wait_for(lambda: p.seq != seen or p.quit.is_set(), 20)
                    seen = p.seq
                self.wfile.write(b"data: " + json.dumps(p.state()).encode() + b"\n\n" if fresh else b":\n\n")
        finally:
            with p.news:
                p.pages -= 1


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 32

    def __init__(self, path, port=0, log=None):
        super().__init__(("127.0.0.1", port), type("H", (Handler,), {}))
        self.port, self.url = self.server_port, f"http://127.0.0.1:{self.server_port}/"
        self.show = self.RequestHandlerClass.show = Preview(path, log)
        threading.Thread(target=self.serve_forever, daemon=True, name="http").start()

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):  # the browser hanging up is normal
            super().handle_error(request, client_address)

    def close(self):
        self.show.close()
        self.shutdown()
        self.server_close()


def _watched_at(port):
    """The file that a `ltk watch` on this port is showing, if there is one."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        c.request("GET", "/state")
        return json.loads(c.getresponse().read())["path"]
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
        return None
    finally:
        c.close()


def _log(msg, secs):
    for e in msg["errors"]:
        where = f"{e['file']}:{e['line']}: " if e["file"] else ""
        print(f"FAILED {e['scene'] + ': ' if e['scene'] else ''}{where}{e['type']}: {e['message']}", flush=True)
    if msg["video"] and not msg["errors"]:
        d = msg["video"]["duration"]
        print(f"loaded {len(msg['video']['scenes'])} scenes, {int(d // 60)}:{d % 60:04.1f}, in {secs:.1f} s", flush=True)


def run(path, port=8900, open_browser=True):
    """Serve the preview until Ctrl-C. A free port near `port` is used if that one is taken."""
    import webbrowser
    path, s = os.path.abspath(path), None
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no such file: {path}")
    for p in range(port, port + 20):
        try:
            s = Server(path, p, _log)
            break
        except OSError:
            if _watched_at(p) == path:
                url = f"http://127.0.0.1:{p}/"
                print(f"already watching {os.path.basename(path)} at {url}", flush=True)
                if open_browser:
                    webbrowser.open(url)
                return 0
    if s is None:
        raise OSError(f"ports {port} to {port + 19} are all taken")
    print(f"watching {os.path.basename(path)} at {s.url} (Ctrl-C stops)", flush=True)
    if open_browser:
        webbrowser.open(s.url)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        print()
    finally:
        s.close()
    return 0
