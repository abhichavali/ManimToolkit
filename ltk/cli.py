"""ltk: check, look at, watch and render a video file."""
import argparse
import json
import os
import re
import sys
import time


def _say(*a): print(*a, flush=True)


def _mmss(t): return f"{int(round(t, 1) // 60)}:{round(t, 1) % 60:04.1f}"


def _load(a, synth=False):
    from . import voice
    from .scene import load
    only = a.scene.split(",") if getattr(a, "scene", None) else None
    v = load(a.file, only=only)
    need = v.unvoiced() if synth else {}
    if need:
        t, k = time.time(), sum(map(len, need.values()))
        _say(f"voicing {k} new lines...")
        for speed, lines in need.items():
            voice.synth_many(lines, speed=speed, progress=lambda i, n, *_: _tick(f"voice {i}/{n}"))
        voice.unload()
        _tick("")
        _say(f"voice: {k} new lines in {time.time() - t:.0f} s")
        v = load(a.file, only=only)
    if not v.scenes and not v.errors:
        sys.exit(f"{a.file}: no scenes{' match ' + a.scene if only else ''}. Mark functions with @scene.")
    return v


def _note(v, end):
    d = os.path.join(os.path.dirname(v.path), ".ltk")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, v.name + end)


def _alive(mark):
    try:
        os.kill(int(open(mark).read()), 0)
        return True
    except (OSError, ValueError):
        return False


def _codes(v):
    try:
        return json.load(open(_note(v, ".codes")))
    except (OSError, ValueError):
        return {}


def _settled(v, codes):
    """Scenes with a voice whose code was the same at two checks in a row, and that aren't rendered yet."""
    from .render import scene_file
    d = os.path.join(os.path.dirname(v.path), "out", ".ltk")
    return [s for s in v.scenes if codes.get(s.name, [None, 0])[0] == s.code and codes[s.name][1] > 1 and not any(b.clip.draft for b in s.beats)
            and not os.path.exists(scene_file(v, s, d, 60, 1080, 1.0)[0])]


def _later(v, whole):
    """After a check, a quiet background process records the voice that's missing, then renders the scenes that seem finished: by the time
    someone asks for the video, most of it is there."""
    if os.environ.get("LTK_VOICE") == "off":
        return
    from . import voice
    was, need = _codes(v), [b for s in v.scenes for b in s.beats if b.clip.draft]
    now = {s.name: [s.code, was[s.name][1] + 1 if was.get(s.name, [None])[0] == s.code else 1] for s in v.scenes}
    now = dict(now if whole else {**was, **now}, **{"voice?": [len(need), 0]})
    with open(_note(v, ".codes.new"), "w") as f:
        json.dump(now, f)
    os.replace(_note(v, ".codes.new"), _note(v, ".codes"))
    if need and not voice.ready():
        return _say(voice.SETUP)
    ahead = os.environ.get("LTK_AHEAD") != "0" and _settled(v, now)
    if (need or ahead) and not _alive(_note(v, ".working")):
        with open(_note(v, ".working"), "w") as f:
            f.write(str(_python(f"main(['work', {v.path!r}])", v).pid))
    if need:
        _say(f"voice: recording {len({b.text for b in need})} new lines in the background, about {sum(b.clip.dur for b in need) * voice.COST:.0f} s; "
             "timing is estimated (within ~5%) until then")


def _python(code, v):
    import subprocess
    code = f"import sys; sys.path.insert(0, {os.path.dirname(os.path.dirname(os.path.abspath(__file__)))!r}); from ltk.cli import main; " + code
    return subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True, cwd=os.path.dirname(v.path))


class _Stale(Exception): pass


def work(a):
    """What check starts in the background: record new narration, then render finished scenes ahead, until there's nothing left to do."""
    if os.nice(0) < 15:
        os.nice(15 - os.nice(0))
    from .render import render_into
    from .scene import load
    left = None
    while True:
        v = load(a.file)
        busy, note = _note(v, ".rendering"), _note(v, ".codes")
        if v.errors or not os.path.exists(note):
            return 1
        seen = os.path.getmtime(note)
        need = {b.text for s in v.scenes for b in s.beats if b.clip.draft}
        if need:
            if need == left or _python(f"main(['voice', {v.path!r}])", v).wait():       # in its own process, so that its memory is free again when it's done
                return 1
            left = need
            continue
        todo = _settled(v, _codes(v))
        if not todo or _alive(busy) or os.environ.get("LTK_AHEAD") == "0":
            return 0

        def watch(u, s=todo[0]):       # a newer check changed this scene or needs a voice, or the user's own render is here
            if _alive(busy) or not os.path.exists(note) or os.path.getmtime(note) != seen and (_codes(v).get(s.name, [None])[0] != s.code or _codes(v)["voice?"][0]):
                raise _Stale
        d = os.path.join(os.path.dirname(v.path), "out", ".ltk")
        os.makedirs(d, exist_ok=True)
        try:
            render_into(v, todo[0], d, 60, 1080, 1.0, watch)
        except _Stale:
            pass


def _tick(s):
    if sys.stderr.isatty():
        sys.stderr.write("\r\033[K" + s)
        sys.stderr.flush()


def _errors(v):
    for e in v.errors:
        _say(f"FAILED {e}")
    return bool(v.errors)


def _drawing(name, path, e):
    """An error raised while drawing, pointed at the user's line, or at LTK's own when none of the user's code was running."""
    import traceback
    from .scene import SceneError, _where
    at = _where(path, e)
    if not at[1]:
        if name in ("check", "still", "render"):      # not even a scene to name: keep the whole traceback
            raise e
        f = traceback.extract_tb(e.__traceback__)[-1]
        at = (f.filename, f.lineno, f"{f.line}   (LTK's own code, given something it can't draw)")
    tb, when = e.__traceback__, ""
    while tb:
        t = tb.tb_frame.f_locals.get("t")
        if tb.tb_frame.f_code.co_name == "draw" and isinstance(t, float):
            when = f"@{t:.2f}"
        tb = tb.tb_next
    return SceneError(f"{name}{when} (while drawing)", *at, e)


def check(a):
    """Build, lint, and draw one storyboard per scene."""
    from PIL import Image
    from . import check as C
    t0 = time.time()
    if a.voice:
        _load(a, synth=True)
    t1 = time.time()
    with C.Slowest(a.file) as slow:
        v = _load(a)
    slow = slow.report(time.time() - t1)
    out = os.path.join(os.path.dirname(v.path), ".ltk", "board")
    os.makedirs(out, exist_ok=True)
    words, fresh, seen = 0, [], C.Seen(out)
    for s in v.scenes:
        n = sum(len(b.text.split()) for b in s.beats)
        words += n
        draft = any(b.clip.draft for b in s.beats)
        _say(f"{s.name}: {s.duration:.1f} s, {len(s.beats)} lines, {n} words{' (voice estimated)' if draft else ''}")
        try:
            for t, m in C.lint_scene(s):
                _say(f"  {s.name}@{t:.1f}  {m}")
            if not a.no_board:
                p = os.path.join(out, s.name + ".jpg")
                old = seen.last(s.name)
                shot = C.storyboard(s, p, a.tiles)
                new = C.new_pictures(old, shot)
                fresh += [new] if old else []
                _say(f"  board: {p}" + ("" if not old else "  (nothing new)" if not new else f"  ({len(new)} of {len(shot)} new)"))
        except Exception as e:  # a live() or tracker function that fails while drawing
            v.errors.append(_drawing(s.name, v.path, e))
    bad = _errors(v)
    if not bad and not a.scene and not a.no_board:      # boards of scenes that are gone or renamed would only mislead
        mine, names = os.path.join(out, f".{v.name}.txt"), [s.name for s in v.scenes]
        if os.path.exists(mine):
            for n in set(open(mine).read().split()) - set(names):
                if os.path.exists(os.path.join(out, n + ".jpg")):
                    os.remove(os.path.join(out, n + ".jpg"))
        with open(mine, "w") as f:
            f.write("\n".join(names))
    if any(fresh):
        new = [x for xs in fresh for x in xs]
        if len(new) <= 15:
            p = os.path.join(out, "new.jpg")
            C.sheet(new, p, cols=2 if len(new) <= 4 else 3)
            _say(f"new since you last looked, all in one: {p}  ({len(new)} pictures)")
        else:
            _say(f"new since you last looked: {len(new)} pictures, too many for one sheet. Open the boards marked new")
    said = None if a.scene else C.lint_words(" ".join(b.text for s in v.scenes for b in s.beats))
    if words >= 250 and not a.scene:
        _say(f"narration: {said or 'reads like talk (sentence length, clipped lines, tics)'}")
    run = [] if a.scene else C.graph_run(v.scenes)
    if len(run) > 2:
        _say(f"pictures: {len(run)} scenes in a row are graphs or bars ({', '.join(run)}). In one of them, draw what the numbers are about (the crowd, the coin, the nerve) and let the graph follow it")
    if slow:
        _say(slow)
    long, most = "", (a.max or 8) * 60
    if v.duration > most + (5 if a.max else 30) and words and not a.scene:
        long = (f". Over {f'{a.max:g} minutes' if a.max else 'the default 5-8 minutes'} by about {round((v.duration - most) * words / v.duration, -1):.0f} words: "
                f"{'' if a.max else 'unless asked for more, '}cut the idea the ending needs least, and keep the reasons")
    if any(b.clip.draft for s in v.scenes for b in s.beats):
        long = " (the real voice may differ by 2% or so)" + long
    if bad:
        long = ", WITHOUT the rest of what failed" + long
    _say(f"total {_mmss(v.duration)}, {words} words, checked in {time.time() - t0:.1f} s{long}")
    if not bad and not a.no_voice:
        _later(v, not a.scene)
    return 1 if bad else 0


def record(a):
    """Record the narration that has no recording yet, and nothing else."""
    if hasattr(os, "nice") and os.nice(0) < 15:
        os.nice(15 - os.nice(0))
    v = _load(a, synth=True)
    return 1 if _errors(v) else 0


def still(a):
    """Full-size stills: scene@seconds, scene@"spoken phrase", scene@12..15 (a strip of six), or video seconds. Several become one sheet."""
    from . import check as C
    from .render import frame
    v = _load(a)
    at, bad = [], False
    for w in a.at:
        try:
            at += _moments(v, w, a.after)
        except ValueError as e:  # the others still get drawn
            bad = True
            _say(f"skipped {w}: {e}")
    if not at:
        _errors(v)
        return 1
    tiles = [(frame(s, t, 1280 if len(at) == 1 else 960), f"{s.name}@{t:.2f}") for s, t in at]
    out = a.out or os.path.join(os.path.dirname(v.path), ".ltk", "still.jpg")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    if len(tiles) == 1:
        from PIL import Image
        Image.fromarray(tiles[0][0]).save(out, quality=90)
    else:
        C.sheet(tiles, out, cols=2 if len(tiles) <= 4 else 3, width=640 if len(tiles) <= 4 else 512)
    _say(out)
    return 1 if _errors(v) or bad else 0


def _moments(v, w, after):
    """[(scene, time)] of one argument of `still`."""
    if "@" not in w:
        return [v.locate(float(w))]
    name, when = w.split("@", 1)
    s = next((s for s in v.scenes if name == s.name), None) or next((s for s in v.scenes if name in s.name), None)
    if s is None:
        raise ValueError(f"no scene {name!r}: {', '.join(s.name for s in v.scenes)}")
    if m := re.fullmatch(r"([\d.]+)\.\.([\d.]+?)(?:/(\d+))?", when):
        t0, t1, n = float(m[1]), float(m[2]), int(m[3] or 6)
        return [(s, t0 + (t1 - t0) * i / max(1, n - 1)) for i in range(n)]
    try:
        t = float(when)
    except ValueError:
        t = None
    if t is not None and t <= s.duration:
        return [(s, t)]
    b = next((b for b in s.beats if when in b.text and _has(b, when)), None) or next((b for b in s.beats if _has(b, when)), None)  # "1986" may be spoken
    if b is None:
        raise ValueError(f"{s.name} lasts only {s.duration:.1f} s" if t is not None else f"{when!r} is not spoken in {s.name}")
    return [(s, b.time(when, search_from=0) + after)]


def _has(b, phrase):
    from .scene import CueError
    try:
        b.last = -1  # the first time it's said, wherever the build left off
        b.time(phrase, search_from=0)
        return True
    except CueError:
        return False


def render(a):
    """Voice what's new, then render to out/<name>.mp4 with captions and chapters."""
    if a.draft:
        a.height, a.fps = min(a.height, 720), min(a.fps, 30)
    v = _load(a, synth=not a.draft)
    if _errors(v):
        return 1
    with open(_note(v, ".rendering"), "w") as f:      # the background worker sees this and stops
        f.write(str(os.getpid()))
    from .render import render as go, still as shot
    from .voice import shown
    d = os.path.join(os.path.dirname(v.path), "out")
    os.makedirs(d, exist_ok=True)
    part = "".join("." + x for x in a.scene.split(",")) if a.scene else ""  # never overwrite the whole video with a piece of it
    out = a.out or os.path.join(d, v.name + part + (".draft" if a.draft else "") + ".mp4")
    r = go(v, out, fps=a.fps, height=a.height, quality=a.quality, progress=lambda u, n: _tick(f"render {100 * u:.0f}% {n}"), cache=not a.fresh)
    _tick("")
    base = os.path.splitext(out)[0]
    write_captions(v, base + ".vtt")
    from PIL import Image
    Image.fromarray(shot(v, a.poster if a.poster is not None else v.duration * 0.35, 1280)).save(base + ".jpg", quality=88)
    meta = dict(title=v.title, duration=round(v.duration, 3), file=os.path.basename(out), poster=os.path.basename(base) + ".jpg",
                chapters=[dict(title=s.title, t=round(s.start, 2)) for s in v.scenes],
                checkpoints=[dict(id=i, prompt=p, t=round(s.start + t, 2)) for s in v.scenes for t, i, p in s.marks],
                transcript=[dict(t0=round(s.start + b.t0, 2), t1=round(s.start + b.t1, 2), text=shown(b.text)) for s in v.scenes for b in s.beats])
    json.dump(meta, open(base + ".json", "w"), indent=1)
    import av
    with av.open(out) as c:         # the file itself, not the plan of it
        off = [s.type for s in c.streams if abs(float(s.duration * s.time_base) - v.duration) > 0.1]
        if off or len(c.streams) < 2:
            _say(f"WARNING: {' and '.join(off) or 'sound'} of the file {'differs in length from the script' if off else 'is missing'}")
    new = sum(1 for x in r["scenes"] if x[1])
    silent = [b.clip.draft for s in v.scenes for b in s.beats]
    if any(silent):
        _say(f"{sum(silent)} of {len(silent)} lines aren't recorded yet: silent here, with estimated timing")
    _say(f"{out}: {_mmss(v.duration)} at {a.height}p{a.fps}, rendered in {r['seconds']:.1f} s ({new} of {len(v.scenes)} scenes new, {os.path.getsize(out) / 1e6:.1f} MB)")
    return 0


def write_captions(v, path):
    """Captions from the narration's word times, in chunks of up to ~9 words."""
    from .voice import shown
    def f(t):
        ms = round(t * 1000)  # first, so 59.9996 s doesn't come out as 60.000
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"
    out = ["WEBVTT", ""]
    for s in v.scenes:
        for b in s.beats:
            cur = []
            ws = b.clip.words
            for i, w in enumerate(ws):
                cur.append(w)
                text = shown(b.text, cur[0].i0, ws[i + 1].i0 if i + 1 < len(ws) else None).strip()
                if i + 1 == len(ws) or len(cur) >= 11 or len(text) > 62 or (len(cur) >= 4 and text[-1:] in ".,;:?!—"):
                    end = ws[i + 1].start if i + 1 < len(ws) else b.clip.dur
                    o = s.start + b.t0
                    out += [f"{f(o + cur[0].start)} --> {f(o + min(end, w.end + 0.6))}", text, ""]
                    cur = []
    open(path, "w").write("\n".join(out))


def script(a):
    """The narration alone: for reading as the viewer. Each line starts with its time in the scene, as `ltk still scene@time` takes it."""
    from .voice import shown
    v = _load(a)
    for s in v.scenes:
        _say(f"\n## {s.title}  ({s.name}, {_mmss(s.start)}, {s.duration:.0f} s)")
        for b in s.beats:
            _say(f"{b.t0:.1f}  {shown(b.text)}")
    return 1 if _errors(v) else 0


def watch(a):
    """Live preview in the browser: scrub, listen, and it updates as the file changes."""
    from .preview import run
    return run(a.file, port=a.port)


def recipe(a):
    from .recipes import recipe as go
    try:
        go(*a.name)
    except KeyError as e:
        sys.exit(e.args[0])


def site(a):
    from .site import build_site
    build_site(a.names or None, out=a.out, kicker=a.kicker, blurb=a.blurb, title=a.title)


def serve(a):
    from .site import serve as go
    go(a.folder, port=a.port, chat=not a.no_chat)


def youtube(a):
    from .site import youtube as go
    if not all("=" in x for x in a.pairs):
        sys.exit("write name=url")
    go(dict(x.split("=", 1) for x in a.pairs))


def guide(a):
    from .site import guide as go
    go(a.src)


def main(argv=None):
    p = argparse.ArgumentParser(prog="ltk", description="Narrated math videos, written by agents.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def cmd(name, fn, **kw):
        q = sub.add_parser(name, help=(fn.__doc__ or "").split("\n")[0], **kw)
        q.set_defaults(fn=fn)
        q.add_argument("file")
        if name != "watch":
            q.add_argument("-s", "--scene", action="append", help="only scenes whose name contains this (comma-separated, or repeat -s)")
            q.add_argument("--no-voice", action="store_true", help="don't record new narration in the background (only check does)")
        return q
    q = cmd("check", check)
    q.add_argument("--voice", action="store_true", help="wait for the recordings instead, for exact timing now")
    q.add_argument("--no-board", action="store_true")
    q.add_argument("--max", type=float, help="the most minutes it may last: says how many words to cut")
    q.add_argument("--tiles", type=int, default=12)
    q = cmd("still", still)
    q.add_argument("at", nargs="+", help='scene@12.4, scene@"spoken phrase", or seconds into the video')
    q.add_argument("--after", type=float, default=0.8, help="seconds after a spoken phrase (default 0.8)")
    q.add_argument("-o", "--out")
    q = cmd("render", render)
    q.add_argument("--draft", action="store_true", help="720p30 without waiting for the voice (lines not voiced yet are silent, with estimated timing)")
    q.add_argument("--fps", type=int, default=60)
    q.add_argument("--height", type=int, default=1080)
    q.add_argument("--quality", type=float, default=1.0)
    q.add_argument("--poster", type=float)
    q.add_argument("--fresh", action="store_true", help="ignore cached scenes")
    q.add_argument("-o", "--out")
    cmd("script", script)
    cmd("voice", record)
    cmd("work", work)
    q = cmd("watch", watch)
    q.add_argument("--port", type=int, default=8900)
    q = sub.add_parser("recipe", help="print tested animation patterns to adapt (no name: list them; any word: those that mention it)")
    q.add_argument("name", nargs="*")
    q.set_defaults(fn=recipe)
    q = sub.add_parser("site", help="a study page for the rendered videos in out/: chapters, transcript, checkpoints, quiz")
    q.add_argument("names", nargs="*", help="videos in out/, in order (default: all)")
    q.add_argument("--title", default="")
    q.add_argument("--kicker", default="", help="small line above the title")
    q.add_argument("--blurb", default="", help="one sentence under the title")
    q.add_argument("--out", default="web")
    q.set_defaults(fn=site)
    q = sub.add_parser("serve", help="open the study page on this computer, with a chat box if you have an API key")
    q.add_argument("folder", nargs="?", default="web")
    q.add_argument("--port", type=int, default=8000)
    q.add_argument("--no-chat", action="store_true")
    q.set_defaults(fn=serve)
    q = sub.add_parser("youtube", help="play YouTube uploads on the page: name=url ... (name= undoes it)")
    q.add_argument("pairs", nargs="*")
    q.set_defaults(fn=youtube)
    q = sub.add_parser("guide", help="turn guide.md (Markdown with math) into a study guide the video pauses for")
    q.add_argument("src", nargs="?", default="guide.md")
    q.set_defaults(fn=guide)
    a, more = p.parse_known_args(argv)
    if more and (not getattr(a, "scene", None) or more[0][0] == "-"):
        p.error(f"unrecognized arguments: {' '.join(more)}")
    if getattr(a, "scene", None):       # -s one,two  or  -s one -s two  or  -s one two
        a.scene = ",".join(a.scene + more)
    if hasattr(os, "nice") and os.nice(0) < 10:
        os.nice(10 - os.nice(0))  # the user's own work comes first
    from .scene import SceneError
    from .voice import NoVoice
    try:
        return a.fn(a) or 0
    except SceneError as e:
        _say(f"FAILED {e}")
        return 1
    except FileNotFoundError as e:
        _say(str(e))
        return 1
    except NoVoice as e:
        _say(str(e))
        return 1
    except BrokenPipeError:  # piped into head
        os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
        return 0
    except Exception as e:
        if not hasattr(a, "file"):
            raise
        _say(f"FAILED {_drawing(a.cmd, os.path.abspath(a.file), e)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
