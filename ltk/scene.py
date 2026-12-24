"""Scenes: a cursor in time, a stage, and narration that animations are pinned to."""
import difflib
import ast
import hashlib
import importlib.util
import inspect
import math
import os
import random
import re
import sys
import traceback

import numpy as np

from . import voice
from .anim import Anim, FadeIn, FadeOut, aim, as_anim
from .geom import Geom, ID, inv, mul
from .mob import CLOCK, FRAME_HEIGHT, FRAME_WIDTH, INF, Group, Live, Mob, Track, _flat

LEAD = 0.12   # an animation pinned to a word starts this much before it, so the picture lands with the sound
GAP = 0.3     # breath between two narration lines


class CueError(ValueError):
    pass


def _norm(w):
    return re.sub(r"[^\w]", "", w.lower())


class Beat:
    """One narration line on the timeline. beat("flip") moves the cursor to the word; beat.to("flip") is the time left."""

    def __init__(self, scene, text, clip, t0):
        self.scene, self.text, self.clip, self.t0, self.t1 = scene, text, clip, t0, t0 + clip.dur
        self.words = [_norm(w.text) for w in clip.words]
        self.cues, self.last = [], -1

    def time(self, phrase, end=False, search_from=None):
        """Scene time at which a phrase is spoken ('^' the start, '$' the end)."""
        if isinstance(phrase, (int, float)):
            return self.t0 + float(phrase)
        p = phrase.strip()
        if p == "^":
            return self.t0
        if p == "$":
            return self.t1
        want = [x for x in (_norm(x) for x in re.split(r"[\s\-–—/]+", p)) if x]
        have = self.words
        if not want:
            raise CueError(f"empty cue {phrase!r}")
        hits = []
        for i in range(len(have)):
            if not have[i]:  # a dash on its own
                continue
            j = i  # words and cue pieces may be split differently (e.g. "even-odd"): compare joined
            acc, goal = "", "".join(want)
            while j < len(have) and len(acc) < len(goal):
                acc += have[j]
                j += 1
            if acc == goal:
                hits.append((i, j - 1))
        if not hits:
            raise CueError(f"cue {phrase!r} is not in the narration: {self.text!r}")
        after = [h for h in hits if h[0] > self.last]
        i, j = (after or hits)[0]
        if search_from is None:
            self.last = i
        w = self.clip.words
        return self.t0 + (w[j].end if end else max(0.0, w[i].start - LEAD))

    def __call__(self, phrase):
        t = self.time(phrase)
        self.scene.t = max(t, self.t0)
        self.cues.append((self.scene.t, phrase))
        return self

    at = __call__

    def then(self, phrase):
        """Move to a phrase, or carry on from here if the last animation is still running when it's spoken."""
        last = self.last
        if self.time(phrase) > self.scene.t:
            self.last = last
            self(phrase)
        return self

    def to(self, phrase="$"):
        """Seconds from the cursor to the end of a phrase: s.play(x.to(5), run_time=b.to("settles"))."""
        return max(0.1, self.time(phrase, end=True, search_from=0) - self.scene.t)

    def __enter__(self):
        self._after = self.scene.t
        self.scene.t = self.t0
        return self

    def __exit__(self, et, ev, tb):
        if et is None:
            self.over = max(self.scene.t - self.t1, 0)
            self.scene.t = max(self.scene.t + self.hold, self._after)
            self.after = self.scene.t  # the board shows the end of the block, not of the words
        return False


class Scene:
    def __init__(self, name="scene", speak=voice.estimate, title=None):
        self.name, self.title, self.speak = name, title or name.replace("_", " "), speak
        self.t, self.start = 0.0, 0.0
        self.all, self._n, self.beats, self.plays, self.marks, self.upd = [], 0, [], [], [], []
        self._known = set()
        self.notes, self.sounds, self.lives = [], [], []
        self.graphs = []  # a line or bar of every Axes and BarChart, for ltk check
        CLOCK.scene = self
        self.frame = Mob()._shape(Geom.rect(FRAME_WIDTH, FRAME_HEIGHT), stroke_width=0)
        self.frame.is_frame = True
        self.frame.reset = lambda: self.frame.become_default()
        self.frame.become_default = lambda: self.frame.put("m", ID) or self.frame

    # ---- the stage
    def stage(self, mob, t=None):
        t = self.t if t is None else t
        for m in mob.leaves():
            if getattr(m, "is_frame", False):
                continue
            if hasattr(m, "space"):  # drawn by its 3D Space
                m.space._show(m, t, True)
                continue
            if m not in self._known:
                self._known.add(m)
                self.all.append(m)
            if m.born == "live" and not CLOCK.live:
                raise ValueError("this is a piece of a live() mob, which is rebuilt as it changes, so what you put on screen is a copy that would stay behind. "
                                 "Animate the whole live mob, give the piece its own live(), or take a .copy() if a frozen copy is what you want")
            if m.home is not self:
                m._claim()
            m.born = m.born if m.born == "live" else min(m.born, t)  # from here on its changes are steps in time
            if not m.ons or m.ons[-1][1] <= t:
                self._n += 1
                m.ons.append([t, INF, self._n])
            elif t < m.ons[-1][0] and not any(a <= t < b for a, b, _ in m.ons):  # brought on earlier than it had been
                m.ons[-1][0] = t
        for m in mob.family():
            if m.upd and m not in self.upd:
                self.upd.append(m)
        return mob

    def unstage(self, mob, t=None):
        t = self.t if t is None else t
        for m in mob.leaves():
            if hasattr(m, "space"):
                m.space._show(m, t, False)
            elif m.ons and m.ons[-1][1] > t:
                m.ons[-1][1] = t

    def _updating(self, mob):
        if mob not in self.upd:
            self.upd.append(mob)

    def sync(self):
        """Bring updater-driven mobs up to date with the cursor (while building)."""
        for m in self.upd:
            for a, b, fn in m.upd:
                if a <= self.t < b and not hasattr(fn, "drawing"):
                    fn(m)

    def add(self, *mobs):
        """Put mobs on screen now (on top)."""
        for m in _flat(mobs):
            self.unstage(m)
            self.stage(m)
        self.sync()
        return self

    def remove(self, *mobs):
        for m in _flat(mobs):
            self.unstage(m)
        return self

    def on_screen(self, t=None):
        t = self.t if t is None else t
        return [m for m in self.all if any(a <= t < b for a, b, _ in m.ons)]

    @property
    def mobjects(self):
        return Group(*self.on_screen())

    def bring_to_back(self, *mobs):
        for i, m in enumerate(Group(*mobs).leaves()):
            if m.ons:
                a, b, _ = m.ons[-1]
                if a < self.t:
                    m.ons[-1][1] = self.t
                    m.ons.append([self.t, b, i - 1e6])
                else:
                    m.ons[-1][2] = i - 1e6
        return self

    def bring_to_front(self, *mobs): return self.add(*mobs)

    # ---- time
    def play(self, *anims, run_time=None, lag_ratio=None, rate_func=None):
        """Run animations together, then move the cursor to the end of the longest. An animation with a run_time of its own keeps it."""
        t0 = self.t
        self.t = max(self._start(anims, t0, run_time, lag_ratio, rate_func, own=True), t0 + (run_time or 0))
        self.sync()
        return self

    def _start(self, anims, t0, run_time=None, lag_ratio=None, rate_func=None, own=False):
        end, keep = t0, self.t
        self.t = t0
        anims = list(_flat(anims))
        aim([a for a in anims if isinstance(a, Anim)])
        for a in anims:
            a = as_anim(a)
            if rate_func is not None:
                todo = [a]
                for x in todo:  # and what's inside a group
                    x.rate_func = rate_func
                    todo += getattr(x, "anims", [])
            if lag_ratio is not None:
                a.lag_ratio = lag_ratio
            t1 = a.go(self, t0, None if a.time_span or own and a.own is not None else run_time)
            self.plays.append((t0, t1, type(a).__name__))
            end = max(end, t1)
        self.t = keep
        return end

    def wait(self, seconds=1.0):
        self.t += seconds
        self.sync()
        return self

    def wait_until(self, t):
        self.t = max(self.t, t)
        return self

    def say(self, text, *steps, hold=0.0, gap=GAP, speed=1.0):
        """Speak a line and run steps against it. A step is an animation (starts with the line), a list of them, or a
        dict of cues: {"flip": anim} starts when "flip" is spoken; {"grows -> settles": anim} lasts from the first
        phrase to the end of the second; "^" and "$" are the line's start and end. A lambda is evaluated at its cue.
        The cursor ends after the line and every animation, plus hold seconds."""
        text = " ".join(text.split())
        t0 = self.t
        b = Beat(self, text, self.speak(text, speed=speed) if speed != 1.0 else self.speak(text), t0)
        b.speed, b.hold = speed, hold
        self.beats.append(b)
        todo = []
        for st in steps:
            if isinstance(st, dict):
                for cue, a in st.items():
                    T = None
                    if isinstance(cue, str) and "->" in cue:
                        x, y = cue.split("->", 1)
                        ta = b.time(x)
                        T = b.time(y, end=True, search_from=0) - ta
                        if T <= 0:
                            raise CueError(f"cue {cue!r}: {y.strip()!r} is spoken before {x.strip()!r} in {text!r}")
                        T = max(0.2, T)
                    else:
                        ta = b.time(cue)
                    todo.append((ta, len(todo), a, T))
                    b.cues.append((ta, str(cue)))
            else:
                todo.append((t0, len(todo), st, None))
        end = b.t1
        for ta, _, a, T in sorted(todo, key=lambda x: x[:2]):
            self.t = ta
            end = max(end, self._start([a() if _is_thunk(a) else a], ta, T))
            self.sync()
        self.t = max(end, b.t1 + gap) + hold
        b.after, b.over = self.t, end - b.t1
        self.sync()
        return b

    def pause(self, seconds): return self.wait(seconds)

    def clear(self, run_time=0.8, keep=()):
        """Fade everything (but keep) out."""
        keep = {l for m in _flat(keep if isinstance(keep, (list, tuple)) else [keep]) for l in m.leaves()}
        ms = [m for m in self.on_screen() if m not in keep]
        return self.play(FadeOut(Group(*ms)), run_time=run_time) if ms else self

    def checkpoint(self, id, prompt):
        """Where the study site pauses for the viewer to try something."""
        self.marks.append((self.t, id, prompt))
        return self

    def finish(self):
        self.duration = self.t
        CLOCK.scene = None


def _is_thunk(a):
    return callable(a) and not isinstance(a, (Mob, Anim))


# ---------- video files
_registry = []


def scene(fn=None, *, title=None):
    """@scene marks a function f(s) as a scene; scenes play in file order. @scene(title="...") names its chapter."""
    def deco(f):
        f._scene_title = title
        _registry.append(f)
        return f
    return deco(fn) if fn else deco


class SceneError(Exception):
    """A scene failed to build: .name, .line (in the user's file), .message."""

    def __init__(self, name, path, line, code, exc):
        self.name, self.path, self.line, self.code, self.exc = name, path, line, code, exc
        super().__init__(f"{name}: {os.path.basename(path)}:{line}: {code}\n    {type(exc).__name__}: {exc}{_hint(exc)}")


_DRIVE = "Instead, drive a ValueTracker and read it in live(lambda: ...); x.follow(values) plays numbers you computed"
_3D = "3D things live in a Space: sp = Space(); sp.sphere(1), sp.graph(f), sp.axes() (space.md)"
_COUNT = "Instead: x = ValueTracker(0); n = live(lambda: Integer(x()).move_to(p)); s.play(x.to(100))"
_PATH = "Instead: Polyline(points), Polygon(*points), ParametricCurve(f, (a, b)), or SVG(path data)"
_INSTEAD = {"UpdateFromAlphaFunc": _DRIVE, "UpdateFromFunc": _DRIVE, "ChangeDecimalToValue": _COUNT, "CountInFrom": _COUNT, "ChangingDecimal": _COUNT, "SVGMobject": 'Instead: SVG("file.svg", height=3)',
            "VMobject": _PATH, "Mobject": _PATH, "Homotopy": "Instead: Warp(mob, f) (maps.md)", "ApplyFunction": "Instead: Warp(mob, f) (maps.md)", "ApplyMatrix": "Instead: Warp(mob, [[a, b], [c, d]]) (maps.md)",
            "ApplyMethod": "Instead: mob.animate.shift(UP)", "InteractiveScene": "Instead: @scene above def name(s):", "TrueDot": "Instead: Dot(p) or GlowDot(p)",
            "AnimatedStreamLines": "Instead: Particles(drift(f), tail=.4, color=\"speed\")", "MaintainPositionRelativeTo": "Instead: live(lambda: label.copy().next_to(mob, UP)), or put both in a Group",
            "BulletedList": "Lists read like slides: show the thing itself", **dict.fromkeys(("Sphere", "Torus", "Cube", "Prism", "Cylinder", "Cone", "Surface", "ParametricSurface", "SurfaceMesh", "TexturedSurface", "ThreeDAxes",
            "ThreeDScene", "Line3D", "VCube", "VPrism", "Square3D", "Dodecahedron", "Sphere3D", "Dot3D", "Arrow3D"), _3D)}


def _hint(exc):
    """What would have worked: close attribute names, or the options a constructor takes."""
    try:
        if isinstance(exc, (AttributeError, NameError)) and getattr(exc, "name", None):
            import ltk
            names = dir(exc.obj) if isinstance(exc, AttributeError) else dir(ltk)
            if exc.name in _INSTEAD:
                return f". {_INSTEAD[exc.name]}"
            near = difflib.get_close_matches(exc.name, [n for n in names if n[0] != "_"], 3, 0.6)
            return f". Did you mean {' / '.join(near)}?" if near else ""
        m = re.match(r"(?:\w+\.)*?(\w+)(?:\.__init__)?\(\) got an unexpected keyword argument", str(exc))
        if m and isinstance(exc, TypeError):
            import ltk
            ps = inspect.signature(getattr(ltk, m[1])).parameters.values()
            return ". It takes: " + ", ".join(p.name for p in ps if p.kind != p.VAR_KEYWORD)
    except Exception:
        pass
    return ""


def _where(path, exc):
    fr = [f for f in traceback.extract_tb(exc.__traceback__) if os.path.dirname(f.filename) == os.path.dirname(path)]
    if isinstance(exc, SyntaxError) and exc.filename:
        return exc.filename, exc.lineno, (exc.text or "").strip()
    return (fr[-1].filename, fr[-1].lineno, fr[-1].line) if fr else (path, 0, "")


class Video:
    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.name = os.path.splitext(os.path.basename(path))[0]
        self.scenes, self.errors, self.title = [], [], self.name

    @property
    def duration(self): return sum(s.duration for s in self.scenes)

    def locate(self, t):
        for s in self.scenes:
            if t < s.start + s.duration:
                return s, max(0.0, t - s.start)
        s = self.scenes[-1]
        return s, s.duration - 1e-3

    def unvoiced(self):
        """{speed: [lines with no recording yet]}"""
        out = {}
        for s in self.scenes:
            for b in s.beats:
                if b.clip.draft and b.text not in out.setdefault(b.speed, []):
                    out[b.speed].append(b.text)
        return {k: x for k, x in out.items() if x}

    def lines(self):
        return [b.text for s in self.scenes for b in s.beats]


def load(path, speak=None, only=None):
    """Run a video file: builds every scene's timeline (fast: nothing is drawn). Scene errors are collected in .errors."""
    v = Video(path)
    speak = speak or (lambda text, **k: voice.cached(text, **k) or voice.estimate(text, **k))
    d = os.path.dirname(v.path)
    before, paths, nobyte = set(sys.modules), list(sys.path), sys.dont_write_bytecode
    try:
        sys.path.insert(0, d)
        sys.dont_write_bytecode = True  # a stale .pyc would hide an edit made within the same second
        return _build(v, d, speak, only, before)
    finally:
        sys.path[:], sys.dont_write_bytecode = paths, nobyte
        for m, _ in _siblings(d, before):  # reload next time
            sys.modules.pop(m, None)


def _siblings(d, before):
    """The user's own helper modules imported since: [(module, file)]."""
    out = []
    for m in sorted(set(sys.modules) - before):
        f = getattr(sys.modules[m], "__file__", None)
        if f and m.split(".")[0] != "ltk" and os.path.abspath(f).startswith(d + os.sep) and "site-packages" not in f:
            out.append((m, os.path.abspath(f)))
    return out


def _build(v, d, speak, only, before):
    _registry.clear()
    from . import shapes
    shapes.T2C.clear()
    spec = importlib.util.spec_from_file_location("_ltk_video", v.path)
    mod = importlib.util.module_from_spec(spec)
    CLOCK.scene = CLOCK.t = CLOCK.dep = CLOCK.ops = CLOCK.ov = None
    CLOCK.live = 0
    src = open(v.path).read()
    if "scene" not in src or "ltk" not in src:  # don't run a file that isn't a video
        raise SceneError("(file)", v.path, 1, "", ValueError("this isn't an LTK video: it needs `from ltk import *` and functions marked @scene"))
    try:
        exec(compile(src, v.path, "exec"), mod.__dict__)
    except Exception as e:
        raise SceneError("(file)", *_where(v.path, e), e) from e
    v.title = getattr(mod, "TITLE", v.name)
    v.module = mod
    fns, named, t2c = list(_registry), {}, dict(shapes.T2C)
    needs = _needs(src, d)
    t = 0.0
    for f in fns:
        named[f.__name__] = k = named.get(f.__name__, 0) + 1
        name = f.__name__ + (f"_{k}" if k > 1 else "")
        if only and not any(o in name for o in only):
            continue
        s = Scene(name, speak, f._scene_title)
        np.random.seed(0)  # each scene starts from the same state, whichever scenes ran before it
        random.seed(0)
        shapes.T2C.clear()
        shapes.T2C.update(t2c)
        try:
            f(s)
        except Exception as e:
            v.errors.append(SceneError(f.__name__, *_where(v.path, e), e))
            CLOCK.ops = CLOCK.dep = None
            CLOCK.live = 0
            if not s.t:
                continue
        s.finish()
        s.start = t
        s.duration = max(1, math.ceil(s.duration * 30 - 1e-6)) / 30  # whole frames at 30 and 60 fps: then an edit here leaves later scenes' frames as they were
        t += s.duration
        s.code = needs(f)
        s.key = s.code + repr([(b.t0, b.t1, [(w.start, w.end) for w in b.clip.words]) for b in s.beats])
        v.scenes.append(s)
    helpers = "".join(open(f).read() for _, f in _siblings(d, before))
    for s in v.scenes:
        s.key, s.code = (hashlib.sha1((x + helpers).encode()).hexdigest()[:16] for x in (s.key, s.code))
    return v


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _reads(n):
    """Names a piece of code reads from outside itself (its own locals and arguments left out)."""
    load, store, outer = set(), set(), set()

    def walk(x):
        if isinstance(x, _SCOPES) and x is not n:
            load.update(_reads(x))
            store.update([x.name] if hasattr(x, "name") else [])
            return
        if isinstance(x, ast.Name):
            (load if isinstance(x.ctx, ast.Load) else store).add(x.id)
        elif isinstance(x, ast.arg):
            store.add(x.arg)
        elif isinstance(x, ast.Global):
            outer.update(x.names)
        for c in ast.iter_child_nodes(x):
            walk(c)
    walk(n)
    if not isinstance(n, _SCOPES):
        return load
    for x in getattr(n, "decorator_list", []) + (n.args.defaults + [y for y in n.args.kw_defaults if y] if hasattr(n, "args") else []):
        outer |= _reads(x) | {y.id for y in ast.walk(x) if isinstance(y, ast.Name)}  # worked out where it's defined
    return load - store | outer


def _needs(src, d):
    """f -> text of everything in the file that scene f depends on: its code, the top-level names it reaches (through other
    names too), and every top-level statement that isn't a plain definition. Comments and layout don't count."""
    tree = ast.parse(src)
    defs, always, info = {}, [], {}

    def look(n):
        if n not in info:
            text, names = ast.dump(n), _reads(n)
            for x in ast.walk(n):  # data files named in the code
                if isinstance(x, ast.Constant) and isinstance(x.value, str) and "." in x.value and len(x.value) < 300 and "\0" not in x.value:
                    p = os.path.expanduser(x.value)
                    p = p if os.path.isfile(p) else os.path.join(d, p)
                    if os.path.isfile(p):
                        text += f"{p} {os.stat(p).st_mtime_ns} {os.path.getsize(p)}"
            info[n] = text, names
        return info[n]
    for n in tree.body:
        ns = []
        if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            ns = [n.name]
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            ns = [(a.asname or a.name).split(".")[0] for a in n.names]
        elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            ts = [y for x in (n.targets if isinstance(n, ast.Assign) else [n.target]) for y in (x.elts if isinstance(x, (ast.Tuple, ast.List)) else [x])]
            ns = [x.id for x in ts] if all(isinstance(x, ast.Name) for x in ts) else []
        if not ns or "*" in ns:
            always.append(n)
        for x in ns:
            defs.setdefault(x, []).append(n)

    def needs(f):
        line = f.__code__.co_firstlineno
        own = [n for n in defs.get(f.__name__, []) if line in (n.lineno, *(x.lineno for x in getattr(n, "decorator_list", [])))]
        todo, seen = list(always) + own, []
        while todo:
            n = todo.pop()
            if n not in seen:
                seen.append(n)
                todo += [m for x in sorted(look(n)[1]) for m in defs.get(x, [])]
        return "\n".join(look(n)[0] for n in sorted(seen, key=lambda n: (n.lineno, n.col_offset)))
    return needs
