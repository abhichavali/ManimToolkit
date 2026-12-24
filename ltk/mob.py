"""Mobs and time. Every property of a mob is a track over scene time, so a frame at any t is a pure lookup:
no replay, no per-frame Python state, and stills, checks and renders can jump anywhere instantly.

While a scene is being built CLOCK.t is None and getters return the latest value; while drawing, CLOCK.t is the
frame's time and the same getters return the value then. That is what lets live(...) lambdas read anything."""
import bisect
import itertools
import math
import sys
import types

import numpy as np

from .geom import Geom, ID, Morph, about, apply, inv, mul

# ---------- constants (manim's names, so nothing new to learn)
ORIGIN = np.array([0.0, 0, 0])
UP, DOWN, LEFT, RIGHT = (np.array(v, float) for v in ([0, 1, 0], [0, -1, 0], [-1, 0, 0], [1, 0, 0]))
UL, UR, DL, DR = UP + LEFT, UP + RIGHT, DOWN + LEFT, DOWN + RIGHT
IN, OUT = np.array([0, 0, -1.0]), np.array([0, 0, 1.0])
PI, TAU, DEG, DEGREES = math.pi, 2 * math.pi, math.pi / 180, math.pi / 180
FRAME_WIDTH, FRAME_HEIGHT = 128 / 9, 8.0
SMALL_BUFF, MED_SMALL_BUFF, MED_LARGE_BUFF, LARGE_BUFF = 0.1, 0.25, 0.5, 1.0
INF = float("inf")

_HEX = dict(
    BLUE_E="#1C758A", BLUE_D="#29ABCA", BLUE_C="#58C4DD", BLUE_B="#9CDCEB", BLUE_A="#C7E9F1",
    TEAL_E="#49A88F", TEAL_D="#55C1A7", TEAL_C="#5CD0B3", TEAL_B="#76DDC0", TEAL_A="#ACEAD7",
    GREEN_E="#699C52", GREEN_D="#77B05D", GREEN_C="#83C167", GREEN_B="#A6CF8C", GREEN_A="#C9E2AE",
    YELLOW_E="#E8C11C", YELLOW_D="#F4D345", YELLOW_C="#FFFF00", YELLOW_B="#FFEA94", YELLOW_A="#FFF1B6",
    GOLD_E="#C78D46", GOLD_D="#E1A158", GOLD_C="#F0AC5F", GOLD_B="#F9B775", GOLD_A="#F7C797",
    RED_E="#CF5044", RED_D="#E65A4C", RED_C="#FC6255", RED_B="#FF8080", RED_A="#F7A1A3",
    MAROON_E="#94424F", MAROON_D="#A24D61", MAROON_C="#C55F73", MAROON_B="#EC92AB", MAROON_A="#ECABC1",
    PURPLE_E="#644172", PURPLE_D="#715582", PURPLE_C="#9A72AC", PURPLE_B="#B189C6", PURPLE_A="#CAA3E8",
    GREY_E="#222222", GREY_D="#444444", GREY_C="#888888", GREY_B="#BBBBBB", GREY_A="#DDDDDD",
    WHITE="#FFFFFF", BLACK="#000000", PINK="#D147BD", LIGHT_PINK="#DC75CD", ORANGE="#FF862F",
    GREEN_SCREEN="#00FF00")
_HEX.update({n: _HEX[n + "_C"] for n in "BLUE TEAL GREEN YELLOW GOLD RED MAROON PURPLE GREY".split()})
_HEX.update({k.replace("GREY", "GRAY"): v for k, v in list(_HEX.items()) if "GREY" in k})
globals().update(_HEX)


def rgb(c):
    """'#rrggbb', '#rgb', a palette name or an (r, g, b) in 0..1 -> (r, g, b)."""
    if isinstance(c, str):
        h = _HEX.get(c.upper(), c).lstrip("#")
        if len(h) == 3:
            h = "".join(x * 2 for x in h)
        try:
            return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
        except ValueError:
            raise ValueError(f"not a color: {c!r}") from None
    return tuple(float(x) for x in c)[:3]


def hexof(c):
    return "#" + "".join(f"{round(255 * min(1, max(0, x))):02x}" for x in c[:3])


def interpolate_color(a, b, t):
    a, b = rgb(a), rgb(b)
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def color_gradient(colors, n):
    cs = [rgb(c) for c in colors]
    if n == 1 or len(cs) == 1:
        return [cs[0]] * n
    u = np.linspace(0, len(cs) - 1, n)
    return [interpolate_color(cs[min(int(x), len(cs) - 2)], cs[min(int(x), len(cs) - 2) + 1], x - min(int(x), len(cs) - 2))
            for x in u]


def pt(p):
    """Any point-like thing -> a 3-vector: a mob (its center), (x, y), (x, y, z), a complex number."""
    if isinstance(p, Mob):
        return p.get_center()
    if isinstance(p, (complex, np.complexfloating)):
        return np.array([p.real, p.imag, 0.0])
    p = np.asarray(p, float)
    return p if p.shape == (3,) else np.array([p[0], p[1], 0.0])


# ---------- easings
def linear(u): return u
def smooth(u): return u * u * u * (10 + u * (6 * u - 15))
def rush_into(u): return 2 * smooth(u / 2)
def rush_from(u): return 2 * smooth(u / 2 + 0.5) - 1
def slow_into(u): return math.sqrt(max(0.0, 1 - (1 - u) ** 2))
def double_smooth(u): return 0.5 * smooth(2 * u) if u < 0.5 else 0.5 * (1 + smooth(2 * u - 1))
def there_and_back(u): return smooth(2 * u if u < 0.5 else 2 * (1 - u))
def there_and_back_with_pause(u, p=1 / 3):
    a = 2 / (1 - p)
    return smooth(a * u) if u < 0.5 - p / 2 else 1.0 if u < 0.5 + p / 2 else smooth(a - a * u)
def running_start(u, k=-0.5):  # dips back before it goes
    v = 1 - u
    return u * u * (15 * k * v ** 4 + 20 * k * v ** 3 * u + 15 * v * v * u * u + 6 * v * u ** 3 + u ** 4)
def overshoot(u, k=1.5): return 1 + (k + 1) * (u - 1) ** 3 + k * (u - 1) ** 2
def wiggle(u, n=2): return there_and_back(u) * math.sin(n * PI * u)
def squish_rate_func(f, a=0.4, b=0.6): return lambda u: f(0.0) if u < a else f(1.0) if u > b else f((u - a) / (b - a))


# ---------- time
class _Clock:
    t = None      # None while building; the frame's time while drawing
    scene = None  # scene being built or drawn
    ov = None     # {(mob, prop): value} written by updaters for this frame
    dep = None    # [(obj, prop, value)] read by the live() being evaluated
    ops = None    # {mob: [op, ...]} transforms recorded inside .animate
    live = 0      # >0 inside a live(): mobs made here are throwaways, mutated directly


CLOCK = _Clock()


def lerp(a, b, e):
    if a is b:
        return a
    if isinstance(a, tuple):
        return tuple([x + (y - x) * e for x, y in zip(a, b)])
    return a + (b - a) * e


def _interp(a, b):
    """e -> value between a and b, for any property type."""
    if isinstance(b, _Look):
        return lambda e: a if e <= 0 else b if e >= 1 else _Look(tuple(a) + (("mix", e, b[len(a):]),))
    if isinstance(a, Geom) and isinstance(b, Geom):
        return Morph(a, b).at
    if a is None or b is None:
        if a is None and b is None:
            return lambda e: None
        if isinstance(a if b is None else b, tuple) and len(a or b) == 4:  # a fill or stroke appearing
            a, b = a or b[:3] + (0.0,), b or a[:3] + (0.0,)
        else:
            return lambda e: a if e < 0.5 else b
    if isinstance(a, (str, bool, Geom)) or (isinstance(a, tuple) and isinstance(b, tuple) and len(a) != len(b)):
        return lambda e: a if e < 0.5 else b
    return lambda e: lerp(a, b, e)


class Seg:
    __slots__ = ("t0", "t1", "a", "b", "ease", "fn")

    def __init__(self, t0, t1, a, b, ease=smooth, fn=None):
        self.t0, self.t1, self.a, self.b, self.ease = t0, t1, a, b, ease
        self.fn = fn or (_interp(a, b) if t1 > t0 else None)

    def at(self, t):
        if t >= self.t1:
            return self.b
        return self.fn(self.ease((t - self.t0) / (self.t1 - self.t0)))


class Track:
    __slots__ = ("init", "t0s", "segs", "last")

    def __init__(self, init):
        self.init, self.t0s, self.segs, self.last = init, [], [], (None, None)

    def add(self, seg):
        i = bisect.bisect_right(self.t0s, seg.t0)
        self.t0s.insert(i, seg.t0)
        self.segs.insert(i, seg)
        self.last = (None, None)

    def at(self, t):
        last = self.last  # a frame may read one tracker thousands of times
        if last[0] == t:
            return last[1]
        i = bisect.bisect_right(self.t0s, t) - 1
        v = self.init if i < 0 else self.segs[i].at(t)
        self.last = (t, v)
        return v

    def until(self, t):
        """The value is constant on [t, until)."""
        i = bisect.bisect_right(self.t0s, t) - 1
        if i >= 0 and t < self.segs[i].t1:
            return t
        return self.t0s[i + 1] if i + 1 < len(self.t0s) else INF


class Timed:
    """Something with tracked properties: s = latest values, tr = {prop: Track} once anything changes over time."""
    DEF = {}

    def _init(self):
        self.s, self.tr = {}, None
        self.born = "live" if CLOCK.live else (CLOCK.scene.t if CLOCK.scene else 0.0)
        self.home = None  # the scene whose timeline this is on

    def get(self, k):
        c = CLOCK
        if c.t is None or self.born == "live":
            v = self.s.get(k, self.DEF.get(k))
        else:
            if c.ov and (self, k) in c.ov:
                v = c.ov[(self, k)]
            elif self.tr and k in self.tr:
                v = self.tr[k].at(c.t)
            else:
                v = self.s.get(k, self.DEF.get(k))
        if c.dep is not None and self.born != "live":
            c.dep.append((self, k, v))
        return v

    def props(self):
        """Every property at CLOCK.t as one dict: what get() returns for each, minus the per-call cost (for drawing)."""
        c, v = CLOCK, {**self.DEF, **self.s}
        if c.t is not None and self.born != "live":
            if self.tr:
                for k, tr in self.tr.items():
                    v[k] = tr.at(c.t)
            if c.ov:
                for (m, k), x in c.ov.items():
                    if m is self:
                        v[k] = x
        return v

    def put(self, k, v):
        """Set a property now: recorded as a step if the scene has moved on since this was made."""
        c = CLOCK
        if self.born == "live":
            self.s[k] = v
        elif c.live:
            raise ValueError(f"this live() changes {type(self).__name__}, which already exists: make a new one inside it, or use "
                             "x.copy(), or for a follower label.always.next_to(dot, UP)")
        elif c.t is not None:
            c.ov[(self, k)] = v
        else:
            if c.ops is None and c.scene and (c.scene.t > self.born or (self.tr and k in self.tr)):
                self.key(k, c.scene.t, c.scene.t, v)
            else:
                self.s[k] = v

    def key(self, k, t0, t1, b, ease=smooth, fn=None, a=None):
        """Animate property k to b over [t0, t1], from whatever it is at t0."""
        if self.home is not CLOCK.scene:
            self._claim()
        if self.tr is None:
            self.tr = {}
        tr = self.tr.get(k)
        if tr is None:
            tr = self.tr[k] = Track(self.s.get(k, self.DEF.get(k)))
        a = tr.at(t0) if a is None else a
        seg = Seg(t0, t1, a, b, ease, fn)
        if t1 > t0 and abs(ease(1.0)) < 1e-9:  # there_and_back and wiggle rest where they began
            seg.b = b = a if fn is None else fn(0.0)
        tr.add(seg)
        self.s[k] = b

    def _claim(self):
        sc = CLOCK.scene
        if self.home is not None and sc is not None:
            raise ValueError(f"{type(self).__name__} is already used in scene {self.home.name!r}: things that move or appear belong to one "
                             "scene, so make it inside each scene (or in a function they call), or use .copy()")
        self.home = sc or self.home

    def until(self, t):
        return min((tr.until(t) for tr in self.tr.values()), default=INF) if self.tr else INF


def freeze(fn, _seen=None):
    """fn with its closure variables captured now, so `for k in ...: live(lambda: f(k))` does what it says. Lambdas it holds are
    captured too, so a lambda handed to a helper that wraps it in another function keeps its own loop variables."""
    if not isinstance(fn, types.FunctionType) or not fn.__closure__:
        return fn
    seen = {} if _seen is None else _seen
    if id(fn) in seen:
        return seen[id(fn)]
    cells, todo = [], []
    for c in fn.__closure__:
        try:
            v = c.cell_contents
        except ValueError:  # not assigned yet: keep the live cell
            cells.append(c)
            continue
        cells.append(types.CellType(v))
        if isinstance(v, types.FunctionType) and v.__name__ == "<lambda>":
            todo.append(cells[-1])
    g = types.FunctionType(fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, tuple(cells))
    g.__kwdefaults__ = fn.__kwdefaults__
    seen[id(fn)] = g
    for c in todo:
        c.cell_contents = freeze(c.cell_contents, seen)
    return g


class ValueTracker(Timed):
    """A number (or complex, or vector) that changes over time. x() reads it, s.play(x.to(5)) moves it."""

    def __init__(self, value=0.0):
        self._init()
        self.s["v"] = np.asarray(value, float) if isinstance(value, (list, tuple)) else value

    def __call__(self):
        return self.get("v")

    get_value = __call__

    def set_value(self, v):
        self.put("v", v)
        return self

    def increment_value(self, d):
        return self.set_value(self() + d)

    def to(self, v, run_time=None, rate_func=smooth, time_span=None, path_arc=0.0):
        """path_arc: a complex number or a point swings there along an arc of this angle."""
        from .anim import TrackTo
        return TrackTo(self, v, run_time, rate_func, time_span, path_arc)

    def follow(self, values, run_time=None, rate_func=linear, time_span=None):
        """Go through numbers you computed, evenly spaced in time: x.follow(sol.y[0], run_time=4). From wherever it was, it starts at the first."""
        from .anim import TrackTo
        return TrackTo(self, None, run_time, rate_func, time_span, through=values)

    @property
    def animate(self):
        from .anim import Animate
        return Animate(self)


# ---------- mobs
_ids = itertools.count()


class Mob(Timed):
    """Geometry plus style plus submobs. Group is a Mob with only submobs."""
    DEF = dict(geom=None, m=ID, fill=None, stroke=None, sw=0.0, op=1.0, fade=1.0, trim=(0.0, 1.0), wr=1.0, z=0.0,
               back=None, dash=None, glow=None, grad=None, cap=0.0, fix=False)

    def __init__(self, *subs, color=None, fill_color=None, fill_opacity=None, stroke_color=None, stroke_width=None,
                 stroke_opacity=None, opacity=None, z_index=None):
        self._init()
        self.subs, self.ons, self.upd, self.old = [], [], [], []
        self._bbk = None
        self.add(*subs)
        if color is not None and subs:
            self.set_color(color)
        if fill_color is not None or fill_opacity is not None:
            self.set_fill(fill_color if fill_color is not None else color, fill_opacity)
        if stroke_color is not None or stroke_width is not None or stroke_opacity is not None:
            self.set_stroke(stroke_color, stroke_width, stroke_opacity)
        if opacity is not None:
            self.set_opacity(opacity)
        if z_index is not None:
            self.set_z_index(z_index)

    def _shape(self, geom, color="#FFFFFF", fill_opacity=0.0, stroke_width=4.0):
        """Take an outline in world coordinates: store it centered, with the position in the transform."""
        x0, y0, x1, y1 = geom.bbox
        c = ((x0 + x1) / 2, (y0 + y1) / 2)
        g = geom if c == (0.0, 0.0) else Geom(geom.pts - c, geom.verbs, geom.evenodd, geom.poly)
        g._bb = (x0 - c[0], y0 - c[1], x1 - c[0], y1 - c[1])
        r = rgb(color)
        self.s.update(geom=g, m=(1.0, 0.0, 0.0, 1.0, float(c[0]), float(c[1])),
                      fill=r + (float(fill_opacity),) if fill_opacity else None,
                      stroke=r + (1.0,) if stroke_width else None, sw=float(stroke_width))
        return self

    # ---- structure
    def add(self, *mobs):
        for m in _flat(mobs):
            if not isinstance(m, Mob):
                raise TypeError(f"expected a mob, got {type(m).__name__}: {m!r}")
            if m is not self and m not in self.subs:
                self._was("subs")
                self.subs.append(m)
        return self

    def _was(self, *ks):
        """Structure (subs, a formula's glyphs) is about to change: frames before now keep what it was."""
        sc = CLOCK.scene
        if sc and CLOCK.t is None and self.born != "live" and sc.t > self.born:
            seen = [d for t, d in self.old if t == sc.t]
            d = {k: list(v) if isinstance(v, list) else v for k in ks for v in [self.__dict__.get(k)] if not any(k in x for x in seen)}
            if d:
                self.old.append((sc.t, d))
                self.old.sort(key=lambda x: x[0])

    def _at(self, k):
        """A structural attribute as of the frame being drawn (the latest while building)."""
        c, v = CLOCK, self.__dict__.get(k)
        if c.t is not None and self.old:
            v = next((d[k] for t, d in self.old if c.t < t and k in d), v)
        if c.dep is not None and self.born != "live":
            c.dep.append((_STRUCT, (self, k), list(v) if isinstance(v, list) else v))
        return v

    def remove(self, *mobs):
        drop = set(_flat(mobs))
        self._was("subs")
        self.subs = [m for m in self.subs if m not in drop]
        return self

    def family(self):
        out, stack = [], [self]
        while stack:
            m = stack.pop()
            out.append(m)
            stack.extend(reversed(m.subs if CLOCK.dep is None and not m.old else m._at("subs")))
        return out

    def leaves(self):
        return [m for m in self.family() if m.drawable()]

    get_family = family

    def _order(self, subs):
        self._was("subs")
        self.subs = list(subs)
        return self

    def set_submobjects(self, mobs): return self._order(mobs)
    def reverse_submobjects(self): return self._order(self.subs[::-1])
    def sort(self, key=lambda p: p[0]): return self._order(sorted(self.subs, key=lambda m: key(m.get_center())))
    def shuffle(self, seed=0): return self._order([self.subs[i] for i in np.random.default_rng(seed).permutation(len(self.subs))])
    def replicate(self, n): return Group(*[self.copy() for _ in range(n)])

    def generate_target(self):
        """m.generate_target(); m.target.shift(UP); s.play(MoveToTarget(m)). m.animate.shift(UP) says the same in one step."""
        self.target = self.copy()
        return self.target

    def drawable(self):
        if CLOCK.t is not None and self.tr and "geom" in self.tr:
            return self.tr["geom"].at(CLOCK.t) is not None
        return self.s.get("geom") is not None

    def __iter__(self): return iter(self._at("subs"))
    def __len__(self): return len(self.subs)
    def __bool__(self): return True

    def __getitem__(self, i):
        if isinstance(i, (slice, list, tuple, np.ndarray)):
            return Group(*(self._at("subs")[i] if isinstance(i, slice) else [self._at("subs")[j] for j in i]))
        return self._at("subs")[i]

    @property
    def submobjects(self):
        return self.subs

    def copy(self):
        memo = {}
        for m in self.family():
            n = memo[m] = object.__new__(type(m))
            n.__dict__.update(m.__dict__)
            n._init()
            for k in list(m.s):
                n.s[k] = m.get(k)
            n.ons, n.upd, n.old = [], [], []
        tags = {}
        for m, n in memo.items():
            if getattr(m, "tag", None) is not None:  # a copied formula is its own piece of text
                n.tag = tags.setdefault(m.tag, type(m.tag)(m.tag.name))
            n.subs = [memo[x] for x in m._at("subs")]
            for k, v in m.__dict__.items():
                if k in ("subs", "s", "tr", "born", "ons", "upd"):
                    continue
                if k == "_saved":  # a copy restores itself, not the original
                    n.__dict__[k] = [(memo.get(x, x), s) for x, s in v]
                elif isinstance(v, Mob) and v in memo:
                    n.__dict__[k] = memo[v]
                elif type(v) is Group and k != "target" and all(x in memo for x in v.leaves()):  # another grouping of its parts (rows, cols)
                    n.__dict__[k] = _regroup(v, memo)
                elif isinstance(v, list) and v and all(isinstance(x, Mob) for x in v):
                    n.__dict__[k] = [memo.get(x, x) for x in v]
        return memo[self]

    def __mul__(self, n):
        return Group(*[self.copy() for _ in range(n)])

    # ---- measuring
    def _bbox1(self):
        g, m = self.get("geom"), self.get("m")
        if self._bbk is not None and self._bbk[0] is g and self._bbk[1] == m:
            return self._bbk[2]
        x0, y0, x1, y1 = g.bbox
        a, b, c, d, e, f = m
        if abs(b) + abs(c) < 1e-12:
            xs, ys = (a * x0 + e, a * x1 + e), (d * y0 + f, d * y1 + f)
        else:
            p = apply(m, np.concatenate([k for k, _ in g.contours()]) if g.contours() else g.pts)
            xs, ys = (p[:, 0].min(), p[:, 0].max()), (p[:, 1].min(), p[:, 1].max())
        r = (min(xs), min(ys), max(xs), max(ys))
        self._bbk = (g, m, r)
        return r

    def bbox(self):
        bs = [m._bbox1() for m in self.leaves()]
        bs = [b for b in bs if b is not None]
        if not bs:
            return (0.0, 0.0, 0.0, 0.0)
        return (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))

    def get_corner(self, d):
        x0, y0, x1, y1 = self.bbox()
        return np.array([(x0 + x1) / 2 + np.sign(d[0]) * (x1 - x0) / 2, (y0 + y1) / 2 + np.sign(d[1]) * (y1 - y0) / 2, 0.0])

    get_edge_center = get_bounding_box_point = get_corner
    def get_center(self): return self.get_corner(ORIGIN)
    def get_left(self): return self.get_corner(LEFT)
    def get_right(self): return self.get_corner(RIGHT)
    def get_top(self): return self.get_corner(UP)
    def get_bottom(self): return self.get_corner(DOWN)
    def get_x(self, d=ORIGIN): return float(self.get_corner(d)[0])
    def get_y(self, d=ORIGIN): return float(self.get_corner(d)[1])
    def get_width(self): b = self.bbox(); return float(b[2] - b[0])
    def get_height(self): b = self.bbox(); return float(b[3] - b[1])
    width, height = property(get_width), property(get_height)

    def pfp(self, a):
        """Point at fraction a of the outline's length."""
        m = self if self.drawable() else self.leaves()[0]
        p = apply(m.get("m"), m.get("geom").at(a))
        return np.append(p, 0.0) if p.ndim == 1 else np.column_stack([p, np.zeros(len(p))])

    point_from_proportion = pfp
    def get_start(self): return self.pfp(0.0)
    def get_end(self): return self.pfp(1.0)
    def get_vector(self): return self.get_end() - self.get_start()
    def get_angle(self): v = self.get_vector(); return math.atan2(v[1], v[0])
    def get_length(self): return float(np.linalg.norm(self.get_vector()))

    def get_color(self):
        for m in self.leaves():
            c = m.get("fill") or m.get("stroke")
            if c:
                return hexof(c)
        return "#ffffff"

    # ---- moving (everything goes through _op, so .animate can replay it smoothly)
    def _op(self, op):
        """op(e) -> affine, e in 0..1; applied to every leaf."""
        full = op(1.0)
        for m in self.leaves():
            if CLOCK.ops is not None:
                CLOCK.ops.setdefault(m, []).append(op)
            m.put("m", mul(full, m.get("m")))
        return self

    def shift(self, *vs):
        v = pt(vs[0]) if len(vs) == 1 else sum(pt(v) for v in vs)
        x, y = float(v[0]), float(v[1])
        return self._op(lambda e: (1.0, 0.0, 0.0, 1.0, e * x, e * y))

    def _about(self, about_point, about_edge):
        return pt(about_point) if about_point is not None else self.get_corner(about_edge if about_edge is not None else ORIGIN)

    def scale(self, k, about_point=None, about_edge=None):
        p, k = self._about(about_point, about_edge), float(k)
        return self._op(lambda e: about((1 + (k - 1) * e, 0.0, 0.0, 1 + (k - 1) * e), p))

    def stretch(self, k, dim, about_point=None, about_edge=None):
        p = self._about(about_point, about_edge)
        kx, ky = (k, 1.0) if dim == 0 else (1.0, k)
        return self._op(lambda e: about((1 + (kx - 1) * e, 0.0, 0.0, 1 + (ky - 1) * e), p))

    def rotate(self, angle, about_point=None, about_edge=None):
        p = self._about(about_point, about_edge)

        def op(e):
            c, s = math.cos(e * angle), math.sin(e * angle)
            return about((c, -s, s, c), p)
        op.turn = angle
        return self._op(op)

    def flip(self, axis=UP):
        return self.stretch(-1, 0 if abs(axis[1]) > abs(axis[0]) else 1)

    def apply_matrix(self, mat, about_point=ORIGIN):
        A, p = np.asarray(mat, float), pt(about_point)
        if not self.drawable() and any(type(m).apply_matrix is not Mob.apply_matrix for m in self.subs):
            for m in self.subs:
                m.apply_matrix(A, p)
            return self
        return self._op(lambda e: about(tuple((np.eye(2) * (1 - e) + A[:2, :2] * e).ravel()), p))

    def apply_function(self, f):
        """Warp every point by f((x, y, 0)) -> point. Curves are sampled finely first, so grids bend smoothly."""
        for m in self.leaves():
            g = m.get("geom")
            parts, M0 = [], m.get("m")
            for c, closed in g.contours():
                n = max(len(c), min(400, 40 * len(c)))
                s = np.linspace(0, len(c) - 1, n)
                q = np.stack([np.interp(s, np.arange(len(c)), c[:, j]) for j in (0, 1)], 1)
                q = apply(M0, q)
                parts.append(np.array([pt(f(np.array([x, y, 0.0])))[:2] for x, y in q]))
            new = Mob()._shape(Geom.multiline(parts) if len(parts) > 1 else Geom.line(parts[0]))
            m.put("geom", new.s["geom"])
            m.put("m", new.s["m"])
        return self

    def apply_complex_function(self, f):
        def g(p):
            z = f(complex(p[0], p[1]))
            return (z.real, z.imag)
        return self.apply_function(g)

    def move_to(self, target, aligned_edge=ORIGIN):
        p = target.get_corner(aligned_edge) if isinstance(target, Mob) else pt(target)
        return self.shift(p - self.get_corner(aligned_edge))

    def center(self): return self.move_to(ORIGIN)

    def next_to(self, target, direction=RIGHT, buff=0.25, aligned_edge=ORIGIN):
        d, a = np.asarray(direction, float), np.asarray(aligned_edge, float)
        p = target.get_corner(d + a) if isinstance(target, Mob) else pt(target)
        v = p + buff * d - self.get_corner(a - d)
        if d[0] and not d[1] and not a.any() and isinstance(target, Mob):      # words side by side stand on one line
            mine, its = self.baseline(), target.baseline()
            if mine is not None and its is not None:
                v[1] = its - mine
        return self.shift(v)

    def baseline(self):
        """The y of the line that text stands on; None for anything but a single line of upright text."""
        return None

    def _frame_box(self):
        return (-FRAME_WIDTH / 2, -FRAME_HEIGHT / 2, FRAME_WIDTH / 2, FRAME_HEIGHT / 2)

    def to_edge(self, edge=LEFT, buff=0.5):
        x0, y0, x1, y1 = self._frame_box()
        c = self.get_corner(edge)
        goal = np.array([(x1 if edge[0] > 0 else x0) - np.sign(edge[0]) * buff if edge[0] else c[0],
                         (y1 if edge[1] > 0 else y0) - np.sign(edge[1]) * buff if edge[1] else c[1], 0.0])
        return self.shift(goal - c)

    to_corner = to_edge

    def shift_onto_screen(self, buff=0.25):
        x0, y0, x1, y1 = self._frame_box()
        a, b, c, d = self.bbox()
        dx = max(0, x0 + buff - a) - max(0, c - x1 + buff)
        dy = max(0, y0 + buff - b) - max(0, d - y1 + buff)
        return self.shift((dx, dy, 0.0)) if dx or dy else self

    def align_to(self, target, direction=UP):
        q, p = target.get_corner(direction) if isinstance(target, Mob) else pt(target), self.get_corner(direction)
        return self.shift([(q[i] - p[i]) if direction[i] else 0.0 for i in range(2)] + [0.0])

    def set_x(self, x, direction=ORIGIN): return self.shift((x - self.get_x(direction), 0, 0))
    def set_y(self, y, direction=ORIGIN): return self.shift((0, y - self.get_y(direction), 0))
    def match_x(self, m, direction=ORIGIN): return self.set_x(m.get_x(direction), direction)
    def match_y(self, m, direction=ORIGIN): return self.set_y(m.get_y(direction), direction)

    def set_width(self, w, stretch=False, about_point=None, about_edge=None):
        k = w / max(self.get_width(), 1e-9)
        return self.stretch(k, 0, about_point, about_edge) if stretch else self.scale(k, about_point, about_edge)

    def set_height(self, h, stretch=False, about_point=None, about_edge=None):
        k = h / max(self.get_height(), 1e-9)
        return self.stretch(k, 1, about_point, about_edge) if stretch else self.scale(k, about_point, about_edge)

    def match_width(self, m): return self.set_width(m.get_width())
    def match_height(self, m): return self.set_height(m.get_height())
    def set_max_width(self, w): return self.set_width(w) if self.get_width() > w else self
    def set_max_height(self, h): return self.set_height(h) if self.get_height() > h else self
    def fit(self, w, h): return self.set_max_width(w).set_max_height(h)
    def set_shape(self, w=None, h=None): return (self.set_width(w, True) if w else self).set_height(h, True) if h else self.set_width(w, True)
    def set_radius(self, r): return self.set_width(2 * r)
    def set_length(self, n): return self.scale(n / max(self.get_length(), 1e-9))
    scale_to_fit_width, scale_to_fit_height = set_width, set_height

    def space_out_submobjects(self, factor=1.5):
        c = self.get_center()
        for m in self.subs:
            m.shift((factor - 1) * (m.get_center() - c))
        return self

    def replace(self, target, stretch=False):
        if stretch:
            self.set_width(target.get_width(), True).set_height(target.get_height(), True)
        else:
            self.set_width(target.get_width())
        return self.move_to(target)

    def surround(self, target, buff=0.25):
        return self.set_width(target.get_width() + 2 * buff, True).set_height(target.get_height() + 2 * buff, True).move_to(target)

    def arrange(self, direction=RIGHT, buff=0.25, aligned_edge=ORIGIN, center=True):
        c = self.get_center()
        for a, b in zip(self.subs, self.subs[1:]):
            b.next_to(a, direction, buff, aligned_edge)
        return self.move_to(c) if center else self

    def level(self):
        """Set the words in a group on one line, the first one's: labels placed above things of their own."""
        y = self.subs[0].baseline()
        for m in self.subs[1:]:
            b = m.baseline()
            if y is not None and b is not None:
                m.shift((0, y - b, 0))
        return self

    def arrange_in_grid(self, n_rows=None, n_cols=None, buff=0.25, h_buff=None, v_buff=None, aligned_edge=ORIGIN):
        n = len(self.subs)
        n_cols = n_cols or (math.ceil(n / n_rows) if n_rows else math.ceil(math.sqrt(n)))
        c = self.get_center()
        W = max(m.get_width() for m in self.subs) + (buff if h_buff is None else h_buff)
        H = max(m.get_height() for m in self.subs) + (buff if v_buff is None else v_buff)
        cell = np.array([W, H, 0]) / 2
        for i, m in enumerate(self.subs):
            q = np.array([(i % n_cols) * W, -(i // n_cols) * H, 0.0])
            m.shift(q + cell * aligned_edge - m.get_corner(aligned_edge))
        if not np.any(aligned_edge):
            for i in range(0, n, n_cols):       # words in a row stand on one line
                row = [(m, m.baseline()) for m in self.subs[i:i + n_cols]]
                if len(row) > 1 and all(b is not None for _, b in row):
                    y = sum(b for _, b in row) / len(row)
                    for m, b in row:
                        m.shift((0, y - b, 0))
        return self.move_to(c)

    def get_grid(self, n_rows, n_cols, height=None, width=None, buff=0.0, group_by_rows=False):
        g = Group(*[self.copy() for _ in range(n_rows * n_cols)]).arrange_in_grid(n_rows, n_cols, buff)
        if height:
            g.set_height(height)
        if width:
            g.set_width(width)
        return Group(*[g[i * n_cols:(i + 1) * n_cols] for i in range(n_rows)]) if group_by_rows else g

    def put_start_and_end_on(self, a, b):
        a, b, p, q = pt(a), pt(b), self.get_start(), self.get_end()
        z = complex(*(b - a)[:2]) / (complex(*(q - p)[:2]) or 1)
        r, th = abs(z), math.atan2(z.imag, z.real)
        return self.rotate(th, about_point=p).scale(r, about_point=p).shift(a - p)

    # ---- styling
    def _each(self, k, f):
        for m in self.leaves():
            m.put(k, f(m))
        return self

    def set_color(self, *colors):
        if len(colors) > 1 or isinstance(colors[0], (list,)):
            return self.set_color_by_gradient(*(colors if len(colors) > 1 else colors[0]))
        c = rgb(colors[0])
        for m in self.leaves():
            f, s = m.get("fill"), m.get("stroke")
            if f:
                m.put("fill", c + (f[3],))
            if s:
                m.put("stroke", c + (s[3],))
            if m.get("grad"):
                m.put("grad", None)
        return self

    def fade(self, darkness=0.5): return self._each("op", lambda m: m.get("op") * (1 - darkness))

    def set_fill(self, color=None, opacity=None):
        def f(m):
            o = m.get("fill")
            c = rgb(color) if color is not None else (o or m.get("stroke") or (1.0, 1.0, 1.0))[:3]
            return c + (float(opacity) if opacity is not None else (o[3] if o and o[3] else 1.0),)
        return self._each("fill", f)

    def set_stroke(self, color=None, width=None, opacity=None, behind=False):
        if behind:
            return self.set_backstroke(color or BLACK, width or 5)
        for m in self.leaves():
            o = m.get("stroke")
            c = rgb(color) if color is not None else (o or m.get("fill") or (1.0, 1.0, 1.0))[:3]
            m.put("stroke", c + (float(opacity) if opacity is not None else (o[3] if o else 1.0),))
            if width is not None or not m.get("sw"):
                m.put("sw", float(width if width is not None else 4.0))
        return self

    def set_backstroke(self, color="#000000", width=5.0):
        return self._each("back", lambda m: rgb(color) + (float(width),))

    def add_background_rectangle(self, color="#000000", opacity=0.8, buff=0.1):
        from .shapes import BackgroundRectangle
        self.subs.insert(0, BackgroundRectangle(self, color=color, fill_opacity=opacity, buff=buff))
        return self

    def set_opacity(self, o): return self._each("op", lambda m: float(o))
    def set_z_index(self, z): return self._each("z", lambda m: float(z))
    def set_glow(self, width=20.0, opacity=0.5): return self._each("glow", lambda m: (float(width), float(opacity)))
    def set_dash(self, on=0.12, off=0.1): return self._each("dash", lambda m: (float(on), float(off)))

    def set_color_by_gradient(self, *colors):
        ls = self.leaves()
        if len(ls) == 1:
            ls[0].put("grad", tuple(rgb(c) for c in colors))
            return self
        for m, c in zip(ls, color_gradient(colors, len(ls))):
            m.set_color(c)
        return self

    def set_submobject_colors_by_gradient(self, *colors):
        for m, c in zip(self.subs, color_gradient(colors, len(self.subs))):
            m.set_color(c)
        return self

    def match_color(self, m): return self.set_color(m.get_color())

    def match_style(self, o):
        src = o.leaves()[0]
        for m in self.leaves():
            for k in ("fill", "stroke", "sw", "op", "back", "dash", "glow"):
                m.put(k, src.get(k))
        return self

    def become(self, o):
        """Take on o's look instantly (same number of leaves: in place)."""
        o = o.copy()
        A, B = self.leaves(), o.leaves()
        if len(A) == len(B):
            for a, b in zip(A, B):
                for k in set(a.s) | set(b.s):
                    a.put(k, b.get(k))
        else:
            sc = CLOCK.scene
            on = sc and any(m.staged() for m in A)
            if CLOCK.ops is not None or CLOCK.t is not None:
                raise ValueError(f"become() here changes the number of parts ({len(A)} to {len(B)}): use Transform(a, b), or live(lambda: ...) "
                                 "for something redrawn on every frame")
            if on:
                sc.remove(self)
            if self.drawable():
                self.put("geom", None)
            self._was("subs")
            self.subs = [o] if o.drawable() else o.subs
            if on:
                sc.add(self)
        return self

    def save_state(self):
        self._saved = [(m, dict(m.s)) for m in self.leaves()]
        return self

    def restore(self):
        for m, s in self._saved:
            for k in set(m.s) | set(s):
                v = s.get(k, self.DEF.get(k))
                if v is not m.s.get(k):
                    if k == "m" and CLOCK.ops is not None:
                        d = mul(v, inv(m.s["m"]))
                        CLOCK.ops.setdefault(m, []).append(lambda e, d=d: lerp(ID, d, e))
                    m.put(k, v)
        return self

    def fix_in_frame(self):
        """Ignore the camera: stay put on screen while the frame moves."""
        for m in self.family():
            m.put("fix", True)
        return self

    def fix_size(self, about=None):
        """Keep the size on screen while the camera zooms: dots, labels. about: the mob it belongs to (it stays attached there).
        Something not on screen yet gets the size it was made with, however far the camera has zoomed by now."""
        fr = CLOCK.scene.frame
        w0 = fr.get_width() if self.staged() else FRAME_WIDTH
        fn = lambda m: m.scale(fr.get_width() / w0, about_point=pt(about) if about is not None else None)
        fn.drawing = True  # it multiplies, so it must not also run while the scene is being built
        self.upd.append([CLOCK.scene.t, INF, fn])
        CLOCK.scene._updating(self)
        return self

    @property
    def fixed(self): return self.get("fix")

    # ---- changing over time
    def staged(self):
        return bool(self.ons) and self.ons[-1][1] == INF

    @property
    def animate(self):
        from .anim import Animate
        return Animate(self)

    @property
    def always(self):
        """label.always.next_to(dot, UP): keep it true on every frame."""
        return _Always(self)

    def add_updater(self, fn):
        """fn(mob) runs on every frame, on top of the mob's own animation. It must depend only on mobs, trackers
        and now(), never on what it did last frame."""
        sc = CLOCK.scene
        self.upd.append([sc.t if sc else 0.0, INF, freeze(fn)])
        if sc:
            sc._updating(self)
        fn(self)
        return self

    def clear_updaters(self):
        sc = CLOCK.scene
        for u in self.upd:
            if u[1] == INF:
                u[2](self)  # it stays where the updater has it now
            u[1] = min(u[1], sc.t if sc else 0.0)
        return self

    def __repr__(self):
        return f"{type(self).__name__}({len(self.subs)})" if self.subs else type(self).__name__


class _Always:
    def __init__(self, mob): self.mob = mob

    def __getattr__(self, name):
        def call(*a, **k):
            self.mob.add_updater(lambda m: getattr(m, name)(*a, **k))
            return self.mob
        return call


def _flat(xs):
    for x in xs:
        if isinstance(x, (list, tuple, types.GeneratorType, map, zip)):
            yield from _flat(x)
        else:
            yield x


class _Struct:
    """Lets a live() depend on a mob's structure the way it depends on a property."""
    def get(self, mk): return mk[0]._at(mk[1])


_STRUCT = _Struct()


def _regroup(g, memo):
    return Group(*[memo[x] if x in memo else _regroup(x, memo) for x in g.subs])


class Group(Mob):
    def __init__(self, *subs, **kw):
        super().__init__(*subs, **kw)


VGroup = Group


class Live(Mob):
    """live(lambda: Line(a(), b())): rebuilt from the current trackers and mobs whenever something it reads changes.
    Behaves like the mob it builds (live_line.get_end() works) and can be faded, drawn on or moved like any other."""

    DEF = {**Mob.DEF, "look": ()}  # look: styling calls made on it, over time
    read = False  # was it measured or copied while the scene was built? Then it may be a guide that is never shown.

    def __init__(self, fn):
        super().__init__()
        self.fn = freeze(fn)
        self._memo = None
        if CLOCK.t is None:
            if CLOCK.scene and hasattr(CLOCK.scene, "lives"):
                f = sys._getframe(1)
                while f.f_back and f.f_globals.get("__name__", "").startswith("ltk."):
                    f = f.f_back
                CLOCK.scene.lives.append((self, f.f_lineno, f.f_code.co_name))  # for ltk check: which were never shown
            try:
                self.now()  # so a mistake in fn is reported at the line that wrote it
            except NameError as e:
                if CLOCK.scene and "free variable" not in str(e):
                    raise
                # else it reads something defined further down

    def drawable(self): return True

    def now(self):
        c = CLOCK
        memo = self._memo
        if memo is not None:
            deps, val = memo
            keep, c.dep = c.dep, None
            try:
                same = all(_same(o.get(k), v) for o, k, v in deps)
            finally:
                c.dep = keep
            if same:
                if c.dep is not None:
                    c.dep.extend(deps)
                return val
        keep, c.dep = c.dep, []
        ops, c.ops = c.ops, None
        c.live += 1
        try:
            look = self.get("look")
            val = self.fn()
            if val is None or isinstance(val, (list, tuple)):
                val = Group(*(val or ()))
            if not isinstance(val, Mob):
                raise TypeError(f"live() needs a function that returns a mob, not {type(val).__name__}")
            if look:
                val = _dress(val, look)
            deps = c.dep
        finally:
            c.live -= 1
            c.dep, c.ops = keep, ops
        deps = list({(id(o), k): (o, k, v) for o, k, v in deps}.values())  # read many times, compared once
        if keep is not None:
            keep.extend(deps)
        self._memo = (deps, val)
        return val

    def _bbox1(self):
        self.read = self.read or CLOCK.t is None
        ls = self.now().leaves()
        if not ls:
            return None
        bs = [b for b in (m._bbox1() for m in ls) if b]
        b = (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))
        a, _, _, d, e, f = m = self.get("m")
        if m == ID:
            return b
        q = apply(m, np.array([(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]))
        return (*q.min(0), *q.max(0))

    def copy(self):
        """A copy is a snapshot."""
        self.read = True
        n, m, op = self.now().copy(), self.get("m"), self.get("op")
        for x in n.leaves():
            x.s["m"], x.s["op"] = mul(m, x.s.get("m", ID)), op * x.s.get("op", 1.0)
        return n

    def _out(self, p):
        """A point (or points) of what it builds, moved the way it has been moved."""
        m = self.get("m")
        return p if m == ID else np.concatenate([apply(m, p[..., :2]), p[..., 2:]], -1)

    def baseline(self):
        y, m = self.now().baseline(), self.get("m")
        return None if y is None or m[1] or m[2] else m[3] * y + m[5]

    def pfp(self, a): return self._out(self.now().pfp(a))
    point_from_proportion = pfp
    def get_start(self): return self._out(self.now().get_start())
    def get_end(self): return self._out(self.now().get_end())
    def get_color(self): return self.now().get_color()
    def __getitem__(self, i): return self.now()[i]

    def __getattr__(self, name):
        if name.startswith("_") or name in ("fn", "subs", "s", "tr", "born", "ons", "upd"):
            raise AttributeError(name)
        return getattr(self.now(), name)

    def _paint(self, k, v):
        self.put("look", _Look(self.get("look") + ((k, *v),)))
        return self

    def set_color(self, *a, **k): return self._paint("set_color", (a, k))
    def set_fill(self, *a, **k): return self._paint("set_fill", (a, k))
    def set_stroke(self, *a, **k): return self._paint("set_stroke", (a, k))
    def set_backstroke(self, *a, **k): return self._paint("set_backstroke", (a, k))


class _Look(tuple):
    """Styling calls for a Live, in order: (name, args, kwargs), or ("mix", e, calls) for part of the way into some."""


def _dress(val, look):
    if any(m.born != "live" for m in val.leaves()):
        val = val.copy()
    for k, a, kw in look:
        if k != "mix":
            getattr(val, k)(*a, **kw)
            continue
        ls, ks = val.leaves(), ("fill", "stroke", "sw", "back", "grad", "op")
        was = [[m.get(p) for p in ks] for m in ls]
        val = _dress(val, kw)
        for m, w in zip(ls, was):
            for p, x in zip(ks, w):
                m.s[p] = _interp(x, m.get(p))(a)
    return val


def _same(a, b):
    if a is b:
        return True
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    return type(a) is type(b) and a == b


def live(fn):
    return Live(fn)


always_redraw = live


class _Now(Timed):
    def __init__(self): self.s, self.tr, self.born = {}, None, 0.0

    def get(self, k):
        v = CLOCK.t if CLOCK.t is not None else (CLOCK.scene.t if CLOCK.scene else 0.0)
        if CLOCK.dep is not None:
            CLOCK.dep.append((self, k, v))
        return v


_now = _Now()


def now():
    """Scene time in seconds, inside live() and updaters: for motion that never stops, e.g. rotate(now())."""
    return _now.get("t")
