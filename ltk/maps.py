"""Maps of the plane and mathematical objects: Warp (any map acting on anything drawn), domain coloring, fractals with deep zooms,
Fourier circles, implicit curves and regions, SVG, space-filling curves, tilings, dissections, circle packings.

One convention: a map is a function of an array of complex numbers, f = lambda z: z**2 (z.real and z.imag are x and y), and the
same f drives a Warp, a DomainColoring, an Orbit and a dot. Functions may read trackers. A plane= says whose coordinates z is in;
without one they are stage units. Everything is a pure function of the scene's time.

    python -m ltk.maps      self-check (a few seconds)"""
import inspect
import math
import re

import numpy as np

from .anim import own_time, Anim
from .geom import C, Geom, ID, L, M, Z, apply, inv, mul, scale_of
from .mob import (BLACK, BLUE, CLOCK, FRAME_HEIGHT, FRAME_WIDTH, PI, RED, TAU, TEAL, WHITE, YELLOW,
                  Group, Live, Mob, ValueTracker, color_gradient, freeze, live, pt, rgb, smooth)
from .shapes import Arrow, Axes, Circle, Dot, GlowDot, Polygon, Shape

__all__ = ["Warp", "Grid", "DomainColoring", "Fractal", "Mandelbrot", "Julia", "Newton", "Orbit", "fourier", "Epicycles", "SVG", "Implicit",
           "Region", "Contours", "Osculating", "LSystem", "color_along", "cut", "dissect", "pour", "Rearrange", "Penrose", "Apollonian"]


# ---------- coordinates
def _coords(plane):
    """Plane coordinates -> stage, as an affine; stage units when there is no plane."""
    if plane is None:
        return ID
    p = plane.c2p(np.array([0.0, 1, 0]), np.array([0.0, 0, 1]))
    (x, y), (a, c), (b, d) = p[0, :2], p[1, :2], p[2, :2]
    return float(a - x), float(b - x), float(c - y), float(d - y), float(x), float(y)


def _cx(p): return p[..., 0] + 1j * p[..., 1]
def _xy(z): return np.stack([z.real, z.imag], -1)


def _number(v, plane=None):
    """A tracker, a function, a mob (where it is on the plane) or a number -> complex."""
    if isinstance(v, Mob):
        return complex(_cx(apply(inv(_coords(plane)), v.get_center()[:2])))
    v = v() if callable(v) else v
    return complex(*v[:2]) if isinstance(v, (tuple, list, np.ndarray)) and np.ndim(v) else complex(v)


def _array(f):
    """f on arrays, whether or not it was written for them."""
    def g(z, *a):
        with np.errstate(all="ignore"):
            try:
                w = np.asarray(f(z, *a))
            except (TypeError, ValueError) as e:
                if "only" not in str(e) and "ambiguous" not in str(e):
                    raise
                w = np.array([f(complex(q), *a) for q in np.ravel(z)]).reshape(np.shape(z))
        return np.broadcast_to(w, np.shape(z))
    return g


def _as_map(f):
    """Anything that names a map -> (F(z, t), number of steps): a function of z, a homotopy (z, t), a 2x2 matrix, or a list of them."""
    if callable(f):
        need = [p for p in inspect.signature(f).parameters.values() if p.default is p.empty and p.kind in (0, 1)] if not isinstance(f, np.ufunc) else [0]
        F = _array(freeze(f))
        if len(need) >= 2:
            return F, 1
        return lambda z, t: z if t == 0 else F(z) if t == 1 else z + t * (F(z) - z), 1
    if isinstance(f, (list, tuple)) and any(callable(g) or np.ndim(g) == 2 for g in f):
        steps = [_as_map(g)[0] for g in f]

        def run(z, t):
            for i, g in enumerate(steps):
                if t > i:
                    z = g(z, min(t - i, 1.0))
            return z
        return run, len(steps)
    A = np.asarray(f, float)
    if A.shape != (2, 2):
        raise ValueError(f"a map is a function of z, a 2x2 matrix, or a list of these to do one after another; got {f!r}")
    (a, b), (c, d) = A
    p, q = complex(a + d, c - b) / 2, complex(a - d, c + b) / 2
    return lambda z, t: (1 - t + t * p) * z + t * q * np.conj(z), 1


# ---------- warping
def _bend(f, z, line, tol, box, depth=10):
    """Images of polylines laid end to end (line[i]: which one point i is on), with points added until every visible bend is smooth.
    Where the image still jumps after that (a pole, a branch cut), cut[i] says that the line stops at i."""
    w = f(z)
    cut = np.r_[line[1:] != line[:-1], True]
    todo = np.flatnonzero(~cut)
    x0, y0, x1, y1 = box
    for k in range(depth + 1):
        if not len(todo):
            break
        a, b = w[todo], w[todo + 1]
        zm = (z[todo] + z[todo + 1]) / 2
        wm = f(zm)
        with np.errstate(all="ignore"):
            seen = (np.minimum(a.real, b.real) < x1) & (np.maximum(a.real, b.real) > x0) & (np.minimum(a.imag, b.imag) < y1) & (np.maximum(a.imag, b.imag) > y0)
            seen |= (abs(wm.real - (x0 + x1) / 2) < (x1 - x0) / 2) & (abs(wm.imag - (y0 + y1) / 2) < (y1 - y0) / 2)
            bad = np.flatnonzero((seen | ~np.isfinite(a) | ~np.isfinite(b)) & ~(abs(wm - (a + b) / 2) <= tol))
        if not len(bad):
            break
        at = todo[bad]
        if k == depth:
            with np.errstate(all="ignore"):  # steep halves with the step; a jump stays whole in one of the halves
                size, half = abs(b - a)[bad], np.maximum(abs(wm - a), abs(b - wm))[bad]
                cut[at[~((size < 40 * tol) | (half < 0.8 * size))]] = True
            break
        z, w, line, cut = (np.insert(v, at + 1, x) for v, x in ((z, zm[bad]), (w, wm[bad]), (line, line[at]), (cut, False)))
        first = at + np.arange(len(at))
        todo = np.sort(np.concatenate([first, first + 1]))
    return z, w, line, cut


def _rigid(m): return isinstance(m, (Dot, GlowDot, Arrow))


class Warp(Live):
    """Warp(mob, f): anything drawn, under a map. f is a function of z (an array of complex numbers), a homotopy f(z, t), a 2x2 matrix,
    or a list of maps to do one after another. s.play(w.t.to(1)) carries it out (t is how far along; to(2) does the second in a list).
    Lines get points where they bend and break at poles; dots and arrows move without being bent. w.at(z) is where z is now.
    plane=: whose coordinates f works in (default: the first plane inside mob). to=: draw the image on another plane."""

    def __init__(self, mob, f, t=None, plane=None, to=None):
        inside = [m for m in mob.family() if isinstance(m, Axes)]
        F, self.steps = _as_map(f)
        self.src, self.F, self.to_plane = mob, F, to
        self.plane = plane if plane is not None else inside[0] if inside else None
        self.t = ValueTracker(0.0 if to is None else float(self.steps)) if t is None else t
        self._cut = {}
        super().__init__(self._build)

    def f(self, z):
        """The map as it stands now: plane coordinates to plane coordinates."""
        t = self.t() if callable(self.t) else self.t
        with np.errstate(all="ignore"):
            return np.asarray(self.F(np.asarray(z, complex), float(t)), complex)

    def at(self, z):
        """Where the point z (plane coordinates) is now, on stage. For arrays: (n, 3)."""
        z = _number(z, self.plane) if isinstance(z, (tuple, Mob)) or callable(z) else z
        p = apply(_coords(self.to_plane if self.to_plane is not None else self.plane), _xy(self.f(z)))
        return self._out(np.concatenate([p, np.zeros(p.shape[:-1] + (1,))], -1))

    def _points(self, g, m, step):
        """A leaf's outline on stage, cut finely enough to start from: (points, how many in each line, which lines are closed)."""
        key = (id(g), m, step)
        if key not in self._cut:
            if len(self._cut) > 4000:
                self._cut.clear()
            P, shut = [], []
            for c, closed in g.contours():
                c = apply(m, c)
                n = np.maximum(np.ceil(np.hypot(*np.diff(c, axis=0).T) / step), 1).astype(int)
                i = np.repeat(np.arange(len(n)), n)
                u = (np.arange(len(i)) - np.repeat(np.cumsum(n) - n, n)) / n[i]
                P.append(np.concatenate([c[i] + (c[i + 1] - c[i]) * u[:, None], c[-1:]]))
                shut.append(closed)
            self._cut[key] = _cx(np.concatenate(P)), [len(p) for p in P], shut, g
        return self._cut[key][:3]

    def _build(self):
        A = _coords(self.plane)
        B, Ai = A if self.to_plane is None else _coords(self.to_plane), inv(A)
        fr = CLOCK.scene.frame.get("m") if CLOCK.scene else ID
        k, parts, step = scale_of(fr), _parts(self.src), None

        def f(z):
            with np.errstate(all="ignore"):
                return _cx(apply(B, _xy(self.f(_cx(apply(Ai, _xy(z)))))))
        out, bent = [None] * len(parts), [i for i, (m, s, a) in enumerate(parts) if s.get("geom") is not None and not _rigid(m)]
        if bent:
            step = max(0.25 * min(k, 1.0), 0.02)
            cuts = [self._points(parts[i][1]["geom"], mul(parts[i][2], parts[i][1]["m"]), step) for i in bent]
            sizes, shut = [n for _, ns, _ in cuts for n in ns], [c for _, _, cs in cuts for c in cs]
            h, v = 0.6 * FRAME_WIDTH * k, 0.6 * FRAME_HEIGHT * k
            z, w, line, stop = _bend(f, np.concatenate([p for p, _, _ in cuts]), np.repeat(np.arange(len(sizes)), sizes), 0.003 * k,
                                     (fr[4] - h, fr[5] - v, fr[4] + h, fr[5] + v))
            ok = np.isfinite(w)
            w = np.where(ok, w, 0)
            pts, start = _xy(w / np.maximum(abs(w) / 3000, 1.0)), np.r_[True, stop[:-1]]
            start[1:] |= ~ok[:-1]
            at, j = np.searchsorted(line, np.arange(len(sizes) + 1)), 0
            for i, (_, ns, _) in zip(bent, cuts):
                lo, hi = at[j], at[j + len(ns)]
                V = np.where(start[lo:hi], M, L).astype(np.uint8)
                q, keep = pts[lo:hi], ok[lo:hi]
                if not keep.all():
                    q, V = q[keep], V[keep]
                    V[:1] = M
                else:
                    V = np.insert(V, [at[c + 1] - lo for c in range(j, j + len(ns)) if shut[c] and not stop[at[c]:at[c + 1] - 1].any()], Z)
                j += len(ns)
                if len(q) > 1:
                    out[i] = {**parts[i][1], "geom": Geom(q, V.tobytes(), True), "m": ID}
        solid = [i for i, (m, s, a) in enumerate(parts) if _rigid(m)]
        if solid:
            ends = [(m.get_start(), m.get_end()) if isinstance(m, Arrow) else (m.get_center(),) * 2 for m in (parts[i][0] for i in solid)]
            Q = np.array([[apply(parts[i][2], e[:2]) for e in p] for i, p in zip(solid, ends)])
            W = np.clip(np.nan_to_num(_xy(f(_cx(Q))), nan=1e4), -1e4, 1e4)
            for i, q, w in zip(solid, Q, W):
                m, s, a = parts[i]
                if isinstance(m, Arrow):
                    new = Arrow(w[0], w[1], **{**m._look, "buff": 0.0})
                    out[i] = {**s, "geom": new.s["geom"], "m": new.s["m"]}
                else:
                    out[i] = {**s, "m": mul((1.0, 0.0, 0.0, 1.0, *(float(x) for x in w[0] - q[0])), mul(a, s["m"]))}
        done = []
        for (m, _, _), s in zip(parts, out):
            if s is not None:
                new = Mob()
                new.s = s
                if hasattr(m, "falloff"):
                    new.falloff = m.falloff
                done.append(new)
        return Group(*done)


def _parts(mob, a=ID):
    """Everything drawn in mob: (leaf, its properties now, the placement of the live() it came from)."""
    out = []
    for m in mob.leaves():
        if isinstance(m, Live):
            out += _parts(m.now(), mul(a, m.get("m")))
        elif CLOCK.t is not None and not m.tr and not m.upd and m.born != "live":  # can't change
            out.append((m, {**m.DEF, **m.s}, a))
        else:
            out.append((m, {k: m.get(k) for k in m.DEF}, a))
    return out


def Grid(x_range=(-7, 7), y_range=(-4, 4), step=1.0, colors=(BLUE, YELLOW), plane=None, polar=False, minor=1, stroke_width=2.0):
    """A grid made to be warped: lines of constant y in the first color, constant x in the second (.h, .v; polar=True: .rings up to
    x_range[1] and .rays, colored by angle like DomainColoring), and `minor` faint lines between."""
    from .space import hue
    A, step = _coords(plane), step if isinstance(step, (tuple, list)) else (step, step)
    ln = lambda zs, **k: Shape(Geom.multiline([apply(A, _xy(np.asarray(z, complex))) for z in zs]), **{"stroke_width": stroke_width, **k})
    ticks = lambda a, b, s: s * np.arange(math.ceil(a / s - 1e-9), math.floor(b / s + 1e-9) + 1)
    if polar:
        R = x_range[1]
        ring = lambda r: r * np.exp(1j * np.linspace(0, TAU, 121))
        n = step[1] if step[1] > 1 else 24
        rings = ln([ring(r) for r in ticks(step[0], R, step[0])], color=WHITE)
        rays = Group(*[ln([[0, R * np.exp(1j * a)]], color=tuple(hue(a))) for a in TAU * np.arange(n) / n])
        g = Group(rays, rings)
        g.rings, g.rays = rings, rays
        return g
    (a, b), (c, d) = x_range[:2], y_range[:2]
    hs = lambda s: [[a + y * 1j, b + y * 1j] for y in ticks(c, d, s)]
    vs = lambda s: [[x + c * 1j, x + d * 1j] for x in ticks(a, b, s)]
    h, v = ln(hs(step[1]), color=colors[0]), ln(vs(step[0]), color=colors[1])
    g = Group(h, v)
    if minor:
        r = minor + 1
        g = Group(ln(hs(step[1] / r), color=colors[0], stroke_opacity=0.3, stroke_width=stroke_width / 2),
                  ln(vs(step[0] / r), color=colors[1], stroke_opacity=0.3, stroke_width=stroke_width / 2), h, v)
    g.h, g.v = h, v
    return g


# ---------- one function, on the processor and on the graphics card
class _Sym:
    """A value in a shader being written. Running f on one writes f in SkSL; the numbers in it (trackers too) become uniforms,
    so the program is compiled once however they change. kind: f real, c complex, b a condition."""

    def __init__(self, tape, code, kind): self.tape, self.code, self.kind = tape, code, kind

    def _new(self, code, kind):
        self.tape.lines.append(f"{dict(f='float', c='float2', b='bool')[kind]} v{len(self.tape.lines)} = {code};")
        return _Sym(self.tape, f"v{len(self.tape.lines) - 1}", kind)

    def _of(self, v):
        if isinstance(v, _Sym):
            return v
        if np.ndim(v):
            raise TypeError("an array")
        cx = isinstance(v, (complex, np.complexfloating))
        self.tape.nums.append(complex(v) if cx else float(v))
        return _Sym(self.tape, f"k{len(self.tape.nums) - 1}", "c" if cx else "f")

    @property
    def cx(self): return self.code if self.kind == "c" else f"float2({self.code}, 0)"

    def _two(self, op, a, b):
        a, b = self._of(a), self._of(b)
        if "c" not in (a.kind, b.kind):
            return self._new(f"{a.code} {op} {b.code}", "f")
        if op in "+-":
            return self._new(f"{a.cx} {op} {b.cx}", "c")
        if op == "*":
            return self._new(f"cmul({a.code}, {b.code})" if a.kind == b.kind else f"{a.code} * {b.code}", "c")
        return self._new(f"{a.code} / {b.code}" if b.kind == "f" else f"cdiv({a.cx}, {b.code})", "c")

    def __add__(self, o): return self._two("+", self, o)
    def __radd__(self, o): return self._two("+", o, self)
    def __sub__(self, o): return self._two("-", self, o)
    def __rsub__(self, o): return self._two("-", o, self)
    def __mul__(self, o): return self._two("*", self, o)
    def __rmul__(self, o): return self._two("*", o, self)
    def __truediv__(self, o): return self._two("/", self, o)
    def __rtruediv__(self, o): return self._two("/", o, self)
    def __neg__(self): return self._new(f"-{self.code}", self.kind)
    def __pos__(self): return self
    def __abs__(self): return self._new(f"{'length' if self.kind == 'c' else 'abs'}({self.code})", "f")

    def __pow__(self, n):
        if not isinstance(n, _Sym) and not isinstance(n, complex) and float(n) == int(n) and abs(n) <= 64:
            k, out, sq = abs(int(n)), None, self
            while k:
                if k & 1:
                    out = sq if out is None else out * sq
                k >>= 1
                if k:
                    sq = sq * sq
            return self._of(1.0) if out is None else 1.0 / out if n < 0 else out
        if self.kind == "f" and not isinstance(n, complex) and getattr(n, "kind", "f") == "f":
            return self._new(f"pow({self.code}, {self._of(n).code})", "f")
        return np.exp(self._of(n) * self._new(f"clog({self.cx})", "c"))

    def __rpow__(self, o): return np.exp(self * np.log(complex(o)))
    def _cmp(self, op, o): return self._new(f"{self.code} {op} {self._of(o).code}", "b")
    def __lt__(self, o): return self._cmp("<", o)
    def __gt__(self, o): return self._cmp(">", o)
    def __le__(self, o): return self._cmp("<=", o)
    def __ge__(self, o): return self._cmp(">=", o)
    def __and__(self, o): return self._cmp("&&", o)
    def __or__(self, o): return self._cmp("||", o)
    def __bool__(self): raise TypeError("a branch")

    @property
    def real(self): return self._new(f"{self.code}.x", "f") if self.kind == "c" else self

    @property
    def imag(self): return self._new(f"{self.code}.y", "f") if self.kind == "c" else self._of(0.0)

    def conjugate(self): return self._new(f"{self.code} * float2(1, -1)", "c") if self.kind == "c" else self
    conj = conjugate

    def _call(self, name, *a):
        a = [self._of(x) for x in a]
        if name in _OPS:
            return _OPS[name](*a)
        if a[0].kind == "c" and name in _CX:
            return self._new(f"{_CX[name]}({a[0].code})", "c")
        if all(x.kind == "f" for x in a) and name in _RE:
            return self._new(f"{_RE[name]}({', '.join(x.code for x in a)})", "f")
        raise TypeError(f"np.{name}")

    def __array_ufunc__(self, uf, method, *a, **k): return self._call(uf.__name__, *a)

    def __array_function__(self, fn, types, a, k):
        n = fn.__name__
        if n == "where":
            c, x, y = (self._of(v) for v in a)
            cx = "c" in (x.kind, y.kind)
            return self._new(f"{c.code} ? {x.cx if cx else x.code} : {y.cx if cx else y.code}", "c" if cx else "f")
        if n == "angle":
            return self._new(f"atan({a[0].cx}.y, {a[0].cx}.x)", "f")
        if n == "clip":
            return self._call("minimum", self._call("maximum", a[0], a[1]), a[2])
        if n in ("real", "imag"):
            return getattr(a[0], n)
        raise TypeError(f"np.{n}")


_OPS = {"add": lambda a, b: a + b, "subtract": lambda a, b: a - b, "multiply": lambda a, b: a * b, "divide": lambda a, b: a / b,
        "power": lambda a, b: a ** b, "negative": lambda a: -a, "absolute": abs, "conjugate": lambda a: a.conjugate(), "square": lambda a: a * a,
        "reciprocal": lambda a: 1.0 / a, "less": lambda a, b: a < b, "greater": lambda a, b: a > b, "positive": lambda a: a}
_CX = {n: "c" + n for n in "exp log sin cos tan sinh cosh tanh sqrt".split()}
_RE = {**{n: n for n in "exp log sin cos tan sqrt floor sign ceil".split()}, "sinh": "rsinh", "cosh": "rcosh", "tanh": "rtanh", "arctan": "atan",
       "arctan2": "atan", "arcsin": "asin", "arccos": "acos", "maximum": "max", "minimum": "min", "hypot": "rhypot", "remainder": "mod", "log2": "log2"}
_LIB = """
float rsinh(float x) { return (exp(x) - exp(-x)) / 2; }
float rcosh(float x) { return (exp(x) + exp(-x)) / 2; }
float rtanh(float x) { return 1 - 2 / (exp(2 * clamp(x, -20, 20)) + 1); }
float rhypot(float x, float y) { return length(float2(x, y)); }
float2 cmul(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
float2 cdiv(float2 a, float2 b) { return float2(dot(a, b), a.y * b.x - a.x * b.y) / dot(b, b); }
float2 cexp(float2 a) { return exp(a.x) * float2(cos(a.y), sin(a.y)); }
float2 clog(float2 a) { return float2(log(length(a)), atan(a.y, a.x)); }
float2 csqrt(float2 a) { float r = length(a); return float2(sqrt(max(r + a.x, 0) / 2), (a.y < 0 ? -1.0 : 1.0) * sqrt(max(r - a.x, 0) / 2)); }
float2 csinh(float2 a) { return float2(rsinh(a.x) * cos(a.y), rcosh(a.x) * sin(a.y)); }
float2 ccosh(float2 a) { return float2(rcosh(a.x) * cos(a.y), rsinh(a.x) * sin(a.y)); }
float2 ctanh(float2 a) { return cdiv(csinh(a), ccosh(a)); }
float2 csin(float2 a) { return float2(sin(a.x) * rcosh(a.y), cos(a.x) * rsinh(a.y)); }
float2 ccos(float2 a) { return float2(cos(a.x) * rcosh(a.y), -sin(a.x) * rsinh(a.y)); }
float2 ctan(float2 a) { return cdiv(csin(a), ccos(a)); }
float3 hue(float a, float l) { float3 k = mod(float3(0, 8, 4) + a * 1.9098593, 12.0);
  return l - .75 * min(l, 1 - l) * clamp(min(k - 3, 9 - k), -1, 1); }
"""


class _Tape:
    """f written out: .lines of SkSL ending in .out, and the .nums it uses right now."""

    def __init__(self, f, *args):
        self.lines, self.nums = [], []
        keep, CLOCK.dep = CLOCK.dep, None
        try:
            w = f(*[_Sym(self, a, k) for a, k in args])
            w = w if isinstance(w, _Sym) else _Sym(self, "", "f")._of(w)
        except TypeError as e:
            raise ValueError(f"this function can't run on the graphics card ({e}): write it with + - * / **, abs, .real .imag, np.where and "
                             f"np.{', '.join([*_CX, 'conj', 'angle', 'arctan2', 'minimum'])}, on z itself") from None
        finally:
            CLOCK.dep = keep
        self.out, self.body = w.cx, "\n".join(self.lines)

    def uniforms(self): return {f"k{i}": v for i, v in enumerate(self.nums)}


_programs = {}


class _Pixels(Mob):
    """A rectangle whose color is computed per pixel. Subclasses give code() (SkSL for `half4 color(float2 u)`, u from 0 to 1 with y up)
    and values() (uniforms, and images under names ending in _img)."""
    effect = None  # tells the painter to compare values() from frame to frame

    def _rect(self, x0, y0, x1, y1):
        self._shape(Geom.rect(x1 - x0, y1 - y0), WHITE, 1.0, 0)
        self.s["m"] = (1.0, 0.0, 0.0, 1.0, float(x0 + x1) / 2, float(y0 + y1) / 2)
        self.size = float(x1 - x0), float(y1 - y0)

    def paint(self, canvas, view):
        import skia
        vals, code, (w, h) = self.values(), self.code(), self.size
        kinds = {k: "shader" if k.endswith("_img") else "float2" if isinstance(v, complex) else f"float{len(v)}" if isinstance(v, tuple) else "float"
                 for k, v in vals.items()}
        src = "".join(f"uniform {t} {k};\n" for k, t in kinds.items()) + "uniform float4 _r;\n" + _LIB + code + \
              "half4 main(float2 q) { return color((q - _r.xy) / _r.zw); }"
        if src not in _programs:
            try:
                e = skia.RuntimeEffect.MakeForShader(src)
            except RuntimeError as err:
                raise ValueError(f"{type(self).__name__}: {err}") from None
            _programs[src] = getattr(e, "effect", e)
        b = skia.RuntimeEffectBuilder(_programs[src])
        for k, v in {**vals, "_r": (-w / 2, -h / 2, w, h)}.items():
            if k.endswith("_img"):
                b.setChild(k, v.makeRawShader(skia.TileMode.kClamp, skia.TileMode.kClamp, skia.SamplingOptions(skia.FilterMode.kNearest)))
            else:
                b.setUniform(k, [v.real, v.imag] if isinstance(v, complex) else list(v) if isinstance(v, tuple) else float(v))
        canvas.drawRect(skia.Rect.MakeLTRB(-w / 2, -h / 2, w / 2, h / 2), skia.Paint(Shader=b.makeShader(), AntiAlias=True))

    def _px(self):
        """The width of a 1080p pixel, as a fraction of this picture's width."""
        fr = CLOCK.scene.frame.get("m") if CLOCK.scene else ID
        return scale_of(fr) * FRAME_WIDTH / 1920 / (self.size[0] * max(abs(self.get("m")[0]), 1e-9))


class DomainColoring(_Pixels):
    """Every point z of the plane colored by f(z): the hue is its angle (red: positive, cyan: negative), each brightness ring a doubling
    of its size, so zeros are dark and poles are bright. The same f as Warp; it may read trackers.
    style="grid": the lines of a square grid pulled back instead (step=)."""

    def __init__(self, f, plane=None, x_range=None, y_range=None, style="hue", step=1.0, rings=1.0, opacity=None):
        super().__init__()
        self.f, self.style, self.step, self.rings = freeze(f), style, step, rings
        xr = tuple((x_range or (plane.x_range if plane is not None else (-FRAME_WIDTH / 2, FRAME_WIDTH / 2)))[:2])
        yr = tuple((y_range or (plane.y_range if plane is not None else (-FRAME_HEIGHT / 2, FRAME_HEIGHT / 2)))[:2])
        self.win = (float(xr[0]), float(yr[0]), float(xr[1] - xr[0]), float(yr[1] - yr[0]))
        self._rect(*apply(_coords(plane), np.array([(xr[0], yr[0]), (xr[1], yr[1])], float)).ravel())
        self._tape()
        if opacity is not None:
            self.set_opacity(opacity)

    def _tape(self): return _Tape(self.f, ("z", "c"))
    def values(self): return {**self._tape().uniforms(), "win": self.win, "px": self._px() * self.win[2], "st": float(self.step), "ring": float(self.rings)}

    def code(self):
        t = self._tape()
        look = """
  float a = atan(w.y, w.x), s = log2(length(w)), ds = max(length(dx), length(dy)) / length(w) * 1.4427 / max(px, 1e-9) * px;
  float saw = mix(fract(s), .5, smoothstep(.15, .6, ds)) - .5;
  float l = .46 + .3 * tanhish(s * .22) + ring * .13 * saw;
  return half4(half3(hue(a, clamp(l, .04, .96))), 1);""" if self.style == "hue" else """
  float2 g = abs(fract(w / st - .5) - .5) * st, d = max(float2(length(float2(dx.x, dy.x)), length(float2(dx.y, dy.y))), 1e-9);
  float2 on = mix(clamp(1.6 - g / d, 0, 1), float2(.22), smoothstep(.1, .4, d / st));
  return half4(half3(clamp(on.y * float3(.345, .769, .867) + on.x * float3(1, .9, .2), 0, 1)), 1);"""
        return f"""float2 F(float2 z) {{ {t.body} return {t.out}; }}
float tanhish(float x) {{ return x / sqrt(1 + x * x); }}
half4 color(float2 u) {{
  float2 z = win.xy + u * win.zw, w = F(z), dx = F(z + float2(px, 0)) - w, dy = F(z + float2(0, px)) - w;{look} }}
"""


# ---------- fractals
class _Win:
    """A window on the plane: center x, y and width w. Tweening between two of them zooms evenly, and what is zoomed into stays put."""
    __slots__ = ("x", "y", "w")

    def __init__(self, x, y, w): self.x, self.y, self.w = float(x), float(y), float(w)
    def __eq__(self, o): return isinstance(o, _Win) and (self.x, self.y, self.w) == (o.x, o.y, o.w)
    def __hash__(self): return hash((self.x, self.y, self.w))
    def __sub__(self, a): return _Zoom(a, self, 1.0)

    def __add__(self, z):
        a, b, e = z.a, z.b, z.e
        w = a.w * (b.w / a.w) ** e
        k = (w - b.w) / (a.w - b.w) if abs(a.w / b.w - 1) > 1e-9 else 1 - e
        return _Win(b.x + (a.x - b.x) * k, b.y + (a.y - b.y) * k, w)


class _Zoom:
    def __init__(self, a, b, e): self.a, self.b, self.e = a, b, e
    def __mul__(self, e): return _Zoom(self.a, self.b, e)


class _Windowed(_Pixels):
    """A picture of part of the complex plane, and that plane's coordinates: n2p, p2n, c2p, p2c follow the zoom."""
    DEF = {**Mob.DEF, "win": None}
    small = 1e-4

    def _place(self, center, span, width, height, plane):
        if plane is not None:
            (a, b), (c, d) = plane.x_range[:2], plane.y_range[:2]
            self._rect(*apply(_coords(plane), np.array([(a, c), (b, d)], float)).ravel())
            center, span = complex(a + b, c + d) / 2, b - a
        else:
            w = width or (height * FRAME_WIDTH / FRAME_HEIGHT if height else FRAME_WIDTH)
            h = height or w * FRAME_HEIGHT / FRAME_WIDTH
            self._rect(-w / 2, -h / 2, w / 2, h / 2)
        center = _number(center)
        self.s["win"] = _Win(center.real, center.imag, span)

    def zoom_to(self, center=None, span=1.0):
        """Look at the part of the plane around `center`, `span` wide: s.play(m.animate.zoom_to(-0.75 + 0.1j, 1e-6), run_time=10)."""
        if span < self.small:
            raise ValueError(f"{type(self).__name__} can zoom to a span of {self.small:g}, not {span:g}")
        w = self.get("win")
        c = complex(w.x, w.y) if center is None else _number(center)
        self.put("win", _Win(c.real, c.imag, span))
        return self

    @property
    def span(self): return self.get("win").w

    def c2p(self, x, y=0.0):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        v, k = self.get("win"), self.size[0]
        p = apply(self.get("m"), np.stack([(x - v.x) / v.w * k, (y - v.y) / v.w * k], -1))
        return np.concatenate([p, np.zeros(p.shape[:-1] + (1,))], -1)

    def n2p(self, z): return self.c2p(np.real(z), np.imag(z))

    def p2c(self, p):
        q, v = apply(inv(self.get("m")), pt(p)[:2]), self.get("win")
        return float(q[0] / self.size[0] * v.w + v.x), float(q[1] / self.size[0] * v.w + v.y)

    def p2n(self, p): return complex(*self.p2c(p))
    coords_to_point, number_to_point, point_to_coords, point_to_number = c2p, n2p, p2c, p2n

    def _frame(self):
        w = self.get("win")
        return {"off": (w.w, w.w * self.size[1] / self.size[0]), "ctr": (w.x, w.y), "px": self._px() * w.w}

    def orbit(self, z, n=30, **kw):
        """The path of a point under this picture's rule (z: a number, a tracker or a dot); see Orbit."""
        return Orbit(self._step(), z, n=n, plane=self, first=self._first, **kw)


_FIRE = ("#0b1530", "#1C758A", "#58C4DD", "#F4FBFF", "#F9D66B", "#CF5044", "#3a1030")


class Fractal(_Windowed):
    """Iterate z -> f(z, c) and color each point by how soon it escapes; black never does. Mandelbrot(): each point is a c, starting from 0.
    Julia(c): each point is a z, and c is one number (a tracker, a function or a dot on a plane: Julia(lambda: m.p2n(dot))).
    m.animate.zoom_to(z, span) dives in, down to spans of 1e-12 for the Mandelbrot set. m.n2p(z) is where z is, and m.orbit(z) its path."""

    def __init__(self, f=None, julia=None, center=None, span=None, width=None, height=None, plane=None, colors=_FIRE, iters=None, inside=BLACK, bands=1.0):
        super().__init__()
        self.f, self.julia, self.iters, self.bands = freeze(f) if f else None, freeze(julia) if callable(julia) and not isinstance(julia, Mob) else julia, iters, bands
        self.small = 1e-12 if f is None and julia is None else 1e-4
        self.cols = tuple(sum((rgb(c) for c in (inside, *colors)), ()))
        self.nc = len(colors)
        self._place((-0.6 if f is None and julia is None else 0) if center is None else center, span or 5.4, width, height, plane)
        self._orb = None
        self._first = julia is not None
        if f:
            self._tape()

    def c(self): return _number(self.julia)
    def _tape(self): return _Tape(self.f, ("z", "c"), ("c", "c")) if self.f else None

    def _step(self):
        f = self.f or (lambda z, c: z * z + c)
        return (lambda z: f(z, self.c())) if self.julia is not None else (lambda z, c: f(z, c))

    def _limit(self):
        """Steps before a point counts as staying. Too few would paint slow escapers black, a shape that isn't there."""
        return self.iters or min(8000, int(300 + 120 * max(0.0, math.log2(4 / self.get("win").w))))

    def _degree(self):
        """How fast the rule grows far out (z^3: 3), which is what makes the colors run smoothly from one count to the next."""
        if not self.f:
            return 2.0
        with np.errstate(all="ignore"):
            d = math.log(max(abs(complex(self.f(1e9 + 0j, 0j))), 1.0)) / math.log(1e9)
        return round(d, 3) if 1.2 < d < 20 else 2.0

    def _deep(self): return self.f is None and self.julia is None and self.get("win").w < 0.02

    def values(self):
        w, n, t = self.get("win"), self._limit(), self._tape()
        v = {**self._frame(), "lim": float(n), "bands": float(self.bands), **{f"col{i}": self.cols[3 * i:3 * i + 3] for i in range(self.nc + 1)}, **(t.uniforms() if t else {})}
        if self.julia is not None:
            v["jc"] = self.c()
        if self._deep():
            n = 1024 * math.ceil(n / 1024)             # in blocks, so a zoom about one point computes few orbits
            if not self._orb or self._orb[0] != (w.x, w.y, n):
                self._orb = (w.x, w.y, n), *_reference(complex(w.x, w.y), n)
            v["orb_img"], v["len"] = self._orb[1:]
        return v

    def code(self):
        n = 256
        while n < self._limit():
            n *= 2
        t, jul, deep = self._tape(), self.julia is not None, self._deep()
        pal = "".join(f"  c += col{i + 1} * max(0.0, 1 - abs(mod(t - {i}.0 + {self.nc / 2}, {self.nc}.0) - {self.nc / 2}));\n" for i in range(self.nc))
        fetch = """float word(half4 b) { float4 v = floor(float4(b) * 255 + .5); float s = v.y >= 128 ? -1.0 : 1.0;
  return v.x == 0 ? 0 : s * ((s < 0 ? v.y - 128 : v.y) / 128 + v.z / 32768 + v.w / 8388608) * exp2(v.x - 127); }
float2 ref(float m) { float r = floor(m / 1024), k = (m - r * 1024) * 2;
  return float2(word(orb_img.eval(float2(k + .5, r + .5))), word(orb_img.eval(float2(k + 1.5, r + .5)))); }
""" if deep else ""
        if deep:                                       # small steps d away from the exact orbit R of the center
            loop = f"""  float2 dc = (u - .5) * off, d = float2(0), z = float2(0), der = float2(0), R = float2(0); float m = 0;
  for (int i = 0; i < {n}; i++) {{ if (float(i) >= lim) break;
    der = 2 * cmul(z, der) + float2(1, 0);
    d = cmul(2 * R + d, d) + dc; m += 1; k += 1; R = ref(m); z = R + d;
    float r2 = dot(z, z); if (r2 > 1e5) {{ out_ = true; break; }}
    if (r2 < dot(d, d) || m >= len) {{ d = z; m = 0; R = float2(0); }} }}
"""
        else:
            step = f"{{ {t.body} z = {t.out}; }}" if t else "z = float2(z.x * z.x - z.y * z.y, 2 * z.x * z.y) + c;"
            grow = "" if t else "der = 2 * cmul(z, der)" + ("" if jul else " + float2(1, 0)") + "; "
            quick = "" if t or jul else """  float qx = c.x - .25, q = qx * qx + c.y * c.y;
  if (q * (q + qx) < .25 * c.y * c.y || dot(c + float2(1, 0), c + float2(1, 0)) < .0625) return half4(half3(col0), 1);
"""
            loop = f"""  float2 p = ctr + (u - .5) * off, z = {'p' if jul else 'float2(0)'}, c = {'jc' if jul else 'p'}, der = {'float2(1, 0)' if jul else 'float2(0)'};
{quick}  for (int i = 0; i < {n}; i++) {{ if (float(i) >= lim) break;
    {grow}{step} k += 1;
    if (dot(z, z) > 1e5) {{ out_ = true; break; }} }}
"""
        edge = "" if t else """  float rr = length(z), D = 2 * rr * log(rr) / max(length(der), 1e-30) / px;
  c = mix(c * .0, c, clamp(pow(D * .9, .5), 0, 1));
"""
        return fetch + f"""half4 color(float2 u) {{ float k = 0; bool out_ = false;
{loop}  if (!out_) return half4(half3(col0), 1);
  k += 1 - log2(max(log2(dot(z, z)) / 2, 1e-6)) / {math.log2(self._degree()):.6f} + 2.05;
  float t = bands * 1.25 * (sqrt(max(k, 1.0)) - 1.75); float3 c_ = float3(0);
{pal.replace('c +=', 'c_ +=')}{edge.replace('c = mix(c * .0, c,', 'c_ = mix(float3(0), c_,')}  return half4(half3(c_ * smoothstep(1.4, 5.0, k)), 1); }}
"""


def _reference(c, n):
    """The orbit of c as an image, 1024 steps a row, and its last index."""
    import skia
    zs, x, y, a, b = [0j], 0, 0, int(c.real * 2 ** 62) << 34, int(c.imag * 2 ** 62) << 34
    for _ in range(n):                                 # exact to 96 bits: rounding here would shift the whole picture when zoomed in
        x, y = ((x * x - y * y) >> 96) + a, ((x * y) >> 95) + b
        z = complex(x / 2 ** 96, y / 2 ** 96)
        if z.real * z.real + z.imag * z.imag > 4:
            break
        zs.append(z)
    zs = np.array(zs if len(zs) > 1 else [0j, 0j])
    v = np.zeros((max(2, math.ceil(len(zs) / 1024)) * 1024, 2))
    v[:len(zs)] = _xy(zs)
    size, e = np.frexp(np.abs(v))                      # a float as four bytes (power of two; sign and 23 bits): Skia clamps float images
    q = np.round(size * 2 ** 23)
    e, q = np.where(q >= 2 ** 23, e + 1, e) + 127, np.where(q >= 2 ** 23, 2 ** 22, q).astype(np.uint32)
    e = np.where((v == 0) | (e < 1), 0, e).astype(np.uint32)
    b = (e << 24 | (v < 0).astype(np.uint32) << 23 | q).byteswap().view(np.uint8).reshape(-1, 2048, 4)
    img = skia.Image.fromarray(np.ascontiguousarray(b), colorType=skia.kRGBA_8888_ColorType, alphaType=skia.AlphaType.kUnpremul_AlphaType)
    return img, float(len(zs) - 1)


def Mandelbrot(center=-0.6, span=5.4, **kw):
    """The Mandelbrot set; see Fractal. Mandelbrot(width=7, height=8) is a panel; f=lambda z, c: z**3 + c another rule."""
    return Fractal(center=center, span=span, **kw)


def Julia(c, span=4.6, **kw):
    """The Julia set of z^2 + c; c may be a tracker, a function or a mob. See Fractal."""
    return Fractal(julia=c, span=span, **kw)


class Newton(_Windowed):
    """Newton's method started from every point of the plane, colored by the root it ends at (darker: more steps).
    roots: numbers, trackers, functions or dots (their place on `plane`), so they can be dragged while it plays."""

    def __init__(self, roots, colors=None, center=0, span=6.0, width=None, height=None, plane=None, steps=40):
        super().__init__()
        self.roots, self.on = [freeze(r) if callable(r) and not isinstance(r, Mob) else r for r in roots], plane
        self.cols = [rgb(c) for c in (colors or ["#29ABCA", "#CF5044", "#E1A158", "#49A88F", "#9A72AC", "#699C52", "#C55F73", "#888888"])[:len(roots)]]
        self.steps, self._first = steps, True
        self._place(center, span, width, height, plane)

    def root(self, i): return _number(self.roots[i], self.on or self)

    def _step(self):
        def f(z):
            r = [self.root(i) for i in range(len(self.roots))]
            if min(abs(z - q) for q in r) < 1e-12:
                return z
            return z - 1 / sum(1 / (z - q) for q in r)
        return f

    def values(self):
        return {**self._frame(), **{f"r{i}": self.root(i) for i in range(len(self.roots))}, **{f"col{i}": c for i, c in enumerate(self.cols)}}

    def code(self):
        n = len(self.roots)
        near = "".join(f"  g = length(z - r{i}); if (g < best) {{ best = g; c = col{i}; }}\n" for i in range(n))
        return f"""half4 color(float2 u) {{ float2 z = ctr + (u - .5) * off, z0 = z; float k = 0, e = 1, last = 1;
  for (int i = 0; i < {self.steps}; i++) {{
    float2 s = {' + '.join(f'cdiv(float2(1, 0), z - r{i})' for i in range(n))}, d = cdiv(float2(1, 0), s);
    last = e; e = length(d); z -= d; k += 1; if (!(e > 1e-3)) break; }}
  float best = 1e9, g; float3 c = float3(0);
{near}  k -= clamp(log(e / 1e-3) / log(1e-3), 0, 1);
  c = best < .05 ? c * (.22 + .78 * exp(-.13 * max(k - 2, 0))) : float3(0);
  return half4(half3(c), 1); }}
"""


def Orbit(f, z0, n=30, plane=None, color=YELLOW, radius=0.07, stroke_width=2.0, first=True, dots=True):
    """The path of z0 under f, f(z0), f(f(z0)), ... as dots joined by lines, fading with age. f and z0 may read trackers; z0 may be a dot.
    With f(z, c) (as in Fractal) z0 is the c, and the path starts from 0."""
    two = not first
    f, z0 = freeze(f), freeze(z0) if callable(z0) and not isinstance(z0, Mob) else z0

    def build():
        c = _number(z0, plane)
        zs = [0j if two else c]
        for _ in range(int(n() if callable(n) else n)):
            z = f(zs[-1], c) if two else f(zs[-1])
            if not np.isfinite(z) or abs(z) > 1e3:
                break
            zs.append(complex(z))
        P = _xy(np.array(zs))
        P = plane.c2p(P[:, 0], P[:, 1])[:, :2] if plane is not None else P
        out = Group()
        if len(P) > 1:
            out.add(Shape(Geom.line(P), color=color, stroke_width=stroke_width, stroke_opacity=0.55))
        if dots:
            out.add(*[Dot(p, radius=radius * max(0.45, 1 - i / 40), color=WHITE if i == 0 else color, opacity=max(0.35, 1 - i / 60)) for i, p in enumerate(P)])
        return out.set_backstroke(BLACK, 3)
    return live(build)


# ---------- Fourier circles
def _outline(path, n):
    """n points evenly along one closed path: a mob (its longest outline), points, SVG path data, or a function on [0, 1]."""
    if callable(path) and not isinstance(path, Mob):
        z = _array(path)(np.arange(n) / n)
        return np.asarray(z, complex)
    if isinstance(path, np.ndarray) and np.iscomplexobj(path) and len(path) == n:
        return path
    if isinstance(path, str):
        path = SVG(path)
    if isinstance(path, Mob):
        lines = [apply(mul(a, s["m"]), c) for m, s, a in _parts(path) if s.get("geom") is not None for c, _ in s["geom"].contours()]
        p = max(lines, key=lambda c: np.hypot(*np.diff(c, axis=0).T).sum())
    else:
        p = np.asarray(path)
        p = _xy(p) if np.iscomplexobj(p) else np.array([pt(q)[:2] for q in p])
    if abs(p[0] - p[-1]).max() > 1e-9:
        p = np.concatenate([p, p[:1]])
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    a = np.arange(n) / n * d[-1]
    return np.interp(a, d, p[:, 0]) + 1j * np.interp(a, d, p[:, 1])


def fourier(path, n=50, samples=2048):
    """A closed path as a sum of c_k e^(2 pi i k t): (frequencies k, coefficients c_k), the constant first, then the n largest circles.
    path: a mob (its longest outline), points, SVG path data, or f(t) complex on [0, 1]."""
    c = np.fft.fft(_outline(path, samples)) / samples
    k = np.fft.fftfreq(samples, 1 / samples).round().astype(int)
    top = np.argsort(-abs(c[1:]), kind="stable")[:n] + 1
    return np.r_[0, k[top]], np.r_[c[0], c[top]]


class Epicycles(Group):
    """Circles riding on circles whose tip draws a path (see fourier). s.play(e.t.to(1, run_time=8, rate_func=linear)) goes round once.
    n may be a tracker: the drawing sharpens as circles are added. Parts: .circles .arms .trace .dot; e.tip() is the pen, e.ghost() the true path."""

    def __init__(self, path, n=50, t=None, color=BLUE, trace_color=YELLOW, stroke_width=4.0, arm_color=WHITE, most=300):
        self.t = ValueTracker(0.0) if t is None else t
        self.n = n if callable(n) else (lambda: n)
        self.path = _outline(path, 2048)
        self.freqs, self.coefs = fourier(self.path, most if callable(n) else n)
        s = np.arange(1201) / 1200
        waves = np.exp(1j * TAU * np.outer(s, self.freqs))

        def weights(): return np.clip(self.n() + 1 - np.arange(len(self.freqs)), 0, 1) * self.coefs

        def joints():
            return np.cumsum(weights() * np.exp(1j * TAU * self.freqs * self.t()))

        def circles():
            j, w = joints(), abs(weights())
            show = [i for i in range(1, len(j)) if w[i] > 0.012][:40]
            return [Circle(w[i], color=color, stroke_width=1.5, stroke_opacity=0.35 + 0.4 * min(1, w[i])).shift(j[i - 1]) for i in show]

        def trace():
            t = self.t()
            a, b = max(t - 1, 0.0), max(t, 1e-6)
            i = np.arange(math.ceil(a * 1200 + 1e-9), math.floor(b * 1200 - 1e-9) + 1)
            ends = np.exp(1j * TAU * np.outer([a, b], self.freqs)) @ weights()
            z = np.r_[ends[0], (waves[i % 1200] @ weights()), ends[1]]
            return Shape(Geom.line(_xy(z)), color=trace_color, stroke_width=stroke_width)
        self.joints = joints
        self.trace, self.circles = live(trace), live(circles)
        self.arms = live(lambda: Shape(Geom.line(_xy(joints()[: int(min(len(self.freqs), self.n() + 2))])), color=arm_color, stroke_width=2))
        self.dot = live(lambda: GlowDot(self.tip(), color=trace_color, radius=0.22))
        super().__init__(self.circles, self.arms, self.trace, self.dot)

    def tip(self): return pt(complex(self.joints()[-1]))
    def ghost(self, color="#666666", stroke_width=1.5): return Shape(Geom.line(_xy(np.r_[self.path, self.path[:1]])), color=color, stroke_width=stroke_width)


# ---------- SVG
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def _absolute(d):
    """SVG path data with every arc turned into cubics and every command absolute, so that Geom.svg reads it."""
    out, cur, start, last = [], 0j, 0j, None
    for cmd, args in re.findall(r"([MmLlHhVvCcSsQqTtAaZz])([^MmLlHhVvCcSsQqTtAaZz]*)", d):
        u, o = cmd.upper(), cmd.islower()
        if u == "Z":
            out.append("Z")
            cur = start
            continue
        if u == "A":
            v = [float(x) for a in re.findall(rf"({_NUM})[\s,]*({_NUM})[\s,]*({_NUM})[\s,]*([01])[\s,]*([01])[\s,]*({_NUM})[\s,]*({_NUM})", args) for x in a]
        else:
            v = [float(x) for x in re.findall(_NUM, args)]
        n = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7}[u]
        for i in range(0, len(v) - n + 1, n):
            a, base = v[i:i + n], cur if o else 0j
            if u == "H":
                q, name = [a[0] + base.real + 1j * cur.imag], "L"
            elif u == "V":
                q, name = [cur.real + 1j * (a[0] + base.imag)], "L"
            elif u == "A":
                q, name = _arc(cur, *a[:5], complex(a[5], a[6]) + base), "C"
            else:
                q, name = [complex(a[j], a[j + 1]) + base for j in range(0, n, 2)], "L" if u == "M" and i else u
            if name == "M":
                start = q[0]
            if q:
                out.append(name + " ".join(f"{z.real!r} {z.imag!r}" for z in q))
                cur = q[-1]
    return "".join(out)


def _arc(p, rx, ry, turn, large, sweep, q):
    """An SVG elliptical arc as cubic control points."""
    rx, ry, w = abs(rx), abs(ry), np.exp(1j * math.radians(turn))
    if not rx or not ry or p == q:
        return [p, q, q]
    f = lambda z: (z / w).real / rx + 1j * (z / w).imag / ry
    a, b = f(p), f(q)
    h = abs(b - a) / 2
    k = max(h, 1.0)
    c = (a + b) / 2 + (1j if bool(large) != bool(sweep) else -1j) * (b - a) / (2 * h) * math.sqrt(max(k * k - h * h, 0))
    s, e = np.angle(a - c), np.angle(b - c)
    d = (e - s) % TAU if sweep else -((s - e) % TAU)
    m = max(1, math.ceil(abs(d) / (PI / 2) - 1e-9))
    g, out = 4 / 3 * math.tan(d / m / 4), []
    for i in range(m):
        t0, t1 = s + d * i / m, s + d * (i + 1) / m
        u, v = np.exp(1j * t0), np.exp(1j * t1)
        for z in (u + 1j * g * u, v - 1j * g * v, v):
            z = c + k * z
            out.append(complex((z.real * rx + 1j * z.imag * ry) * w))
    out[-1] = q
    return out


def SVG(src, height=5.0, color=None, stroke_width=2.0, fill_opacity=None):
    """A drawing from an .svg file, SVG text, or just path data ("M0 0 L..."): a Group with one shape per path, in its own colors
    unless color= is given. Works with ShowCreation, Transform, Warp, Epicycles."""
    import os
    import xml.etree.ElementTree as ET
    text = open(src).read() if len(src) < 1000 and os.path.exists(src) else src
    if "<" not in text:
        if not re.match(r"\s*[Mm][\s\d.+-]", text):
            raise FileNotFoundError(f"no SVG file {src!r} (and it isn't path data, which starts with M)")
        text = f'<svg><path d="{text}" fill="none" stroke="#fff"/></svg>'
    out = Group()

    def color_of(v):
        v = (v or "").strip()
        m = re.match(r"rgb\(([^)]*)\)", v)
        if m:
            return tuple(float(x) / 255 for x in re.findall(_NUM, m[1])[:3])
        v = {"black": "#000000", "white": "#ffffff", "red": "#FC6255", "blue": "#58C4DD", "green": "#83C167", "yellow": "#FFFF00"}.get(v, v)
        try:
            return rgb(v)
        except ValueError:
            return WHITE

    def walk(e, m, st):
        tag = e.tag.split("}")[-1]
        if tag in ("defs", "clipPath", "mask", "metadata", "title", "style", "symbol"):
            return
        own = {k: v for k, v in e.attrib.items() if k in ("fill", "stroke", "stroke-width", "fill-rule")}
        own.update(re.findall(r"([\w-]+)\s*:\s*([^;]+)", e.get("style", "")))
        st = {**st, **own}
        for name, args in re.findall(r"(\w+)\s*\(([^)]*)\)", e.get("transform", "")):
            v = [float(x) for x in re.findall(_NUM, args)]
            if name == "matrix":
                k = (v[0], v[2], v[1], v[3], v[4], v[5])
            elif name == "translate":
                k = (1, 0, 0, 1, v[0], v[1] if len(v) > 1 else 0)
            elif name == "scale":
                k = (v[0], 0, 0, v[-1], 0, 0)
            elif name == "rotate":
                c, s = math.cos(math.radians(v[0])), math.sin(math.radians(v[0]))
                x, y = v[1:3] if len(v) > 2 else (0, 0)
                k = (c, -s, s, c, x - c * x + s * y, y - s * x - c * y)
            else:
                continue
            m = mul(m, k)
        num = lambda k, d=0.0: float(re.findall(_NUM, e.get(k, str(d)))[0])
        g = None
        if tag == "path" and e.get("d"):
            g = Geom.svg(_absolute(e.get("d")))
        elif tag in ("circle", "ellipse"):
            rx, ry = (num("r"),) * 2 if tag == "circle" else (num("rx"), num("ry"))
            g = Geom.arc(0, TAU, rx=rx, ry=ry, close=True)
            g = Geom(g.pts + [num("cx"), num("cy")], g.verbs)
        elif tag == "rect":
            g = Geom.rect(num("width"), num("height"), num("rx"))
            g = Geom(g.pts + [num("x") + num("width") / 2, num("y") + num("height") / 2], g.verbs)
        elif tag in ("polygon", "polyline"):
            v = np.array(re.findall(_NUM, e.get("points", "")), float).reshape(-1, 2)
            g = Geom.line(v, tag == "polygon")
        elif tag == "line":
            g = Geom.line([[num("x1"), num("y1")], [num("x2"), num("y2")]])
        if g is not None and len(g.pts) > 1:
            fill, stroke = st.get("fill", "#000"), st.get("stroke", "none")
            g = Geom(apply(m, g.pts) * [1, -1], g.verbs, st.get("fill-rule") == "evenodd")
            s = Mob()._shape(g, WHITE, 0, 0)
            if fill != "none":
                s.set_fill(color or color_of(fill), 1.0 if fill_opacity is None else fill_opacity)
            if stroke != "none" or fill == "none":
                s.set_stroke(color or color_of(stroke), stroke_width)
            out.add(s)
        for c in e:
            walk(c, m, st)
    walk(ET.fromstring(text), ID, {})
    if not len(out):
        raise ValueError("nothing to draw in this SVG")
    if not color and all(max(m.get("fill") or (1,)) and sum((m.get("fill") or m.get("stroke"))[:3]) < 0.2 for m in out):
        out.set_color(WHITE)  # black line art on a black stage
    k = height / max(out.get_height(), 0.6 * out.get_width(), 1e-9)
    return out.scale(k).center()


# ---------- curves given by equations
_CELL = {1: "da", 2: "ab", 3: "db", 4: "bc", 6: "ac", 7: "dc", 8: "cd", 9: "ca", 11: "cb", 12: "bd", 13: "ba", 14: "ad"}


def _level(f, xr, yr, nx, ny, level=0.0, F=None, close=None):
    """The curve f(x, y) = level as polylines [(points (n, 2), closed)], f > level on its left; vertices solved for on f itself.
    close=-inf puts a wall around the frame, so that the region f < level gets a closed outline."""
    x, y = np.linspace(*xr, nx), np.linspace(*yr, ny)
    if F is None:
        F = f(*np.meshgrid(x, y))
    if close is not None:
        ex, ey = (x[1] - x[0]) * 1e-6, (y[1] - y[0]) * 1e-6
        x, y = np.r_[x[0] - ex, x, x[-1] + ex], np.r_[y[0] - ey, y, y[-1] + ey]
        F = np.pad(np.nan_to_num(F, nan=1e30, posinf=1e30, neginf=-1e30), 1, constant_values=1e30)
        nx, ny = nx + 2, ny + 2
    G = F - level
    with np.errstate(all="ignore"):
        up = G < 0
    ok = np.isfinite(G)
    ok = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]
    case = (up[:-1, :-1] * 1 + up[:-1, 1:] * 2 + up[1:, 1:] * 4 + up[1:, :-1] * 8) * ok
    J, I = np.nonzero((case > 0) & (case < 15))
    if not len(J):
        return []
    H = ny * (nx - 1)                                  # edges: a bottom, b right, c top, d left
    edge = {"a": J * (nx - 1) + I, "c": (J + 1) * (nx - 1) + I, "d": H + J * nx + I, "b": H + J * nx + I + 1}
    case, pairs = case[J, I], []
    for k in np.unique(case):
        w = np.flatnonzero(case == k)
        if k in (5, 10):
            mid = (G[J[w], I[w]] + G[J[w] + 1, I[w]] + G[J[w], I[w] + 1] + G[J[w] + 1, I[w] + 1]) < 0
            joined, apart = (("ba", "dc"), ("da", "bc")) if k == 5 else (("ad", "cb"), ("ab", "cd"))
            for sel, ps in ((w[mid], joined), (w[~mid], apart)):
                pairs += [np.stack([edge[p[0]][sel], edge[p[1]][sel]], 1) for p in ps]
        else:
            p = _CELL[int(k)]
            pairs.append(np.stack([edge[p[0]][w], edge[p[1]][w]], 1))
    E, idx = np.unique(np.concatenate(pairs), return_inverse=True)
    idx = idx.reshape(-1, 2)
    hor = E < H
    j0 = np.where(hor, E // (nx - 1), (E - H) // nx)
    i0 = np.where(hor, E % (nx - 1), (E - H) % nx)
    j1, i1 = j0 + ~hor, i0 + hor
    x0, y0, x1, y1, g0, g1 = x[i0], y[j0], x[i1], y[j1], G[j0, i0], G[j1, i1]
    wall = (abs(g0) > 1e29) | (abs(g1) > 1e29)
    lo, hi = np.zeros(len(E)), np.ones(len(E))
    a, b = np.where(wall, np.sign(g0), g0), np.where(wall, np.sign(g1), g1)
    with np.errstate(all="ignore"):
        u = np.where(wall, 0.5, np.clip(a / (a - b), 0.001, 0.999))
        for _ in range(3):                             # bracketed secant steps on f itself
            g = f(x0 + (x1 - x0) * u, y0 + (y1 - y0) * u) - level
            same = np.sign(g) == np.sign(a)
            lo, a = np.where(same, u, lo), np.where(same, g, a)
            hi, b = np.where(same, hi, u), np.where(same, b, g)
            u = np.where(wall, 0.5, lo + (hi - lo) * np.clip(a / np.where(a == b, 1, a - b), 0, 1))
        pole = ~wall & (abs(g) > 1.01 * np.maximum(abs(g0), abs(g1)))
    P = np.stack([x0 + (x1 - x0) * u, y0 + (y1 - y0) * u], 1)
    nxt = {}
    for p, q in idx.tolist():
        if not (pole[p] or pole[q]):
            nxt[p] = q
    out, heads = [], set(nxt) - set(nxt.values())
    for h in [*heads, *nxt]:
        if h not in nxt:
            continue
        run = [h]
        while run[-1] in nxt:
            run.append(nxt.pop(run[-1]))
        shut = run[0] == run[-1] and len(run) > 2
        if len(run) > 1:
            out.append((P[run], shut))
    return out


def _xyf(f):
    def g(x, y):
        with np.errstate(all="ignore"):
            return np.broadcast_to(np.asarray(f(x, y), float), np.shape(x))
    return g


def _span(plane, x_range, y_range, n):
    xr = tuple((x_range or (plane.x_range if plane is not None else (-FRAME_WIDTH / 2, FRAME_WIDTH / 2)))[:2])
    yr = tuple((y_range or (plane.y_range if plane is not None else (-FRAME_HEIGHT / 2, FRAME_HEIGHT / 2)))[:2])
    a, b = _coords(plane)[0], _coords(plane)[3]
    r = abs((yr[1] - yr[0]) * b / ((xr[1] - xr[0]) * a))
    return xr, yr, max(8, n), max(8, round(n * r))


def _line_geom(lines, A):
    pts, verbs = [], b""
    for p, shut in lines:
        pts.append(apply(A, p))
        verbs += bytes([M]) + bytes([L]) * (len(p) - 1) + (bytes([Z]) if shut else b"")
    return Geom(np.concatenate(pts), verbs, True) if pts else Geom(np.zeros((2, 2)) + 1e4, bytes([M, L]))


def Implicit(f, plane=None, level=0.0, color=YELLOW, stroke_width=3.0, n=160, x_range=None, y_range=None):
    """The curve f(x, y) = level, for any f on arrays: Implicit(lambda x, y: x**2 + y**2 - r()**2, plane). Follows trackers, splits and joins."""
    f = _xyf(freeze(f))

    def build():
        lines = _level(f, *_span(plane, x_range, y_range, n), level() if callable(level) else level)
        return Shape(_line_geom(lines, _coords(plane)), color=color, stroke_width=stroke_width)
    return live(build)


def Region(f, plane=None, color=BLUE, opacity=0.35, n=240, x_range=None, y_range=None):
    """Where f(x, y) < 0, filled: the inside of Implicit(f). np.maximum(f, g) is where both hold, np.minimum(f, g) where either does."""
    f = _xyf(freeze(f))

    def build():
        lines = _level(f, *_span(plane, x_range, y_range, n), 0.0, close=True)
        return Shape(_line_geom(lines, _coords(plane)), color=color, fill_opacity=opacity, stroke_width=0)
    return live(build)


def Contours(f, plane=None, levels=12, colors=("#1C758A", "#58C4DD", "#FFFFFF"), stroke_width=2.0, n=140, x_range=None, y_range=None):
    """Level curves of f(x, y), colored from low to high. levels: how many, or a list of values (then .now()[i] is the i-th)."""
    f = _xyf(freeze(f))

    def build():
        xr, yr, nx, ny = _span(plane, x_range, y_range, n)
        F = f(*np.meshgrid(np.linspace(*xr, nx), np.linspace(*yr, ny)))
        if np.ndim(levels):
            ls = levels
        else:
            a, b = np.nanpercentile(F[np.isfinite(F)], [1, 99])
            ls = np.linspace(a, b, levels + 2)[1:-1]
        A = _coords(plane)
        return [Shape(_line_geom(_level(f, xr, yr, nx, ny, v, F), A), color=c, stroke_width=stroke_width) for v, c in zip(ls, color_gradient(colors, len(ls)))]
    return live(build)


def Osculating(f, x, plane=None, color=TEAL, stroke_width=2.5, h=1e-3, biggest=200.0):
    """The circle that fits a curve best at one point (same place, slope and bend). f: a function y = f(x), or z(t) complex; x: number or tracker."""
    f = freeze(f)

    def build():
        t = x() if callable(x) else x
        A = _coords(plane)
        w = [f(t + d) for d in (-h, 0, h)]
        if not any(isinstance(v, (complex, np.complexfloating)) for v in w):
            w = [complex(t + d, v) for d, v in zip((-h, 0, h), w)]
        a, b, c = (complex(_cx(apply(A, _xy(np.asarray(v, complex))))) for v in w)
        d1, d2 = (c - a) / 2, a - 2 * b + c
        k = (d1.conjugate() * d2).imag / abs(d1) ** 3
        if abs(k) < 1 / biggest:
            u = d1 / abs(d1) * 20
            return Shape(Geom.line(_xy(np.array([b - u, b + u]))), color=color, stroke_width=stroke_width)
        return Circle(1 / abs(k), color=color, stroke_width=stroke_width).shift(b + 1j * d1 / abs(d1) / k)
    return live(build)


# ---------- curves by rewriting
_SYSTEMS = {  # axiom, rules, angle in degrees; capitals A-H draw a step unless they are listed as silent
    "hilbert": ("X", {"X": "-YF+XFX+FY-", "Y": "+XF-YFY-FX+"}, 90),
    "peano": ("X", {"X": "XFYFX+F+YFXFY-F-XFYFX", "Y": "YFXFY-F-XFYFX+F+YFXFY"}, 90),
    "gosper": ("A", {"A": "A-B--B+A++AA+B-", "B": "+A-BB--B-A++A+B"}, 60),
    "dragon": ("FX", {"X": "X+YF+", "Y": "-FX-Y"}, 90),
    "koch": ("F", {"F": "F+F--F+F"}, 60),
    "snowflake": ("F--F--F", {"F": "F+F--F+F"}, 60),
    "sierpinski": ("A", {"A": "B-A-B", "B": "A+B+A"}, 60),
    "levy": ("F", {"F": "+F--F+"}, 45),
    "square": ("F+F+F+F", {"F": "F+F-F-FF+F+F-F"}, 90),
}


def LSystem(name, order=4, height=6.0, rules=None, angle=90, color=BLUE, stroke_width=3.0):
    """A curve grown by rewriting: "hilbert" "peano" "gosper" "dragon" "koch" "snowflake" "sierpinski" "levy" "square", or your own axiom with
    rules={"F": "F+F--F+F"}, angle=60 (F and A-H step forward, + - turn, other letters only rewrite). Orders morph into each other."""
    if rules is None:
        if name not in _SYSTEMS:
            raise KeyError(f"no curve {name!r}; there are {', '.join(_SYSTEMS)}, or give rules=")
        s, rules, angle = _SYSTEMS[name]
    else:
        s = name
    for _ in range(order):
        s = "".join(rules.get(c, c) for c in s)
        if len(s) > 4_000_000:
            raise ValueError(f"order {order} is more than this can draw: try {order - 2}")
    ch = np.frombuffer(s.encode(), np.uint8)
    turn = np.cumsum((ch == ord("+")).astype(int) - (ch == ord("-")))
    go = (ch == ord("F")) | ((ch >= ord("A")) & (ch <= ord("H")))
    z = np.r_[0, np.cumsum(np.exp(1j * math.radians(angle) * turn[go]))]
    if name == "levy" or name == "dragon":
        z = z / z[-1] if abs(z[-1]) > 1e-9 else z       # orders share their ends
    g = Shape(Geom.line(_xy(z)), color=color, stroke_width=stroke_width)
    k = min(height / max(g.get_height(), 1e-9), 13.4 / max(g.get_width(), 1e-9))
    return g.scale(k).center()


def color_along(curve, colors=(BLUE, TEAL, YELLOW, RED), n=96):
    """A curve cut into n lengths, colored along the way (so ShowCreation(..., lag_ratio=1) draws it end to end)."""
    m = curve.leaves()[0]
    c = apply(m.get("m"), m.get("geom").contours()[0][0])
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    out, sw = Group(), m.get("sw")
    for a, b, col in zip(np.arange(n) / n * d[-1], np.arange(1, n + 1) / n * d[-1], color_gradient(list(colors), n)):
        i, j = np.searchsorted(d, [a, b], "right")
        ends = [[np.interp(v, d, c[:, 0]), np.interp(v, d, c[:, 1])] for v in (a, b)]
        s = Shape(Geom.line(np.concatenate([ends[:1], c[i:j][(d[i:j] > a) & (d[i:j] < b)], ends[1:]])), color=col, stroke_width=sw)
        s.s["cap"] = 1.0
        out.add(s)
    return out


# ---------- cutting and rearranging
def _area(z): return 0.5 * float(np.sum((np.conj(z) * np.roll(z, -1)).imag))


def _half(z, p, q):
    """The part of polygon z to the left of the line from p to q."""
    side = ((z - p) * np.conj(q - p)).imag / abs(q - p)
    out = []
    for i in range(len(z)):
        j = (i + 1) % len(z)
        if side[i] >= -1e-9:
            out.append(z[i])
        if (side[i] > 1e-9 and side[j] < -1e-9) or (side[i] < -1e-9 and side[j] > 1e-9):
            out.append(z[i] + (z[j] - z[i]) * side[i] / (side[i] - side[j]))
    out = np.array(out, complex)
    if len(out) > 1:
        out = out[abs(out - np.roll(out, 1)) > 1e-7]
    return out


def _clip_to(z, cell):
    """Convex cell (counterclockwise) intersected with z."""
    for p, q in zip(cell, np.roll(cell, -1)):
        z = _half(z, p, q)
        if len(z) < 3:
            return z
    return z


def _verts(m):
    """A polygon's corners on stage, counterclockwise."""
    m = m.leaves()[0]
    c = apply(m.get("m"), m.get("geom").contours()[0][0])
    z = _cx(c[:-1] if abs(c[0] - c[-1]).max() < 1e-9 else c)
    return z if _area(z) > 0 else z[::-1]


def _poly_like(z, m):
    g = Polygon(_xy(z))
    for k in ("fill", "stroke", "sw", "op"):
        g.s[k] = m.get(k)
    return g


def cut(shape, a, b):
    """Cut a polygon, or every piece of a group, along the line through points a and b: a Group of the pieces (same look, same place)."""
    p, q, out = _cx(pt(a)[:2]), _cx(pt(b)[:2]), Group()
    for m in shape.leaves():
        z = _verts(m)
        parts = [w for w in (_half(z, p, q), _half(z, q, p)) if len(w) > 2 and abs(_area(w)) > 1e-6]
        out.add(*[_poly_like(w, m) for w in parts])
    return out


def _triangles(z):
    """Ear clipping."""
    z, out = list(z), []
    cross = lambda a, b, c: ((b - a).conjugate() * (c - a)).imag
    while len(z) > 3:
        for i in range(len(z)):
            a, b, c = z[i - 1], z[i], z[(i + 1) % len(z)]
            if cross(a, b, c) > 1e-12 and not any(min(cross(a, b, p), cross(b, c, p), cross(c, a, p)) > 1e-12 for p in z if p not in (a, b, c)):
                out.append(np.array([a, b, c]))
                z.pop(i)
                break
        else:
            z.pop(0)
    return [*out, np.array(z)]


def _to_strip(z, w):
    """Cut polygon z and move the pieces, without turning any over, into a rectangle w wide: [(piece there, turn, move)], there = turn * here + move."""
    out, y = [], 0.0
    n = len(z)
    square = n == 4 and all(abs(((z[i - 1] - z[i]) * np.conj(z[(i + 1) % 4] - z[i])).real) < 1e-7 for i in range(4))
    for t in [z] if square else _triangles(z):
        side = [abs(t[(i + 1) % len(t)] - t[i]) for i in range(len(t))]
        i = int(np.argmax(side))
        b, r = side[i], np.conj(t[(i + 1) % len(t)] - t[i]) / side[i]
        ps = [(r * (t - t[i]), r, -r * t[i])]
        big = 1e3

        def move(ps, cells):
            new = []
            for p, u, v in ps:
                for cell, a, c in cells:
                    q = _clip_to(p, np.array(cell, complex))
                    if len(q) > 2 and _area(q) > 1e-7:
                        new.append((a * q + c, a * u, a * v + c))
            return new
        box = lambda x0, y0, x1, y1: [x0 + 1j * y0, x1 + 1j * y0, x1 + 1j * y1, x0 + 1j * y1]
        if square:
            h = side[(i + 1) % 4]
        else:
            top = ps[0][0][(i + 2) % 3]
            h = top.imag / 2
            ps = move(ps, [(box(-big, 0, big, h), 1, 0), (box(-big, h, top.real, big), -1, 2 * (top.real / 2 + 1j * h)),
                           (box(top.real, h, big, big), -1, 2 * ((top.real + b) / 2 + 1j * h))])
        while b >= 2 * w - 1e-9 and b > w + 1e-9:
            ps = move(ps, [(box(-big, -big, b / 2, big), 1, 0), (box(b / 2, -big, big, big), 1, -b / 2 + 1j * h)])
            b, h = b / 2, 2 * h
        while b < w - 1e-9:
            ps = move(ps, [(box(-big, -big, big, h / 2), 1, 0), (box(-big, h / 2, big, big), 1, b - 1j * h / 2)])
            b, h = 2 * b, h / 2
        if b > w + 1e-9:                               # the slide: a cut along a slope turns b x h into w x d
            d = b * h / w
            under = lambda x0, x1: [x0 - 1j * big, x1 - 1j * big, x1 + 1j * d * (1 - x1 / b), x0 + 1j * d * (1 - x0 / b)]
            ps = move(ps, [(under(-1, w), 1, 0), (under(w, b + 1), 1, -w + 1j * h),
                           ([b + 1 - 1j * d / b, b + 1 + 1j * big, -1 + 1j * big, -1 + 1j * d * (1 + 1 / b)], 1, -(b - w) + 1j * (d - h))])
            h = d
        out += [(p + 1j * y, u, v + 1j * y) for p, u, v in ps]
        y += h
    return out


def _together(cuts):
    """Neighbors that make the same journey become one piece: [(piece in a, turn, move)]."""
    import skia
    trips = {}
    for k, (u, v), (r, t) in cuts:
        turn, z = u / r, (k - v) / u
        move = (v - t) / r
        trips.setdefault((round(turn.real, 5), round(turn.imag, 5), round(move.real, 4), round(move.imag, 4)), []).append((z, turn, move))
    out = []
    for ps in trips.values():
        if len(ps) == 1:
            out += ps
            continue
        path = skia.Path()
        for z, _, _ in ps:
            fat = z + 1e-5 * (z - z.mean())            # so that shared edges overlap
            path = skia.Op(path, Geom.line(_xy(fat), True).path, skia.PathOp.kUnion_PathOp)
        whole = [_cx(c[:-1]) for c, _ in _read(path).contours()]
        whole = [_tidy(z if _area(z) > 0 else z[::-1]) for z in whole if abs(_area(z)) > 1e-7]
        out += [(z, *ps[0][1:]) for z in whole] if abs(sum(map(_area, whole)) / sum(_area(z) for z, _, _ in ps) - 1) < 1e-3 else ps
    return out


def _read(path):
    P, V = [], []
    for verb, pts in path:
        if verb == path.kMove_Verb or verb == path.kLine_Verb:
            V.append(M if verb == path.kMove_Verb else L)
            P.append((pts[-1].x(), pts[-1].y()))
        elif verb == path.kClose_Verb:
            V.append(Z)
    return Geom(P, bytes(V))


def _tidy(z, eps=1e-3):
    """Without repeated corners and corners on straight edges."""
    z = z[abs(z - np.roll(z, 1)) > eps]
    a, b = z - np.roll(z, 1), np.roll(z, -1) - z
    return z[abs((np.conj(a) * b).imag) > eps * abs(a) * abs(b)]


def dissect(a, b, colors=(BLUE, TEAL, YELLOW, RED), tries=40):
    """Cut polygon a so that its pieces, moved and turned (never flipped or stretched), make polygon b: (pieces of a, the same pieces in b).
    s.play(Rearrange(*dissect(a, b))). Works for any two polygons of the same area; b is scaled if its area is off by less than 1%."""
    A, B = _verts(a), _verts(b)
    sa, sb = _area(A), _area(B)
    if abs(sa / sb - 1) > 0.01:
        raise ValueError(f"these can't be cut into each other: their areas are {sa:.3f} and {sb:.3f}")
    c = B.mean()
    B = c + (B - c) * math.sqrt(sa / sb)
    best = None
    lens = [abs(z[i] - z[i - 1]) for z in (A, B) for i in range(len(z))]
    for w in [math.sqrt(sa), *lens, *(l / 2 for l in lens), *np.linspace(0.6, 1.8, tries) * math.sqrt(sa)]:
        P, Q, cuts = _to_strip(A, w), _to_strip(B, w), []
        for flip in (False, True):
            H = sa / w
            R = [(w + 1j * H - q, -u, w + 1j * H - v) for q, u, v in Q] if flip else Q
            cuts = [(k, p[1:], q[1:]) for p in P for q in R for k in [_clip_to(p[0], q[0])] if len(k) > 2 and _area(k) > 1e-4 * sa]
            cuts = _together(cuts) if best is None or len(cuts) < 2 * len(best) else cuts
            slivers = sum(_area(z) < 0.03 * math.sqrt(sa) * abs(np.diff(z, append=z[:1])).sum() / 2 for z, _, _ in cuts)
            if best is None or len(cuts) + slivers < score:
                best, score = cuts, len(cuts) + slivers
    first, then = Group(), Group()
    best.sort(key=lambda k: k[0].mean().real)
    for (z, turn, move), col in zip(best, color_gradient(list(colors), len(best))):
        look = dict(color=col, fill_opacity=0.75, stroke_width=2)
        first.add(Polygon(_xy(z), **look).set_stroke(WHITE, 2))
        then.add(Polygon(_xy(turn * z + move), **look).set_stroke(WHITE, 2))
    return first, then


def pour(axes, f, x_range=None, height=None, center=None, color=TEAL, fill_opacity=0.4, stroke_width=3.0, n=600):
    """The area under f >= 0, which pours into a box without losing any: p = pour(ax, f, (0, 5)); s.play(p.go()).
    Without `height` the box keeps the width of the range, so its height is the average of f; with `height` its width is area / height.
    `center`: the x in the middle of the box (default: the middle of the range, or the peak if a height is given). p.u is the tracker, 0 to 1;
    p.box() is (left, right, height, area) of the finished box in axes numbers. f, height and center may read trackers."""
    a, b = x_range or axes.x_range[:2]
    x, u, g = np.linspace(a, b, n), ValueTracker(0.0), _array(f)
    num = lambda v: v() if callable(v) else v

    def parts():
        y = np.broadcast_to(np.asarray(g(x), float), x.shape)
        if np.nanmin(y) < -1e-9 * max(1.0, np.nanmax(np.abs(y))):
            raise ValueError("pour() needs f >= 0 on the whole range: area below the axis can't be poured")
        y = np.maximum(np.nan_to_num(y), 0)
        F = np.concatenate([[0], np.cumsum((y[1:] + y[:-1]) / 2 * np.diff(x))])
        H = num(height) if height is not None else F[-1] / (b - a)
        mid = num(center) if center is not None else (a + b) / 2 if height is None else x[int(y.argmax())]
        return y, F, max(float(H), 1e-12), float(mid)

    def box():
        y, F, H, mid = parts()
        W = F[-1] / H
        return mid - W / 2, mid + W / 2, H, F[-1]

    def draw():
        y, F, H, mid = parts()
        e = min(max(u(), 0.0), 0.999999)
        X = (1 - e) * x + e * (mid - F[-1] / H / 2 + F / H)      # where each column has got to, and how wide it is by now
        Y = y / ((1 - e) + e * y / H)                             # so its height is what keeps its area
        return Polygon(np.concatenate([axes.c2p(X, Y), axes.c2p(X[[-1, 0]], np.zeros(2))]), color=color, fill_color=color, fill_opacity=fill_opacity, stroke_width=stroke_width)
    m = Live(draw)
    m.u, m.box = u, box
    m.go = own_time(lambda run_time=2.5, **k: u.to(1.0, run_time=run_time, **k))
    return m


class Rearrange(Anim):
    """Rearrange(pieces, targets): each piece slides and turns, rigidly, to where its twin is. Refuses pieces that would change shape."""
    run_time, lag_ratio = 2.5, 0.15

    def __init__(self, pieces, targets, **kw):
        super().__init__(pieces, **kw)
        self.to = targets

    def run(self, sc, t0, T):
        a, b = self.leaves(), self.to.leaves()
        if len(a) != len(b):
            raise ValueError(f"{len(a)} pieces but {len(b)} places for them")
        for m in self.mobs:
            sc.stage(m, t0)
        for i, ((m, (s, e)), n) in enumerate(zip(self.each(a, t0, T), b)):
            turn, move = _motion(_cx(apply(m.get("m"), m.get("geom").pts)), _cx(apply(n.get("m"), n.get("geom").pts)), i)
            start, c, ang = m.get("m"), _cx(np.array(m.get_center()[:2])), float(np.angle(turn))
            goal = turn * c + move

            def fn(u, start=start, c=c, goal=goal, ang=ang):
                r = np.exp(1j * ang * u)
                q = c + (goal - c) * u - r * c
                return mul((float(r.real), float(-r.imag), float(r.imag), float(r.real), float(q.real), float(q.imag)), start)
            m.key("m", s, e, fn(1.0), self.rate_func, fn)


def _motion(p, q, i=0):
    """The turn and shift that take outline p to outline q (which may start at another corner)."""
    best = (1e9, 1, 0)
    if len(p) == len(q):
        x = p - p.mean()
        for k in range(len(q)):
            y = np.roll(q, -k)
            u = np.sum(np.conj(x) * (y - y.mean()))
            u = u / abs(u) if abs(u) > 1e-12 else 1
            err = abs(u * x - (y - y.mean())).max()
            if err < best[0] - 1e-6:
                best = err, u, y.mean() - u * p.mean()
    if best[0] > 0.02 * max(np.ptp(p.real), np.ptp(p.imag)):
        raise ValueError(f"piece {i} would have to change shape (or be flipped over) to get there; ReplacementTransform does that")
    return best[1:]


# ---------- tilings and packings
def Penrose(order=5, radius=4.2, colors=("#1C758A", "#E1A158"), stroke_width=1.5, fill_opacity=0.75):
    """Penrose's two rhombs, by repeated subdivision of a wheel: a Group with .thin and .thick, each a Group of tiles sorted outward."""
    g, a = (1 + 5 ** 0.5) / 2, np.exp(1j * PI / 10 * (2 * np.arange(10)[:, None] + [-1, 1]))
    T = [(0, 0j, *(w if i % 2 else w[::-1])) for i, w in enumerate(a)]
    for _ in range(order):
        new = []
        for k, A, B, D in T:
            if k == 0:
                P = A + (B - A) / g
                new += [(0, D, P, B), (1, P, D, A)]
            else:
                Q, R = B + (A - B) / g, B + (D - B) / g
                new += [(1, R, D, A), (1, Q, R, B), (0, R, Q, A)]
        T = new
    tiles = {}
    for k, A, B, D in T:
        m = (B + D) / 2
        tiles[(round(m.real, 6), round(m.imag, 6))] = k, np.array([A, B, B + D - A, D]) * radius, abs(m)
    out = [Group(), Group()]
    for k, z, _ in sorted(tiles.values(), key=lambda t: t[2]):
        out[k].add(Polygon(_xy(z), color=colors[k], fill_opacity=fill_opacity, stroke_width=0).set_stroke(BLACK, stroke_width))
    G = Group(*out)
    G.thin, G.thick = out
    return G


def Apollonian(bends=(-1, 2, 2, 3), radius=3.6, smallest=0.035, colors=(BLUE, TEAL, YELLOW), labels=0.16):
    """Circles packed in a circle, each touching its neighbors. bends (1/radius) of the first four, the outer one negative; the rest follow.
    A Group with .circles (largest first), .labels (the bend in every circle of at least this radius; None for no labels) and .bends."""
    from .shapes import Tex
    k = [float(b) for b in bends]
    if abs(sum(k) ** 2 - 2 * sum(b * b for b in k)) > 1e-6 * sum(b * b for b in k):
        raise ValueError(f"four circles with bends {bends} can't all touch: (a+b+c+d)^2 must be 2(a^2+b^2+c^2+d^2)")
    R, r = -1 / k[0], [1 / b for b in k[1:]]
    z1 = complex(R - r[0], 0)

    def place(s, sign):
        a, d = R - s, R - r[0]
        x = (a * a - (r[0] + s) ** 2 + d * d) / (2 * d) if d > 1e-12 else 0.0
        return complex(x, sign * math.sqrt(max(a * a - x * x, 0)))
    z2 = place(r[1], 1)
    z3 = min((place(r[2], s) for s in (1, -1)), key=lambda z: abs(abs(z - z2) - r[1] - r[2]))
    first = [(k[0], 0j), (k[1], z1), (k[2], z2), (k[3], z3)]
    quad = [(b, b * z) for b, z in first]
    found, stack, scale = {(round(b, 4), round((w / b).real, 6), round((w / b).imag, 6)): (b, w / b) for b, w in quad}, [quad], radius / R
    while stack:
        q = stack.pop()
        for i in range(4):
            o = q[:i] + q[i + 1:]
            b, w = 2 * sum(x[0] for x in o) - q[i][0], 2 * sum(x[1] for x in o) - q[i][1]
            if b <= 0 or scale / b < smallest:
                continue
            key = (round(b, 4), round((w / b).real, 6), round((w / b).imag, 6))
            if key not in found:
                found[key] = b, w / b
                stack.append(q[:i] + [(b, w)] + q[i + 1:])
    cs = sorted(found.values(), key=lambda c: (abs(c[0]), -c[1].imag, c[1].real))
    top = math.log(scale / smallest)
    out, names = Group(), Group()
    ramp = color_gradient(list(colors), 64)
    for b, z in cs:
        c = Circle(scale / abs(b), color=WHITE if b < 0 else ramp[min(63, int(63 * math.log(max(b * R, 1)) / math.log(max(scale / smallest, 2))))],
                   stroke_width=2 if b < 0 else 1.5, fill_opacity=0 if b < 0 else 0.35).shift(z * scale)
        out.add(c)
        if labels and b > 0 and scale / b > labels:
            t = Tex(f"{b:.0f}" if abs(b - round(b)) < 1e-6 else f"{b:.1f}")
            names.add(t.fit(1.1 * scale / b, 0.75 * scale / b).move_to(z * scale))
    G = Group(out, names)
    G.circles, G.labels, G.bends = out, names, [b for b, _ in cs]
    return G


# ---------- self-check: python -m ltk.maps
def _run(m, last, size=(64, 36)):
    """A _Pixels mob evaluated on the processor with its final lines replaced: the red, green, blue bytes at each pixel, y up."""
    import skia

    class View: px = 100.0
    real, surf = m.code, skia.Surface(*size)
    code = m.code()
    m.code = lambda: last(code)
    c = surf.getCanvas()
    c.concat(skia.Matrix.MakeAll(size[0] / m.size[0], 0, size[0] / 2, 0, -size[1] / m.size[1], size[1] / 2, 0, 0, 1))
    m.paint(c, View)
    m.code = real
    return surf.toarray(colorType=skia.kRGBA_8888_ColorType)[::-1, :, :3].astype(int)


def _check():
    import time
    t0 = time.time()
    rng = np.random.default_rng(1)

    # a map moves points where f says, curves stay within half a pixel of the truth, right angles survive a conformal map
    t = ValueTracker(0.0)
    line = Shape(Geom.line([(1, -40), (1, 40)]))
    w = Warp(line, lambda z: 1 / z, t)
    t.s["v"] = 1.0
    p = _cx(w.now()[0].s["geom"].pts)
    assert abs(abs(p - 0.5) - 0.5).max() < 1e-9 and abs(abs((p[1:] + p[:-1]) / 2 - 0.5) - 0.5).max() < 0.004     # a line becomes a circle
    t.s["v"] = 0.5
    assert np.allclose(w.at(2 + 1j)[:2], _xy(np.array((2 + 1j + 1 / (2 + 1j)) / 2)))
    sq = Polygon((0, 0), (1, 0), (1, 1), (0, 1))
    A, B = np.array([[1, 2], [0.5, 3]]), np.array([[0, -1], [1, 0]])
    two = Warp(sq, [A, B], t)
    for v, D in ((1.0, 2.0), (1.5, 2 * 0.5), (2.0, 2.0)):                                                   # halfway to a quarter turn: det 1/2
        t.s["v"] = v
        assert abs(_area(_verts(two.now())) - D) < 1e-9
    assert np.allclose(two.at(1 + 1j)[:2], B @ A @ [1, 1])
    root = Warp(Circle(2.0), np.sqrt, t)
    t.s["v"] = 1.0
    run = [c for c, _ in root.now()[0].s["geom"].contours()]
    assert max(abs(np.diff(_cx(c))).max() for c in run) < 0.3 and all(abs(abs(_cx(c)) - 2 ** 0.5).max() < 1e-3 for c in run)  # broken at the cut
    f, z, h = (lambda z: np.exp(z) + z ** 3), rng.normal(size=50) + 1j * rng.normal(size=50), 1e-6
    assert abs(((f(z + h) - f(z)) * np.conj(f(z + 1j * h) - f(z))).real / abs(f(z + h) - f(z)) ** 2).max() < 1e-3

    # the graphics card computes the same function as numpy
    k = ValueTracker(0.7)
    for f in (lambda z: (z ** 3 - 1) / (z ** 2 + k() ** 2), lambda z: np.exp(1j * z) * np.sin(z) + z ** -2, lambda z: np.sqrt(z) + np.log(z) * np.conj(z),
              lambda z: np.where(abs(z) < 1, z, 1 / z) + np.tanh(z.real) * 1j * np.angle(z), lambda z: z ** 1.5 + np.cosh(z / 2) - np.tan(z / 5)):
        m = DomainColoring(f, x_range=(-3.2, 3.2), y_range=(-1.8, 1.8))
        got = _run(m, lambda c: c[:c.index("float2 z = win")] + "float2 w = F(win.xy + u * win.zw); w /= 1 + length(w); return half4(half2(.5 + .5 * w), 0, 1); }")
        X, Y = np.meshgrid(-3.2 + 6.4 * (np.arange(64) + 0.5) / 64, -1.8 + 3.6 * (np.arange(36) + 0.5) / 36)
        w = f(X + 1j * Y)
        w = w / (1 + abs(w))
        assert np.percentile(abs(got[..., 0] - 127.5 * (1 + w.real)), 99) < 1.6 and np.percentile(abs(got[..., 1] - 127.5 * (1 + w.imag)), 99) < 1.6

    # fractals: escape counts agree with exact integer arithmetic, at full size and at a span of 1e-11
    count = lambda c: c[:c.index("  if (!out_) return")] + "return half4(half(floor(k / 256) / 255), half(mod(k, 256) / 255), out_ ? 1 : 0, 1); }"
    for center, span in ((-0.6 + 0j, 5.4), (-0.743643887037151 + 0.131825904205330j, 1e-11)):
        m = Mandelbrot(center, span, iters=2500)
        got = _run(m, count, (16, 9))
        assert np.ptp(_run(m, lambda c: c, (16, 9))) > 100
        S, some = 1 << 90, 0

        def exact(u, v):
            x, y = (int(c * 2 ** 60) * (S >> 60) + int(d * span * S) for c, d in ((center.real, u), (center.imag, v)))
            a = b = n = 0
            while n < 2500 and a * a + b * b <= 100000 * S * S:
                a, b, n = (a * a - b * b) // S + x, 2 * a * b // S + y, n + 1
            return n
        for j, i in [(j, i) for j in range(9) for i in range(0, 16, 3)]:
            u, v, g = (i + 0.5) / 16 - 0.5, ((j + 0.5) / 9 - 0.5) * 9 / 16, got[j, i]
            n, seen = exact(u, v), g[0] * 256 + g[1] if g[2] else 2500
            some += n < 2500
            near = [n, *(exact(u + d, v) for d in (1e-6, -1e-6, 3e-7))] if abs(seen - n) > 1 and g.any() else [n]
            assert abs(seen - n) <= 1 or not g.any() and n == 2500 or np.ptp(near) > 1, (span, i, j, seen, near)  # or chaos: a nudge changes it too
        assert some > 20
    r = [1, -0.5 + 0.8j, -0.5 - 0.8j]
    N = Newton(r)
    z = N._step()
    v = 0.3 + 1.1j
    for _ in range(30):
        v = z(v)
    q = N.values()
    seen = _run(N, lambda c: c, (32, 18))                                                                  # each root sits in its own color
    for x, c in zip(r, N.cols):
        i, j = int((x.real / 6 + 0.5) * 32), int((x.imag / 6 * 16 / 9 + 0.5) * 18)
        assert np.corrcoef(seen[j, i], c)[0, 1] > 0.95
    assert min(abs(v - x) for x in r) < 1e-9 and np.allclose(N.p2n(N.n2p(0.3 - 0.2j)), 0.3 - 0.2j) and q["r1"] == r[1]

    # Fourier: an ellipse is two circles; more circles never fit worse; all of them give the path back
    n, c = fourier(lambda t: 3 * np.cos(TAU * t) + 1j * np.sin(TAU * t) + 2, 4)
    assert sorted(n[1:3]) == [-1, 1] and np.allclose(sorted(abs(c[1:3])), [1, 2]) and abs(c[0] - 2) < 1e-12 and abs(c[3:]).max() < 1e-9
    P = _outline(Polygon((0, 0), (4, 0), (4, 1), (1, 1), (1, 3)), 1024)
    s, last = np.arange(1024) / 1024, 9.0
    for k in (2, 8, 40, 1023):
        n, c = fourier(P, k, 1024)
        e = np.sqrt(np.mean(abs(np.exp(1j * TAU * np.outer(s, n)) @ c - P) ** 2))
        assert e <= last + 1e-12
        last = e
    assert last < 1e-9

    # SVG arcs: on the circle, the long or the short way
    for large, sweep in ((0, 0), (0, 1), (1, 0), (1, 1)):
        g = Geom.svg(_absolute(f"M0 0a5 5 0 {large} {sweep} 6 0")).contours()[0][0]
        assert min(abs(abs(_cx(g) - q) - 5).max() for q in (3 + 4j, 3 - 4j)) < 2e-3 and np.allclose(g[-1], (6, 0))
        assert (np.hypot(*np.diff(g, axis=0).T).sum() > 5 * PI) == bool(large), (large, sweep)
        assert (_area(_cx(g)) > 0) == bool(sweep)

    # implicit curves lie on the equation, close up, split where they should; a pole is not a zero
    f = lambda x, y: x ** 2 + y ** 2 - 4
    (c, shut), = _level(f, (-3, 3), (-3, 3), 40, 40)
    assert shut and abs(np.hypot(*c.T) - 2).max() < 1e-5
    ovals = lambda a: _level(lambda x, y: ((x - 1) ** 2 + y ** 2) * ((x + 1) ** 2 + y ** 2) - a ** 4, (-3, 3), (-2, 2), 121, 81)
    assert [len(ovals(a)) for a in (0.9, 1.1)] == [2, 1] and not _level(lambda x, y: 1 / (x - 0.013), (-1, 1), (-1, 1), 30, 30)
    half = _level(lambda x, y: np.maximum(f(x, y), -x), (0 - 3, 3), (-3, 3), 400, 400, close=True)
    assert abs(abs(sum(_area(_cx(c[:-1])) for c, _ in half)) - TAU) < 2e-3
    o = Osculating(lambda x: x ** 2, 0.0).now()
    assert abs(o.get_radius() - 0.5) < 1e-4 and np.allclose(o.get_center()[:2], (0, 0.5), atol=1e-4)

    # Hilbert visits every cell once; the dragon never repeats an edge; a Koch step is 4/3 as long
    g = LSystem("hilbert", 5, height=31).s["geom"].pts
    assert len(np.unique(np.round(g - g.min(0)).astype(int), axis=0)) == 4 ** 5 == len(g)
    d = _cx(LSystem("dragon", 10).s["geom"].pts)
    mids = (d[1:] + d[:-1]) / 2 / abs(d[1] - d[0])
    assert len(np.unique(np.round(mids, 3))) == 1024
    ln = lambda c: c.s["geom"].length / (c.s["geom"].bbox[2] - c.s["geom"].bbox[0])
    assert abs(ln(LSystem("koch", 4)) / ln(LSystem("koch", 3)) - 4 / 3) < 1e-9

    # dissections: rigid pieces that cover both shapes exactly once
    tri, star = Polygon((0, 0), (4, 0), (1, 3)), Polygon((0, 0), (2, 0.2), (3, 1.5), (1.2, 1.1), (0.4, 2.5))
    for a, b in ((tri, Polygon(*_xy(6 ** 0.5 * np.array([0, 1, 1 + 1j, 1j])))), (star, tri.copy().scale(math.sqrt(_area(_verts(star)) / 6)))):
        P, Q = dissect(a, b)
        for shape, parts in ((a, P), (b, Q)):
            z = _verts(shape)
            x = rng.uniform(z.real.min(), z.real.max(), 3000) + 1j * rng.uniform(z.imag.min(), z.imag.max(), 3000)
            assert abs(_inside(x, z).astype(int) - sum(_inside(x, _verts(q)).astype(int) for q in parts)).mean() < 2e-3
        for x, y in zip(P, Q):
            _motion(_verts(x), _verts(y))
    assert len(P) < 40, len(P)
    halves = cut(tri, (0, 1), (4, 1))
    assert len(halves) == 2 and abs(sum(_area(_verts(q)) for q in halves) - 6) < 1e-9

    # Penrose: thick to thin tends to the golden ratio; Apollonian: whole bends, and no two circles overlap
    g = Penrose(6)
    assert abs(len(g.thick) / len(g.thin) - (1 + 5 ** 0.5) / 2) < 0.06
    a = Apollonian(labels=None)
    b = np.array(a.bends)
    assert abs(b - b.round()).max() < 1e-6 and {6, 11, 14, 15, 18, 23} <= set(b.round())
    z, r = np.array([_cx(c.get_center()) for c in a.circles[1:]]), np.array([c.get_radius() for c in a.circles[1:]])
    gap = abs(z[:, None] - z) - r[:, None] - r + 9 * np.eye(len(z))
    assert gap.min() > -1e-6 and (abs(gap) < 1e-6).sum(1).min() >= 2
    print(f"maps ok ({time.time() - t0:.1f} s)")


def _inside(p, z):
    """Is each point p in polygon z (even-odd)?"""
    a, b = z, np.roll(z, -1)
    P = p[:, None]
    with np.errstate(all="ignore"):
        x = a.real + (P.imag - a.imag) / (b.imag - a.imag) * (b.real - a.real)
    return (((a.imag > P.imag) != (b.imag > P.imag)) & (P.real < x)).sum(1) % 2 == 1


if __name__ == "__main__":
    _check()
