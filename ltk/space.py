"""3D inside a 2D scene. A Space is one ordinary mob (move it, fade it, put text beside it) with its own camera; the
things in it (surfaces, curves, arrows, dots, labels) are mobs too, drawn together on the GPU with a real depth buffer.

    sp = Space(phi=70*DEG, theta=-30*DEG)
    axes, bump = sp.axes((-3, 3), (-3, 3), (0, 2)), sp.graph(lambda x, y: 2*np.exp(-x*x - y*y), (-3, 3), (-3, 3))
    s.play(FadeIn(axes), ShowCreation(bump))
    s.play(sp.animate.orient(theta=20*DEG, phi=55*DEG))

Functions get whole numpy arrays. They may read trackers and now(): the picture follows, no live() needed.
A plane is always (normal, at): the points p with p . normal = at (or `at` a point on it). Both may be functions."""
import inspect
import math

import numpy as np

from . import solids
from .anim import Anim, AnimationGroup, FadeIn, enter, hold
from .geom import ID, apply, inv, mul
from .mob import (BLACK, BLUE, CLOCK, DEG, FRAME_HEIGHT, FRAME_WIDTH, GREY_B, GREY_C, INF, ORIGIN, OUT, TAU, UP, WHITE, YELLOW,
                  Group, Live, Mob, Track, ValueTracker, _flat, _Now, _same, freeze, interpolate_color, linear, now, rgb, smooth)
from .solids import hull, platonic, unit

__all__ = ["Space", "hue", "Rise", "hull", "platonic", "lattice"]

SS = 2          # supersampling on top of 4x multisampling
BAND = 224      # rows of the picture drawn at a time: 16 samples a pixel for a whole 1080p frame would take 330 MB
FOCAL = 9.66    # viewing distance at persp=1: a 45 degree field of view over the 8-unit frame


def hue(angle, lightness=0.6, saturation=0.75):
    """Angle in radians -> rgb array, the usual coloring of a complex number's argument (0 is red)."""
    h = np.asarray(angle, float)[..., None] / TAU
    k = (np.array([0.0, 8.0, 4.0]) + h * 12) % 12
    return lightness - saturation * min(lightness, 1 - lightness) * np.clip(np.minimum(k - 3, 9 - k), -1, 1)


def _ramp(cols, v):
    c = np.array([rgb(x) for x in cols])
    u = np.linspace(0, 1, len(c))
    return np.stack([np.interp(v, u, c[:, j]) for j in range(3)], -1)


def _p3(p):
    """Point in space: (x, y, z), (x, y), or a 3D object (its center)."""
    if isinstance(p, (Obj3, Group3)):
        return p.center3()
    if isinstance(p, Label):
        return _p3(p.get("at"))
    if callable(p) and not isinstance(p, Mob):
        return _p3(p())
    if isinstance(p, Mob):
        return p.get_center()
    p = np.asarray(p, float)
    return p if p.shape == (3,) else np.array([p[0], p[1], 0.0])


def _val(x): return x() if callable(x) and not isinstance(x, Mob) else x


def _plane(normal, at):
    """(unit normal, offset) of a plane, right now."""
    n, a = unit(_p3(_val(normal))), _val(at)
    return n, float(a) if np.ndim(a) == 0 and not isinstance(a, Mob) else float(_p3(a) @ n)


def _each(c, n):
    """Colors for n things: an (n, 3) rgb array, a number each (cool to warm), or a list of colors, repeated if it is shorter."""
    if not isinstance(c, np.ndarray):
        c = np.array(c, float) if len(c) and isinstance(c[0], (int, float, np.number)) else np.array([rgb(x) for x in c], float)
        c = c if c.ndim == 1 else np.resize(c, (n, 3))
    c = _shades(c, None) if c.ndim == 1 else c
    if len(c) != n:
        raise ValueError(f"colors has {len(c)} entries for {n} things")
    return c


def _shades(c, colors, lo=None, hi=None):
    """What a color function returned (rgb, a number, a complex number) -> rgb per point."""
    if np.iscomplexobj(c):
        return hue(np.angle(c))
    if c.dtype == bool:
        c = c.astype(float)
    ok = np.isfinite(c)
    lo = (np.min(c[ok]) if ok.any() else 0) if lo is None else lo
    hi = (np.max(c[ok]) if ok.any() else 1) if hi is None else hi
    return _ramp(colors or ("#1C758A", "#58C4DD", "#FFFF00", "#FC6255"), np.nan_to_num((c - lo) / max(hi - lo, 1e-9)))


def lattice(n=(5, 5, 5), gap=1.0):
    """The points of an n[0] x n[1] x n[2] grid centered at the origin, as an (N, 3) array."""
    n = (n,) * 3 if isinstance(n, int) else n
    return np.stack(np.meshgrid(*[(np.arange(k) - (k - 1) / 2) * gap for k in n], indexing="ij"), -1).reshape(-1, 3)


# ---------- data: functions and arrays that remember what they read, and that can be blended
class Memo:
    """Runs fn once, noting the trackers it reads; runs it again only when one of them has changed."""
    __slots__ = ("key", "deps", "val")

    def __init__(self): self.key, self.deps, self.val = None, None, None

    def __call__(self, key, fn):
        c = CLOCK
        keep = c.dep
        if self.deps is not None and key == self.key:
            c.dep = None
            try:
                same = all(_same(o.get(k), v) for o, k, v in self.deps)
            finally:
                c.dep = keep
            if same:
                if keep is not None:
                    keep.extend(self.deps)
                return self.val
        c.dep = []
        try:
            self.val = fn()
            self.key, self.deps = key, c.dep
        finally:
            c.dep = keep
        if keep is not None:
            keep.extend(self.deps)
        return self.val

    def until(self, t):
        """The value stays the same on [t, until)."""
        u = INF
        for o, k, _ in self.deps or ():
            if not isinstance(o, Mob) and not hasattr(o, "born"):      # what a group consists of
                u = min([u] + [x for x, _ in k[0].old if x > t])
                continue
            if isinstance(o, _Now) or o.born == "live":
                return t
            if o.tr and k in o.tr:
                u = min(u, o.tr[k].until(t))
        return u


class Src:
    """One function (or fixed array) of positions. n = grid size; surfaces get one extra sample around the edge."""

    def __init__(self, fn, n=()):
        self.fn, self.n, self.memo, self.f = fn, n, {}, None       # f(u, v): single points, for surfaces

    def at(self, n):
        m = self.memo.get(n)
        if m is None:
            m = self.memo[n] = Memo()
        return m(None, lambda: self.fn(*n))


class Data:
    """A blend of sources: a + (b - a) * e works on it, which is all the animation system needs to morph a into b."""
    __slots__ = ("terms", "memo")

    def __init__(self, terms):
        self.terms, self.memo = tuple(terms), None

    @staticmethod
    def of(fn, *n):
        return Data(((1.0, Src(fn, n)),))

    def __add__(self, o):
        if not isinstance(o, Data):
            return self
        d = {}
        for k, s in self.terms + o.terms:
            d[s] = d.get(s, 0.0) + k
        return Data((k, s) for s, k in d.items() if abs(k) > 1e-12)

    def __mul__(self, k): return Data((k * c, s) for c, s in self.terms)
    def __sub__(self, o): return self + o * -1.0 if isinstance(o, Data) else Data(())
    def __rsub__(self, o): return Data(())      # from something that isn't 3D: just switch over at the end
    def __radd__(self, o): return self if self.terms else o

    @property
    def n(self):
        ns = [s.n for _, s in self.terms]
        return tuple(max(x) for x in zip(*ns)) if len({len(n) for n in ns}) == 1 else ns[0]

    def arr(self):
        n = self.n
        parts = [(k, s.at(n)) for k, s in self.terms]
        if len(parts) == 1 and parts[0][0] == 1.0:
            return parts[0][1]
        key = tuple((k, id(a)) for k, a in parts)
        if self.memo is None or self.memo[0] != key:
            m = min(len(a) for _, a in parts)
            self.memo = key, sum(k * a[:m] for k, a in parts), parts
        return self.memo[1]

    def point(self, u, v):
        if any(s.f is None for _, s in self.terms):
            raise TypeError("only a surface made from a function has points at (u, v)")
        return sum(k * s.f(u, v) for k, s in self.terms)

    def until(self, t):
        return min((s.memo[self.n].until(t) if self.n in s.memo else t for _, s in self.terms), default=INF)


def _call(f, args, what):
    """f on whole arrays, or point by point if it can't take arrays."""
    with np.errstate(all="ignore"):
        try:
            r = f(*args)
        except (TypeError, ValueError) as e:
            if "array" not in str(e) and "truth value" not in str(e) and "scalar" not in str(e):
                raise
            flat = [f(*[float(x) for x in xs]) for xs in zip(*[a.ravel() for a in args])]
            r = np.array(flat, float)
            r = r.reshape(args[0].shape + r.shape[1:])
            return r if r.ndim > args[0].ndim else r
    if isinstance(r, (tuple, list)):
        if len(r) != 3:
            raise ValueError(f"{what} must return x, y, z (got {len(r)} values)")
        return np.stack(np.broadcast_arrays(*[np.asarray(c, float) for c in r], args[0])[:3], -1)
    r = np.asarray(r)
    if r.shape == (3,) + args[0].shape and r.shape[-1] != 3:
        r = np.moveaxis(r, 0, -1)
    return r


# ---------- geometry
def _grid_mesh(P, col):
    """(nu+2, nv+2, 3) positions with one ghost sample all round -> vertices (pos, normal, color, uv) and quads."""
    P = P.astype(float)
    fine = np.isfinite(P.sum())
    with np.errstate(all="ignore"):
        def diff(axis):
            Q = np.moveaxis(P, axis, 0)
            a, b, c = Q[:-2], Q[1:-1], Q[2:]
            d = c - a
            if fine:
                return np.moveaxis(d, 0, axis)
            for alt in (2 * (c - b), 2 * (b - a)):
                bad = ~np.isfinite(d).all(-1)
                d = np.where(bad[..., None], alt, d)
            return np.moveaxis(d, 0, axis)
        du, dv = diff(0)[:, 1:-1], diff(1)[1:-1]
        (a, b, c), (x, y, z) = np.moveaxis(du, -1, 0), np.moveaxis(dv, -1, 0)
        N = np.stack([b * z - c * y, c * x - a * z, a * y - b * x], -1)
        L = np.sqrt((N * N).sum(-1))
        flat = ~(L > 1e-6 * max(L.max() if fine else np.max(L[np.isfinite(L)], initial=0), 1e-30))
        N = N / np.where(flat, 1, L)[..., None]
    N[flat] = 0
    if flat.any():     # poles of a sphere, tip of a cone: borrow the neighbours' average
        for ax in (0, 1):
            M = np.moveaxis(N, ax, 0)
            F = np.moveaxis(flat, ax, 0)
            for i, j in ((0, 1), (-1, -2)):
                if F[i].mean() > 0.9:
                    v = M[j].mean(0)
                    M[i] = v / max(np.linalg.norm(v), 1e-9)
    P = P[1:-1, 1:-1]
    nu, nv = P.shape[:2]
    U, V = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
    ok = np.ones((nu, nv), bool) if fine else np.isfinite(P).all(-1)
    vs = np.empty((nu, nv, 11), "f4")
    vs[..., :3], vs[..., 3:6], vs[..., 6:9], vs[..., 9], vs[..., 10] = P if fine else np.where(ok[..., None], P, 0), N if fine else np.nan_to_num(N), \
        col(P, U, V), U, V
    i = np.arange(nu * nv).reshape(nu, nv)
    a, b, c, d = i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]
    keep = ok[:-1, :-1] & ok[1:, :-1] & ok[1:, 1:] & ok[:-1, 1:]
    quads = np.stack([a, b, c, a, c, d], -1)[keep]
    return _Mesh(vs.reshape(-1, 11), quads, P.reshape(-1, 3) if fine else P[ok])


class _Mesh:
    __slots__ = ("v", "q", "mid", "lo", "hi")

    def __init__(self, v, q, pts):
        if not len(q):      # nothing here: one empty triangle keeps the buffers happy
            v, q, pts = np.zeros((1, 11)), np.zeros((1, 6), int), pts if len(pts) else np.zeros((1, 3))
        self.v, self.q = np.asarray(v, "f4"), q.astype("i4")
        self.mid = (self.v[q[:, 0], :3] + self.v[q[:, 2 if q.shape[1] == 6 else 1], :3]) / 2 if len(q) else np.zeros((0, 3))
        self.lo, self.hi = (pts.min(0), pts.max(0)) if len(pts) else (np.zeros(3), np.zeros(3))


class _Poly:
    """Polylines for the line shader: rows (x, y, z, s, width factor, r, g, b); s = -1 marks a gap."""
    __slots__ = ("v", "lo", "hi", "length")

    @classmethod
    def raw(cls, v):
        """From (parts, points, 8) rows: every part has its own s from 0 to 1, so they all draw at once."""
        o = object.__new__(cls)
        bad = ~np.isfinite(v[..., :3]).all(-1)
        v = np.concatenate([np.where(bad[..., None], 0, v), np.zeros(v.shape[:1] + (1, 8))], 1)
        v[..., :-1, 3][bad] = -1
        v[:, -1, 3] = -1
        gap = np.array([[0, 0, 0, -1, 0, 1, 1, 1.0]] * 2)
        o.v = np.concatenate([gap, v.reshape(-1, 8), gap]).astype("f4")
        p = v.reshape(-1, 8)
        p = p[p[:, 3] >= 0][:, :3] if (p[:, 3] >= 0).any() else np.zeros((1, 3))
        o.lo, o.hi, o.length = p.min(0), p.max(0), 1.0
        return o

    def __init__(self, parts, s=None, wf=None, col=None):
        parts = [p for p in parts if len(p) > 1] or [np.zeros((2, 3))]
        lens = [np.linalg.norm(np.diff(p, axis=0), axis=1) for p in parts]
        self.length = L = max(sum(x.sum() for x in lens), 1e-9)
        gap = np.array([[0, 0, 0, -1, 0, 1, 1, 1.0]])
        rows, at = [gap], 0.0
        for i, (p, d) in enumerate(zip(parts, lens)):
            c = at + np.concatenate([[0], np.cumsum(d)])
            at = c[-1]
            rows += [np.column_stack([p, c / L if s is None else s[i], np.ones(len(p)) if wf is None else wf[i],
                                      np.ones((len(p), 3)) if col is None else col(p, c / L) if callable(col) else col[i]]), gap]
        self.v = np.concatenate(rows + [gap]).astype("f4")
        al = np.concatenate(parts)
        self.lo, self.hi = al.min(0), al.max(0)


def _split(p):
    """Cut a polyline at NaNs."""
    ok = np.isfinite(p[:, :3]).all(1)
    if ok.all():
        return [p]
    idx = np.flatnonzero(np.diff(np.concatenate([[0], ok.view("i1"), [0]])))
    return [p[a:b] for a, b in zip(idx[::2], idx[1::2])]


def _rot3(r):
    a, x, y, z = r
    if not a:
        return np.eye(3)
    n = math.sqrt(x * x + y * y + z * z) or 1.0
    x, y, z, c, s = x / n, y / n, z / n, math.cos(a), math.sin(a)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def _axis_angle(R):
    a = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    if a < 1e-9:
        return (0.0, 0.0, 0.0, 1.0)
    if math.pi - a < 1e-5:
        w, V = np.linalg.eigh((R + R.T) / 2)
        v = V[:, -1]
    else:
        v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        v = v / np.linalg.norm(v)
    return (a, float(v[0]), float(v[1]), float(v[2]))


# ---------- objects
class Obj3(Mob):
    """Something in a Space. Points and directions are 3D: surf.shift((0, 0, 1)), arrow.rotate(90*DEG, axis=RIGHT)."""
    DEF = {**Mob.DEF, "pos": (0.0, 0.0, 0.0), "rot": (0.0, 0.0, 0.0, 1.0), "scl": 1.0, "cmix": 0.0, "mesh": (1.0, 1.0, 1.0, 0.0),
           "on3": None, "cut": None}
    kind = "line"
    used = False     # what a Transform aims at: never shown itself, and that is fine

    def __init__(self, space, data, color=WHITE, opacity=1.0, stroke_width=0.0, pivot=None):
        super().__init__()
        self.space, self._pivot, self._built, self._cutm = space, None if pivot is None else tuple(map(float, pivot)), Memo(), Memo()
        c = rgb(color) + (float(opacity),)
        self.s.update(geom=data, fill=c if self.kind == "surf" else None, stroke=None if self.kind == "surf" else c, sw=stroke_width)
        space._own(self)

    def _style(self, kw):
        """Common options."""
        if "z_index" in kw:
            self.set_z_index(kw.pop("z_index"))
        if kw:
            raise TypeError(f"3D object has no option {', '.join(kw)}")
        return self

    def copy(self):
        m = super().copy()
        for x in m.family():
            if isinstance(x, Obj3):
                x._built, x._cutm, x.used = Memo(), Memo(), True
                x.space._own(x)
        return m

    # ---- geometry
    def build(self):
        raise NotImplementedError

    def built(self):
        """The mesh or polyline to draw now, rebuilt only when the data it came from has changed."""
        g = self.get("geom")
        return self._built((g.terms, self._bkey()), lambda: self.build(g))

    def _bkey(self): return None

    @property
    def pivot(self):
        if self._pivot is None:
            b = self.built()
            self._pivot = tuple(float(x) for x in (b.lo + b.hi) / 2)
        return self._pivot

    def model(self):
        """3x4 matrix: this object's own move, turn and scale."""
        g = self.get
        p, r, k = g("pos"), g("rot"), g("scl")
        if r[0] == 0.0 and k == 1.0:
            return np.array([[1, 0, 0, p[0]], [0, 1, 0, p[1]], [0, 0, 1, p[2]]], float)
        c = np.array(self.pivot)
        A = _rot3(r) * k
        return np.column_stack([A, np.array(p) + c - A @ c])

    def center3(self):
        """The object's center in 3D."""
        b, M = self.built(), self.model()
        return M[:, :3] @ ((b.lo + b.hi) / 2) + M[:, 3]

    def corners(self):
        b, M = self.built(), self.model()
        c = np.array([[(b.lo, b.hi)[i >> j & 1][j] for j in range(3)] for i in range(8)])
        return c @ M[:, :3].T + M[:, 3]

    def _bbox1(self):
        q = self.space.project(self.corners())
        q = apply(self.get("m"), q[:, :2])
        r = self._pad() * self.space.get("zoom")
        return (q[:, 0].min() - r, q[:, 1].min() - r, q[:, 0].max() + r, q[:, 1].max() + r)

    def _pad(self): return 0.0

    def until(self, t):
        u = super().until(t)
        return u if u <= t else min(u, self.get("geom").until(t), self._built.until(t), self._cutm.until(t))

    # ---- cutting
    def cut(self, normal=(1, 0, 0), at=0.0):
        """Hide everything on the far side of a plane (where the normal points): ball.animate.cut(RIGHT, 0.5) sweeps it in from
        outside; cut(RIGHT, tracker) follows a tracker; uncut() heals."""
        if callable(normal) or callable(at):
            n, a = (_keep(x) if callable(x) else tuple(map(float, x)) if np.ndim(x) else float(x) for x in (normal, at))
            self.put("cut", (n, a))
        else:
            n, a = _plane(normal, at)
            self.put("cut", (*map(float, n), a))
        return self

    def uncut(self):
        self.put("cut", None)
        return self

    def key(self, k, t0, t1, b, ease=smooth, fn=None, a=None):
        if k == "cut" and t1 > t0 and a is None:      # to or from whole: the plane comes in from just outside
            c = self.tr["cut"].at(t0) if self.tr and "cut" in self.tr else self.s.get("cut")
            far = lambda p: (*p[:3], float((self.corners() @ np.array(p[:3])).max()) + 0.05)
            if c is None and b is not None and len(b) == 4:
                a = far(b)
            elif b is None and c is not None and len(c) == 4:
                super().key(k, t0, t1, far(c), ease, None, c)
                return super().key(k, t1, t1, None)
        return super().key(k, t0, t1, b, ease, fn, a)

    def plane(self):
        """The cutting plane now, as (nx, ny, nz, offset)."""
        c = self.get("cut")
        if c is None:
            return (0.0, 0.0, 0.0, 1e9)
        if len(c) == 4:
            return c
        n, a = self._cutm(c, lambda: _plane(*c))
        return (*n, a)

    def paint(self, canvas, view):
        raise TypeError("a 3D object can't sit inside live() with 2D ones: use sp.live(lambda: ...), or give it functions of trackers")

    def pfp(self, a):
        """2D point (on the frame) where this is drawn."""
        return self.space.project(self.p3(a))
    point_from_proportion = pfp

    # ---- moving in 3D
    def shift(self, *vs):
        p = np.array(self.get("pos")) + sum(_p3(v) for v in vs)
        self.put("pos", tuple(map(float, p)))
        return self

    def move_to(self, p, aligned_edge=None):
        return self.shift(_p3(p) - self.center3())

    def scale(self, k, about_point=None, about_edge=None):
        if about_point is not None:
            q, c = _p3(about_point), np.array(self.pivot) + self.get("pos")
            self.shift((k - 1) * (c - q))
        self.put("scl", self.get("scl") * float(k))
        return self

    def rotate(self, angle, axis=OUT, about_point=None, about_edge=None):
        x, r = _p3(axis), self.get("rot")
        x = x / np.linalg.norm(x)
        if about_point is not None:
            q, c = _p3(about_point), np.array(self.pivot) + self.get("pos")
            self.shift(_rot3((angle, *x)) @ (c - q) + q - c)
        same = r[0] == 0.0 or np.allclose(x, r[1:])
        self.put("rot", ((r[0] if same else 0.0) + float(angle), *map(float, x)) if same else _axis_angle(_rot3((angle, *x)) @ _rot3(r)))
        return self

    def set_color(self, *colors):
        self.put("cmix", 0.0)
        c = rgb(colors[0] if not isinstance(colors[0], list) else colors[0][0])
        for k in ("fill", "stroke"):
            if self.get(k):
                self.put(k, c + (self.get(k)[3],))
        return self

    def become(self, o):
        o.used = True
        for k in set(o.s) | set(self.s):
            if k != "on3":
                self.put(k, o.get(k))
        return self


class Surface(Obj3):
    kind = "surf"

    def __init__(self, space, data, color=BLUE, opacity=0.8, color_fn=None, colors=None, mesh=True, mesh_color=WHITE, mesh_opacity=0.3,
                 mesh_width=1.0, z_clip=None, shade=1.0, pivot=None, n=None, rim=0.0, fade=None, texture=None, cut=None, **kw):
        if isinstance(color, (list, tuple)) and not isinstance(color[0], (int, float)):
            colors, color = color, color[len(color) // 2]
        self.cfn, self.colors = freeze(color_fn) if color_fn else None, colors
        self.lines = (20, 20) if mesh is True else (0, 0) if not mesh else (mesh, mesh) if isinstance(mesh, int) else tuple(mesh)
        self.zc, self.shade, self.rim, self.fade = z_clip or (-1e9, 1e9), shade, float(rim), fade
        self.skin = None if texture is None else texture if isinstance(texture, Sheet) else Pixels(texture, colors)
        super().__init__(space, data, color, opacity, mesh_width, pivot)
        self.s["mesh"] = rgb(mesh_color) + (float(mesh_opacity) if any(self.lines) else 0.0,)
        if self.cfn or colors:
            self.s["cmix"] = 1.0
        if cut:
            self.cut(*cut)
        self._style(kw)
        if not CLOCK.live:
            self.built()   # mistakes in the function show up here, with the author's line

    def _col(self, P, U, V):
        if self.cfn is None and self.colors is None:
            return 0.0
        x, y, z = P[..., 0], P[..., 1], P[..., 2]
        with np.errstate(all="ignore"):
            if self.cfn:
                a = (x, y, z, U, V)
                k = len([p for p in inspect.signature(self.cfn).parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                         and p.default is p.empty])
                c = np.asarray(self.cfn(*a[:k or 5]))
            else:
                c = z
        if np.iscomplexobj(c) or c.shape == P.shape[:-1]:
            ok = np.isfinite(c)
            lo, hi = (max(np.min(c[ok]), self.zc[0]), min(np.max(c[ok]), self.zc[1])) if ok.any() and self.cfn is None else (None, None)
            c = _shades(c, self.colors, lo, hi)
        return np.nan_to_num(np.broadcast_to(c, P.shape))

    def build(self, g):
        P = g.arr()
        if abs(self.zc[0]) < 1e8 or abs(self.zc[1]) < 1e8:      # keep walls near a pole steep but finite
            lo, hi = self.zc
            pad = min(hi - lo, 1e6) * 1.5
            P = np.concatenate([P[..., :2], np.clip(np.nan_to_num(P[..., 2:], nan=np.nan, posinf=1e30, neginf=-1e30), lo - pad, hi + pad)], -1)
        return _grid_mesh(P, self._col)

    def become_surface(self, f, u_range=None, v_range=None):
        """Morph to another function: surf.animate.become_surface(g). Takes what the surface was made with: z = f(x, y)
        for a graph, (x, y, z) = f(u, v) for a parametric one. Or another surface: every (u, v) goes to the same (u, v)."""
        if isinstance(f, Mob):
            f.used = True
        self.put("geom", f.get("geom") if isinstance(f, Mob) else self.make(f, u_range, v_range))
        return self

    # ---- points on it
    def at(self, u, v):
        """The 3D point at (u, v), or (x, y) for a graph. Arrays and trackers work, and it follows a morph."""
        P = np.asarray(self.get("geom").point(np.asarray(_val(u), float), np.asarray(_val(v), float)), float)
        M = self.model()
        return P @ M[:, :3].T + M[:, 3]

    def along(self, u, v, h=1e-3):
        """The two tangent vectors at (u, v): how the point moves per unit of u, and per unit of v."""
        u, v = float(_val(u)), float(_val(v))
        return (self.at(u + h, v) - self.at(u - h, v)) / (2 * h), (self.at(u, v + h) - self.at(u, v - h)) / (2 * h)

    def normal(self, u, v):
        n = unit(np.cross(*self.along(u, v)))
        return n if n[2] >= 0 or not self.is_graph else -n

    def slope(self, x, y):
        """(df/dx, df/dy) of a graph."""
        a, b = self.along(x, y)
        return np.array([a[2] / a[0], b[2] / b[1]])

    is_graph = False

    def tangent_plane(self, u, v, size=2.0, color=YELLOW, opacity=0.4, mesh=4, **kw):
        """A square touching the surface at (u, v); u and v may be trackers."""
        u, v = _keep(u), _keep(v)

        def f(a, b):
            p, (e, g) = self.at(u, v), self.along(u, v)
            e = unit(e)
            g = unit(g - (g @ e) * e)
            n = np.cross(e, g) * 0.004
            return tuple(p[i] + a * e[i] + b * g[i] + n[i] for i in range(3))
        return self.space.surface(f, (-size / 2, size / 2), (-size / 2, size / 2), n=8, color=color, opacity=opacity, mesh=mesh, shade=0.0,
                                  **{"mesh_color": color, "mesh_opacity": 0.5, **kw})

    def flattened(self, z):
        """What it looks like pressed onto the floor, as geometry to morph from."""
        g = self.get("geom")

        def fn(*n):
            P = np.array(Data(g.terms).arr() if tuple(n) == g.n else sum(k * s.at(n) for k, s in g.terms), float)
            P[..., 2] = z
            return P

        def point(u, v):
            P = np.array(g.point(u, v), float)
            P[..., 2] = z
            return P
        d = Data.of(fn, *g.n)
        if all(s.f for _, s in g.terms):
            d.terms[0][1].f = point
        return d

    def set_mesh(self, color=None, opacity=None, width=None):
        m = self.get("mesh")
        self.put("mesh", (rgb(color) if color else m[:3]) + (float(opacity) if opacity is not None else m[3],))
        if width is not None:
            self.put("sw", float(width))
        return self

    def set_fill(self, color=None, opacity=None):
        if color is not None:
            self.set_color(color)
        if opacity is not None:
            self.put("fill", self.get("fill")[:3] + (float(opacity),))
        return self

    def _bkey(self): return (self.cfn, self.zc)
    def _uv(self, u, v):
        P = self.get("geom").arr()
        nu, nv = P.shape[0] - 2, P.shape[1] - 2
        M = self.model()
        return M[:, :3] @ P[1 + round(u * (nu - 1)), 1 + round(v * (nv - 1))] + M[:, 3]
    def p3(self, a): return self._uv(a, 0.5)


class Solid(Surface):
    """Flat faces: verts (n, 3), faces = lists of vertex indices."""

    def __init__(self, space, verts, faces, **kw):
        self.faces = faces
        V = verts if callable(verts) else (lambda: np.asarray(verts, float))
        super().__init__(space, Data.of(V), **kw)

    def build(self, g):
        P = np.asarray(g.arr(), float)
        mid = P.mean(0)
        vs, quads, n = [], [], 0
        fine = self._bkey()[-1]
        if fine:
            k = 14 if len(self.faces) <= 6 else 5
            ij = [(i, j) for i in range(k + 1) for j in range(k + 1 - i)]
            at = {x: m for m, x in enumerate(ij)}
            W = np.array([(k - i - j, i, j) for i, j in ij]) / k
            small = [(at[i, j], at[i + 1, j], at[i, j + 1]) for i, j in ij if i + j < k] + \
                    [(at[i + 1, j], at[i + 1, j + 1], at[i, j + 1]) for i, j in ij if i + j < k - 1]
        for f in self.faces:
            p = P[list(f)]
            # Newell's normal, facing out
            q = np.roll(p, -1, 0)
            N = np.cross(p, q).sum(0)
            N = N / max(np.linalg.norm(N), 1e-12)
            if N @ (p.mean(0) - mid) < 0:
                N = -N
            tris = _earclip(p, N)
            uv = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float) if len(p) == 4 else np.full((len(p), 2), 0.5)
            vs.append(np.column_stack([p, np.tile(N, (len(p), 1)), np.broadcast_to(self._col(p, uv[:, 0], uv[:, 1]), p.shape), uv]))
            if fine:       # see-through faces are cut small, so they sort correctly against whatever crosses them
                T = np.array([[vs[-1][i] for i in t] for t in tris])
                vs[-1] = np.einsum("pc,tck->tpk", W, T).reshape(-1, 11)
                quads += [[n + j * len(W) + i for i in (*t, t[0], t[0], t[0])] for j in range(len(tris)) for t in small]
            else:
                quads += [[n + i for i in (*t, t[0], t[0], t[0])] for t in tris]      # the second triangle is empty
            n += len(vs[-1])
        return _Mesh(np.concatenate(vs), np.array(quads), P)

    def _bkey(self): return (self.cfn, self.zc, len(self.faces) <= 24 and self.get("fill")[3] < 0.996)
    def _uv(self, u, v): return self.center3()


def _earclip(p, N):
    """Triangles of a flat polygon."""
    n = len(p)
    if n <= 4 or n > 400:
        return [(0, i, i + 1) for i in range(1, n - 1)]
    a = np.eye(3)[np.argmin(abs(N))]
    x = np.cross(N, a)
    x /= np.linalg.norm(x)
    q = np.column_stack([p @ x, p @ np.cross(N, x)])
    cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    idx = list(range(n))
    if sum(cr((0, 0), q[i], q[(i + 1) % n]) for i in range(n)) < 0:
        idx.reverse()
    out = []
    while len(idx) > 3:
        for k in range(len(idx)):
            i, j, l = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if cr(q[i], q[j], q[l]) <= 1e-12:
                continue
            if any(cr(q[i], q[j], q[m]) >= 0 and cr(q[j], q[l], q[m]) >= 0 and cr(q[l], q[i], q[m]) >= 0 for m in idx if m not in (i, j, l)):
                continue
            out.append((i, j, l))
            idx.pop(k)
            break
        else:
            break
    return out + [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)]


class Cubes(Surface):
    """Many boxes as one object; the data is rows of (center, size, color)."""
    def build(self, g):
        R = np.asarray(g.arr(), float)
        return _Mesh(*solids.boxes(R[:, :3], R[:, 3:6], R[:, 6:9]))

    def _uv(self, u, v): return self.center3()

    def flattened(self, z):
        g = self.get("geom")

        def fn():
            R = np.array(g.arr(), float)
            R[:, 2], R[:, 5] = z, 0.0
            return R
        return Data.of(fn)


class Patch(Surface):
    """A flat region with any outline, holes too. The data is (loops as (k, 2) arrays, origin, right, up)."""
    def __init__(self, space, fn, color=YELLOW, opacity=0.5, shade=0.35, **kw):
        super().__init__(space, Data.of(fn), color=color, opacity=opacity, shade=shade, mesh=False, **kw)

    def build(self, g):
        loops, o, r, u = g.arr()
        q = solids.trapezoids(loops)
        P = o + q[..., :1] * r + q[..., 1:] * u
        n = len(q)
        lo, hi = (q.reshape(-1, 2).min(0), q.reshape(-1, 2).max(0)) if n else (0, 1)
        v = np.concatenate([P, np.broadcast_to(np.cross(r, u), P.shape), np.zeros(P.shape), (q - lo) / np.maximum(hi - lo, 1e-9)], -1).reshape(-1, 11)
        return _Mesh(v, np.arange(n)[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3]), P.reshape(-1, 3) if n else o[None])

    def _uv(self, u, v): return self.center3()


class Cast(Surface):
    """Another surface thrown onto a plane. The data is (corners, quads)."""
    def build(self, g):
        P, q = g.arr()
        ok = np.isfinite(P).all(1)
        v = np.zeros((len(P), 11))
        v[:, :3], v[:, 5] = np.where(ok[:, None], P, 0), 1.0
        return _Mesh(v, q[ok[q].all(1)], P[ok])

    def _uv(self, u, v): return self.center3()


class Pixels:
    """What is painted on a surface: an image (path or array) or a function of (u, v) in 0..1, u around and v up."""
    def __init__(self, src, colors=None, size=(1024, 512)):
        self.src, self.colors, self.memo, self.size = freeze(src) if callable(src) else src, colors, Memo(), size
        self.pixels(None)

    def pixels(self, view):
        def make():
            a = self.src
            if callable(a):
                w, h = self.size
                a = np.asarray(_call(a, tuple(np.meshgrid((np.arange(w) + 0.5) / w, 1 - (np.arange(h) + 0.5) / h)), "a texture"))
                a = _shades(a, self.colors) if a.ndim == 2 else a
            elif isinstance(a, str):
                from PIL import Image as I
                a = np.asarray(I.open(a).convert("RGBA"))
            a = np.asarray(a)
            a = (np.clip(np.nan_to_num(a), 0, 1) * 255).round().astype(np.uint8) if a.dtype != np.uint8 else a
            a = np.repeat(a[..., None], 3, -1) if a.ndim == 2 else a
            if a.shape[-1] == 3:
                a = np.concatenate([a, np.full(a.shape[:2] + (1,), 255, np.uint8)], -1)
            return np.concatenate([(a[..., :3].astype(np.uint16) * a[..., 3:] // 255).astype(np.uint8), a[..., 3:]], -1)
        return self.memo(None, make)

    def until(self, t): return self.memo.until(t)


class Curve(Obj3):
    """A line through 3D points; stroke_width in the usual units, constant on screen."""

    def __init__(self, space, data, color=YELLOW, stroke_width=3.0, opacity=1.0, dash=None, color_fn=None, glow=False, cut=None, **kw):
        self.colors = color if isinstance(color, (list, tuple)) and not isinstance(color[0], (int, float)) else None
        self.cfn, color = freeze(color_fn) if color_fn else None, color[-1] if self.colors else color
        super().__init__(space, data, color, opacity, tuple(map(float, stroke_width)) if isinstance(stroke_width, (tuple, list)) else float(stroke_width))
        if dash:
            self.set_dash(*(dash if isinstance(dash, (tuple, list)) else (0.12, 0.1)))
        if glow:
            self.set_glow(*(glow if isinstance(glow, (tuple, list)) else (18.0, 0.55)))
        if self.colors or self.cfn:
            self.s["cmix"] = 1.0
        if cut:
            self.cut(*cut)
        self._style(kw)
        if not CLOCK.live:
            self.built()

    def build(self, g):
        P = _split(np.asarray(g.arr(), float))
        if P and P[0].shape[1] == 6:       # with a color for every point
            return _Poly([p[:, :3] for p in P], col=[p[:, 3:] for p in P if len(p) > 1])
        return _Poly(P, col=self._col(P) if self.colors or self.cfn else None)

    def _col(self, P):
        """Colors along it: by height for a list, else by color_fn(x, y, z, s), s from 0 to 1 along the length."""
        z = np.concatenate([p[:, 2] for p in P]) if P else np.zeros(1)
        k = 4 if self.cfn is None else len([p for p in inspect.signature(self.cfn).parameters.values() if p.default is p.empty])
        full = [None]

        def col(p, s):
            if self.cfn is None:
                return _shades(p[:, 2], self.colors, z.min(), z.max())
            c = np.asarray(self.cfn(*(p[:, 0], p[:, 1], p[:, 2], s)[:k]))
            if np.iscomplexobj(c) or c.shape == s.shape:
                if full[0] is None and len(P) > 1 and k < 4 and not np.iscomplexobj(c):      # one scale for all the parts
                    v = np.concatenate([np.broadcast_to(self.cfn(*q[:, :3].T[:k]), len(q)) for q in P])
                    full[0] = np.nanmin(v), np.nanmax(v)
                return _shades(c, self.colors, *(full[0] or (None, None)))
            return np.broadcast_to(c, p.shape)
        return col

    def become_curve(self, f, t_range=None):
        self.put("geom", self.make(f, t_range))
        return self

    def p3(self, a):
        """3D point at fraction a of the length."""
        b, M = self.built(), self.model()
        v = b.v[b.v[:, 3] >= 0]
        q = np.array([np.interp(a, v[:, 3], v[:, j]) for j in range(3)])
        return M[:, :3] @ q + M[:, 3]


class Rows(Curve):
    """Many separate lines drawn at once; the data is (parts, points, 8) rows for the line shader."""
    def build(self, g): return _Poly.raw(np.asarray(g.arr(), float))


class Arrow3(Curve):
    """Shaft plus a tip that always shows its flat side."""

    def __init__(self, space, data, color=WHITE, thickness=3.0, **kw):
        self.th = thickness * 0.015
        self._cut = {}
        super().__init__(space, data, color=color, stroke_width=self.th * 100, **kw)

    def polys(self, trim):
        """The arrow drawn only up to trim[1]: the tip rides along the front."""
        b = self.built()
        if trim == (0.0, 1.0):
            return b
        key = (id(b), trim)
        if self._cut.get("k") != key:
            a, h = b.lo_hi
            self._cut = {"k": key, "v": self._make(a + (h - a) * trim[0], a + (h - a) * trim[1]), "b": b}
        return self._cut["v"]

    def _make(self, a, b):
        L = float(np.linalg.norm(b - a))
        if L < 1e-6:
            return _ArrowPoly([np.array([a, a + 1e-6])], (a, b))
        tip = min(self.th * 5 * 0.95, L * 0.5)
        c = b - (b - a) / L * tip
        k = tip / (self.th * 5 * 0.95)
        return _ArrowPoly([np.array([a, c]), np.array([c, b])], (a, b), [[0.0, 0.9], [0.9, 1.0]], [[1.0, 1.0], [5.0 * k, 0.0]])

    def build(self, g):
        p = np.asarray(g.arr(), float)
        return self._make(p[0], p[1])

    def become_arrow(self, a, b):
        self.put("geom", Data.of(lambda: np.array([_p3(a), _p3(b)])))
        return self
    put_start_and_end_on = become_arrow


class _ArrowPoly(_Poly):
    __slots__ = ("lo_hi",)

    def __init__(self, parts, ends, s=None, wf=None):
        super().__init__(parts, s, wf)
        self.lo_hi = ends


class Dots3(Obj3):
    """One dot or thousands: hard discs, or soft lights with glow=2."""
    kind = "pts"

    def __init__(self, space, data, color=YELLOW, radius=0.08, glow=0.0, opacity=1.0, colors=None, sizes=None, cut=None, **kw):
        self.cols, self.sizes = colors, sizes
        super().__init__(space, data, color, opacity, 0.0)
        self.s["rad"], self.s["glw"] = float(radius), float(glow)
        if colors is not None:
            self.s["cmix"] = 1.0
        if cut:
            self.cut(*cut)
        self._style(kw)
        if not CLOCK.live:
            self.built()

    DEF = {**Obj3.DEF, "rad": 0.08, "glw": 0.0}

    def build(self, g):
        P = np.asarray(g.arr(), float).reshape(-1, 3)
        c = _val(self.cols)
        c = np.zeros((len(P), 3)) if c is None else _each(c, len(P))
        k = _val(self.sizes)
        return _Pts(P, c, 1.0 if k is None else k)

    def set_radius(self, r):
        self.put("rad", float(r))
        return self

    def _pad(self): return self.get("rad")

    def p3(self, a):
        b, M = self.built(), self.model()
        return M[:, :3] @ b.v[int(a * (len(b.v) - 1)), :3] + M[:, 3]


class Balls(Dots3):
    """Lit spheres, one or thousands, for the price of dots."""
    kind = "balls"


class _Pts:
    __slots__ = ("v", "lo", "hi")

    def __init__(self, P, c, k=1.0):
        ok = np.isfinite(P).all(1)
        self.v = np.column_stack([P[ok], c[ok], np.broadcast_to(k, len(P))[ok]]).astype("f4")
        self.lo, self.hi = (P[ok].min(0), P[ok].max(0)) if ok.any() else (np.zeros(3), np.zeros(3))


class Group3(Mob):
    """Several 3D things moved as one (shift, scale and rotate about their common center)."""

    def __init__(self, space, *subs):
        self.space = space
        super().__init__(*subs)

    def objs(self):
        return [m for x in self.subs for m in (x.objs() if isinstance(x, Group3) else [x])]

    def center3(self):
        c = np.concatenate([o.corners() for o in self.objs() if isinstance(o, Obj3)])
        return (c.min(0) + c.max(0)) / 2

    def shift(self, *vs):
        for o in self.objs():
            o.shift(*vs)
        return self

    def move_to(self, p, aligned_edge=None): return self.shift(_p3(p) - self.center3())

    def scale(self, k, about_point=None, about_edge=None):
        q = self.center3() if about_point is None else _p3(about_point)
        for o in self.objs():
            o.scale(k, about_point=q)
        return self

    def rotate(self, angle, axis=OUT, about_point=None, about_edge=None):
        q = self.center3() if about_point is None else _p3(about_point)
        for o in self.objs():
            o.rotate(angle, axis, about_point=q)
        return self


class Axes3(Group3):
    """Three thin lines with ticks. c2p(x, y, z) takes numbers or arrays; graph/surface/curve/dot take axis coordinates."""

    def __init__(self, space, x_range, y_range, z_range, lengths=None, color=GREY_B, stroke_width=2.0, ticks=True, labels=None, tick_size=0.07,
                 font_size=30):
        R = [tuple(r) if len(r) > 2 else (r[0], r[1], 1.0) for r in (x_range, y_range, z_range)]
        self.ranges = R
        k = [(l / (r[1] - r[0])) if l else 1.0 for l, r in zip(lengths or (None,) * 3, R)]
        self.k = np.array(k)
        super().__init__(space)
        o = np.array([min(max(0.0, r[0]), r[1]) for r in R])
        for i, (a, b, st) in enumerate(R):
            e, side = np.eye(3)[i], np.eye(3)[1 if i == 0 else 0]
            p, q = o + (a - o[i]) * e, o + (b - o[i]) * e
            parts = [np.array([p, q]) * self.k]
            if ticks and st:
                for j in range(math.ceil(a / st - 1e-9), math.floor(b / st + 1e-9) + 1):
                    if abs(j * st - o[i]) > 1e-9:
                        c = (o + (j * st - o[i]) * e) * self.k
                        parts.append(np.array([c - tick_size * side, c + tick_size * side]))
            rows = np.concatenate([np.vstack([x, np.full(3, np.nan)]) for x in parts])
            self.add(Curve(space, Data.of(lambda rows=rows: rows), color=color, stroke_width=stroke_width))
        self.x_axis, self.y_axis, self.z_axis = self.subs[:3]
        self.labels = []
        for i, tex in enumerate(labels or ()):
            if tex:
                end = (o + (R[i][1] - o[i]) * np.eye(3)[i]) * self.k + 0.3 * np.eye(3)[i]
                self.labels.append(space.label(tex, end, direction=ORIGIN, font_size=font_size))
        self.add(*self.labels)

    def c2p(self, x, y=0.0, z=0.0):
        x, y, z = np.broadcast_arrays(*(np.asarray(c, float) for c in (x, y, z)))
        return np.stack([x, y, z], -1) * self.k
    coords_to_point = c2p

    def _in(self, f): return lambda *a: _scale3(f(*a), self.k)
    def surface(self, f, u_range, v_range, **kw): return self.space.surface(self._in(f), u_range, v_range, **kw)
    def curve(self, f, t_range=(0, 1), **kw): return self.space.curve(self._in(f), t_range, **kw)
    def dot(self, p, **kw): return self.space.dot((lambda: self.c2p(*_p3(p))), **kw)
    def arrow(self, a, b, **kw): return self.space.arrow((lambda: self.c2p(*_p3(a))), (lambda: self.c2p(*_p3(b))), **kw)
    def line(self, a, b, **kw): return self.space.line((lambda: self.c2p(*_p3(a))), (lambda: self.c2p(*_p3(b))), **kw)
    def label(self, m, at, **kw): return self.space.label(m, (lambda: self.c2p(*_p3(at))), **kw)

    def graph(self, f, x_range=None, y_range=None, **kw):
        """Surface z = f(x, y) in these axes' coordinates."""
        return self.space.graph(f, x_range or self.ranges[0][:2], y_range or self.ranges[1][:2], scale=self.k, **kw)


def _scale3(r, k):
    return tuple(c * s for c, s in zip(r, k)) if isinstance(r, (tuple, list)) else np.asarray(r) * k


class Section(Group3):
    """The exact cross-section of surfaces by a plane: .outline and .fill (None for an open cut)."""
    def __init__(self, space, objs, normal, at, color, opacity, stroke_width, base, **kw):
        self.normal, self.offset, memo = _keep(normal), _keep(at), Memo()
        surfs = [m for o in objs for m in o.leaves() if isinstance(m, Surface)]
        if not surfs:
            raise ValueError("slice() needs a surface: a graph, sphere, box, revolve...")

        def cross():
            n, a = _plane(self.normal, self.offset)
            out = []
            for m in surfs:
                b, M = m.built(), m.model()
                P = b.v[:, :3].astype(float) @ M[:, :3].T + M[:, 3]
                out += solids.level_lines(P, b.q.reshape(-1, 3), P @ n, a)
            return out, n * a, *solids.plane_axes(n), n
        self.cross = lambda: memo(None, cross)

        def rows():
            ls = self.cross()[0]
            return np.concatenate([np.vstack([p, np.full(3, np.nan)]) for p in ls]) if ls else np.full((2, 3), np.nan)

        def region():
            ls, o, r, u, n = self.cross()
            return [np.stack([(p - o) @ r, (p - o) @ u], 1) for p in self._closed(ls, base)], o + 0.002 * n, r, u
        self.region = region
        closed = base is not None or not self.cross()[0] or any(np.allclose(p[0], p[-1], atol=1e-5) for p in self.cross()[0])
        inside = color if opacity < 1 else interpolate_color(BLACK, color, 0.72)      # a solid face: darker, so its outline still shows
        self.fill = Patch(space, region, color=inside, opacity=opacity, **kw) if closed and opacity else None
        self.outline = Curve(space, Data.of(rows), color=color, stroke_width=stroke_width)
        super().__init__(space, *([self.fill] if self.fill else []), self.outline)

    @staticmethod
    def _closed(ls, base):
        out = []
        for p in ls:
            if np.allclose(p[0], p[-1], atol=1e-5):
                out.append(p[:-1])
            elif base is not None:
                out.append(np.vstack([p, [*p[-1, :2], base], [*p[0, :2], base]]))
        return out

    def area(self):
        """The area of the cut, exact for the mesh. Reads trackers, so DecimalNumber(cut.area) stays live."""
        return solids.area(self.region()[0])


class Sheet(Mob):
    """Ordinary 2D mobs painted on a surface, or on a flat panel standing in space; each can still be animated by itself."""
    def __init__(self, space, mobs, surf, box, res=150):
        super().__init__(*mobs)
        self.space, self.surf, self.box, self.res, self._pic = space, surf, box and tuple(map(float, box)), res, None
        for m in self.family():
            m.space = space
        space._own(self)

    def extent(self):
        """The 2D rectangle that is painted: a panel is as big as what is on it at the moment, in steps of half a unit."""
        if self.box:
            return self.box
        on = [m for m in self.leaves() if CLOCK.t is None or self.space._on(self, m)] or self.leaves()
        b = np.array([x for x in (m._bbox1() for m in on) if x])
        return (*(np.floor(b[:, :2].min(0) * 2 - 0.2) / 2).tolist(), *(np.ceil(b[:, 2:].max(0) * 2 + 0.2) / 2).tolist()) if len(b) else (-1.0, -1.0, 1.0, 1.0)

    def pixels(self, view):
        import skia
        ls = [m for m in self.leaves() if m is not self and self.space._on(self, m)]
        t = CLOCK.t
        sig = tuple((id(m), id(m.now())) if isinstance(m, Live) else id(m) for m in ls)
        if self._pic and self._pic[0] <= t < self._pic[1] and self._pic[2] == sig:
            return self._pic[3]
        x0, y0, x1, y1 = self.extent()
        k = min(self.res, 2048 / max(x1 - x0, y1 - y0))
        w, h = max(8, round((x1 - x0) * k)), max(8, round((y1 - y0) * k))
        kx, ky = w / (x1 - x0), h / (y1 - y0)
        k = math.sqrt(kx * ky)
        s = skia.Surface.MakeRaster(skia.ImageInfo.Make(w, h, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType))
        c = s.getCanvas()
        c.concat(skia.Matrix.MakeAll(kx, 0, -x0 * kx, 0, -ky, y1 * ky, 0, 0, 1))
        v = type(view)((kx, 0.0, 0.0, -ky, -x0 * kx, y1 * ky), k, 1.0, view.painter)
        for m in ls:
            v.leaf(c, m)
        a = np.array(s.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType))
        a[..., :3] = (a[..., :3].astype(np.uint16) * a[..., 3:] + 127) // 255
        self._pic = t, min([m.until(t) for m in ls], default=INF), sig, a, [m.now() for m in ls if isinstance(m, Live)]
        return a


class Rise(Anim):
    """Rise(hill): a surface, a field of columns or a solid grows up from the floor (z = floor)."""
    run_time = 2.0

    def setup(self, floor=0.0): self.floor = floor

    def run(self, sc, t0, T):
        up = [m for m in self.leaves() if isinstance(m, Surface) and not isinstance(m, (Patch, Cast))]
        rest = [m for m in self.leaves() if m not in up]
        if rest:
            FadeIn(*rest).run(sc, t0, T)
        enter(sc, up, t0)
        for m, (a, b) in self.each(up, t0, T):
            g, flat = m.s["geom"], m.flattened(self.floor)
            hold(m, "geom", t0, a, flat)
            m.key("geom", a, b, g, self.rate_func, a=flat)


class Tour(Anim):
    """The camera flies through several views without stopping at each."""
    run_time = 6.0
    rate_func = staticmethod(linear)

    def __init__(self, space, views, **kw):
        self.views = views
        super().__init__(space, **kw)

    def run(self, sc, t0, T):
        sp = self.mobs[0]
        now_ = {k: sp.tr[k].at(t0) if sp.tr and k in sp.tr else sp.s[k] for k in ("theta", "phi", "zoom", "center", "persp", "roll")}
        at, V = [0.0], [now_]
        when = [(0, 0.0)] + [(i + 1, float(v[0])) for i, v in enumerate(self.views) if isinstance(v, tuple)]
        if when[-1][0] < len(self.views):
            when.append((len(self.views), 1.0))                  # views without a time are spread between those that have one
        for i, v in enumerate(self.views):
            v = v[1] if isinstance(v, tuple) else v
            at.append(float(np.interp(i + 1, *zip(*when))))
            V.append({**V[-1], **{k: tuple(map(float, _p3(x))) if k == "center" else float(x) for k, x in v.items()}})
        if any(b <= a for a, b in zip(at, at[1:])) or at[-1] > 1:
            raise ValueError("tour() times must go up from 0 to at most 1")
        sc.stage(sp, t0)
        for k in now_:
            if all(v[k] == now_[k] for v in V):
                continue
            y = np.array([np.atleast_1d(np.log(v[k]) if k == "zoom" else v[k]) for v in V], float)
            f = _hermite(np.array(at), y)
            out = (lambda e, f=f: math.exp(f(e)[0])) if k == "zoom" else (lambda e, f=f: tuple(map(float, f(e)))) if k == "center" else (lambda e, f=f: float(f(e)[0]))
            sp.key(k, t0, t0 + T, V[-1][k], self.rate_func, out)
        if sp.s.get("drift") and any("theta" in (v[1] if isinstance(v, tuple) else v) for v in self.views):
            sp.key("drift", t0, t0 + min(1.0, T), 0.0)


def _hermite(x, y):
    """A smooth curve through the points that never swings past them, at rest at both ends."""
    d = np.diff(y, axis=0) / np.diff(x)[:, None]
    m = np.zeros_like(y)
    a, b = d[:-1], d[1:]
    with np.errstate(all="ignore"):
        m[1:-1] = np.where(a * b > 0, 2 * a * b / (a + b), 0)

    def f(e):
        i = int(np.clip(np.searchsorted(x, e, "right") - 1, 0, len(x) - 2))
        h = x[i + 1] - x[i]
        u = min(1.0, max(0.0, (e - x[i]) / h))
        return y[i] * (1 + 2 * u) * (1 - u) ** 2 + h * m[i] * u * (1 - u) ** 2 + y[i + 1] * u * u * (3 - 2 * u) + h * m[i + 1] * u * u * (u - 1)
    return f


class Label(Mob):
    """A 2D mob pinned to a point in space: always faces you, always the same size."""
    DEF = {**Mob.DEF, "at": (0.0, 0.0, 0.0)}

    def __init__(self, space, mob, at, direction=UP, buff=0.12, back=True, hide=False):
        super().__init__()
        self.space, self.mob, self.hide = space, mob, hide
        self.fn = freeze(at) if callable(at) and not isinstance(at, Mob) else (lambda: at.center3()) if isinstance(at, (Obj3, Group3)) else None
        self.s["at"] = tuple(map(float, _p3(self.fn() if self.fn else at)))
        self.memo = Memo()
        self.a0 = space.project(self.s["at"])[:2]
        mob.move_to(ORIGIN)
        d = np.asarray(direction, float)
        mob.shift((self.a0[0], self.a0[1], 0) - mob.get_corner(-d) + buff * d)
        if back and not any(m.get("back") for m in mob.leaves()):
            mob.set_backstroke(BLACK, 5)
        for m in mob.family():
            m.space = space
        self.add(mob)
        space._own(self)

    def center3(self):
        p = np.array(self.get("at"))
        return p if self.fn is None else p + (_p3(self.memo(None, self.fn)) - self.s["at"])

    def shift(self, *vs):
        self.put("at", tuple(map(float, np.array(self.get("at")) + sum(_p3(v) for v in vs))))
        return self

    def move_to(self, p, aligned_edge=None): return self.shift(_p3(p) - self.center3())

    def scale(self, k, about_point=None, about_edge=None):
        if about_point is None:
            self.mob.scale(k)
        return self

    def rotate(self, angle, axis=OUT, about_point=None, about_edge=None):
        if about_point is not None:
            q = _p3(about_point)
            self.move_to(q + _rot3((angle, *_p3(axis))) @ (self.center3() - q))
        return self

    def until(self, t): return min(super().until(t), self.memo.until(t))


class Flat(Mob):
    """Ordinary 2D mobs lying in the plane z = 0."""

    def __init__(self, space, *mobs):
        super().__init__(*mobs)
        self.space = space
        for m in self.family():
            m.space = space
        space._own(self)


# ---------- the viewport
class Space(Mob):
    """A window into 3D. phi=0 looks straight down (the plane z=0 then matches 2D coordinates exactly); phi tilts, theta
    turns, zoom scales, center is the point in the middle, persp 0 = orthographic, 1 = a strong 45 degree lens."""
    DEF = {**Mob.DEF, "theta": -30 * DEG, "phi": 70 * DEG, "zoom": 1.0, "center": (0.0, 0.0, 0.0), "persp": 0.5, "drift": 0.0, "roll": 0.0, "fog": 0.0}
    draws_on = True      # ShowCreation(space) and Write(space) draw what's in it, see visible()

    def __init__(self, width=FRAME_WIDTH, height=FRAME_HEIGHT, theta=-30 * DEG, phi=70 * DEG, zoom=1.0, center=(0, 0, 0), persp=0.5, roll=0.0,
                 clip=False, fog=0.0):
        super().__init__()
        self.size, self.clip = (float(width), float(height)), clip
        self.objs, self._img, self._auto, self.steers, self._steer = [], None, set(), [], Memo()
        self.s.update(theta=float(theta), phi=float(phi), zoom=float(zoom), center=tuple(map(float, _p3(center))), persp=float(persp), roll=float(roll), fog=float(fog))

    def drawable(self): return True

    def _bbox1(self):
        w, h = self.size[0] / 2, self.size[1] / 2
        q = apply(self.get("m"), np.array([(-w, -h), (w, -h), (w, h), (-w, h)]))
        return (*q.min(0), *q.max(0))

    def copy(self):
        raise TypeError("a Space can't be copied: make another one")

    def pfp(self, a): return self.get_center()

    # ---- camera
    def orient(self, theta=None, phi=None, zoom=None, center=None, persp=None, roll=None):
        """sp.animate.orient(theta=20*DEG, phi=60*DEG). Ends a spin."""
        for k, v in (("theta", theta), ("phi", phi), ("zoom", zoom), ("persp", persp), ("roll", roll)):
            if v is not None:
                self.put(k, float(v))
        if center is not None:
            self.look_at(center)
        if theta is not None and self.get("drift"):
            self.put("drift", 0.0)
        return self

    reorient = orient

    def look_at(self, p):
        self.put("center", tuple(map(float, _p3(p))))
        return self

    def zoom_to(self, z):
        self.put("zoom", float(z))
        return self

    def flat_view(self): return self.orient(theta=0.0, phi=0.0)

    def face(self, normal=OUT, at=None, persp=0.0, zoom=None):
        """Look straight at a plane from the side its normal points to: with persp=0 the 3D view is then an exact 2D diagram.
        sp.animate.face(RIGHT) shows y across and z up; face(OUT) is the floor plan; `at` is the point to center on."""
        n = unit(_p3(_val(normal)))
        flat = math.hypot(n[0], n[1]) < 1e-6
        t0, t = self.get("theta"), 0.0 if flat else math.atan2(n[0], -n[1])
        t += TAU * round((t0 - t) / TAU)       # the short way round
        return self.orient(theta=t, phi=math.acos(max(-1.0, min(1.0, n[2]))), persp=persp, zoom=zoom, center=at)

    def set_fog(self, k):
        """Things fade into the dark with distance behind the center: 0 none, 1 strong."""
        self.put("fog", float(k))
        return self

    def tour(self, *views, **kw):
        """An animation through several views in one smooth move: s.play(sp.tour(dict(phi=60*DEG), dict(theta=1, zoom=2), run_time=8)).
        A view is a dict of orient() options; (0.3, dict(...)) says when, as a fraction of the run time."""
        return Tour(self, views, **kw)

    def steer(self, fn, ramp=1.0):
        """From now on the camera obeys fn() -> dict(theta=, phi=, zoom=, center=, ...), a function of trackers or now(): ride along a
        curve, orbit, keep something in view. Eases in over `ramp` seconds. steer(None) hands back, just as smoothly."""
        t = CLOCK.scene.t if CLOCK.scene else 0.0
        if self.steers and self.steers[-1][1] > t:
            self.steers[-1][1] = t
        if fn is not None:
            self.steers.append([t, INF, freeze(fn), max(float(ramp), 1e-6)])
        return self

    def follow(self, obj, ramp=1.0):
        """Keep a 3D object, or the point a function gives, in the middle. follow(None) stops."""
        return self.steer(None if obj is None else lambda: dict(center=_p3(obj)), ramp)

    def _steered(self, v):
        t = CLOCK.t if CLOCK.t is not None else CLOCK.scene.t if CLOCK.scene else 0.0
        for a, b, fn, ramp in self.steers:
            if t < a or t >= b + ramp:
                continue
            w = smooth(min(1.0, (t - a) / ramp)) if CLOCK.t is not None or t > a else 1.0
            w *= 1 - smooth((t - b) / ramp) if t > b else 1.0
            for k, x in self._steer(fn, fn).items():
                x = np.array(_p3(x)) if k == "center" else float(x)
                v[k] = np.array(v[k]) * (1 - w) + x * w if k == "center" else v[k] + (x - v[k]) * w
        return v

    def spin(self, rate=2.0, start=None):
        """Turn slowly from now on, in degrees per second (spin(0) stops). Runs under everything else."""
        t = start if start is not None else CLOCK.scene.t if CLOCK.scene else 0.0
        far = 1e5
        self.key("drift", t, t + far, self._drift(t) + rate * DEG * far, linear)
        return self

    def _drift(self, t): return self.tr["drift"].at(t) if self.tr and "drift" in self.tr else self.s.get("drift", 0.0)

    def camera(self):
        """(4x4 view matrix, 1/focal distance)."""
        g = {k: self.get(k) for k in ("theta", "phi", "roll", "zoom", "center", "persp")}
        g["theta"] += self.get("drift") if CLOCK.t is not None else self._drift(CLOCK.scene.t if CLOCK.scene else 0.0)
        if self.steers:
            g = self._steered(g)
        R = _rot3((g["theta"], 0, 0, 1)) @ _rot3((g["phi"], 1, 0, 0)) @ _rot3((g["roll"], 0, 0, 1))
        V = np.eye(4)
        V[:3, :3] = R.T * g["zoom"]
        V[:3, 3] = -V[:3, :3] @ np.array(g["center"])
        return V, g["persp"] / FOCAL

    def project(self, p):
        """Where a 3D point (or (n, 3) array) appears on the 2D frame: Tex(...).next_to(sp.project((1, 0, 2)), UP)."""
        p = _p3(p) if not (isinstance(p, np.ndarray) and p.ndim == 2) else p
        V, d = self.camera()
        v = p @ V[:3, :3].T + V[:3, 3]
        w = np.maximum(1 - v[..., 2:3] * d, 0.02)
        q = apply(self.get("m"), v[..., :2] / w)
        return np.concatenate([q, np.zeros(q.shape[:-1] + (1,))], -1)

    # ---- things
    def _own(self, m):
        if not CLOCK.live:
            self.objs.append(m)
            m._since = len(self.ons)

    def _on(self, owner, leaf):
        """Is it on screen? Things brought in by their own animation follow that; the rest came with the Space, if they
        were in it when it was added (so a Transform's target, say, stays invisible)."""
        v = leaf.get("on3")
        if v is not None:
            return v
        t = CLOCK.t if CLOCK.t is not None else INF
        return any(a <= t for i, (a, *_) in enumerate(self.ons) if i >= owner._since and i not in self._auto)

    def _show(self, leaf, t, on):
        """Called when a leaf of this space goes on or off screen."""
        sc = CLOCK.scene
        if isinstance(leaf, Live) and leaf not in self.objs:
            self._own(leaf)
        if leaf.tr is None:
            leaf.tr = {}
        if "on3" not in leaf.tr:
            home = next((o for o in self.objs if o is leaf or leaf in o.family()), None)      # it may have come with the space already
            came = home is not None and any(a <= t for i, (a, *_) in enumerate(self.ons) if i >= home._since and i not in self._auto)
            leaf.tr["on3"] = Track(False if on and not came else None)
        if on != leaf.tr["on3"].at(t):
            leaf.key("on3", t, t, on)
        if on and sc and not self.staged():
            off = self.ons[-1][1] if self.ons else None      # what left with the Space last time stays gone
            for m in [m for o in self.objs for m in o.leaves() if m is not leaf] if off is not None else ():
                x = m.tr and m.tr.get("on3")
                if x and x.t0s and x.t0s[-1] <= off and x.at(off):
                    m.key("on3", off, off, False)
            self._auto.add(len(self.ons))
            sc.stage(self, t)

    def axes(self, x_range=(-3, 3), y_range=(-3, 3), z_range=(0, 2), **kw):
        """axes((-3, 3), (-3, 3), (0, 2), labels=("x", "y", "z"), lengths=(6, 6, 3))"""
        return Axes3(self, x_range, y_range, z_range, **kw)

    def surface(self, f, u_range=(0, 1), v_range=(0, 1), n=(80, 80), **kw):
        """Parametric: f(u, v) -> x, y, z on arrays. Options: color, opacity=.8, mesh=True | n | (nu, nv) | False,
        color=[low, ..., high] by height, color_fn=(x, y, z, u, v) -> rgb array, a number (mapped through colors=[...]),
        or a complex array (hue = its angle); z_clip=(lo, hi) cuts it off cleanly; texture=an image or f(u, v) with u, v in 0..1;
        opacity=0 leaves only the mesh; rim=1 makes a bubble, clear in the middle; fade=r dissolves it r from its center;
        cut=(normal, at) hides the part beyond a plane."""
        n, k = (n, n) if isinstance(n, int) else tuple(n), kw.pop("_graph", None)

        def make(f, ur=None, vr=None):
            return _surf_data(f, ur or u_range, vr or v_range, n, k)
        box = kw.pop("paint", None)
        s = Surface(self, make(f), **kw)
        s.make, s.is_graph, s.box = make, k is not None, box or (u_range[0], v_range[0], u_range[1], v_range[1])
        return s

    def graph(self, f, x_range=(-3, 3), y_range=(-3, 3), n=(80, 80), scale=None, **kw):
        """The surface z = f(x, y)."""
        return self.surface(f, x_range, y_range, n, _graph=np.ones(3) if scale is None else np.asarray(scale, float), pivot=(0, 0, 0), **kw)

    def plane(self, x_range=(-3, 3), y_range=(-3, 3), z=0.0, color="#29ABCA", opacity=0.25, mesh=None, **kw):
        """A flat translucent sheet with a unit grid."""
        mesh = mesh if mesh is not None else (round(x_range[1] - x_range[0]), round(y_range[1] - y_range[0]))      # opacity=0: only the grid
        return self.graph(lambda x, y: 0 * x + z, x_range, y_range, n=(24, 24), color=color, opacity=opacity, mesh=mesh, shade=0.0,
                          **{"mesh_color": color, "mesh_opacity": 0.8, **kw})

    def floor(self, r=8.0, z=0.0, color=GREY_C, step=1.0, opacity=0.0, mesh_opacity=0.45, **kw):
        """A square grid that dissolves into the dark r units out: something to stand on, with no edges to look at."""
        k = math.ceil(r / step)
        return self.plane((-k * step, k * step), (-k * step, k * step), z, color=color, opacity=opacity, mesh=2 * k, mesh_opacity=mesh_opacity,
                          **{"fade": r, **kw})

    def sphere(self, r=1.0, center=(0, 0, 0), color=BLUE, mesh=(24, 12), opacity=1.0, n=(72, 48), **kw):
        c = _p3(center)
        return self.surface(lambda u, v: (c[0] + r * np.cos(u) * np.sin(v), c[1] + r * np.sin(u) * np.sin(v), c[2] - r * np.cos(v)),
                            (0, TAU), (0, np.pi), n=n, color=color, mesh=mesh, opacity=opacity, pivot=c, **kw)

    def torus(self, R=2.0, r=0.7, center=(0, 0, 0), color=BLUE, mesh=(36, 16), opacity=1.0, n=(108, 48), **kw):
        c = _p3(center)
        return self.surface(lambda u, v: (c[0] + (R + r * np.cos(v)) * np.cos(u), c[1] + (R + r * np.cos(v)) * np.sin(u), c[2] + r * np.sin(v)),
                            (0, TAU), (0, TAU), n=n, color=color, mesh=mesh, opacity=opacity, pivot=c, **kw)

    def cylinder(self, r=1.0, height=2.0, center=(0, 0, 0), color=BLUE, mesh=(24, 4), opacity=1.0, r2=None, n=(72, 12), **kw):
        """The side of a cylinder along z; r2 = radius at the top (r2=0 is a cone)."""
        c, r2 = _p3(center), r if r2 is None else r2
        return self.surface(lambda u, v: (c[0] + (r + (r2 - r) * v) * np.cos(u), c[1] + (r + (r2 - r) * v) * np.sin(u), c[2] + (v - 0.5) * height),
                            (0, TAU), (0, 1), n=n, color=color, mesh=mesh, opacity=opacity, pivot=c, **kw)

    def cone(self, r=1.0, height=2.0, **kw): return self.cylinder(r, height, r2=0.0, **kw)

    def revolve(self, f, x_range=(0, 1), axis="x", angle=TAU, color=BLUE, mesh=(24, 8), opacity=1.0, caps=True, n=(96, 64), **kw):
        """A solid of revolution. axis="x" or "y": the graph y = f(x) in the plane z = 0 turned about that axis; axis="z": radius f(z)
        at height z. ShowCreation sweeps it out; `angle` may be a tracker. caps close the ends."""
        f, angle, (a, b) = freeze(f), _keep(angle), x_range
        caps = caps and axis != "y"

        def grid(nu, nv):
            w = np.linspace(0, float(_val(angle)), nu)
            w = np.concatenate([[2 * w[0] - w[1]], w, [2 * w[-1] - w[-2]]])
            x = np.linspace(a, b, nv - 4 if caps else nv + 2)
            y = np.asarray(_call(f, (x,), "a profile"), float) * np.ones_like(x)
            if caps:       # the end discs: center, rim, and the rim again so the edge stays sharp
                x, y = np.concatenate([[x[0]] * 3, x, [x[-1]] * 3]), np.concatenate([[-y[0], 0, y[0]], y, [y[-1], 0, -y[-1]]])
            else:
                x[0], x[-1] = 2 * x[1] - x[2], 2 * x[-2] - x[-3]
                y[0], y[-1] = 2 * y[1] - y[2], 2 * y[-2] - y[-3]
            (c, x), (s_, y) = np.meshgrid(np.cos(w), x, indexing="ij"), np.meshgrid(np.sin(w), y, indexing="ij")
            return np.stack({"x": (x, y * c, y * s_), "y": (x * c, y, -x * s_), "z": (y * c, y * s_, x)}[axis], -1)
        s = Surface(self, Data.of(grid, *n), color=color, mesh=mesh, opacity=opacity, **kw)
        s.box = (0, 0, 1, 1)
        return s

    def tube(self, path, t_range=(0, 1), r=0.08, color=YELLOW, n=(400, 14), mesh=False, opacity=1.0, **kw):
        """A lit tube along a curve: f(t) -> x, y, z, an (n, 3) array or a curve from this space. Knots, helices, wires. r may be a
        function of t. ShowCreation draws it from one end."""
        f = path if isinstance(path, (Obj3, np.ndarray)) else freeze(path)
        rr = freeze(r) if callable(r) else r

        def grid(nu, nv):
            ts = np.linspace(*[float(_val(x)) for x in t_range], nu - 2)
            if isinstance(f, (Obj3, np.ndarray)):
                P = f.built().v if isinstance(f, Obj3) else f
                P = P[P[:, 3] >= 0][:, :3].astype(float) if isinstance(f, Obj3) else P
                d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
                P = np.stack([np.interp(np.linspace(0, d[-1], nu - 2), d, P[:, j]) for j in range(3)], -1)
            else:
                P = np.array(_call(f, (ts,), "a tube"), float)
            shut = np.linalg.norm(P[0] - P[-1]) < 1e-3 * max(np.ptp(P, axis=0).max(), 1e-9)
            _, N, B = solids.frames(P, shut)
            k = np.asarray(rr(ts) if callable(rr) else _val(rr), float) * np.ones(len(P))
            i = np.concatenate([[1, 0], np.arange(len(P)), [-1, -2]]) if shut else np.concatenate([[0, 0], np.arange(len(P)), [-1, -1]])
            k = k[i]
            if not shut:       # closed ends
                k[0], k[1], k[-2], k[-1] = -k[0], 0, 0, -k[-1]
            v = np.linspace(0, TAU, nv)
            v = np.concatenate([[v[-2] - TAU], v, [v[1] + TAU]])
            return P[i][:, None] + k[:, None, None] * (N[i][:, None] * np.cos(v)[:, None] + B[i][:, None] * np.sin(v)[:, None])
        s = Surface(self, Data.of(grid, *n), color=color, mesh=mesh, opacity=opacity, **kw)
        s.box = (0, 0, 1, 1)
        return s

    @staticmethod
    def frame_at(f, t):
        """Where a curve f(t) is at t and how it bends there: (point, tangent, normal, binormal, curvature)."""
        return solids.frenet(f, float(_val(t)))

    # ---- planes and light: every plane is (normal, at)
    def slice(self, *objs, normal=(1, 0, 0), at=0.0, color=YELLOW, opacity=None, stroke_width=4.0, base=None, cut=False, **kw):
        """The exact cross-section of surfaces by a plane: a Group of .fill and .outline that follows trackers in `at` or `normal`.
        base=0 closes the cut through a graph down to that height. cut=True also hides the part of the surface beyond the plane,
        so an opaque solid shows its inside. .area() is its area."""
        opacity = opacity if opacity is not None else 1.0 if cut else 0.5
        c = Section(self, objs, normal, at, color, opacity, stroke_width, base, **kw)
        for m in ([m for o in objs for m in o.leaves() if isinstance(m, Obj3)] if cut else ()):
            m.cut(normal, at)
        return c

    def lift(self, obj, to=(0, 0), scale=1.0, color=None, fill_opacity=0.5, stroke_width=4, normal=None, center=None):
        """Take a slice (or any flat curve) out of space and lay it flat on the screen at `to`, in true shape: s.play(pic.go()).
        A live 2D mob driven by pic.u: 0 is exactly where the 3D one is seen, 1 is the flat figure. `center` is the 3D point that
        lands on `to` (default: the middle of the outline)."""
        line = obj.outline if isinstance(obj, Section) else obj
        n = obj.normal if isinstance(obj, Section) else normal if normal is not None else OUT
        u, c, to = ValueTracker(0.0), color or line.get("stroke")[:3], _p3(to)
        shut = isinstance(obj, Section) and obj.fill is not None

        def draw():
            from .shapes import Polygon, Polyline
            b, M, e = line.built().v, line.model(), u()
            nn = unit(_p3(_val(n)))
            r, up = solids.plane_axes(nn)
            if shut:
                loops, o, er, eu = obj.region()
                ps = [o + q[:, :1] * er + q[:, 1:] * eu for q in (np.vstack([l, l[:1]]) for l in loops)]
            else:
                rows = np.where(b[:, 3:4] >= 0, b[:, :3], np.nan)
                ps = [p @ M[:, :3].T + M[:, 3] for p in _split(rows) if len(p) > 2]
            if not ps:
                return Group()
            al = np.concatenate(ps)
            q0 = al @ r, al @ up
            c0 = [(q.min() + q.max()) / 2 for q in q0] if center is None else [_p3(_val(center)) @ r, _p3(_val(center)) @ up]
            out = []
            for p in ps:
                flat = np.stack([(p @ r - c0[0]) * scale + to[0], (p @ up - c0[1]) * scale + to[1], 0 * p[:, 0]], -1)
                q = (1 - e) * self.project(p) + e * flat
                out.append(Polygon(q[:-1], color=c, fill_opacity=fill_opacity, stroke_width=stroke_width) if shut
                           else Polyline(q, color=c, stroke_width=stroke_width))
            return Group(*out)
        m = Live(draw)
        m.u = u
        m.go = lambda run_time=2.0, **k: AnimationGroup(FadeIn(m, run_time=0.05), u.to(1.0, run_time=run_time, **k))
        return m

    def contours(self, surf, levels=10, by=None, color=WHITE, drop=0.0, floor=0.0, stroke_width=2.0, **kw):
        """Level curves on a surface, as one object. levels: how many, a list, or a function returning one; by=f(x, y, z) for the curves
        of something other than height; drop (0 to 1, a tracker is fine) lowers them onto the floor; color=[low, ..., high]."""
        by, levels, drop = by and freeze(by), _keep(levels), _keep(drop)
        cols = color if isinstance(color, (list, tuple)) and not isinstance(color[0], (int, float)) else [color] * 2

        def rows():
            d, out = float(_val(drop)), [np.full((2, 6), np.nan)]
            for m in surf.leaves():
                if not isinstance(m, Surface):
                    continue
                b, M = m.built(), m.model()
                P = b.v[:, :3].astype(float) @ M[:, :3].T + M[:, 3]
                g = P[:, 2] if by is None else np.asarray(by(*P.T), float) * np.ones(len(P))
                v = _val(levels)
                lo, hi = max(g.min(), m.zc[0]) if by is None else np.nanmin(g), min(g.max(), m.zc[1]) if by is None else np.nanmax(g)
                v = np.linspace(lo, hi, v + 2)[1:-1] if isinstance(v, int) else np.atleast_1d(np.asarray(v, float))
                for x, c in zip(v, _ramp(cols, (v - v.min()) / max(np.ptp(v), 1e-9))):
                    for p in solids.level_lines(P, b.q.reshape(-1, 3), g, x):
                        p = np.column_stack([p[:, :2], p[:, 2] * (1 - d) + floor * d + 0.004, np.broadcast_to(c, p.shape)])
                        out += [p, np.full((1, 6), np.nan)]
            return np.concatenate(out)
        c = Curve(self, Data.of(rows), color=cols[-1], stroke_width=stroke_width, **kw)
        c.s["cmix"] = 1.0
        return c

    def shadow(self, *objs, normal=OUT, at=0.0, light=None, color=None, opacity=0.35, stroke_width=None):
        """What things throw onto a plane (default: the floor, from straight above). light=(x, y, z) is a lamp: shadows spread out from
        it, and a lamp on top of a sphere standing on the floor makes the shadow its stereographic projection. Follows moves, morphs
        and trackers. For a wall use normal=RIGHT, at=-3."""
        normal, at, light = _keep(normal), _keep(at), _keep(light)

        def throw(P):
            n, a = _plane(normal, at)
            if light is None:
                return P + (a + 0.004 - P @ n)[:, None] * n
            L = _p3(_val(light))
            h = L @ n - a
            d = L @ n - P @ n
            with np.errstate(all="ignore"):
                k = np.where(d * np.sign(h) > 1e-3 * abs(h), h / d, np.nan)
            return L + (P - L) * k[:, None] + 0.004 * n * np.sign(h)

        def world(o):
            b, M = o.built(), o.model()
            return b, b.v[:, :3].astype(float) @ M[:, :3].T + M[:, 3]

        def one(o):
            c = color or (o.get("fill") or o.get("stroke") or (1.0, 1.0, 1.0))[:3]
            if isinstance(o, Surface):
                def mesh():
                    b, P = world(o)
                    return throw(P), b.q
                return Cast(self, Data.of(mesh), color=interpolate_color(BLACK, c, opacity), opacity=1.0, mesh=False, shade=0.0)
            if isinstance(o, Balls):
                def discs():      # the disc that faces the light, for every ball
                    b, P = world(o)
                    n, _ = _plane(normal, at)
                    d = unit(_p3(_val(light)) - P) if light is not None else np.broadcast_to(n, P.shape)
                    e = unit(np.cross(d, np.eye(3)[np.argmin(np.abs(d).max(0))]))
                    f, r = np.cross(d, e), (b.v[:, 6] * o.get("rad") * o.get("scl"))[:, None, None]
                    w = np.linspace(0, TAU, 33)[:-1, None]
                    R = P[:, None] + r * (e[:, None] * np.cos(w) + f[:, None] * np.sin(w))
                    i = np.arange(0, 32 * len(P), 32)[:, None, None] + np.array([[0, a, a + 1, 0, a + 1, a + 2] for a in range(1, 30, 2)])
                    return throw(R.reshape(-1, 3)), i.reshape(-1, 6)
                return Cast(self, Data.of(discs), color=interpolate_color(BLACK, c, opacity), opacity=1.0, mesh=False, shade=0.0)
            if isinstance(o, Dots3):
                return Dots3(self, Data.of(lambda: throw(world(o)[1])), c, o.get("rad"), o.get("glw"), opacity=opacity, colors=o.cols, sizes=o.sizes)

            def rows():
                b, P = world(o)
                return throw(np.where(b.v[:, 3:4] >= 0, P, np.nan))
            return Curve(self, Data.of(rows), color=c, stroke_width=stroke_width or o.get("sw"), opacity=opacity)
        ms = [one(o) for g in objs for o in g.leaves() if isinstance(o, Obj3)]
        return ms[0] if len(ms) == 1 else Group3(self, *ms)

    # ---- crowds
    def balls(self, P, radius=0.12, color=BLUE, colors=None, sizes=None, **kw):
        """Lit spheres at an (n, 3) array of points (or a function returning one): atoms, planets, samples, by the thousands. colors is
        (n, 3) rgb, a number each, or a list of colors (repeated if shorter); sizes multiplies the radius of each."""
        one = not callable(P) and not isinstance(P, (list, np.ndarray))
        fn = freeze(P) if callable(P) and not isinstance(P, Mob) else (lambda: _p3(P)[None]) if one or np.ndim(P) == 1 else (lambda: np.asarray(P, float))
        return Balls(self, Data.of(lambda: np.atleast_2d(np.asarray(fn(), float))), color, radius, colors=_keep(colors), sizes=_keep(sizes), **kw)

    def ball(self, p=(0, 0, 0), radius=0.2, color=YELLOW, **kw):
        """One lit sphere that stays a perfect circle; p may be a function of trackers."""
        p = _keep(p)
        return self.balls(lambda: _p3(p)[None], radius, color, **kw)

    def cubes(self, P, size=1.0, color=BLUE, colors=None, opacity=1.0, mesh_opacity=0.5, **kw):
        """Many boxes as one object, centered at an (n, 3) array of points. size: a number, (x, y, z), or an (n, 3) array. All may be
        functions."""
        P, size, colors = _keep(P), _keep(size), _keep(colors)

        def rows():
            p = np.asarray(_val(P), float)
            z, c = np.asarray(_val(size), float), _val(colors)
            c = np.broadcast_to(rgb(color), p.shape) if c is None else _each(c, len(p))
            return np.concatenate([p, np.broadcast_to(z, p.shape), c], 1)
        s = Cubes(self, Data.of(rows), color=color, opacity=opacity, mesh=1, mesh_opacity=mesh_opacity, **kw)
        s.s["cmix"] = float(colors is not None)
        return s

    def columns(self, f, x_range=(-3, 3), y_range=(-3, 3), n=(12, 12), floor=0.0, color=BLUE, gap=0.0, **kw):
        """Riemann columns under z = f(x, y), touching the surface at their middles: a double integral, a 3D histogram. n may be a
        function of a tracker; color=[low, ..., high] by height."""
        f, n = freeze(f), _keep(n)
        cols = color if isinstance(color, (list, tuple)) and not isinstance(color[0], (int, float)) else None

        def rows():
            k = _val(n)
            nx, ny = (int(k), int(k)) if np.ndim(k) == 0 else map(int, k)
            dx, dy = (x_range[1] - x_range[0]) / nx, (y_range[1] - y_range[0]) / ny
            X, Y = np.meshgrid(x_range[0] + dx * (np.arange(nx) + 0.5), y_range[0] + dy * (np.arange(ny) + 0.5), indexing="ij")
            z = (np.asarray(_call(f, (X, Y), "columns"), float) * np.ones_like(X)).ravel()
            h, o = z - floor, np.ones(z.size)
            c = np.broadcast_to(rgb(color), (z.size, 3)) if cols is None else _shades(z, cols)
            return np.column_stack([X.ravel(), Y.ravel(), floor + h / 2, o * dx * (1 - gap), o * dy * (1 - gap), h, c])
        s = Cubes(self, Data.of(rows), color=cols[-1] if cols else color, mesh=1, **{"mesh_opacity": 0.5, "opacity": 1.0, **kw})
        s.s["cmix"] = float(cols is not None)
        return s

    def solid(self, name, r=1.0, color=BLUE, opacity=0.85, **kw):
        """A regular solid: "tetrahedron", "cube", "octahedron", "dodecahedron", "icosahedron"."""
        V = platonic(name, r)
        return self.polyhedron(V, hull(V), color=color, opacity=opacity, **kw)

    def net(self, V, fold=1.0, faces=None, root=0, color=BLUE, opacity=0.85, **kw):
        """A polyhedron that unfolds: fold (a tracker) 1 is the solid standing on z = 0, 0 its flat net. V: corners, or a solid's name."""
        V = platonic(V) if isinstance(V, str) else np.asarray(V, float)
        fold = _keep(fold)
        corners, own = solids.net(V, faces or hull(V), root)
        return self.polyhedron(lambda: corners(float(_val(fold))), own, color=color, opacity=opacity, **kw)

    # ---- fields
    def field(self, F, x_range=(-2, 2), y_range=(-2, 2), z_range=(-2, 2), step=1.0, color=("#1C758A", "#58C4DD", "#FFFF00", "#FC6255"), size=0.85,
              thickness=2.5, **kw):
        """Arrows of a vector field F(x, y, z) -> three arrays, one per grid point, colored by strength. A range may be a single number (one
        layer). F may read trackers. Long arrows are squashed to fit `size` steps."""
        F, ax = freeze(F), [np.array([float(r)]) if np.ndim(r) == 0 else np.arange(r[0], r[1] + 1e-9, step) for r in (x_range, y_range, z_range)]
        P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        cols = [color] * 2 if isinstance(color, str) else color
        w5 = 5.0

        def rows():
            with np.errstate(all="ignore"):
                V = np.stack([np.broadcast_to(np.asarray(c, float), len(P)) for c in F(*P.T)], -1)
            L = np.linalg.norm(V, axis=1)
            big = np.nanpercentile(L[np.isfinite(L)], 95) if np.isfinite(L).any() else 1.0
            k = np.clip(L / max(big, 1e-9), 0, 1)
            l = size * step * np.sqrt(k)
            d = V / np.where(L < 1e-12, 1, L)[:, None]
            a, b = P - d * l[:, None] / 2, P + d * l[:, None] / 2
            tip = np.minimum(thickness * 0.015 * w5 * 0.95, l * 0.5)
            m = b - d * tip[:, None]
            f = w5 * tip / (thickness * 0.015 * w5 * 0.95)
            c = _ramp(cols, k)
            row = lambda p, s_, w: np.column_stack([p, np.full(len(p), s_), np.broadcast_to(w, len(p)), c])
            gap = np.zeros((len(P), 8))
            gap[:, 3] = -1
            R = np.stack([row(a, 0.0, 1.0), row(m, 0.8, 1.0), gap, row(m, 0.8, f), row(b, 1.0, 0.0)], 1)
            R[~np.isfinite(L) | (L < 1e-9)] = gap[0]
            return R
        c = Rows(self, Data.of(rows), color=cols[-1], stroke_width=thickness * 1.5, **kw)
        c.s["cmix"] = 1.0
        return c

    def stream(self, F, seeds, time=4.0, color=("#1C758A", "#58C4DD", "#FFFF00", "#FC6255"), stroke_width=2.0, flow=0.0, box=None, both=False, n=120, **kw):
        """Paths that follow a vector field F(x, y, z) from an (m, 3) array of seeds, colored by speed. flow=0.3 sends pulses along them,
        that many lengths a second, forever; box=((x0, x1), (y0, y1), (z0, z1)) ends them there; both=True also follows them back."""
        F, seeds = freeze(F), np.asarray(seeds, float)
        cols = [color] * 2 if isinstance(color, str) else color
        memo, phase = Memo(), (np.arange(len(seeds)) * 0.618034) % 1

        def base():
            P, S = solids.stream(F, seeds, time, n, box, both)
            v = np.empty(P.shape[:2] + (8,))
            v[..., :3], v[..., 3], v[..., 4] = P, np.linspace(0, 1, P.shape[1]), 1.0
            ok = S[np.isfinite(S)]
            v[..., 5:] = _ramp(cols, np.clip(S / max(np.percentile(ok, 95) if len(ok) else 1.0, 1e-9), 0, 1))
            return v

        def rows():
            v = memo(None, base)
            if flow:
                x = (phase[:, None] + now() * flow - v[..., 3]) % 1.0
                v = v.copy()
                v[..., 4] = 0.25 + 1.6 * np.clip(1 - x / 0.3, 0, 1) ** 1.5 * np.clip(x / 0.02, 0, 1)
            return v
        c = Rows(self, Data.of(rows), color=cols[-1], stroke_width=stroke_width, **kw)
        c.s["cmix"] = 1.0
        return c

    # ---- 2D things in space
    def panel(self, *mobs, at=(0, 0, 0), normal=OUT, scale=1.0, up=None, backing=0.0, res=150):
        """Stand ordinary 2D mobs (a plane, a graph, a formula) up as a sheet in space: their (0, 0) goes to `at`, facing `normal`. 3D
        things can pass in front, and each 2D one can still be animated by itself. backing: how dark the sheet behind them is."""
        sheet = []
        n = unit(_p3(normal))
        r, u = solids.plane_axes(n)
        if up is not None:
            u = unit(_p3(up) - (_p3(up) @ n) * n)
            r = np.cross(u, n)
        o = _p3(at)

        def grid(nu, nv):
            x0, y0, x1, y1 = sheet[0].extent() if sheet else (-1, -1, 1, 1)
            i, j = np.meshgrid(np.arange(-1, nu + 1) / (nu - 1), np.arange(-1, nv + 1) / (nv - 1), indexing="ij")
            return o + scale * ((x0 + (x1 - x0) * i)[..., None] * r + (y0 + (y1 - y0) * j)[..., None] * u)
        q = Surface(self, Data.of(grid, 8, 8), color=BLACK, opacity=backing, mesh=False, shade=0.0, pivot=o)
        self.objs.remove(q)
        q.skin = Sheet(self, _flat(mobs), q, None, res)
        sheet.append(q.skin)
        q._built, q.get("geom").terms[0][1].memo = Memo(), {}
        return q.skin

    def wrap(self, surf, *mobs, box=None, res=150):
        """Paint 2D mobs onto a surface: the 2D point (u, v) lands on f(u, v), so a NumberPlane drawn over the parameter ranges becomes the
        surface's own grid, and it bends as the surface morphs. For sphere, torus, cylinder: u, v are the angles (and 0..1 up a cylinder)."""
        surf.skin = Sheet(self, _flat(mobs), surf, box or surf.box, res)
        return surf.skin

    def box(self, size=(1, 1, 1), center=(0, 0, 0), color=BLUE, opacity=1.0, mesh_opacity=0.6, **kw):
        """A box; size and center may be functions of trackers."""
        def verts():
            s = size() if callable(size) else size
            s = np.array([s] * 3 if np.isscalar(s) else s, float) / 2
            c = _p3(center)
            return np.array([[c[j] + (s[j] if i >> j & 1 else -s[j]) for j in range(3)] for i in range(8)])
        return Solid(self, verts, [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)], color=color, opacity=opacity,
                     mesh=1, mesh_opacity=mesh_opacity, **kw)

    def cube(self, side=1.0, center=(0, 0, 0), **kw): return self.box((side,) * 3 if not callable(side) else side, center, **kw)

    def polyhedron(self, verts, faces=None, color=BLUE, opacity=1.0, edges=True, edge_width=2.0, edge_color=WHITE, **kw):
        faces = faces or hull(verts() if callable(verts) else verts)
        s = Solid(self, verts, faces, color=color, opacity=opacity, mesh=False, **kw)
        if not edges:
            return s
        E = sorted({tuple(sorted((f[i], f[(i + 1) % len(f)]))) for f in faces for i in range(len(f))})
        gap = np.full(3, np.nan)
        P = lambda: np.asarray(verts() if callable(verts) else verts, float)
        return Group3(self, s, Curve(self, Data.of(lambda: np.concatenate([[p[a], p[b], gap] for p in [P()] for a, b in E])), edge_color, edge_width))

    def polygon(self, *points, color=BLUE, opacity=0.5, edges=True, edge_width=2.0, **kw):
        """A flat filled polygon through 3D points."""
        pts = points[0] if len(points) == 1 else points
        return self.polyhedron(lambda: np.array([_p3(p) for p in (pts() if callable(pts) else pts)]), [tuple(range(len(pts() if callable(pts) else pts)))],
                               color=color, opacity=opacity, edges=edges, edge_width=edge_width, edge_color=kw.pop("edge_color", color), **{"shade": 0.4, **kw})

    def curve(self, f, t_range=(0, 1), n=300, color=YELLOW, stroke_width=3.0, **kw):
        """f(t) -> x, y, z on an array of t; or an (n, 3) array of points."""
        def make(f, tr=None):
            if not callable(f):
                P = np.array([_p3(p) for p in f]) if not isinstance(f, np.ndarray) else f
                return Data.of(lambda: P)
            f, tr = freeze(f), tr or t_range
            return Data.of(lambda n: _call(f, (np.linspace(*[float(x() if callable(x) else x) for x in tr[:2]], n),), "a curve"), n)
        c = Curve(self, make(f), color=color, stroke_width=stroke_width, **kw)
        c.make = make
        return c

    def line(self, a, b, color=WHITE, stroke_width=3.0, **kw):
        a, b = _keep(a), _keep(b)
        return Curve(self, Data.of(lambda: np.array([_p3(a), _p3(b)])), color=color, stroke_width=stroke_width, **kw)

    def dashed(self, a, b, color=WHITE, stroke_width=2.0, **kw): return self.line(a, b, color, stroke_width, dash=True, **kw)

    def arrow(self, a, b=None, color=WHITE, thickness=3.0, **kw):
        """arrow(tail, head), or arrow(head) from the origin. Ends may be 3D objects or functions of trackers."""
        a, b = (ORIGIN, a) if b is None else (a, b)
        a, b = _keep(a), _keep(b)
        return Arrow3(self, Data.of(lambda: np.array([_p3(a), _p3(b)])), color=color, thickness=thickness, **kw)

    vector = arrow

    def dot(self, p=(0, 0, 0), color=YELLOW, radius=0.08, glow=0.0, **kw):
        """A hard dot; glow=2 with radius .3 makes a soft light."""
        p = _keep(p)
        return Dots3(self, Data.of(lambda: _p3(p)[None]), color, radius, glow, **kw)

    def glow(self, p=(0, 0, 0), color=YELLOW, radius=0.3, **kw): return self.dot(p, color, radius, 2.0, **kw)

    def points(self, P, color=BLUE, radius=0.03, glow=0.0, colors=None, **kw):
        """Thousands of dots as one object: P is an (n, 3) array or a function returning one; colors is (n, 3) rgb."""
        fn = freeze(P) if callable(P) else (lambda: np.asarray(P, float))
        return Dots3(self, Data.of(fn), color, radius, glow, colors=colors, **kw)

    def label(self, m, at=(0, 0, 0), direction=UP, buff=0.12, font_size=36, back=True, hide=False, **kw):
        """Tex (or any 2D mob) that stays upright at a 3D point, which may be a 3D object or a function. hide=True: it fades out when the
        point goes behind a surface."""
        if isinstance(m, str):
            from .shapes import Tex
            m = Tex(m, font_size=font_size, **kw)
        return Label(self, m, at, direction, buff, back, hide)

    def flat(self, *mobs):
        """Lay ordinary 2D mobs (a NumberPlane, a Tex, a graph) in the plane z=0, where they tilt with the camera. If
        they're already on screen they carry on without a jump when the view is phi=0, theta=0."""
        sc, on = CLOCK.scene, []
        for m in _flat(mobs):
            if sc:
                on += [l for l in m.leaves() if l.staged()]
                sc.unstage(m)
        f = Flat(self, *_flat(mobs))
        for l in on:
            self._show(l, sc.t, True)
        return f

    def group(self, *objs): return Group3(self, *objs)

    def live(self, fn):
        """Rebuild 3D things whenever what fn reads changes: sp.live(lambda: sp.arrow(a(), b())). Rarely needed: functions
        passed to surface, curve, dot, arrow... already follow trackers."""
        return Live3(self, fn)

    # ---- drawing
    def until(self, t):
        u = super().until(t)
        for a, b, _, ramp in self.steers:
            if a <= t < a + ramp or b <= t < b + ramp:
                return t
            u = min(u, a if t < a else INF, self._steer.until(t) if t < b else INF, b if t < b else INF)
        for o in self.objs:
            if u <= t:
                return t
            skin = getattr(o, "skin", None)
            if isinstance(skin, Pixels):
                u = min(u, skin.until(t))
            for m in o.family():
                u = min(u, m.until(t))
                if m.upd or isinstance(m, Live):
                    return t
        return u

    def visible(self):
        """[(object, alpha, trim, extra 2D matrix)] for what's on screen at this moment."""
        out, all_, w0 = [], self.get("trim"), self.get("wr")
        if w0 < 1:
            all_ = (0.0, w0)
        for o in self.objs:
            if isinstance(o, (Label, Flat)):
                continue
            if isinstance(o, Sheet):
                if o.surf not in self.objs and any(self._on(o, m) and m.get("op") * m.get("fade") > 0.002 for m in o.leaves()):
                    out.append((o.surf, 1.0, (0.0, 1.0), ID))
                continue
            for m in o.leaves():
                if not self._on(o, m):
                    continue
                a = m.get("op") * m.get("fade")
                if a <= 0.002:
                    continue
                if isinstance(m, Live):
                    for x in m.now().leaves():
                        if isinstance(x, Obj3):
                            out.append((x, a * x.get("op") * x.get("wr") * m.get("wr"), m.get("trim"), m.get("m")))
                else:
                    wr = m.get("wr")
                    out.append((m, a * (wr if m.kind != "line" else 1.0), m.get("trim") if m.kind != "line" or wr >= 1 else (0.0, wr), m.get("m")))
        return out if all_ == (0.0, 1.0) else [(m, a, t if t != (0.0, 1.0) else all_, x) for m, a, t, x in out]

    def paint(self, canvas, view):
        import skia
        T = canvas.getTotalMatrix()
        T = (T.getScaleX(), T.getSkewX(), T.getSkewY(), T.getScaleY(), T.getTranslateX(), T.getTranslateY())
        k = math.sqrt(abs(T[0] * T[3] - T[1] * T[2]))
        px = view.stroke(1.0) * k            # pixels per unit of stroke width
        cam, d = self.camera()
        items = self.visible()
        flats = [m for o in self.objs if isinstance(o, Flat) for m in o.leaves() if self._on(o, m)]
        S = self.get("m")
        if self.clip:
            canvas.save()
            canvas.clipRect(skia.Rect.MakeLTRB(-self.size[0] / 2, -self.size[1] / 2, self.size[0] / 2, self.size[1] / 2), skia.ClipOp.kIntersect, True)
        under = None
        if flats:
            H = skia.Matrix.MakeAll(cam[0, 0], cam[0, 1], cam[0, 3], cam[1, 0], cam[1, 1], cam[1, 3], -d * cam[2, 0], -d * cam[2, 1], 1 - d * cam[2, 3])
            above = cam[2, 2] >= 0

            def lay(c):
                c.save()
                c.concat(H)
                for m in flats:
                    view.leaf(c, m)
                c.restore()
            zs = [(b.corners()[:, 2].min(), b.corners()[:, 2].max()) for b, *_ in items]
            if all((lo >= -1e-3) if above else (hi <= 1e-3) for lo, hi in zs):
                lay(canvas)
            else:
                under = lay
        if items or under:
            r = self._render(canvas, T, k, px, cam, d, items, S, under, flats, view)
            if r is not None:
                img, x, y, w, h = r
                canvas.save()
                canvas.resetMatrix()
                canvas.drawImageRect(img, skia.Rect.MakeXYWH(0, 0, w, h), skia.Rect.MakeXYWH(x, y, w, h), skia.SamplingOptions(), None,
                                     skia.Canvas.kFast_SrcRectConstraint)
                canvas.restore()
        whole = min(self.get("wr"), self.get("trim")[1])
        for ls, dx, dy, a in self.labels(cam, d, items):
            canvas.save()
            canvas.translate(dx, dy)
            for m in ls:
                view.leaf(canvas, m, a * whole)
            canvas.restore()
        if self.clip:
            canvas.restore()

    def labels(self, cam=None, d=None, items=None):
        """[(leaves, shift x, shift y, alpha)] for the labels on screen now."""
        out, seen = [], None
        for o in self.objs:
            if not isinstance(o, Label):
                continue
            ls = [m for m in o.leaves() if self._on(o, m)]
            if not ls:
                continue
            if cam is None:
                (cam, d), items = self.camera(), self.visible()
            p = o.center3()
            v = cam[:3, :3] @ p + cam[:3, 3]
            w = 1 - v[2] * d
            if w <= 0.02:
                continue
            a = 1.0
            if o.hide:
                if seen is None:
                    seen = _covers(items, cam, d)
                a = _uncovered(seen, v, d)
            if a > 0.004:
                out.append((ls, float(v[0] / w - o.a0[0]), float(v[1] / w - o.a0[1]), a))
        return out

    def unseen(self):
        """3D things that were made but never brought on: for the lint."""
        out = []
        for o in self.objs:
            if isinstance(o, (Label, Flat, Sheet, Live)) or o.used or o.born == "live":
                continue
            came = o.s.get("on3") is not None or (o.tr and "on3" in o.tr) or any(i >= o._since and i not in self._auto for i in range(len(self.ons)))
            if not came:
                out.append(o)
        return out

    def shapes(self):
        """[(name, 2D box)] of the solid things on screen now, for the lint: floors, washes and anything cut off on purpose left out."""
        out = []
        for o, a, trim, _ in self.visible():
            if o.kind not in ("surf", "balls") or a < 0.3 or isinstance(o, Cast) or trim != (0.0, 1.0) or getattr(o, "fade", None) or getattr(o, "skin", None):
                continue
            c = o.corners()
            z = np.ptp(c, axis=0)
            if z.min() > 0.05 * z.max() and (o.kind != "surf" or o.get("fill")[3] >= 0.3):
                out.append((o.name if hasattr(o, "name") else {"balls": "ball"}.get(o.kind, "surface"), o._bbox1()))
        return out

    def _render(self, canvas, T, k, px, cam, d, items, S, under, flats, view):
        """The GPU pass -> (image, x, y, w, h) in device pixels, reused while nothing changes."""
        size = canvas.getBaseLayerSize()
        W, H = size.width(), size.height()
        glows = [(o, a, t, m, True) for o, a, t, m in items if o.kind == "line" and o.get("glow")]
        items = glows + [(*x, False) for x in items]
        surf, lines, pts, balls, pics = [], [], [], [], []
        P = np.zeros((max(1, len(items)), 12, 4), "f4")      # one row of numbers per object, read by the shaders
        Si = inv(S) if S != ID else None
        geoms, pads, lift = [], np.zeros(len(items)), 0.1    # lift: how far the shaders pull lines and dots toward the viewer
        zoom = cam_scale(cam)
        for i, (o, alpha, trim, m2, halo) in enumerate(items):
            g = o.get
            b = o.polys(trim) if isinstance(o, Arrow3) else o.built()
            geoms.append(b)
            q = P[i]
            q[0], q[1], q[2] = o.model()
            if Si and m2 != ID:
                m2 = mul(Si, mul(m2, S))
            q[3], q[4, :2] = m2[:4], m2[4:]
            q[9], q[10, 2], q[11, 0] = o.plane(), -1, alpha
            if o.kind == "surf":
                f, zc = g("fill"), o.zc
                q[10, 0], q[10, 1] = o.rim, max(0.0, 1 - f[3] / 0.2)
                if o.fade:
                    q[10, 3], q[11, 1:3] = o.fade, o.pivot[:2]
                if o.skin is not None:
                    a = o.skin.pixels(view)
                    if len(pics) == 4:
                        raise ValueError("at most four surfaces with a texture or 2D mobs on them at once")
                    q[10, 2] = len(pics)
                    pics.append(((id(o.skin), id(a)), a))
                q[5] = (*f[:3], f[3] * alpha)
                q[6] = g("mesh")
                q[7] = (o.lines[0], o.lines[1], g("sw"), o.shade)
                q[8] = (*trim, max(zc[0], -1e9), min(zc[1], 1e9))
                surf.append((i, b, f[3] * alpha >= 0.996))
            elif o.kind == "line":
                c, sw, dash = g("stroke") or (1.0, 1.0, 1.0, 0.0), g("sw"), g("dash")
                q[5] = (*c[:3], c[3] * alpha)
                if isinstance(sw, tuple):
                    w5 = np.interp(np.linspace(0, 1, 5), np.linspace(0, 1, len(sw)), sw)
                    q[6], q[7, 0], sw = w5[:4], w5[4], max(sw)
                else:
                    q[6] = q[7, 0] = sw
                q[7, 1:] = (dash[0], dash[1], b.length) if dash else (0, 0, b.length)
                hard = c[3] * alpha >= 0.996 and sw * px * SS >= 1.6
                if halo:       # a soft wide copy under the line
                    w, glow = g("glow")
                    hard, q[6], q[7, 0], q[5, 3] = False, q[6] + w, q[7, 0] + w, q[5, 3] * glow
                    sw += w
                q[8] = (*((0, 1) if isinstance(o, Arrow3) else trim), hard, halo)
                pads[i] = 6 * px * sw
                lift = max(lift, 0.05 + 1.1 * px * sw / k)
                lines.append((i, b, hard))
            else:
                c = g("stroke")
                q[5] = (*c[:3], c[3] * alpha)
                q[6, :2] = g("rad"), g("glw")
                pads[i] = 1.6 * g("rad") * k * zoom / max(1e-3, 1 - d * float(cam[2, :3] @ (q[:3, :3] @ b.lo + q[:3, 3]) + cam[2, 3]))
                lift = max(lift, 0.05 + 3 * g("rad"))
                (balls if o.kind == "balls" else pts).append((i, b))
                if o.kind == "balls":
                    pads[i] *= max(1.0, float(np.max(b.v[:, 6], initial=1.0)))
            q[4, 2] = g("cmix")
        # where it all lands: every object's box corners, through the model, camera and 2D transforms at once
        lo, hi, zmax, cross = np.zeros(2), np.array([W, H], float), 1e-3, False
        if items:
            C = np.stack([_corners(b, items[i][0].zc if items[i][0].kind == "surf" else None) for i, b in enumerate(geoms)])
            Q = P[:len(items)].astype(float)
            C = np.einsum("nij,nkj->nki", Q[:, :3, :3], C) + Q[:, None, :3, 3]
            boxes = [(C[i].min(0), C[i].max(0)) for i, _, solid in surf if not solid]
            near = lambda a0, a1, b0, b1: 0.02 * max((a1 - a0).max(), (b1 - b0).max())     # a disc just over a floor also needs exact order
            cross = any((a0 < b1 + e).all() and (b0 < a1 + e).all() for n, (a0, a1) in enumerate(boxes) for b0, b1 in boxes[:n]
                        for e in [near(a0, a1, b0, b1)]) if len(boxes) < 60 else False
            v = C @ cam[:3, :3].T + cam[:3, 3]
            zmax = max(zmax, float(np.abs(v[..., 2]).max()))
            w = 1 - v[..., 2] * d
            if w.min() >= 0.1:
                s0 = v[..., :2] / w[..., None]
                s1 = np.einsum("nij,nkj->nki", Q[:, 3].reshape(-1, 2, 2), s0) + Q[:, None, 4, :2]
                P[:len(items), 4, 3] = 3 * np.linalg.norm((s1 - s0).mean(1), axis=1)    # sliding in: stay in front of what it slides over
                s2 = apply(T, s1.reshape(-1, 2)).reshape(s1.shape)
                lo, hi = (s2.min(1) - pads[:, None]).min(0) - 4, (s2.max(1) + pads[:, None]).max(0) + 4
                zmax += float(P[:len(items), 4, 3].max())
            for n, (i, *_) in enumerate(surf):
                P[i, 4, 3] += 2e-4 * min(n, 40)      # surfaces in the same plane: the later one is on top
        box = None
        if under:
            lo, hi = np.zeros(2), np.array([W, H], float)
            bs = [b for b in (m._bbox1() for m in flats) if b]
            box = [min(b[0] for b in bs) - 0.5, min(b[1] for b in bs) - 0.5, max(b[2] for b in bs) + 0.5, max(b[3] for b in bs) + 0.5]
            zmax = max(zmax, *(abs(float(cam[2, 0] * x + cam[2, 1] * y + cam[2, 3])) for x in box[::2] for y in box[1::2]))
        cl = canvas.getDeviceClipBounds()
        x0, y0 = max(0, cl.left(), int(math.floor(max(lo[0], -1e6)))), max(0, cl.top(), int(math.floor(max(lo[1], -1e6))))
        x1, y1 = min(W, cl.right(), int(math.ceil(min(hi[0], 1e6)))), min(H, cl.bottom(), int(math.ceil(min(hi[1], 1e6))))
        if x1 <= x0 or y1 <= y0:
            return None
        fog = self.get("fog")
        key = (T, px, d, x0, y0, x1, y1, cam.tobytes(), P.tobytes(), tuple(map(id, geoms)), fog, tuple(k for k, _ in pics))
        if self._img is not None and self._img[0] == key and not under:
            return self._img[1]
        gpu = _gpu()
        try:
            img = gpu.draw(self, (x0, y0, x1 - x0, y1 - y0), (W, H), T, k, px, cam, d, zmax * 1.02 + lift, P, surf, lines, pts, cross, under and (under, box), canvas,
                           balls, pics, fog)
        finally:
            gpu.gr.resetContext()
        self._img = key, (img, x0, y0, x1 - x0, y1 - y0), geoms, pics     # geoms: keeps the ids in the key alive
        return self._img[1]


def _covers(items, cam, d):
    """Every surface on screen as it lies in front of the viewer, to look up what covers a point."""
    out = []
    for o, a, trim, _ in items:
        if o.kind != "surf" or isinstance(o, Cast):
            continue
        b, M, f = o.built(), o.model(), o.get("fill")[3] * a
        if f < 0.02:
            continue
        P = b.v[:, :3] @ M[:, :3].T + M[:, 3]
        n = o.plane()
        ok = (P @ np.array(n[:3]) <= n[3]) & (b.v[:, 2] >= o.zc[0]) & (b.v[:, 2] <= o.zc[1]) & (b.v[:, 9] >= trim[0]) & (b.v[:, 9] <= trim[1])
        V = P @ cam[:3, :3].T + cam[:3, 3]
        w = 1 - V[:, 2] * d
        t = b.q.reshape(-1, 3)
        t = t[ok[t].all(1) & (w[t] > 0.02).all(1)]
        if len(t):
            out.append((np.concatenate([V[:, :2] / w[:, None], V[:, 2:]], 1)[t], f))      # (triangles, 3, (x, y, depth))
    return [(q, q[..., :2].min(1), q[..., :2].max(1), f) for q, f in out]


def _uncovered(seen, v, d):
    """How much of a point can be seen past the surfaces in front of it, averaged over a small spot so it fades and doesn't blink."""
    p, total = v[:2] / (1 - v[2] * d), 0.0
    spots = 0.07 * np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)])
    for e in spots:
        x, y = p + e
        left = 1.0
        for q, lo, hi, f in seen:
            i = np.flatnonzero((lo[:, 0] <= x) & (hi[:, 0] >= x) & (lo[:, 1] <= y) & (hi[:, 1] >= y))
            if not len(i):
                continue
            a, b, c = q[i, 0], q[i, 1], q[i, 2]
            D = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
            D = np.where(np.abs(D) < 1e-12, 1e-12, D)
            s = ((x - a[:, 0]) * (c[:, 1] - a[:, 1]) - (y - a[:, 1]) * (c[:, 0] - a[:, 0])) / D
            t = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (b[:, 1] - a[:, 1]) * (x - a[:, 0])) / D
            z = a[:, 2] + s * (b[:, 2] - a[:, 2]) + t * (c[:, 2] - a[:, 2])
            n = int(((s >= 0) & (t >= 0) & (s + t <= 1) & (z > v[2] + 0.08)).sum())
            left *= (1 - min(f, 1.0)) ** min(n, 2)
        total += left / len(spots)
    return total


def _corners(b, zc=None):
    """The 8 corners of a mesh's box, cut to a z range."""
    (x0, y0, z0), (x1, y1, z1) = b.lo.tolist(), b.hi.tolist()
    if zc:
        z0, z1 = min(max(z0, zc[0]), zc[1]), min(max(z1, zc[0]), zc[1])
    return np.array([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])


def cam_scale(cam): return float(np.linalg.norm(cam[0, :3]))


class Live3(Live):
    def __init__(self, space, fn):
        super().__init__(fn)
        self.space = space
        space._own(self)

    def center3(self): return self.now().center3()


def _keep(p):
    """Freeze a function's captured variables, so arrows made in a loop keep their own."""
    return freeze(p) if callable(p) and not isinstance(p, Mob) else p


def _surf_data(f, ur, vr, n, graph):
    f = freeze(f)

    def point(u, v):
        r = f(u, v)
        if graph is None:
            return np.stack(np.broadcast_arrays(*r), -1) if isinstance(r, (tuple, list)) else np.asarray(r)
        r = abs(r) if np.iscomplexobj(r) else r
        return np.stack(np.broadcast_arrays(u, v, r), -1) * graph

    def grid(nu, nv):
        a, b = (np.linspace(r[0], r[1], m) for r, m in ((ur, nu), (vr, nv)))
        ext = lambda x: np.concatenate([[2 * x[0] - x[1]], x, [2 * x[-1] - x[-2]]])
        U, V = np.meshgrid(ext(a), ext(b), indexing="ij")
        r = _call(f, (U, V), "a surface")
        if graph is not None:
            r = np.asarray(r)
            if np.iscomplexobj(r):
                r = np.abs(r)
            if r.ndim > 2:
                raise ValueError("graph needs z = f(x, y); for x, y, z use surface(f, u_range, v_range)")
            return np.stack([U, V, np.broadcast_to(np.asarray(r, float), U.shape)], -1) * graph
        if r.shape != U.shape + (3,):
            raise ValueError("surface needs f(u, v) -> x, y, z; for z = f(x, y) use graph(f, x_range, y_range)")
        return r
    d = Data.of(grid, *n)
    d.terms[0][1].f = point
    return d


# ---------- the GPU side
_COMMON = """#version 330
uniform sampler2D P; uniform mat4 cam; uniform mat3 dev; uniform float invd; uniform vec2 zab; uniform vec2 res; uniform float px; uniform float fog;
float haze(float z) { return exp(-fog * max(0.0, -z) / 4.0); }
vec4 T(int id, int i) { return texelFetch(P, ivec2(i, id), 0); }
vec3 world(vec3 p, int id) { vec4 q = vec4(p, 1); return vec3(dot(T(id, 0), q), dot(T(id, 1), q), dot(T(id, 2), q)); }
vec3 viewp(vec3 p, int id) { return (cam * vec4(world(p, id), 1)).xyz; }
vec4 clip(vec3 v, int id, float bias) {
  float w = 1.0 - v.z * invd; vec4 m = T(id, 3); vec2 t = T(id, 4).xy;
  vec3 c = dev * vec3(m.x * v.x + m.y * v.y + t.x * w, m.z * v.x + m.w * v.y + t.y * w, w);
  return vec4(c.xy, zab.x * (v.z + bias + T(id, 4).w) + zab.y, w); }
"""
_SURF_V = _COMMON + """
in vec3 pos, nrm, col; in vec2 uv; in float ido; uniform float side;
out vec3 vn, vp, vc, vo; out vec2 vuv; flat out int id;
void main() { id = int(ido + .5); vec4 s = T(id, 8), k = T(id, 9); vo = pos; vec3 v = viewp(pos, id);
  gl_Position = clip(v, id, 0.0); vp = v; vc = col; vuv = uv;
  vn = mat3(cam) * vec3(dot(T(id, 0).xyz, nrm), dot(T(id, 1).xyz, nrm), dot(T(id, 2).xyz, nrm));
  gl_ClipDistance[0] = pos.z - s.z; gl_ClipDistance[1] = s.w - pos.z;
  gl_ClipDistance[2] = uv.x - s.x + (s.x <= 0.0 ? 1.0 : 0.0); gl_ClipDistance[3] = s.y - uv.x + (s.y >= 1.0 ? 1.0 : 0.0);
  gl_ClipDistance[4] = side == 0.0 ? 1.0 : side * world(pos, id).z; gl_ClipDistance[5] = k.w - dot(k.xyz, world(pos, id)); }
"""
_SURF_F = _COMMON + """
in vec3 vn, vp, vc, vo; in vec2 vuv; flat in int id; out vec4 color; uniform sampler2D last, tex0, tex1, tex2, tex3; uniform int peel;
vec4 paint(float k, vec2 q) { q.y = 1.0 - q.y; vec2 a = dFdx(q), b = dFdy(q);
  return k < 0.5 ? textureGrad(tex0, q, a, b) : k < 1.5 ? textureGrad(tex1, q, a, b) : k < 2.5 ? textureGrad(tex2, q, a, b) : textureGrad(tex3, q, a, b); }
void main() {
  if (peel == 1 && gl_FragCoord.z >= texelFetch(last, ivec2(gl_FragCoord.xy), 0).r - 2.5e-7) discard;
  vec4 f = T(id, 5), ms = T(id, 6), g = T(id, 7), x = T(id, 10), y = T(id, 11);
  vec3 base = mix(f.rgb, vc, T(id, 4).z); float a = f.a;
  if (x.z >= 0.0) { vec4 q = paint(x.z, vuv); base = base * (1.0 - q.a) + q.rgb; a = mix(a, y.x, q.a); }
  vec3 n = normalize(length(vn) > 1e-9 ? vn : vec3(0, 0, 1)), e = normalize(vec3(-vp.xy * invd, 1.0 - vp.z * invd));
  if (dot(n, e) < 0.0) n = -n;
  vec3 l = normalize(vec3(-0.55, 0.75, 0.75)), h = normalize(l + e);
  float dif = max(dot(n, l), 0.0), rim = 1.0 - max(dot(n, e), 0.0);
  float lum = 0.46 + 0.62 * dif - 0.10 * rim * rim;
  float spec = 0.28 * pow(max(dot(n, h), 0.0), 28.0) + 0.05 * pow(max(dot(n, h), 0.0), 5.0);
  vec3 lit = base * lum; lit += spec * (1.0 - lit); vec3 c = mix(base, lit, g.w);
  if (x.x > 0.0) a = min(y.x, a * mix(1.0, 0.25 + 2.6 * pow(rim, 3.0), x.x));      // a bubble: clear in the middle, bright at the edge
  if (ms.a > 0.0) {
    vec2 q = vuv * g.xy, w = max(vec2(length(vec2(dFdx(q.x), dFdy(q.x))), length(vec2(dFdx(q.y), dFdy(q.y)))), 1e-6);
    vec2 dist = abs(fract(q - 0.5) - 0.5) / w; float hw = max(0.5 * g.z * px, 0.5), dim = min(1.0, g.z * px);
    vec2 k = (1.0 - smoothstep(hw - 0.5, hw + 0.5, dist)) * (1.0 - smoothstep(0.12, 0.45, w)) * step(0.5, g.xy);
    float m = max(k.x, k.y) * ms.a * dim;
    float a2 = max(a + (min(1.0, a * 1.25) - a) * m, x.y * y.x * m);
    c = mix(c, ms.rgb, max(m, a < 0.004 ? 1.0 : 0.0)); a = a2;
  }
  if (x.w > 0.0) a *= 1.0 - smoothstep(0.35, 1.0, length(vo.xy - y.yz) / x.w);
  color = vec4(clamp(c, 0.0, 1.0) * haze(vp.z) * a, a); }
"""
_LAYER = """
uniform sampler2D front; uniform int mode;
void layer() { if (mode == 0) return; float z = texelFetch(front, ivec2(gl_FragCoord.xy), 0).r;
  if (mode == 1 ? gl_FragCoord.z <= z : gl_FragCoord.z > z) discard; }
"""
_LINE_V = _COMMON + """
in vec4 p0, p1, p2, p3; in float f1, f2; in vec3 c1, c2; in float ido; uniform float hard, pxl;
flat out int id; out float vs, vx, vhw, vk; out vec3 vc;
float wid(float s, vec4 a, float last, vec2 tr) {
  float u = clamp((s - tr.x) / max(tr.y - tr.x, 1e-6), 0.0, 1.0) * 4.0;
  return u < 1.0 ? mix(a.x, a.y, u) : u < 2.0 ? mix(a.y, a.z, u - 1.0) : u < 3.0 ? mix(a.z, a.w, u - 2.0) : mix(a.w, last, u - 3.0); }
vec2 scr(vec4 c) { return c.xy / c.w * res * 0.5; }
vec2 perp(vec2 d) { return vec2(-d.y, d.x); }
void main() { id = int(ido + .5); vec2 tr = T(id, 8).xy; gl_Position = vec4(2, 2, 2, 1); vs = vx = vhw = 0.0; vk = 1.0; vc = vec3(1);
  if (T(id, 8).z != hard || p1.w < 0.0 || p2.w < 0.0 || p2.w <= tr.x || p1.w >= tr.y) return;
  float L = max(p2.w - p1.w, 1e-9), ka = clamp((tr.x - p1.w) / L, 0.0, 1.0), kb = clamp((tr.y - p1.w) / L, 0.0, 1.0);
  bool end = gl_VertexID >= 2; float sd = (gl_VertexID % 2 == 0) ? 1.0 : -1.0;
  vec3 A = viewp(mix(p1.xyz, p2.xyz, ka), id), B = viewp(mix(p1.xyz, p2.xyz, kb), id);
  float near = invd > 0.0 ? 0.95 / invd : 1e9;
  if (A.z > near && B.z > near) return;
  if (A.z > near) A = mix(B, A, (near - B.z) / (A.z - B.z)); else if (B.z > near) B = mix(A, B, (near - A.z) / (B.z - A.z));
  vec4 w5 = T(id, 6), g = T(id, 7); float s = mix(p1.w, p2.w, end ? kb : ka);
  float hw = 0.5 * px * wid(s, w5, g.x, tr) * mix(f1, f2, end ? kb : ka);
  float world_hw = 0.5 * px * wid(s, w5, g.x, tr) / pxl;
  float bias = 0.015 + 2.0 * max(world_hw, 0.004);
  vec4 ca = clip(A, id, bias), cb = clip(B, id, bias); vec2 a = scr(ca), b = scr(cb), dir = b - a;
  dir = length(dir) > 1e-5 ? normalize(dir) : vec2(1, 0); vec2 off = perp(dir);
  if (f1 > 1.5 && f2 == 0.0) {     // an arrow's tip: never squashed flat when it points toward or away from the viewer
    float full = 0.95 * 2.0 * 0.5 * px * w5.x * f1, l = length(b - a), want = min(0.75 * full, 5.0 * l);
    if (l < want && !end) { ca.xy = (b - dir * want) / (res * 0.5) * ca.w; } }
  vec4 nb = end ? p3 : p0; bool cut = end ? kb < 1.0 : ka > 0.0;
  if (nb.w >= 0.0 && !cut) { vec3 N = viewp(nb.xyz, id); if (N.z < near) {
    vec2 q = scr(clip(N, id, bias)), d2 = end ? q - b : a - q;
    if (length(d2) > 1e-4) { d2 = normalize(d2); vec2 t = dir + d2; if (length(t) > 0.2) { t = normalize(t); off = perp(t) / max(dot(t, dir), 0.6); } } } }
  float h = max(hw, 0.5); vhw = hw; vx = sd * (h + EDGE); vs = s * g.w;
  vec4 k = T(id, 9); vk = k.w - dot(k.xyz, world(mix(p1.xyz, p2.xyz, end ? kb : ka), id));
  vc = mix(T(id, 5).rgb, mix(c1, c2, end ? kb : ka), T(id, 4).z) * haze(end ? B.z : A.z);
  vec4 c = end ? cb : ca; c.xy += off * sd * (h + EDGE) / (res * 0.5) * c.w; gl_Position = c; }
"""
_LINE_F = _COMMON + "\n#ifdef SOFT" + _LAYER + "#endif" + """
flat in int id; in float vs, vx, vhw, vk; in vec3 vc; out vec4 color;
void main() { if (vk < 0.0) discard; vec4 c = T(id, 5), g = T(id, 7); float a = c.a;
  if (g.y > 0.0 && mod(vs, g.y + g.z) > g.y) discard;
#ifdef SOFT
  layer(); float h = max(vhw, 0.5); a *= clamp(h + 0.5 - abs(vx), 0.0, 1.0) * min(1.0, vhw / 0.5);
  if (T(id, 8).w > 0.0) { float r = clamp(1.0 - abs(vx) / h, 0.0, 1.0); a *= r * r; }
#endif
  color = vec4(vc * a, a); }
"""
_PT_V = _COMMON + """
in vec3 pos, col; in float ido; uniform float pxu;
flat out int id; out vec2 q; out vec3 vc; flat out float r;
void main() { id = int(ido + .5); vec2 g = T(id, 6).xy; vec3 v = viewp(pos, id); float w = 1.0 - v.z * invd;
  vec4 k = T(id, 9); gl_Position = vec4(2, 2, 2, 1); if (w < 0.05 || dot(k.xyz, world(pos, id)) > k.w) return;
  r = g.x * pxu / w * length(T(id, 3).xz); float R = max(r, 0.5) + 1.0; vec4 c = clip(v, id, 0.02 + (g.y > 0.0 ? g.x : min(3.0 * g.x, g.x + 0.25)));
  q = vec2(gl_VertexID % 2 == 0 ? -R : R, gl_VertexID < 2 ? -R : R); vc = mix(T(id, 5).rgb, col, T(id, 4).z) * haze(v.z);
  c.xy += q / (res * 0.5) * c.w; gl_Position = c; }
"""
_PT_F = _COMMON + _LAYER + """
flat in int id; in vec2 q; in vec3 vc; flat in float r; out vec4 color;
void main() { layer(); float d = length(q), glow = T(id, 6).y;
  float a = T(id, 5).a * (glow > 0.0 ? pow(clamp(1.0 - d / max(r, 0.5), 0.0, 1.0), glow) : clamp(max(r, 0.5) + 0.5 - d, 0.0, 1.0) * min(1.0, r * r * 4.0));
  color = vec4(vc * a, a); }
"""
_BALL_V = _COMMON + """
in vec3 pos, col; in float size; in float ido; uniform float pxu;
flat out int id; out vec2 q; out vec3 vc; flat out vec3 mid; flat out float r, big;
void main() { id = int(ido + .5); vec3 v = viewp(pos, id); float w = 1.0 - v.z * invd; vec4 k = T(id, 9);
  gl_Position = vec4(2, 2, 2, 1); if (w < 0.05 || dot(k.xyz, world(pos, id)) > k.w) return;
  float s = T(id, 6).x * size; r = max(s * pxu / w * length(T(id, 3).xz), 0.5); big = s * length(cam[0].xyz); mid = v; vec4 c = clip(v, id, 0.0);
  float R = r + 1.0; q = vec2(gl_VertexID % 2 == 0 ? -R : R, gl_VertexID < 2 ? -R : R);
  vc = mix(T(id, 5).rgb, col, T(id, 4).z); c.xy += q / (res * 0.5) * c.w; gl_Position = c; }
"""
_BALL_F = _COMMON + """
flat in int id; in vec2 q; in vec3 vc; flat in vec3 mid; flat in float r, big; out vec4 color;
void main() { float d = length(q) / r, a = T(id, 5).a * clamp((1.0 - d) * r + 0.5, 0.0, 1.0); if (a <= 0.0) discard;
  float h = sqrt(max(0.0, 1.0 - d * d)); vec3 n = normalize(vec3(q.x / r, -q.y / r, h + 1e-4)), l = normalize(vec3(-0.55, 0.75, 0.75));
  float dif = max(dot(n, l), 0.0), rim = 1.0 - h, spec = 0.3 * pow(max(dot(n, normalize(l + vec3(0, 0, 1))), 0.0), 30.0);
  vec3 c = vc * (0.30 + 0.80 * dif - 0.10 * rim * rim); c += spec * (1.0 - c);
  float z = mid.z + h * big + T(id, 4).w; gl_FragDepth = clamp((zab.x * z + zab.y) / (1.0 - z * invd) * 0.5 + 0.5, 0.0, 1.0);
  color = vec4(clamp(c, 0.0, 1.0) * haze(mid.z) * a, a); }
"""
_QUAD_V = "#version 330\nvoid main() { gl_Position = vec4(gl_VertexID % 2 * 4 - 1, gl_VertexID / 2 * 4 - 1, 0, 1); }"
_DOWN_F = """#version 330
uniform sampler2DMS src; uniform int n, off; out vec4 color;
void main() { ivec2 b = ivec2(gl_FragCoord.xy - vec2(0, off)) * n; vec4 s = vec4(0);
  for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) for (int k = 0; k < 4; k++) s += texelFetch(src, b + ivec2(i, j), k);
  color = s / float(4 * n * n); }"""
_STACK_F = """#version 330
uniform sampler2D img, dep; out vec4 color;
void main() { ivec2 p = ivec2(gl_FragCoord.xy); color = texelFetch(img, p, 0); if (color.a <= 0.0) discard; gl_FragDepth = texelFetch(dep, p, 0).r; }"""
_PLANE_V = _COMMON + """
uniform vec4 box;
void main() { vec2 q = vec2(gl_VertexID % 2 == 0 ? box.x : box.z, gl_VertexID < 2 ? box.y : box.w);
  vec3 v = (cam * vec4(q, 0, 1)).xyz; float w = 1.0 - v.z * invd; vec3 c = dev * vec3(v.xy, w);
  gl_Position = vec4(c.xy, zab.x * v.z + zab.y, w); }
"""
_PLANE_F = """#version 330
uniform sampler2D img; uniform int n, off; out vec4 color;
void main() { color = texelFetch(img, ivec2(gl_FragCoord.xy) / n + ivec2(0, off), 0); if (color.a <= 0.0) discard; }"""


class _GPU:
    """Programs and targets on the painter's GL context, so the picture never leaves the card."""

    def __init__(self, ctx, gr):
        self.ctx, self.gr = ctx, gr
        p = ctx.program
        self.surf = p(vertex_shader=_SURF_V, fragment_shader=_SURF_F)
        self.line = p(vertex_shader=_LINE_V.replace("EDGE", "0.0"), fragment_shader=_LINE_F)
        self.soft = p(vertex_shader=_LINE_V.replace("EDGE", "1.0"), fragment_shader=_LINE_F.replace("#version 330", "#version 330\n#define SOFT"))
        self.pt = p(vertex_shader=_PT_V, fragment_shader=_PT_F)
        self.ball = p(vertex_shader=_BALL_V, fragment_shader=_BALL_F)
        self.pics = {}
        self.down = p(vertex_shader=_QUAD_V, fragment_shader=_DOWN_F)
        self.plane = p(vertex_shader=_PLANE_V, fragment_shader=_PLANE_F)
        self.stack = p(vertex_shader=_QUAD_V, fragment_shader=_STACK_F)
        self.stack["img"].value, self.stack["dep"].value = 2, 3
        self.empty = ctx.vertex_array(self.down, [])
        self.empty_stack = ctx.vertex_array(self.stack, [])
        self.blank = ctx.texture((1, 1), 4, bytes(4))
        self.empty_plane = ctx.vertex_array(self.plane, [])
        self.outs, self.geo, self.extra = {}, {}, {}
        self.tables, self.turn = [None] * 3, 0
        self.size, self.ms = (0, 0), None
        self.asked = {}  # glass: per Space and band, a query for each layer, and how many were used last time

    def target(self, w, h):
        """One band's color and depth, 4 samples at SS x SS. There is only this one, and it only grows."""
        w, h = max(self.size[0], (w + 63) // 64 * 64), max(self.size[1], (min(h, BAND) + 31) // 32 * 32)
        if (w, h) != self.size:
            for x in {id(y): y for v in (self.ms or (), *self.extra.values()) for y in v}.values():
                x.release()
            self.extra, self.size = {}, (w, h)
            c, n = self.ctx, (w * SS, h * SS)
            col, dep = c.texture(n, 4, samples=4), c.depth_texture(n, samples=4)
            self.ms = c.framebuffer([col], dep), col, dep
        return self.ms

    def spare(self, name, color=None):
        """A single-sample depth texture the size of a band (with a color one), made the first time something needs it: glass with
        soft lines or dots, glass through glass."""
        if name not in self.extra:
            c, n = self.ctx, (self.size[0] * SS, self.size[1] * SS)
            dep = c.depth_texture(n)
            dep.compare_func = ""
            col = [color() if callable(color) else color] if color else []
            self.extra[name] = (c.framebuffer(col, dep), dep, *col)
        return self.extra[name]

    def peel(self, ms, rect, draw, who):
        """Glass that cuts through other glass: take the farthest layer off, then the next one nearer, until one is empty, and blend them in in
        that order. Three at a time, because going to and fro between the layers and ms (16 samples a pixel) is what costs. Asking whether a
        layer is empty means waiting for the GPU, so ask only once as many are done as this band (who) needed in the frame before."""
        import moderngl
        c, N = self.ctx, 3
        layers = [self.spare(f"peel {k}", lambda: c.texture(tuple(SS * x for x in self.size), 4)) for k in range(N)]
        qs, used = self.asked.pop(who, ([], 0))
        while len(qs) < 12 // N:
            qs.append(c.query(samples=True))
        need = next((i for i in range(used) if not qs[i].samples), used)      # drawn long ago: no waiting here
        for i in range(12 // N):
            c.disable(moderngl.BLEND)
            c.depth_func = ">"
            c.polygon_offset = 1.0, 1.0     # one depth per pixel here, four in ms: something solid in the same plane must win at all four
            for k, (f, *_) in enumerate(layers):
                f.viewport, f.depth_mask = rect, True
                f.use()
                f.clear(0, 0, 0, 0, depth=0.0)
                layers[k - 1][1].use(1)
                self.surf["last"].value, self.surf["peel"].value = 1, int(i + k > 0)
                if k == N - 1:
                    with qs[i]:
                        draw()
                else:
                    draw()
            c.polygon_offset = 0.0, 0.0
            c.enable(moderngl.BLEND)
            c.depth_func = "<="
            self.surf["peel"].value = 0
            ms.use()
            ms.depth_mask = False
            for _, dep, col in layers:
                col.use(2)
                dep.use(3)
                self.empty_stack.render(moderngl.TRIANGLES, vertices=3)
            if i >= need and not qs[i].samples:
                break
        self.asked[who] = qs, i + 1
        if len(self.asked) > 48:
            self.asked.pop(next(iter(self.asked)))

    def out(self, owner, w, h):
        """The finished picture's texture, one per Space so two of them can be on screen."""
        w, h = (w + 63) // 64 * 64, (h + 63) // 64 * 64
        o = self.outs.pop(owner, None)
        if o is None or o[0] < w or o[1] < h:
            if o:
                o[3].release()
                o[2].release()
            t = self.ctx.texture((w, h), 4)
            o = (w, h, t, self.ctx.framebuffer([t]))
        self.outs[owner] = o
        if len(self.outs) > 3:
            old = next(iter(self.outs))
            for x in self.outs.pop(old)[:1:-1]:
                x.release()
            old._img = None
        return o

    def table(self, P):
        """One row of numbers per object as a texture, from a few used in turn."""
        import moderngl
        n = (P.shape[0] + 63) // 64 * 64
        self.turn = (self.turn + 1) % 3
        t = self.tables[self.turn]
        if t is None or t.height < n:
            if t:
                t.release()
            t = self.tables[self.turn] = self.ctx.texture((P.shape[1], n), 4, dtype="f4")
            t.filter = moderngl.NEAREST, moderngl.NEAREST
        t.write(P, viewport=(0, 0, P.shape[1], P.shape[0]))
        return t

    def room(self, kind, v, n, arrays):
        """Buffers holding the vertices v (and room for n bytes of indices), with their vertex arrays. Things that move get new
        geometry every frame: they take over the buffers of the oldest geometry of their kind, so nothing piles up in the driver."""
        old = [k for k in self.geo if k[0] == kind]
        v = np.ascontiguousarray(v, "f4")
        if len(old) > 2:
            gl = self.geo.pop(old[0])[2]
            if gl[0].size >= v.nbytes and (not n or gl[1].size >= n) and gl[0].size <= 8 * v.nbytes + 65536:
                gl[0].orphan()
                gl[0].write(v)
                self.gl = gl
                return gl
            for x in gl[::-1]:
                x.release()
        up = lambda k: (k * 5 // 4 + 65535) // 65536 * 65536
        vb = self.ctx.buffer(reserve=up(v.nbytes), dynamic=True)
        vb.write(v)
        ib = [self.ctx.buffer(reserve=up(n), dynamic=True)] if n else []
        self.gl = [vb, *ib, *arrays(vb, *(ib or [None]))]
        return self.gl

    def buffers(self, kind, parts):
        """One vertex buffer for all objects of a kind, rebuilt only when their geometry changes."""
        key = (kind,) + tuple((i, id(b)) for i, b, *_ in parts)
        hit = self.geo.pop(key, None)
        if hit:
            self.geo[key] = hit
            return hit[0]
        c = self.ctx
        ids = lambda i, b: np.full((len(b.v), 1), i, "f4")
        v = np.concatenate([np.hstack([b.v, ids(i, b)]) for i, b, *_ in parts])
        if kind == "surf":
            off, q, mid, own = 0, [], [], []
            for i, b, _ in parts:
                q.append(b.q + off)
                mid.append(b.mid)
                own.append(np.full(len(b.q), i))
                off += len(b.v)
            q, mid, own = np.concatenate(q), np.concatenate(mid), np.concatenate(own)
            vb, ib, va = self.room(kind, v, q.size * 4, lambda vb, ib: [c.vertex_array(
                self.surf, [(vb, "3f 3f 3f 2f 1f", "pos", "nrm", "col", "uv", "ido")], ib)])
            r = (vb, ib, va, q, mid, own)
        elif kind == "line":     # one instance per segment, which also sees its neighbours for the joints
            seg = np.hstack([v[:-3, :4], v[1:-2, :5], v[2:-1, :5], v[3:, :4], v[1:-2, 5:8], v[2:-1, 5:8], v[1:-2, 8:]]).astype("f4")
            r = (*self.room(kind, seg, 0, lambda vb, _: [c.vertex_array(
                prog, [(vb, "4f 4f 1f 4f 1f 4f 3f 3f 1f /i", "p0", "p1", "f1", "p2", "f2", "p3", "c1", "c2", "ido")]) for prog in (self.line, self.soft)]), len(seg))
        else:
            ball = kind == "balls"
            r = (*self.room(kind, v, 0, lambda vb, _: [c.vertex_array(
                self.ball if ball else self.pt, [(vb, "3f 3f 1f 1f /i" if ball else "3f 3f 4x 1f /i", "pos", "col", *(["size"] if ball else []), "ido")])]), len(v), v)
        self.geo[key] = (r, [b for _, b, *_ in parts], self.gl)       # the list keeps the ids in the key alive
        return r

    def draw(self, owner, rect, full, T, k, px, cam, d, far, P, surf, lines, pts, cross, under, canvas, balls=(), pics=(), fog=0.0):
        import moderngl
        import skia
        c, (x, y, w, h), (W, H) = self.ctx, rect, full
        ms, samples, _ = self.target(w, h)
        w2, h2 = w * SS, h * SS
        # local 2D units -> device pixels -> clip space of the cropped target; row 0 of the target is the top of the picture
        dev = np.array([[2 * T[0] / w, 2 * T[1] / w, 2 * (T[4] - x) / w - 1], [2 * T[2] / h, 2 * T[3] / h, 2 * (T[5] - y) / h - 1], [0, 0, 1]])
        near = min(far, 0.96 / d) if d > 0 else far
        wn, wf = 1 - near * d, 1 + far * d
        A = (-wn - wf) / (near + far)
        B = wf + A * far
        Ptex = self.table(P)
        for prog in (self.surf, self.line, self.soft, self.pt, self.ball, self.plane):
            for name, v in (("cam", cam.T.astype("f4").tobytes()), ("dev", dev.T.astype("f4").tobytes()), ("invd", d), ("zab", (A, B)),
                            ("res", (w2, h2)), ("px", px * SS), ("P", 0), ("front", 1), ("mode", 0), ("fog", fog), *((f"tex{i}", 4 + i) for i in range(4)), ("pxu", k * cam_scale(cam) * SS), ("pxl", k * SS)):
                if name in prog:
                    u = prog[name]
                    u.write(v) if isinstance(v, bytes) else setattr(u, "value", v)
        c.clear_samplers()             # skia leaves its samplers bound and its stencil test on
        c.disable_direct(0x0B90)
        c.enable_only(moderngl.DEPTH_TEST | moderngl.BLEND)
        c.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        c.blend_equation = moderngl.FUNC_ADD
        c.depth_func = "<="
        c.wireframe = False
        Ptex.use(0)
        self.blank.use(1)
        for i in range(4):
            (self.pic(*pics[i]) if i < len(pics) else self.blank).use(4 + i)
        G = self.buffers("surf", surf) if surf else None
        clear = None
        if surf:
            q, mid, own = G[3:]
            solid = np.array([s for *_, s in surf])
            tab = np.zeros(len(P), bool)
            tab[[i for i, *_ in surf]] = solid
            isol = tab[own]
            clips = [0x3000 + i for i in range(6)]
            qs = q[isol]
            glass = np.flatnonzero(~isol)
            if len(glass):
                M = P[own[glass], :3].reshape(-1, 3, 4)
                p = np.einsum("nij,nj->ni", M[:, :, :3], mid[glass]) + M[:, :, 3]
                r = cam[2, :3]
                depth = p @ r if d == 0 else -np.linalg.norm(p @ cam[:3, :3].T + cam[:3, 3] - (0, 0, 1 / d), axis=1)
                clear = q[glass[np.argsort(depth, kind="stable")]]
                G[1].write(np.concatenate([qs, clear]).astype("i4").tobytes())
            else:
                G[1].write(qs.astype("i4").tobytes())

        LB = self.buffers("line", lines) if lines else None
        soft = [i for i, _, hard in lines if not hard]
        BB, PB = (self.buffers(name, x) if x else None for name, x in (("balls", balls), ("pts", pts)))
        if BB and any(P[i, 5, 3] < 0.996 for i, _ in balls):
            self._far_first(BB, P, cam)
        if PB:
            self._far_first(PB, P, cam)
        sheet = self._under(under, canvas, full, rect, T) if under else None

        def tris(first, n, side=0.0):
            self.surf["side"].value = side
            for e in clips:
                c.enable_direct(e)
            G[2].render(moderngl.TRIANGLES, vertices=n, first=first)
            for e in clips:
                c.disable_direct(e)

        def glassy(side=0.0):
            if cross:
                self.peel(ms, vp, lambda: tris(qs.size, clear.size, side), (id(owner), top, side))
            else:
                tris(qs.size, clear.size, side)

        def floor():
            sheet.use(2)
            self.plane["img"].value, self.plane["n"].value, self.plane["off"].value = 2, SS, top
            ms.depth_mask = False
            self.empty_plane.render(moderngl.TRIANGLE_STRIP, vertices=4)

        def softs(mode):
            ms.depth_mask = False
            self.soft["mode"].value = self.pt["mode"].value = mode
            if mode:
                self.spare("front")[1].use(1)
            if soft:
                self._lines(LB, False)
            if PB:
                PB[1].render(moderngl.TRIANGLE_STRIP, vertices=4, instances=PB[2])
            ms.depth_mask = True
        both = clear is not None and (soft or PB)
        ow, oh, tex, fb = self.out(owner, w, h)
        for top in range(0, h, self.size[1]):
            vp = (0, -top * SS, w2, h2)      # the same picture every time, slid up so this band lands in the target
            c.enable_only(moderngl.DEPTH_TEST | moderngl.BLEND)
            ms.viewport = vp
            ms.scissor = None
            ms.color_mask, ms.depth_mask = (True,) * 4, True
            ms.use()
            ms.clear(0, 0, 0, 0, depth=1.0)
            if surf and len(qs):
                tris(0, qs.size)
            if lines and len(soft) < len(lines):
                self._lines(LB, True)
            if BB:
                BB[1].render(moderngl.TRIANGLE_STRIP, vertices=4, instances=BB[2])
            if both:     # how far the nearest glass is, so soft lines and dots go in front of it or behind it
                front = self.spare("front")[0]
                self.blank.use(1)
                front.viewport = vp
                front.use()
                front.clear(depth=1.0)
                tris(qs.size, clear.size)
                ms.use()
                softs(1)
            if clear is not None:
                ms.depth_mask = False
                if under:
                    side = 1.0 if cam[2, 2] >= 0 else -1.0
                    glassy(-side)
                    floor()
                    glassy(side)
                else:
                    glassy()
                ms.depth_mask = True
            elif under:
                floor()
                ms.depth_mask = True
            if soft or PB:
                softs(2 if both else 0)
            # 4 samples x 4 pixels -> one
            fb.viewport = (0, top, w, min(self.size[1], h - top))
            fb.use()
            c.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
            samples.use(0)
            self.down["src"].value, self.down["n"].value, self.down["off"].value = 0, SS, top
            self.empty.render(moderngl.TRIANGLES, vertices=3)
            Ptex.use(0)
        if sheet:
            sheet.release()
        su = canvas.getSurface()
        if su is None or su.recordingContext() is None:     # a CPU canvas: read the pixels back
            a = np.empty((h, w, 4), np.uint8)
            fb.read_into(a, viewport=(0, 0, w, h), components=4)
            return skia.Image.fromarray(a, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType, copy=True)
        be = skia.GrBackendTexture(ow, oh, skia.GrMipmapped.kNo, skia.GrGLTextureInfo(0x0DE1, tex.glo, 0x8058))
        return skia.Image.MakeFromTexture(self.gr, be, skia.kTopLeft_GrSurfaceOrigin, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType, None)

    def _far_first(self, B, P, cam):
        v = B[3]
        if len(v) > 1:
            M = P[v[:, 7].astype(int), :3].reshape(-1, 3, 4)
            z = (np.einsum("nij,nj->ni", M[:, :, :3], v[:, :3]) + M[:, :, 3]) @ cam[2, :3]
            B[0].write(v[np.argsort(z, kind="stable")].tobytes())

    def pic(self, key, a):
        """The texture for some pixels ((h, w, 4), premultiplied), kept while they stay the same."""
        import moderngl
        t = self.pics.pop(key, None)
        if t is None:
            t = self.ctx.texture((a.shape[1], a.shape[0]), 4, np.ascontiguousarray(a).tobytes())
            t.build_mipmaps()
            t.filter, t.anisotropy = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR), 8.0
        self.pics[key] = t
        while len(self.pics) > 4 and sum(x.width * x.height for x in self.pics.values()) > 6 << 20:
            self.pics.pop(next(iter(self.pics))).release()
        return t

    def _lines(self, LB, hard):
        import moderngl
        prog = self.line if hard else self.soft
        prog["hard"].value = float(hard)
        LB[1 if hard else 2].render(moderngl.TRIANGLE_STRIP, vertices=4, instances=LB[3])

    def _under(self, under, canvas, full, rect, T):
        """Flat 2D things crossed by the 3D ones: drawn by skia at screen resolution -> a texture that is then laid on the plane
        z=0 in the depth buffer, so they stay crisp."""
        import skia
        (lay, box), (x, y, w, h) = under, rect
        self.plane["box"].value = tuple(box)
        s = skia.Surface.MakeRasterN32Premul(w, h)
        cv = s.getCanvas()
        cv.translate(-x, -y)
        cv.concat(skia.Matrix.MakeAll(T[0], T[1], T[4], T[2], T[3], T[5], 0, 0, 1))
        lay(cv)
        a = s.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)
        a = a.astype(np.uint16)      # straight -> premultiplied alpha
        al = a[..., 3:]
        a = np.concatenate([(a[..., :3] * al + 127) // 255, al], -1).astype(np.uint8)
        return self.ctx.texture((w, h), 4, a.tobytes())


_gpu_ = None


def _gpu():
    global _gpu_
    from .render import gl
    G = gl()
    if _gpu_ is None or _gpu_.ctx is not G.ctx:
        _gpu_ = _GPU(G.ctx, G.gr)
    return _gpu_
