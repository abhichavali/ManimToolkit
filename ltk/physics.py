"""Things that move by laws, and light. Solved once when made; a ValueTracker is the clock; drawings are views of the solution.

    t = ValueTracker(0)
    p = pendulum([2.0, 2.5], T=20)                   # two links: a double pendulum. One angle: a plain one. Thirty: a rope
    sw = Swing(p, t, origin=2 * UP, scale=1.5)
    s.play(FadeIn(sw), FadeIn(sw.trail(tail=3)))     # sw.at() is the tip, sw.velocity() its arrow
    s.play(t.to(20, run_time=20, rate_func=linear))

Solvers -> Motion: motion(t) is the state at t (`python -m ltk.physics` checks them against exact results)
    ode(f, y0, T)                     y' = f(y) or f(y, t); y0 of shape (n, d) runs n starts at once
    pendulum(angles, lengths, masses) any chain of links, exact equations; a list of lists swings many at once
    gravity(masses, x, v, T)          bodies pulling on each other
    slide(curve, T)                   a bead on any curve, by gravity alone; .arrival is when it reaches the end
    collide(masses, v, x)             blocks on a line and a wall, exact event times; .hits, .count(t)
Views: Body(f, t) puts a mob (or several) at f(t); Swing, Blocks; all have .at() .trail() .velocity() .force(..)
Light: Rays(beam(..) or fan(..), glass={mob: 1.5}, mirrors=[..], walls=[..], t=clock, fronts=.4), Lens(focal), Shadow(p, mob)
Parts: Spring(a, b), Rope(a, b, length), Wheel(r)"""
import inspect
import math

import numpy as np

from .geom import Geom, L, M, apply, skpath
from .mob import (BLACK, BLUE, BLUE_E, DOWN, GREEN, GREY_B, GREY_C, INF, LEFT, ORIGIN, RED, TEAL, UP, WHITE, YELLOW, Group,
                  Live, Mob, color_gradient, freeze, live, pt, rgb)
from .shapes import Arrow, Circle, Dot, Line, Polyline, Rectangle, Shape, Tex

__all__ = ["Motion", "ode", "pendulum", "gravity", "slide", "collide", "Body", "Swing", "Blocks", "Trail", "Spring", "Rope", "Wheel",
           "Rays", "beam", "fan", "Lens", "Shadow"]


# ================================================================ solutions
class Motion:
    """States y (nt, ...) at even times ts, with their rates of change: motion(t) is the state at t, cubic in between, and
    motion(array) stacks them. motion.T is the end; before 0 and after T it rests at the ends."""

    def __init__(self, ts, y, dy=None):
        self.ts, self.y, self.T = np.asarray(ts, float), np.asarray(y, float), float(ts[-1])
        if not np.isfinite(self.y).all():
            raise FloatingPointError("the motion blew up: stop it earlier (smaller T)")
        self.dy = np.gradient(self.y, self.ts, axis=0) if dy is None else np.asarray(dy, float)

    def _cubic(self, t, rate=False):
        h, n = self.ts[1] - self.ts[0], len(self.ts)
        s = np.clip((np.asarray(t, float) - self.ts[0]) / h, 0, n - 1)
        i = np.minimum(s.astype(int), n - 2)
        e = (s - i).reshape(s.shape + (1,) * (self.y.ndim - 1))
        a, b, p, q = self.y[i], self.y[i + 1], self.dy[i] * h, self.dy[i + 1] * h
        if rate:
            return ((6 * e * e - 6 * e) * (a - b) + (3 * e * e - 4 * e + 1) * p + (3 * e * e - 2 * e) * q) / h
        return (1 + 2 * e) * (1 - e) ** 2 * a + e * (1 - e) ** 2 * p + e * e * (3 - 2 * e) * b + e * e * (e - 1) * q

    def __call__(self, t): return self._cubic(t)
    def rate(self, t): return self._cubic(t, True)


def ode(f, y0, T=10.0, frames=None, tol=1e-9):
    """y' = f(y), or f(y, t). y0 is (d,) for one start or (n, d) for n at once: write f with y[..., 0], y[..., 1].
    x'' = -x is ode(lambda y: np.stack([y[..., 1], -y[..., 0]], -1), [1, 0]). Draw it with Body, Trail or Particles."""
    from scipy.integrate import solve_ivp
    y0 = np.asarray(y0, float)
    names = [k for k, p in inspect.signature(f).parameters.items() if p.default is p.empty and p.kind < 2]
    many = len(names) > 1
    if many and names[0] == "t":                                 # scipy's order
        f = lambda y, t, g=f: g(t, y)
    F = (lambda t, y: np.asarray(f(y.reshape(y0.shape), t), float).ravel()) if many else (lambda t, y: np.asarray(f(y.reshape(y0.shape)), float).ravel())
    if F(0.0, y0.ravel()).size != y0.size:
        raise ValueError(f"ode: f must return one rate per number in y, shape {y0.shape}")
    ts = np.linspace(0, T, frames or int(min(8000, max(600, 120 * T))) + 1)
    r = solve_ivp(F, (0, T), y0.ravel(), "DOP853", ts, rtol=tol, atol=tol * 1e-2)
    if not r.success or r.y.shape[1] < len(ts):
        raise FloatingPointError(f"ode: it blows up near t = {r.t[-1] if len(r.t) else 0:.3g}; use a smaller T")
    y = r.y.T.reshape((len(ts),) + y0.shape)
    return Motion(ts, y, np.stack([F(t, q.ravel()).reshape(y0.shape) for t, q in zip(ts, y)]))


class Pendulum(Motion):
    """.joints(t): (links + 1, 2) from the pivot down, or (n, links + 1, 2) for n of them; .energy(t); .angles(t)."""

    def joints(self, t):
        a = self(t)[..., 0, :]
        p = np.stack([np.cumsum(self.l * np.sin(a), -1), -np.cumsum(self.l * np.cos(a), -1)], -1)
        return np.concatenate([np.zeros_like(p[..., :1, :]), p], -2)

    def angles(self, t): return self(t)[..., 0, :]

    def energy(self, t):
        a, w = np.moveaxis(self(t), -2, 0)
        v = np.stack([np.cumsum(self.l * np.cos(a) * w, -1), np.cumsum(self.l * np.sin(a) * w, -1)], -1)
        return (self.m * (v ** 2).sum(-1) / 2 + self.m * self.g * -np.cumsum(self.l * np.cos(a), -1)).sum(-1)


def pendulum(angles, lengths=1.0, masses=1.0, T=10.0, g=9.8, damping=0.0, speeds=0.0, tol=None):
    """Links swinging from a pivot: angles (from straight down, radians) of each link. pendulum(0.5) is one, [2, 2.5] a double
    pendulum, np.full(30, 1.2) with lengths=.1 and damping=.01 a rope. A 2D array of angles is many pendulums, one per row."""
    a = np.atleast_1d(np.asarray(angles, float))
    n = a.shape[-1]
    l, m = np.broadcast_to(np.asarray(lengths, float), n), np.broadcast_to(np.asarray(masses, float), n)
    below = np.cumsum(m[::-1])[::-1]                             # the mass each link holds up
    K = below[np.maximum.outer(np.arange(n), np.arange(n))] * np.outer(l, l)
    D = damping * (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))
    D[-1, -1] = damping                                          # friction in the joints

    def f(y):
        th, w = y[..., 0, :], y[..., 1, :]
        d = th[..., :, None] - th[..., None, :]
        rhs = -(K * np.sin(d) * w[..., None, :] ** 2).sum(-1) - g * l * below * np.sin(th) - w @ D
        return np.stack([w, np.linalg.solve(K * np.cos(d), rhs[..., None])[..., 0]], -2)
    p = ode(f, np.stack([a, np.broadcast_to(np.asarray(speeds, float), a.shape)], -2), T,
            frames=int(min(12000, max(900, 400 * T))) if n < 6 else None, tol=tol or (1e-8 if n < 6 else 1e-5))
    p.__class__, p.l, p.m, p.g = Pendulum, l, m, g
    return p


def gravity(masses, x, v, T=10.0, G=1.0):
    """Bodies attracting each other: positions (n, 2) and velocities (n, 2) at the start. motion(t) is the positions, .rate(t)
    the velocities. A circular orbit of radius r around mass M has speed sqrt(G M / r)."""
    m, x, v = np.asarray(masses, float), np.asarray(x, float), np.asarray(v, float)
    n = len(m)

    def f(y):
        p = y[0]
        d = p[None] - p[:, None]
        r2 = (d ** 2).sum(-1) + np.eye(n)
        return np.stack([y[1], G * (d * (m[None, :] / r2 ** 1.5)[..., None]).sum(1)])
    y = ode(f, np.stack([x, v]), T, frames=int(min(12000, max(1200, 120 * T))), tol=1e-10)
    return Motion(y.ts, y.y[:, 0], y.y[:, 1])


class Slide(Motion):
    """motion(t) is the point on the curve; .arrival the time it reaches the far end (None if it never does); .s(t) distance along."""
    arrival = None

    def s(self, t): return np.interp(t, self.ts, self._s)
    def speed(self, t): return np.interp(t, self.ts, abs(self._v))


def slide(curve, T=10.0, g=9.8, v0=0.0, start=0.0, friction=0.0, inertia=0.0, steps=6000):
    """A bead on a wire: gravity pulls, the curve decides. curve: a mob, (n, 2) points or f(u) for u in 0..1; start: how far along
    it begins (a fraction). It swings back if it can't get over; at the far end it stops. inertia=.4 rolls a ball, .5 a disk."""
    if isinstance(curve, Mob):
        q = np.concatenate([apply(m.get("m"), c) for m in curve.leaves() for c, _ in m.get("geom").contours()])
    else:
        q = np.array([pt(curve(u))[:2] for u in np.linspace(0, 1, 2001)]) if callable(curve) else np.asarray(curve, float)[:, :2]
    d = np.hypot(*np.diff(q, axis=0).T)
    q, d = q[np.r_[True, d > 1e-9]], d[d > 1e-9]
    s = np.r_[0, np.cumsum(d)]
    S = np.linspace(0, s[-1], 8001)
    Q = np.stack([np.interp(S, s, q[:, 0]), np.interp(S, s, q[:, 1])], 1)
    if len(q) > 40:                                              # a sampled smooth curve: take the facets out
        from scipy.interpolate import CubicSpline
        Q = CubicSpline(s, q)(S)
    up, h, k, k1 = np.gradient(Q[:, 1], S), T / steps, S[1], g / (1 + inertia)
    slope, height = (lambda x: up[min(max(int(x / k + .5), 0), 8000)]), (lambda x: float(np.interp(x, S, Q[:, 1])))
    x, v, xs, vs, end = start * S[-1], float(v0), [], [], None
    e0 = v * v / 2 + k1 * height(x)
    for i in range(steps + 1):
        xs.append(x)
        vs.append(v)
        if end is not None:
            continue
        a = -k1 * slope(x) - friction * v
        w = v + h / 2 * a                                        # midpoint rule, then back onto the energy if nothing takes it
        nx = x + h * w
        v = v + h * (-k1 * slope(x + h / 2 * v) - friction * w)
        if not friction and v * v > 0.04 * k1:
            v = math.copysign(math.sqrt(max(2 * (e0 - k1 * height(nx)), 0)), v)
        if nx >= S[-1] and v > 0:
            end = (i + (S[-1] - x) / max(nx - x, 1e-12)) * h
            nx, v = S[-1], 0.0
        x = max(nx, 0.0)
        if nx < 0:
            v = 0.0
    xs, ts = np.array(xs), np.linspace(0, T, steps + 1)
    out = Slide(ts, np.stack([np.interp(xs, S, Q[:, 0]), np.interp(xs, S, Q[:, 1])], 1))
    out._s, out._v, out.arrival = xs, np.array(vs), end
    return out


class Collisions:
    """Blocks on a line. c(t) -> positions (centers); .hits the exact time of each collision, .pairs who met (i, i + 1; -1 is the
    wall), .count(t) how many so far, .v[k] the velocities after k of them, .velocity(t)."""

    def __init__(self, masses, widths, wall, t, x, v, pairs):
        self.masses, self.widths, self.wall, self.pairs = masses, widths, wall, pairs
        self.at_, self.x, self.v = np.array(t), np.array(x), np.array(v)
        self.hits = self.at_[1:]
        self.T = float(self.hits[-1]) if len(self.hits) else 0.0  # the last one

    def _k(self, t): return np.searchsorted(self.at_, np.maximum(t, 0), "right") - 1
    def count(self, t): return self._k(t)
    def velocity(self, t): return self.v[self._k(t)]

    def __call__(self, t):
        k = self._k(t)
        return self.x[k] + self.v[k] * (np.asarray(np.maximum(t, 0), float) - self.at_[k])[..., None]


def collide(masses, v, x=None, widths=None, wall=0.0, elastic=1.0, most=400000):
    """Blocks sliding without friction, left to right, and a wall at x=wall (None: no wall). x: their centers (spaced out if not
    given). Every collision time is solved for, not stepped to: collide([1, 100 ** k], [0, -1]) makes the digits of pi."""
    m, v = [float(a) for a in masses], [float(a) for a in v]
    n = len(m)
    w = list(widths) if widths is not None else [0.7 + 0.25 * math.log10(a / min(m)) for a in m]
    lo = wall if wall is not None else 0.0
    x = [float(a) for a in x] if x is not None else [lo + 2 * (i + 1) + sum(w[:i]) + w[i] / 2 for i in range(n)]
    for i in range(n - 1):
        if x[i + 1] - x[i] < (w[i] + w[i + 1]) / 2 - 1e-9:
            raise ValueError(f"collide: blocks {i} and {i + 1} overlap; widths are {[round(a, 2) for a in w]}")
    t, T, X, V, P = 0.0, [0.0], [list(x)], [list(v)], []
    while len(P) < most:
        best, who = INF, None
        if wall is not None and v[0] < 0:
            best, who = max((wall + w[0] / 2 - x[0]) / v[0], 0.0), -1
        for i in range(n - 1):
            u = v[i] - v[i + 1]
            if u > 1e-13:
                a = max((x[i + 1] - x[i] - (w[i] + w[i + 1]) / 2) / u, 0.0)
                if a < best:
                    best, who = a, i
        if who is None:
            break
        t += best
        x = [a + b * best for a, b in zip(x, v)]
        if who < 0:
            v[0] = -elastic * v[0]
        else:
            a, b, s = m[who], m[who + 1], m[who] + m[who + 1]
            c, u = (a * v[who] + b * v[who + 1]) / s, v[who] - v[who + 1]
            v[who], v[who + 1] = c - elastic * u * b / s, c + elastic * u * a / s
        T.append(t), X.append(list(x)), V.append(list(v)), P.append(who)
    return Collisions(np.array(m), np.array(w), wall, T, X, V, P)


# ================================================================ views
class Body(Live):
    """A mob that follows f(t) -> point, or several points (n, 2). f: a Motion (its first two numbers) or any function of the clock.
    Body(orbit, t), Body(planets, t, look=[Dot(..), Dot(..)]), Body(lambda t: (t, 1), t, look=Wheel(1), turn=lambda t: -t).
    Points are in scene units, or in axes=ax, or scaled and moved by scale= and origin=."""

    def __init__(self, f, t, look=None, axes=None, origin=ORIGIN, scale=1.0, color=None, radius=0.12, turn=None):
        if isinstance(f, Pendulum) and type(self) is Body:       # its state is angles; what one wants to see is where the weights are
            f = lambda x, p=f: p.joints(x)[..., 1:, :]
        self.f, self.clock, self.axes, self.origin, self.size, self.turn = f, t, axes, pt(origin)[:2], scale, turn
        self.tint, self.radius = color, radius
        n = len(self.spots(0.0)[0])
        self.hues = [rgb(c) for c in color] if isinstance(color, (list, tuple)) and not isinstance(color[0], float) else [rgb(color or BLUE)] * n if n < 2 or color else \
            color_gradient([BLUE, TEAL, YELLOW], n)
        self.looks = list(look) if isinstance(look, (list, tuple)) else [look] * n
        super().__init__(self._draw)

    def time(self): return float(self.clock() if callable(self.clock) else self.clock)

    def spots(self, t):
        """(nt, n, 2): where every body is at each of the times t, before any move of this view itself."""
        t = np.atleast_1d(np.asarray(t, float))
        if isinstance(self.f, Motion):
            p = np.asarray(self.f(t), float)
        else:
            p = [self.f(x) for x in t]
            p = np.stack([pt(q) if np.iscomplexobj(q) or isinstance(q, Mob) else np.asarray(q, float) for q in p])
        if p.ndim < 2 or p.shape[-1] < 2:
            raise ValueError("Body and Trail need f(t) -> (x, y). For one number over time use f=lambda t: (t, y(t)[0]) with axes=, or ax.get_graph")
        p = (p[:, None] if p.ndim == 2 else p)[..., :2]
        return self._fit(p)

    def _fit(self, p):
        if self.axes is not None:
            return np.asarray(self.axes.c2p(p[..., 0].ravel(), p[..., 1].ravel()))[..., :2].reshape(p.shape)
        return self.origin + self.size * p

    def _draw(self):
        t, out = self.time(), Group()
        for p, look, c in zip(self.spots(t)[0], self.looks, self.hues):
            m = look.copy() if look is not None else Dot(radius=self.radius, color=c)
            m.shift(pt(p) - m.get_center())
            out.add(m.rotate(float(self.turn(t)), about_point=pt(p)) if self.turn else m)
        return out

    def _spot(self, k, t): return self.spots(t)[0][k]

    def at(self, k=-1, t=None):
        """Where body k (the last by default) is now, on screen; t= for another time."""
        return self._out(pt(self._spot(k, self.time() if t is None else t)))

    def trail(self, k=-1, tail=None, color=None, width=3.0, start=0.0, opacity=1.0):
        """The path of body k up to now, drawn by the clock (rewinding undraws it). tail=2: only the last 2, tapering. k=None: all."""
        ks = range(len(self.hues)) if k is None else [k]

        def build():
            t = self.time()
            a, h = max(start, t - tail) if tail else start, self._step()
            ts = np.r_[a, np.arange(math.floor(a / h) + 1, math.ceil(max(t, a) / h)) * h, max(t, a + 1e-6)]
            P = self._path(ts)
            return Group(*[Shape(Geom.line(self._out(np.pad(P[:, i], ((0, 0), (0, 1)))) if len(ts) > 1 else P[:, i]), color=color or self.hues[i],
                                 stroke_width=(0.0, width) if tail else width, opacity=opacity) for i in ks])
        return live(build)

    def _step(self):
        T = getattr(self.f, "T", 60.0) or 60.0
        return max(T / 3000, 1 / 120)

    def _path(self, ts):
        h = self._step()
        if not hasattr(self, "_seen") or self._seen[0] != (key := (tuple(self.origin), self.size, h, self.axes and self.axes.c2p(1, 1).tobytes())):
            key = (tuple(self.origin), self.size, h, self.axes and self.axes.c2p(1, 1).tobytes())
            self._seen = key, self.spots(np.arange(0, 1) * h)
        have = self._seen[1]
        need = int(ts[-1] / h) + 2
        if len(have) < need:                                     # samples are kept, so a long trail costs nothing per frame
            grow = max(need, min(2 * len(have), need + 600))
            have = np.concatenate([have, self.spots(np.arange(len(have), grow) * h)])
            self._seen = self._seen[0], have
        i = np.round(ts[1:-1] / h).astype(int)
        return np.concatenate([self.spots(ts[:1]), have[i], self.spots(ts[-1:])])

    def _rate(self, k, order=1):
        t, h = self.time(), 1e-3 if order == 1 else 0.02
        a, b, c = self.spots([t - h, t, t + h])[:, k]
        return (c - a) / (2 * h) if order == 1 else (a - 2 * b + c) / h ** 2

    def force(self, vec, k=-1, label=None, color=RED, scale=1.0, thickness=4.0, font_size=40):
        """An arrow that stays on body k: vec is (x, y), or a function of the clock's time giving one."""
        def build():
            v = np.asarray(pt(vec(self.time()) if callable(vec) else vec), float)[:2] * scale
            p, n = self.at(k), math.hypot(*v)
            if n < 0.02:
                return Group()
            a = Arrow(p, p + pt(v), buff=0, color=color, thickness=thickness)
            if label is None:
                return a
            tag = Tex(label, font_size=font_size, color=color).set_backstroke(BLACK, 6)
            u = v / n
            tag.move_to(p + pt(v) + pt(u) * (0.12 + abs(u[0]) * tag.get_width() / 2 + abs(u[1]) * tag.get_height() / 2))
            return Group(a, tag)
        return live(build)

    def velocity(self, k=-1, label=None, color=GREEN, scale=0.4, **kw):
        return self.force(lambda t: self._rate(k), k, label, color, scale, **kw)

    def acceleration(self, k=-1, label=None, color=YELLOW, scale=0.15, **kw):
        return self.force(lambda t: self._rate(k, 2), k, label, color, scale, **kw)


class Swing(Body):
    """A pendulum() drawn from its pivot (origin). Few links: rods and bobs; more than five, or rope=True: a rope. .at(k) is joint k."""

    def __init__(self, p, t, origin=2 * UP, scale=1.0, color=None, radius=None, rope=None, rod=GREY_B, width=2.5, opacity=1.0):
        self.many = p.y.ndim == 4
        self.rope = p.y.shape[-1] > 5 if rope is None else rope
        n = p.y.shape[1] if self.many else p.y.shape[-1]
        self.rod, self.w, self.fade_ = rod, width, opacity
        r = 0.12 if radius is None else radius
        self.rs = r * (p.m / p.m.max()) ** (1 / 3)
        if color is None:
            color = color_gradient([BLUE, TEAL, YELLOW], n) if self.many or n > 1 else [rgb(BLUE)]
        elif isinstance(color, str):
            color = [color] * n
        self.p = p
        super().__init__(p.joints, t, None, None, origin, scale, None, r)
        self.hues = [rgb(c) for c in color]
        self._memo = None

    def spots(self, t):
        j = self.p.joints(np.atleast_1d(np.asarray(t, float)))
        return self._fit(j[..., -1, :] if self.many else j[..., 1:, :])

    def _draw(self):
        J = self._fit(self.p.joints(self.time()))
        out = Group()
        hues = getattr(self, "hues", [rgb(BLUE)])
        for i, j in enumerate(J if self.many else [J]):
            c = hues[i % len(hues)]
            if self.rope:
                out.add(Shape(Geom.smooth(j), color=c if self.many or len(set(hues)) == 1 else "#D8C3A5", stroke_width=5, opacity=self.fade_))
                continue
            out.add(Shape(Geom.line(j), color=c if self.many else self.rod, stroke_width=self.w, opacity=self.fade_))
            out.add(*[Dot(pt(q), radius=float(r), color=c if self.many else hues[k % len(hues)], opacity=self.fade_) for k, (q, r) in enumerate(zip(j[1:], self.rs))])
        return out.add(Dot(pt(self.origin), radius=0.06, color=GREY_B))


class Blocks(Body):
    """collide() drawn on a floor with its wall. origin is where the wall meets the floor. Blocks carry their masses (labels= to
    change, None for none); a spark marks each hit. .at(k) is the center of block k."""

    def __init__(self, c, t, origin=5.5 * LEFT + DOWN, scale=1.0, labels="mass", color=None, length=12.0, spark=True):
        self.c, self.spark, self.length = c, spark, length
        n = len(c.masses)
        unit = c.masses.min()
        names = [f"{m / unit:,.0f}".replace(",", "{,}") + R"\,\text{kg}" for m in c.masses] if labels == "mass" else labels or [None] * n
        self.names = [Tex(x, font_size=40).set_max_width(0.86 * w * scale) if x else None for x, w in zip(names, c.widths)]
        super().__init__(c, t, None, None, origin, scale, list(color) if color else color_gradient([BLUE_E, "#7A5AA6", "#B5524A"], n) if n > 1 else [BLUE_E])

    def spots(self, t):
        x = self.c(np.atleast_1d(np.asarray(t, float)))
        x = x - (self.c.wall or 0.0)
        return self._fit(np.stack([x, np.broadcast_to(self.c.widths / 2, x.shape)], -1))

    def _step(self): return 1 / 60

    def _draw(self):
        c, t, o, k = self.c, self.time(), self.origin, self.size
        out = Group(Line(o, o + [self.length, 0], color=GREY_B, stroke_width=2))
        if c.wall is not None:
            top = o + [0, max(2.2, 1.25 * k * float(c.widths.max()))]
            marks = [[(o[0], y), (o[0] - 0.22, y - 0.22)] for y in np.arange(o[1] + 0.25, top[1] + 1e-6, 0.3)]
            out.add(Line(o, top, color=GREY_B, stroke_width=2), Shape(Geom.multiline(marks), color=GREY_C, stroke_width=1.5))
        P = self.spots(t)[0]
        for p, w, h, name in zip(P, c.widths, self.hues, self.names):
            out.add(Rectangle(w * k, w * k, 0.05, color=WHITE, stroke_width=1.5, fill_color=h, fill_opacity=1).move_to(pt(p)))
            if name is not None:
                out.add(name.copy().move_to(pt(p)))
        n = int(c.count(t))
        age = (t - c.at_[n]) / 0.25 if n else 1
        if self.spark and age < 1:
            i = c.pairs[n - 1]
            q = o if i < 0 else P[i] + [c.widths[i] * k / 2, -c.widths[i] * k / 2]
            q = q + [0, k * min(c.widths[max(i, 0)], c.widths[min(i + 1, len(P) - 1)]) / 2]
            r0, r1 = 0.08 + 0.3 * age ** 0.5, 0.16 + 0.42 * age ** 0.5
            out.add(Shape(Geom.multiline([[q + r0 * d, q + r1 * d] for a in np.arange(8) * math.pi / 4 + math.pi / 8 for d in [np.array([math.cos(a), math.sin(a)])]]),
                          color=YELLOW, stroke_width=2.5, opacity=1 - age))
        return out


def Trail(f, t, axes=None, tail=None, color=None, width=3.0, head=0.08, opacity=1.0, **kw):
    """The path of a Motion or f(t) -> point (or (n, 2) points) up to the clock t, with a dot at its head (head=0 for none).
    Trail(ode(F, starts, 20), t, axes=ax): phase portraits, orbits, Lissajous figures. Unlike TracedPath it follows the clock, both ways."""
    b = Body(f, t, None, axes, color=color, radius=head or 0.1, **kw)
    path = b.trail(None, tail, None, width, opacity=opacity)
    return Group(path, b) if head else path


# ================================================================ parts
def Spring(a, b, coils=9, width=0.3, color=GREY_B, stroke_width=2.5, lead=0.12, **kw):
    """A spring from a to b (points or mobs' centers): in live() it stretches with them."""
    p, q = pt(a)[:2], pt(b)[:2]
    d = q - p
    n = max(float(np.hypot(*d)), 1e-6)
    u, v = d / n, np.array([-d[1], d[0]]) / n
    k = min(lead, 0.2 * n)
    s = np.linspace(0, 1, 24 * coils + 1)
    ph = 2 * math.pi * coils * s
    r = width / 2
    r *= np.clip(np.minimum(s, 1 - s) * coils * 2, 0, 1)         # the ends come in to the middle
    P = p + np.outer(np.r_[0, k + (n - 2 * k) * s, n], u) + np.outer(np.r_[0, r * np.sin(ph), 0], v)
    return Shape(Geom.line(P), color=color, stroke_width=stroke_width, **kw)


def Rope(a, b, length=None, color="#D8C3A5", stroke_width=5.0, **kw):
    """A rope or chain hanging at rest between a and b: the true catenary of that length (default: 1.2 times the distance)."""
    p, q = pt(a)[:2], pt(b)[:2]
    flip = q[0] < p[0]
    p, q = (q, p) if flip else (p, q)
    dx, dy = q - p
    d = math.hypot(dx, dy)
    ln = 1.2 * d if length is None else length
    if ln < d - 1e-9:
        raise ValueError(f"Rope: length {ln:.3g} is shorter than the distance {d:.3g}")
    if ln < d * 1.00001 or dx < 1e-6:
        low = min(p[1], q[1]) - max(ln - abs(dy), 0) / 2
        pts = np.array([p, (p[0], low), (q[0], low), q]) if dx < 1e-6 else np.array([p, q])
    else:
        from scipy.optimize import brentq
        want = math.sqrt(ln ** 2 - dy ** 2) / dx                 # sinh(z)/z, z = dx / 2c
        z = brentq(lambda z: math.sinh(z) / z - want, 1e-9, 50)
        c = dx / 2 / z
        x0 = (p[0] + q[0]) / 2 - c * math.atanh(dy / ln)
        x = np.linspace(p[0], q[0], 160)
        pts = np.stack([x, c * np.cosh((x - x0) / c)], 1)
        pts[:, 1] += p[1] - pts[0, 1]
    return Shape(Geom.line(pts[::-1] if flip else pts), color=color, stroke_width=stroke_width, **kw)


def Wheel(radius=1.0, spokes=6, color=BLUE, stroke_width=4.0, mark=YELLOW):
    """A wheel with a marked point on its rim (at the bottom), so rolling shows: Body(lambda t: (r * t, r), t, look=Wheel(r), turn=lambda t: -t)."""
    a = np.arange(spokes) * 2 * math.pi / spokes - math.pi / 2
    g = Group(Circle(radius, color=color, stroke_width=stroke_width),
              Shape(Geom.multiline([[(0, 0), (radius * math.cos(x), radius * math.sin(x))] for x in a]), color=color, stroke_width=1.5, opacity=0.6),
              Dot(radius=0.05, color=color))
    if mark:
        g.add(Dot(radius * DOWN, radius=0.09, color=mark), Dot(radius * UP, radius=0.001, opacity=0))
    return g


# ================================================================ light
def beam(a, b, n=9, angle=None):
    """n parallel rays starting along the segment a-b, heading to the right of a -> b as you walk it (so top to bottom goes left):
    beam((-6, -1), (-6, 1)) goes right. angle= (radians) to choose another heading. For Rays(source=...)."""
    a, b = pt(a)[:2], pt(b)[:2]
    d = b - a
    th = math.atan2(-d[0], d[1]) if angle is None else angle
    P = a + np.linspace(0, 1, n)[:, None] * d if n > 1 else ((a + b) / 2)[None]
    return np.column_stack([P, np.full(n, th)])


def fan(p, a0=0.0, a1=2 * math.pi, n=24):
    """n rays from the point p, at angles a0 to a1 (all around by default)."""
    p = pt(p)[:2]
    full = abs(a1 - a0 - 2 * math.pi) < 1e-9
    return np.column_stack([np.tile(p, (n, 1)), np.linspace(a0, a1, n, endpoint=not full)])


def Lens(focal=3.0, height=3.0, n=1.5, thickness=0.08, color=BLUE, fill_opacity=0.25, stroke_width=2.0, **kw):
    """A symmetric glass lens with this focal length (thin-lens formula; negative: a diverging one). Use it as glass={lens: n}."""
    R = 2 * (n - 1) * abs(focal)
    if height / 2 > 0.98 * R:
        raise ValueError(f"Lens: with focal={focal} and n={n} the faces have radius {R:.2f}: height must stay under {1.96 * R:.2f}")
    y = R * np.sin(np.linspace(-1, 1, 161) * math.asin(height / 2 / R))
    bulge = np.sqrt(R * R - y * y) - math.sqrt(R * R - height ** 2 / 4)
    x = thickness / 2 + (bulge if focal > 0 else bulge.max() - bulge)
    m = Shape(Geom.line(np.concatenate([np.stack([x, y], 1), np.stack([-x, y], 1)[::-1]]), True), color=color, stroke_width=stroke_width, fill_opacity=fill_opacity, **kw)
    m.focal, m.n = focal, n
    return m


def _outline(m):
    """Segments (k, 2, 2) of a mob's outlines in scene units, with a unit normal at each end (outward for closed ones)."""
    S, N = [], []
    for x in (m.now() if isinstance(m, Live) else m).leaves():
        for c, closed in x.get("geom").contours():
            p = apply(x.get("m"), c)
            if closed and np.hypot(*(p[0] - p[-1])) > 1e-9:
                p = np.concatenate([p, p[:1]])
            p = p[np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-9]]
            d = np.diff(p, axis=0)
            if len(d) < 1:
                continue
            nn = np.stack([d[:, 1], -d[:, 0]], 1) / np.hypot(*d.T)[:, None]
            if closed and (p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1]).sum() < 0:
                nn = -nn
            prev, nxt = np.roll(nn, 1, 0), np.roll(nn, -1, 0)
            if not closed:
                prev[0], nxt[-1] = nn[0], nn[-1]
            ends = []
            for o in (prev, nxt):                                # smooth across gentle joints, sharp at corners
                e = np.where(((o * nn).sum(1) > 0.94)[:, None], o + nn, nn)
                ends.append(e / np.hypot(*e.T)[:, None])
            S.append(np.stack([p[:-1], p[1:]], 1))
            N.append(np.stack(ends, 1))
    if not S:
        raise ValueError("Rays: this mob has no outline to hit")
    return np.concatenate(S), np.concatenate(N)


def trace(src, S, N, kind, index, reach=30.0, inside=0, depth=24):
    """Rays (n, 3) through segments: kind 0 glass, 1 mirror, 2 wall; index (n, k) the refractive index inside each segment's body.
    Returns per ray the corner points and the optical length at each: [(points, taus)]."""
    n = len(src)
    p, d = src[:, :2].copy(), np.stack([np.cos(src[:, 2]), np.sin(src[:, 2])], 1)
    left, tau, on, bounced = np.full(n, float(reach)), np.zeros(n), np.ones(n, bool), np.zeros(n, int)
    now = np.ones(n)                                             # index of the medium each ray is in
    P, U = [p.copy()], [tau.copy()]
    a, e = S[:, 0], S[:, 1] - S[:, 0]
    for step in range(depth):
        i = np.flatnonzero(on)
        if not len(i):
            break
        hit, best = np.full(len(i), -1), left[i] / now[i]
        if len(S):
            D, w = d[i], a[None] - p[i][:, None]
            den = D[:, None, 0] * e[None, :, 1] - D[:, None, 1] * e[None, :, 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (w[..., 0] * e[None, :, 1] - w[..., 1] * e[None, :, 0]) / den
                u = (w[..., 0] * D[:, None, 1] - w[..., 1] * D[:, None, 0]) / den
            s = np.where((u >= -1e-9) & (u <= 1 + 1e-9) & (s > 1e-6) & np.isfinite(s), s, INF)
            j = s.argmin(1)
            sj = s[np.arange(len(i)), j]
            got = sj < best
            hit, best = np.where(got, j, -1), np.where(got, sj, best)
        p[i] += best[:, None] * d[i]
        tau[i] += best * now[i]
        left[i] -= best * now[i]
        out = hit < 0
        on[i[out]] = False
        for r, j in zip(i[~out], hit[~out]):
            if kind[j] == 2:
                on[r] = False
                continue
            f = np.clip(((p[r] - a[j]) @ e[j]) / (e[j] @ e[j]), 0, 1)
            m = (1 - f) * N[j, 0] + f * N[j, 1]
            m /= math.hypot(*m)
            c = float(d[r] @ m)
            if kind[j] == 1:
                d[r] -= 2 * c * m
                continue
            into = c < 0
            n1, n2 = (1.0, index[r, j]) if into else (index[r, j], 1.0)
            if not into:
                m, c = -m, -c
                if not step:                                     # it started inside
                    tau[r] *= n1
            k = n1 / n2
            q = 1 - k * k * (1 - c * c)
            if q < 0 or (not into and bounced[r] < inside):      # total internal reflection, or one that was asked for
                d[r] -= 2 * c * m
                bounced[r] += not into
                now[r] = n1
            else:
                d[r] = k * d[r] + (-k * c - math.sqrt(q)) * m
                now[r] = n2
            d[r] /= math.hypot(*d[r])
        P.append(p.copy())
        U.append(tau.copy())
    P, U = np.stack(P, 1), np.stack(U, 1)
    return [(q[:max(2, int((np.diff(u) > 1e-9).sum()) + 1)], u[:max(2, int((np.diff(u) > 1e-9).sum()) + 1)]) for q, u in zip(P, U)]


SPECTRUM = ["#FF3B30", "#FF8A1F", "#FFD60A", "#4CD964", "#2AC9DE", "#3478F6", "#8E44EC"]


class Rays(Mob):
    """Light through things. source: beam(..), fan(..), an (n, 3) array of x, y, angle, or a function giving one (it may read
    trackers). glass={mob: index}, mirrors=[..], walls=[..]: any mobs, moving ones too. t: how far light has traveled (it is
    slower in glass); None shows whole rays. fronts=.4 draws wavefronts that far apart. spread=.03 splits each ray into colors.
    inside=1 reflects once inside the glass before leaving (a raindrop). .paths() are the corner points, .end(k) where ray k is."""
    effect = None

    def __init__(self, source, glass=None, mirrors=(), walls=(), t=None, color=YELLOW, width=2.5, reach=30.0, fronts=None, spread=0.0,
                 inside=0, opacity=0.85):
        super().__init__()
        self.source, self.glass, self.t = freeze(source) if callable(source) else np.asarray(source, float), glass, t
        if not isinstance(glass, dict):                          # a lens on its own, or a list of pieces
            self.glass = {m: getattr(m, "n", 1.5) for m in _many(glass or [])}
        self.mirrors, self.walls = _many(mirrors), _many(walls)
        self.w, self.reach, self.fronts, self.spread, self.inside = width, reach, fronts, spread, inside
        n = len(self._src())
        self.cols = SPECTRUM if spread else [color] if isinstance(color, str) or np.ndim(color[0]) == 0 and not isinstance(color[0], str) else color_gradient(color, n)
        self.cols = [rgb(c) for c in self.cols]
        self._got = None
        self._shape(Geom.rect(14.2, 8), WHITE, 1.0, 0)
        self.set_opacity(opacity)

    def _src(self): return np.asarray(self.source() if callable(self.source) else self.source, float).reshape(-1, 3)

    def _scene(self):
        things = [(m, 0, k() if callable(k) else k) for m, k in self.glass.items()] + [(m, 1, 1.0) for m in self.mirrors] + [(m, 2, 1.0) for m in self.walls]
        key = (self._src().tobytes(),) + tuple((k, i) + tuple((id(x.get("geom")), x.get("m")) for x in (m.now() if isinstance(m, Live) else m).leaves()) for m, k, i in things)
        return key, things

    def paths(self):
        """[(points, optical lengths)], one per ray (per color when it is split)."""
        key, things = self._scene()
        if self._got is None or self._got[0] != key:
            src = self._src()
            o = [_outline(m) for m, _, _ in things]
            S = np.concatenate([a for a, _ in o]) if o else np.zeros((0, 2, 2))
            N = np.concatenate([b for _, b in o]) if o else np.zeros((0, 2, 2))
            sizes = [len(a) for a, _ in o]
            kind = np.repeat([k for _, k, _ in things], sizes).astype(int)
            idx = np.repeat([float(i) for _, _, i in things], sizes)
            c = len(self.cols) if self.spread else 1
            tilt = np.linspace(-1, 1, c) * self.spread if c > 1 else np.zeros(1)
            index = np.tile(idx[None] + (idx[None] - 1) * tilt[:, None] * 2, (len(src), 1))
            self._got = key, trace(np.repeat(src, c, 0), S, N, kind, index, self.reach, self.inside), None
        return self._got[1]

    def values(self):
        return self._scene()[0], None if self.t is None else float(self.t() if callable(self.t) else self.t)

    def end(self, k=0, t=None):
        """Where ray k has got to (a point on screen)."""
        p, u = self.paths()[k]
        t = self.values()[1] if t is None else t
        t = u[-1] if t is None else t
        return pt((np.interp(t, u, p[:, 0]), np.interp(t, u, p[:, 1])))

    def _bbox1(self):
        P = np.concatenate([p for p, _ in self.paths()])
        W = np.array([7.1, 4.0])
        return (*np.maximum(P.min(0), -W), *np.minimum(P.max(0), W))

    def paint(self, canvas, view):
        import skia
        t, R = self.values()[1], self.paths()
        by = {}
        for i, (p, u) in enumerate(R):
            if t is not None:
                k = int(np.searchsorted(u, t))
                if t <= 0:
                    continue
                if k < len(u):
                    p = np.concatenate([p[:k], [[np.interp(t, u, p[:, 0]), np.interp(t, u, p[:, 1])]]])
            by.setdefault(i % len(self.cols), []).append(p)
        for c, ps in by.items():
            g = Geom.multiline(ps)
            path = skpath(g.pts, g.verbs)
            for w, a in ((3.2, 0.10), (1.0, 1.0)):               # a faint halo, then the ray; light adds up
                canvas.drawPath(path, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=view.stroke(self.w * w), StrokeJoin=skia.Paint.kRound_Join,
                                                 StrokeCap=skia.Paint.kRound_Cap, Color4f=skia.Color4f(*self.cols[c], a if len(ps) < 40 or self.spread else a * 0.7),
                                                 BlendMode=skia.BlendMode.kPlus if self.spread else skia.BlendMode.kSrcOver))
        if self.fronts and not self.spread:
            segs, top = [], max(u[-1] for _, u in R)
            src = self._src()                                    # neighbors join unless something came between them
            gap, turn = np.hypot(*np.diff(src[:, :2], axis=0).T), abs(np.diff(src[:, 2]))
            t = top if t is None else min(t, top)
            for tau in np.arange(t, 0, -self.fronts):
                q = np.array([[np.interp(tau, u, p[:, 0]), np.interp(tau, u, p[:, 1])] if tau <= u[-1] + 1e-9 else [np.nan] * 2 for p, u in R])
                ok = np.hypot(*np.diff(q, axis=0).T) < np.maximum(4 * gap, 0.7) + 1.5 * turn * tau
                segs += [[q[i], q[i + 1]] for i in np.flatnonzero(ok)]
            if segs:
                g = Geom.multiline(segs)
                canvas.drawPath(skpath(g.pts, g.verbs), skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=view.stroke(2.0),
                                                                   StrokeCap=skia.Paint.kRound_Cap, Color4f=skia.Color4f(1, 1, 1, 0.75)))


def _many(x): return [x] if isinstance(x, Mob) else list(x)


def Shadow(source, *mobs, reach=30.0, color=BLACK, opacity=1.0):
    """The region a point light at source cannot reach behind these mobs (closed shapes or lines), following all of them."""
    def build():
        p, parts = pt(source() if callable(source) and not isinstance(source, Mob) else source)[:2], []
        for m in mobs:
            for a, b in _outline(m)[0]:
                far = [q + (q - p) * reach / max(np.hypot(*(q - p)), 1e-9) for q in (b, a)]
                quad = np.array([a, b, *far])
                x, y = quad.T
                parts.append(quad if (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() > 0 else quad[::-1])
        g = Geom(np.concatenate(parts), bytes([M, L, L, L, 5]) * len(parts))
        return Shape(g, color=color, stroke_width=0, fill_opacity=opacity)
    return live(build)


# ================================================================ self-check: python -m ltk.physics
def _check():
    import time
    t0 = time.time()
    # one pendulum: the exact period is 4 K(sin(a/2)) sqrt(l/g), and energy stays
    from scipy.special import ellipk
    a = 2.0
    p = pendulum(a, 1.3, T=12)
    ts = np.linspace(0, 12, 20001)
    x = p(ts)[:, 0, 0]
    up = ts[1:][(x[1:] < 0) & (x[:-1] >= 0)]
    want = 4 * ellipk(math.sin(a / 2) ** 2) * math.sqrt(1.3 / 9.8)
    assert abs(np.diff(up).mean() / want - 1) < 1e-4, (np.diff(up), want)
    d = pendulum([2.0, 2.6], [1, .8], [1, 2], T=12)
    E = d.energy(ts)
    assert np.ptp(E) < 1e-4 * abs(E).max(), np.ptp(E)
    many = pendulum(np.array([[2.0, 2.6], [2.0, 2.6 + 1e-6]]), [1, .8], [1, 2], T=12)
    assert np.abs(many.joints(3.0)[0] - d.joints(3.0)).max() < 1e-4
    rope = pendulum(np.full(16, 1.0), 0.15, T=4, damping=2e-3)
    assert abs(np.hypot(*np.diff(rope.joints(2.2), axis=0).T) - 0.15).max() < 1e-9 and np.all(np.diff(rope.energy(np.linspace(0, 4, 50))) < 1e-3)
    # Lotka-Volterra keeps x - ln x + y - ln y; many starts at once agree with one
    lv = ode(lambda y: np.stack([y[..., 0] * (1 - y[..., 1]), y[..., 1] * (y[..., 0] - 1)], -1), [[2, 1], [.5, .5]], 20)
    q = lv(ts)
    H = (q - np.log(q)).sum(-1)
    assert np.ptp(H, axis=0).max() < 1e-6
    assert abs(ode(lambda y, t: [math.cos(t)], [0.0], 5)(4.0)[0] - math.sin(4)) < 1e-7
    # gravity: Kepler's third law and the areas
    g = gravity([1, 1e-9], [[0, 0], [1, 0]], [[0, 0], [0, 1.2]], T=2 * math.pi / (2 - 1.44) ** 1.5)
    assert np.abs(g(g.T)[1] - [1, 0]).max() < 1e-5
    r, v = g(ts[:9000] * .5)[:, 1], g.rate(ts[:9000] * .5)[:, 1]
    assert np.ptp(r[:, 0] * v[:, 1] - r[:, 1] * v[:, 0]) < 1e-6
    # a bead: the cycloid is fastest, and takes the same time from anywhere
    cyc = lambda u: (u * math.pi - math.sin(u * math.pi), -1 + math.cos(u * math.pi))
    T0 = math.pi / math.sqrt(9.8)
    got = [slide(cyc, 2, start=x).arrival for x in (0.0, 0.4, 0.8)]
    assert max(abs(x / T0 - 1) for x in got) < 4e-3, (got, T0)
    line = slide(np.array([[0, 0], [math.pi, -2]]), 3).arrival
    assert abs(line - math.sqrt(2 * (math.pi ** 2 + 4) / (2 * 9.8))) < 2e-3 and line > T0
    # collisions: the digits of pi, momentum and energy
    for k, n in enumerate((3, 31, 314, 3141, 31415)):
        c = collide([1, 100 ** k], [0, -1])
        assert len(c.hits) == n, (k, len(c.hits))
    c = collide([1, 3, 2, 5], [1, -2, 0, -1], wall=None)
    assert np.abs(c.v @ c.masses - c.v[0] @ c.masses).max() < 1e-12 and np.ptp(c.v ** 2 @ c.masses) < 1e-12
    c = collide([1, 100], [0, -1])
    assert np.diff(c(np.linspace(0, 30, 5000)), axis=1).min() > c.widths.mean() - 1e-9 and c.count(c.hits[4]) == 5
    # light: Snell, the lens formula, a parabola's focus, the raindrop's 42 degrees, equal optical paths
    glass = Rectangle(20, 4).move_to((0, -2, 0))
    q, u = Rays(np.array([[-1, 1, -math.pi / 4]]), {glass: 1.5}).paths()[0]
    s = (q[2] - q[1]) / np.hypot(*(q[2] - q[1]))
    assert abs(math.sin(math.pi / 4) - 1.5 * s[0]) < 1e-9 and abs(u[2] - u[1] - 1.5 * np.hypot(*(q[2] - q[1]))) < 1e-9
    lens = Lens(4, 2)
    for y in (0.05, 0.2):
        q, _ = Rays(np.array([[-5, y, 0]]), {lens: 1.5}).paths()[0]
        f = q[2, 0] - q[2, 1] * (q[3] - q[2])[0] / (q[3] - q[2])[1]
        assert abs(f / 4 - 1) < 0.03, f
    y = np.linspace(-2, 2, 400)
    para = Polyline(np.stack([y ** 2 / 4 - 3, y], 1))
    R = Rays(beam((3, 1.8), (3, -1.8), 8), mirrors=[para]).paths()
    miss = [abs((q[2] - q[1])[0] * (0 - q[1, 1]) - (q[2] - q[1])[1] * (-2 - q[1, 0])) / np.hypot(*(q[2] - q[1])) for q, _ in R]
    assert max(miss) < 2e-3, miss
    drop = Circle(1.0)
    b = np.linspace(.6, .95, 400)
    R = Rays(np.column_stack([np.full(400, -3), b, np.zeros(400)]), {drop: 1.333}, inside=1).paths()
    out = [math.degrees(math.atan2(*(-(q[4] - q[3]))[::-1])) for q, _ in R]
    assert abs(max(abs(x) for x in out) - 42.1) < 0.4, max(abs(x) for x in out)
    # statics
    ch = Rope((-2, 1), (3, 0), 7)
    assert abs(ch.get("geom").length - 7) < 5e-3
    print(f"physics ok ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    _check()
