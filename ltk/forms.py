"""Shapes made from other shapes (Union, Intersection, Difference), lines and crowds that follow a flow, speech bubbles, and the small
helpers ManimGL scripts lean on."""
import itertools
import math
import random

import numpy as np

from .anim import AnimationGroup, FadeIn, FadeOut, ShowCreation, Write
from .geom import C, Geom, L, M, Q, Z, apply, inv, mul
from .geom import ID
from .mob import (BLACK, BLUE, CLOCK, DL, FRAME_HEIGHT, FRAME_WIDTH, GREY_E, LEFT, ORIGIN, PI, RIGHT, TAU, UP, WHITE, YELLOW, GREY_B, RED, Group, Live, Mob, ValueTracker, color_gradient, interpolate_color,
                  lerp, linear, pt, rgb)
from .shapes import Arrow, DecimalNumber, Dot, Matrix, Polyline, Shape, Tex, Text, _arc_pts

__all__ = ["Union", "Intersection", "Difference", "Exclusion", "get_area", "StreamLines", "drift", "Wire", "Magnifier", "Numbers", "SpeechBubble", "Elbow", "ArcBetweenPoints", "CurvedDoubleArrow",
           "CubicBezier", "Segments", "LabeledDot", "DrawBorderThenFill", "IntegerMatrix", "ComplexValueTracker", "interpolate", "inverse_interpolate", "clip", "get_norm", "normalize",
           "midpoint", "rotate_vector", "angle_of_vector", "angle_between_vectors", "average_color", "compass_directions", "choose", "random", "it", "VFadeIn", "VFadeOut"]
it = itertools
DrawBorderThenFill, IntegerMatrix, ComplexValueTracker, interpolate, VFadeIn, VFadeOut = Write, Matrix, ValueTracker, lerp, FadeIn, FadeOut


# ---------- shapes from shapes
UNIT = 256.0      # skia's path arithmetic is made for pixels


def _world(mob, a=ID):
    """The outlines of everything in a mob, where they are now, as one skia path."""
    pts, verbs = [], []
    for m in mob.leaves():
        if isinstance(m, Live):
            p, v = _world(m.now(), mul(a, m.get("m")))
            pts.append(p)
            verbs.append(v)
        elif m.get("geom") is not None:
            g = m.get("geom")
            pts.append(apply(mul(a, m.get("m")), g.pts))
            verbs.append(g.verbs)
    return (np.concatenate(pts) if pts else np.zeros((0, 2))), b"".join(verbs)


def _combine(op, mobs, kw):
    import skia
    from .geom import skpath
    if len(mobs) < 2:
        raise ValueError(f"{op} needs two or more shapes")
    ps = [skpath(p * UNIT, v) for p, v in map(_world, mobs)]
    path = ps[0]
    for p in ps[1:]:
        path = skia.Op(path, p, getattr(skia.PathOp, f"k{op}_PathOp"))
    pts, verbs = [], []
    V = skia.Path.Verb
    for v, p in path or ():
        i, j, k = {V.kMove_Verb: (0, 1, M), V.kLine_Verb: (1, 2, L), V.kQuad_Verb: (1, 3, Q), V.kCubic_Verb: (1, 4, C), V.kClose_Verb: (0, 0, Z)}.get(v, (0, 0, None))
        if k is not None:
            pts += [(q.x() / UNIT, q.y() / UNIT) for q in p[i:j]]
            verbs.append(k)
    color = next((c[:3] for m in mobs[0].leaves() for c in [m.now().get_color() if isinstance(m, Live) else m.get("stroke") or m.get("fill")] if c), WHITE)
    kw = {"color": color, "fill_opacity": 0.5, "stroke_width": 4.0, **kw}
    if not pts:      # nothing in common: an outline too small to see, so whatever follows it still works
        c = mobs[0].get_center()[:2]
        return Shape(Geom(np.array([c, c + 1e-6]), bytes([M, L])), **{**kw, "fill_opacity": 0, "stroke_width": 0})
    return Shape(Geom(np.array(pts), bytes(verbs)), **kw)


def Union(*mobs, **kw):
    """Everything covered by any of the shapes, as one shape: Union(a, b, color=BLUE, fill_opacity=.5)."""
    return _combine("Union", mobs, kw)


def Intersection(*mobs, **kw):
    """What all the shapes share. live(lambda: Intersection(a, b)) follows them as they move; get_area(it) is its true area."""
    return _combine("Intersect", mobs, kw)


def Difference(a, *rest, **kw):
    """The first shape without the others."""
    return _combine("Difference", (a, *rest), kw)


def Exclusion(*mobs, **kw):
    """What an odd number of the shapes covers: for two, one or the other but not both."""
    return _combine("XOR", mobs, kw)


def _signed_area(g):
    """The area inside an outline of lines and Bezier curves, by Green's theorem: three-point Gauss is exact for cubics."""
    seg, k, start, at = [], 0, None, None
    for v in g.verbs:
        if v == M:
            if start is not None:
                seg.append((at, at, start, start))
            start = at = g.pts[k]
            k += 1
        elif v == L:
            seg.append((at, at, g.pts[k], g.pts[k]))
            at, k = g.pts[k], k + 1
        elif v == C:
            seg.append((at, *g.pts[k:k + 3]))
            at, k = g.pts[k + 2], k + 3
        elif v == Z:
            seg.append((at, at, start, start))
            at = start
        else:           # a quadratic
            q, b = g.pts[k], g.pts[k + 1]
            seg.append((at, at + 2 / 3 * (q - at), b + 2 / 3 * (q - b), b))
            at, k = b, k + 2
    if at is not None:
        seg.append((at, at, start, start))
    a, b, c, d = np.array(seg, float).transpose(1, 0, 2)
    total = 0.0
    for t, w in ((0.5 - math.sqrt(0.15), 5 / 18), (0.5, 8 / 18), (0.5 + math.sqrt(0.15), 5 / 18)):
        u = 1 - t
        x = u ** 3 * a[:, 0] + 3 * u * u * t * b[:, 0] + 3 * u * t * t * c[:, 0] + t ** 3 * d[:, 0]
        total += w * float(np.sum(x * 3 * (u * u * (b - a) + 2 * u * t * (c - b) + t * t * (d - c))[:, 1]))
    return total


def get_area(mob):
    """The exact area a closed shape covers, in square units; holes don't count."""
    if isinstance(mob, Live):
        mob = mob.now()
    total = 0.0
    for m in mob.leaves():
        g, a = m.get("geom"), m.get("m")
        if g is not None:
            total += abs(_signed_area(g) * (a[0] * a[3] - a[1] * a[2]))
    return total


# ---------- flows
def _field(f):
    """f(x, y) -> (u, v) on arrays of points, whether or not it was written for them."""
    def g(p, *t):
        with np.errstate(all="ignore"):
            try:
                u, v = f(p[:, 0], p[:, 1], *t)[:2]
                w = np.stack([np.broadcast_to(np.asarray(c, float), len(p)) for c in (u, v)], 1)
            except (TypeError, ValueError):
                w = np.array([np.asarray(f(x, y, *t), float)[:2] for x, y in p])
        return np.nan_to_num(w, posinf=0, neginf=0)
    return g


def StreamLines(f, axes=None, x_range=None, y_range=None, gap=0.35, length=8.0, colors=("#1C758A", "#58C4DD", "#FFFF00", "#FC6255"), max_norm=None,
                stroke_width=2.0, opacity=0.9, arrows=True, seed=0):
    """Evenly spaced lines along f(x, y) -> (u, v), colored by speed, each with a small arrowhead. gap is the distance between lines and
    length the longest one, in screen units. s.play(lines.draw()) draws them along the flow. For moving ones use Particles(drift(f), tail=.4)."""
    xr = tuple((x_range or (axes.x_range if axes is not None else (-FRAME_WIDTH / 2, FRAME_WIDTH / 2)))[:2])
    yr = tuple((y_range or (axes.y_range if axes is not None else (-FRAME_HEIGHT / 2, FRAME_HEIGHT / 2)))[:2])
    o = axes.c2p(0, 0) if axes is not None else ORIGIN
    k = np.array([axes.c2p(1, 0)[0] - o[0], axes.c2p(0, 1)[1] - o[1]]) if axes is not None else np.ones(2)
    lo, hi, F = np.array([xr[0], yr[0]]), np.array([xr[1], yr[1]]), _field(f)
    # everything below happens on a fine screen grid of the field, so f is called once
    size = (hi - lo) * k
    n = np.maximum(np.ceil(size / 0.05).astype(int), 2)
    X, Y = np.meshgrid(np.linspace(lo[0], hi[0], n[0] + 1), np.linspace(lo[1], hi[1], n[1] + 1), indexing="ij")
    V = (F(np.stack([X.ravel(), Y.ravel()], 1)) * k).reshape(n[0] + 1, n[1] + 1, 2)
    S = np.hypot(V[..., 0], V[..., 1])
    top = max_norm or float(np.percentile(S, 95)) or 1.0
    cell, step = size / n, 0.05
    U, u_, S_ = (V / np.maximum(S, 1e-12)[..., None]).tolist(), None, S.tolist()

    def at(x, y):
        i, j = min(int(x / cell[0]), n[0] - 1), min(int(y / cell[1]), n[1] - 1)
        a, b = x / cell[0] - i, y / cell[1] - j
        p, q, r, s = U[i][j], U[i + 1][j], U[i][j + 1], U[i + 1][j + 1]
        w = (1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b
        vx, vy = sum(w[c] * m[0] for c, m in enumerate((p, q, r, s))), sum(w[c] * m[1] for c, m in enumerate((p, q, r, s)))
        h = math.hypot(vx, vy)
        return (vx / h, vy / h) if h > 0.3 and S_[i][j] > 1e-3 * top else None
    taken = {}      # points of finished lines, by cells of one gap

    def near(x, y, d):
        i, j = int(x // gap), int(y // gap)
        return any((x - a) ** 2 + (y - b) ** 2 < d * d for p in (-1, 0, 1) for q in (-1, 0, 1) for a, b in taken.get((i + p, j + q), ()))

    def walk(x, y, sign):
        out, own = [], {}
        while len(out) * step < length / 2:
            v = at(x, y)
            if v is None:
                break
            w = at(min(max(x + sign * step / 2 * v[0], 0), size[0]), min(max(y + sign * step / 2 * v[1], 0), size[1])) or v
            x, y = x + sign * step * w[0], y + sign * step * w[1]
            if not (0 <= x <= size[0] and 0 <= y <= size[1]) or near(x, y, 0.5 * gap):
                break
            key = int(x / 0.12), int(y / 0.12)      # came back to where it started: a closed loop is one turn long
            if len(out) - own.setdefault(key, len(out)) > 12:
                break
            out.append((x, y))
        return out
    m = (size / (gap * 0.8)).astype(int) + 1
    seeds = np.stack(np.meshgrid((np.arange(m[0]) + 0.5) / m[0] * size[0], (np.arange(m[1]) + 0.5) / m[1] * size[1], indexing="ij"), -1).reshape(-1, 2)
    ramp, lines = color_gradient(colors, 12), Group()
    for x, y in np.random.default_rng(seed).permutation(seeds):
        if near(x, y, gap) or at(x, y) is None:
            continue
        p = np.array(walk(x, y, -1)[::-1] + [(x, y)] + walk(x, y, 1))
        if len(p) * step < 1.5 * gap:
            continue
        for a, b in p[::3]:
            taken.setdefault((int(a // gap), int(b // gap)), []).append((a, b))
        ij = np.minimum((p / cell).astype(int), n)
        bins = np.minimum((S[ij[:, 0], ij[:, 1]] / top * 11.99).astype(int), 11)
        q = p + lo * k + o[:2]
        cuts = [0, *(np.nonzero(np.diff(bins))[0] + 1), len(p)]
        line = Group(*[Polyline(np.c_[q[a:b + 1], np.zeros(len(q[a:b + 1]))], color=ramp[bins[a]], stroke_width=stroke_width, opacity=opacity) for a, b in zip(cuts, cuts[1:]) if b > a and len(q[a:b + 1]) > 1])
        if arrows and len(p) > 12:
            h = len(p) // 2
            d = q[min(h + 2, len(q) - 1)] - q[h - 2]
            d = d / (np.hypot(*d) or 1) * (0.05 + 0.022 * stroke_width)
            e = np.array([-d[1], d[0]]) * 0.62
            line.add(Shape(Geom.line([q[h] + d, q[h] - d * 0.6 + e, q[h] - d * 0.6 - e], True), color=ramp[bins[h]], fill_opacity=opacity, stroke_width=0))
        lines.add(line)
    lines.draw = lambda run_time=2.0, lag_ratio=None: AnimationGroup(*[ShowCreation(m, lag_ratio=1, rate_func=linear) for m in lines],
                                                                     lag_ratio=2 / (len(lines) + 1) if lag_ratio is None else lag_ratio, run_time=run_time)
    return lines


def drift(f, n=800, T=10.0, box=None, life=3.0, start=None, seed=0, frames=None):
    """Particles carried by a velocity f(x, y) or f(x, y, t) -> (u, v), for Particles(drift(f), t, tail=.4, color="speed").
    Each lives about `life`, then starts again somewhere in the box, so the crowd stays even; start=(n, 2) points and life=None follows those instead."""
    from .sim import Traj
    x0, x1, y0, y1 = box or (-FRAME_WIDTH / 2, FRAME_WIDTH / 2, -FRAME_HEIGHT / 2, FRAME_HEIGHT / 2)
    F, r, timed = _field(f), np.random.default_rng(seed), f.__code__.co_argcount - len(f.__defaults__ or ()) > 2 if hasattr(f, "__code__") else False
    frames = frames or int(min(1500, max(200, 60 * T)))
    ts = np.linspace(0, T, frames)
    dt, fresh = ts[1], lambda m: np.column_stack([r.uniform(x0, x1, m), r.uniform(y0, y1, m)])
    p = fresh(n) if start is None else np.asarray(start, float)[:, :2].copy()
    n, age, P, sp = len(p), r.uniform(0, life or 1, len(p)), np.empty((frames, len(p), 2), np.float32), np.empty((frames, len(p)), np.float32)
    v = lambda q, t: F(q, t) if timed else F(q)
    for i, t in enumerate(ts):
        a = v(p, t)
        P[i], sp[i] = p, np.hypot(*a.T)
        b = v(p + dt / 2 * a, t + dt / 2)
        c = v(p + dt / 2 * b, t + dt / 2)
        p = p + dt / 6 * (a + 2 * b + 2 * c + v(p + dt * c, t + dt))
        if life:
            age += dt
            old = (age > life) | (p[:, 0] < x0) | (p[:, 0] > x1) | (p[:, 1] < y0) | (p[:, 1] > y1)
            p[old], age[old] = fresh(old.sum()), r.uniform(0, 0.3 * life, old.sum())
    jump = None if not life else max(2.5 * dt * float(np.percentile(sp, 99.9)), 0.05)
    return Traj(ts, P, jump=jump, speed=sp, xr=(x0, x1), yr=(y0, y1))


def _run_of(curve):
    """A curve's points from start to end, wherever it is now."""
    p, v = _world(curve)
    if set(v) - {M, L}:
        m = next(x for x in curve.leaves())
        p = np.concatenate([apply(m.get("m"), c) for c, _ in m.get("geom").contours()]) if not isinstance(m, Live) else m.now().leaves()[0]
        if isinstance(p, Mob):
            return _run_of(p)
    return p


def Wire(curve, f, t=None, x_range=None, thickness=0.25, cmap="heat", vmin=None, vmax=None, rim=GREY_B, n=240):
    """A thing drawn as itself, colored by a value along it: a rod by its heat, a nerve by its voltage, a road by its traffic.
    curve: any line or curve, or [(trunk, (0, 4)), (branch, (4, 7)), ..] with the stretch of x that each one covers. f(x, t) on an array of x, or a 1D
    simulation (heat, wave or react with y_range=None). t: a tracker, a function, or nothing for scene time. It follows the curves if they move."""
    from .mob import live, now
    from .shapes import ramp
    from .sim import Sim
    clock = t if callable(t) else now if t is None else (lambda: t)
    if isinstance(f, Sim):
        x_range = x_range or f.xr
        lo, hi = np.percentile(f.u[:: max(1, len(f.u) // 40)], [0.3, 99.7])
        vmin, vmax = (-max(-lo, hi) if lo < -0.05 * hi else min(lo, 0.0)) if vmin is None else vmin, max(-lo, hi) if vmax is None else vmax
    runs = curve if isinstance(curve, (list, tuple)) else [(curve, x_range or (0.0, 1.0))]
    lo, hi = 0.0 if vmin is None else float(vmin), 1.0 if vmax is None else float(vmax)
    colors = [tuple(c / 255) for c in ramp(cmap, np.linspace(0, 1, 128))]

    def draw():
        time, parts, back = clock(), [[] for _ in colors], []
        for c, (a, b) in runs:
            p = _run_of(c)
            d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
            m = max(8, int(n * min(1.0, d[-1] / 6)))
            u = np.linspace(0, d[-1], m + 1)
            q = np.stack([np.interp(u, d, p[:, 0]), np.interp(u, d, p[:, 1])], 1)
            v = np.broadcast_to(np.nan_to_num(np.asarray(f(a + (b - a) * (np.arange(m) + 0.5) / m, time), float)), m)
            k = (np.clip((v - lo) / ((hi - lo) or 1), 0, 1) * (len(colors) - 1) + 0.5).astype(int)
            cuts = [0, *(np.nonzero(np.diff(k))[0] + 1), m]
            for i, j in zip(cuts, cuts[1:]):
                parts[k[i]].append(q[i:min(j + 2, m + 1)])       # a little over the next piece, so no seam shows
            if np.hypot(*(q[0] - q[-1])) < 1e-6:
                parts[k[-1]][-1] = np.concatenate([parts[k[-1]][-1], q[1:2]])
                q = np.concatenate([q, q[1:2]])
            back.append(q)
        w = 100 * thickness
        under = [Shape(Geom.multiline(back), color=rim, stroke_width=w + 6)] if rim else []
        return Group(*under, *[Shape(Geom.multiline(x), color=c, stroke_width=w) for x, c in zip(parts, colors) if x])
    return live(draw)


class _Glass(Mob):
    """A disc that shows everything drawn before it, enlarged around a point."""
    effect = None      # ask for a new frame each time: anything under it may have moved

    def __init__(self, at, radius, power):
        super().__init__()
        self.at, self.radius, self.power = at, radius, power
        self._shape(Geom.arc(0, TAU, radius, close=True), WHITE, 1.0, 0)

    def values(self): return CLOCK.t, self.power(), tuple(self.at())

    def paint(self, canvas, view):
        import skia
        painter, k, p = view.painter, self.power(), self.at()
        canvas.save()
        canvas.clipPath(self.s["geom"].path, True)
        canvas.drawColor(0xFF000000)
        canvas.scale(k, k)
        canvas.translate(-float(p[0]), -float(p[1]))
        inner = type(view)(mul(view.mat, mul(self.get("m"), (k, 0.0, 0.0, k, -k * float(p[0]), -k * float(p[1])))), view.px * k, view.zoom / k, painter)
        for m in painter.active:
            if m is self:
                break
            if not m.fixed and not isinstance(m, _Glass):
                painter.leaf(canvas, m, inner)
        canvas.restore()


def Magnifier(at, to, power=5.0, radius=1.6, color=YELLOW, stroke_width=3.0):
    """A round window at `to` that shows the neighborhood of `at` enlarged `power` times, live: g = Magnifier(dot, to=(4, 2, 0), power=10).
    Lines keep their width, so detail shows that was too small to see. at: a point, a mob or a function; power: a number or a tracker.
    It shows what was put on screen before it, so add a marker dot after it if the dot shouldn't be enlarged. FadeIn(g) brings it on; .glass .ring .source .rays are its parts."""
    from .mob import freeze, live
    where = (lambda f=freeze(at): pt(f())) if callable(at) and not isinstance(at, Mob) else (lambda: at.get_center()) if isinstance(at, Mob) else (lambda q=pt(at): q)
    k = power if callable(power) else (lambda: power)
    glass = _Glass(where, radius, k).move_to(pt(to))
    ring = Shape(Geom.arc(0, TAU, radius, close=True), color=color, stroke_width=stroke_width).move_to(pt(to))
    parts = {}

    def stay(name, p):      # moving the window moves these too, but they belong to the point: take that back
        m = parts[name].get("m") if name in parts else ID
        return np.append(apply(inv(m), np.array(p, float)[None, :2])[0], 0.0) if m != ID else p
    source = live(lambda: Shape(Geom.arc(0, TAU, max(ring.get_width() / 2 / k(), 0.02), close=True), color=color, stroke_width=stroke_width * 0.7).move_to(stay("source", where())))

    def rays():
        a, b, r = where(), ring.get_center(), ring.get_width() / 2
        d = b - a
        n = float(np.hypot(*d[:2]))
        if n < r * (1 + 1 / k()):
            return Group()
        s = (r - r / k()) / n       # the two outer tangents of the circles
        c, base = math.sqrt(max(0.0, 1 - s * s)), math.atan2(d[1], d[0])
        return Group(*[Polyline([stay("rays", a + r / k() * u), stay("rays", b + r * u)], color=color, stroke_width=stroke_width * 0.4, opacity=0.6)
                       for e in (1, -1) for u in [np.array([math.cos(base + e * math.acos(-s)), math.sin(base + e * math.acos(-s)), 0.0])]])
    g = Group(live(rays), source, glass, ring)
    g.rays, g.source, g.glass, g.ring = g.subs
    parts.update(rays=g.rays, source=source)
    return g


# ---------- small shapes
def SpeechBubble(content, direction=DL, buff=0.35, color=WHITE, fill_color="#1c1c1c", fill_opacity=1.0, stroke_width=3.0, tail=0.7, font_size=40):
    """Words (or any mob) in a bubble whose tail points toward `direction`: .content, .body, .tip (where it points)."""
    from .shapes import RoundedRectangle, Polygon
    m = Text(content, font_size=font_size) if isinstance(content, str) else content
    d = np.sign(pt(direction))
    d = d if d.any() else DL
    w, h = m.get_width() + 2 * buff + 0.1, m.get_height() + 2 * buff
    c, r = m.get_center(), min(0.35, h / 2)
    foot = c + np.array([d[0] * (w / 2 - r - 0.25), d[1] * (h / 2 - 0.1), 0]) if d[1] else c + np.array([d[0] * (w / 2 - 0.1), 0, 0])
    side = np.array([0.18, 0, 0]) if d[1] else np.array([0, 0.18, 0])
    tip = foot + tail * d * (np.array([0.55, 1, 0]) if d[1] else 1)
    body = Union(RoundedRectangle(w, h, corner_radius=r).move_to(c), Polygon(foot - side, foot + side, tip), color=color, stroke_width=stroke_width).set_fill(fill_color, fill_opacity)
    g = Group(body, m)
    g.body, g.content, g.tip = body, m, tip
    return g


def Elbow(width=0.2, angle=0.0, **kw):
    """A small corner, for marking a right angle by hand. RightAngle(A, vertex, C) places itself."""
    return Polyline([(0, width, 0), (width, width, 0), (width, 0, 0)], **kw).rotate(angle, about_point=ORIGIN)


def ArcBetweenPoints(start, end, angle=TAU / 4, **kw):
    p, q = pt(start), pt(end)
    return Shape(Geom.smooth(_arc_pts(p, q, angle)) if angle else Geom.line([p, q]), **kw)


def CurvedDoubleArrow(start, end, path_arc=PI / 2, **kw):
    p, q = pt(start), pt(end)
    m = np.append(_arc_pts(p, q, path_arc, 41)[20], 0.0)
    return Group(Arrow(m, p, buff=0, path_arc=-path_arc / 2, **kw), Arrow(m, q, buff=0, path_arc=path_arc / 2, **kw))


def CubicBezier(a, h1, h2, b, **kw):
    return Shape(Geom(np.array([pt(x)[:2] for x in (a, h1, h2, b)]), bytes([M, C])), **kw)


def Segments(starts, ends, **kw):
    """Hundreds of straight lines as one object: two (n, 2) or (n, 3) arrays of points."""
    if not len(starts):
        return Group()
    a, b = np.asarray(starts, float)[:, :2], np.asarray(ends, float)[:, :2]
    return Shape(Geom(np.stack([a, b], 1).reshape(-1, 2), bytes([M, L]) * len(a)), **kw)


def LabeledDot(label, radius=None, color=BLUE, text_color=WHITE, font_size=36, **kw):
    """A filled dot with a symbol in it: .dot, .label."""
    t = label if isinstance(label, Mob) else Tex(str(label), font_size=font_size, color=text_color)
    g = Group(Dot(t.get_center(), radius or max(t.get_width(), t.get_height()) / 2 + 0.14, color=color, **kw), t)
    g.dot, g.label = g[0], t
    return g


class Numbers(Matrix):
    """An array of decimals in brackets, colored by value (red below zero, blue above): Numbers(W, rows=6, cols=7) shows that many
    and puts dots where it skips. Rebuild it in live() to watch the numbers change. .entry(i, j) .rows .cols .brackets"""

    def __init__(self, values, rows=8, cols=8, places=1, font_size=34, colors=(RED, GREY_B, BLUE), top=None, h_buff=0.22, v_buff=0.14, **kw):
        a = np.atleast_2d(np.asarray(values, float))
        a = a.T if np.ndim(values) == 1 else a
        top = top or max(float(np.abs(a).max()), 1e-9)
        pick = lambda n, k: list(range(n)) if n <= k else [*range(k - 2), None, n - 1]
        self.at_i, self.at_j = pick(a.shape[0], rows), pick(a.shape[1], cols)

        def cell(i, j):
            if i is None or j is None:
                return Tex(R"\ddots" if i is j else R"\vdots" if i is None else R"\cdots", font_size=font_size, color=GREY_B)
            v = a[i, j]
            c = interpolate_color(colors[1], colors[2] if v > 0 else colors[0], min(1.0, abs(v) / top) ** 0.6)
            return DecimalNumber(v, places, font_size, c, include_sign=bool((a < 0).any()))
        super().__init__([[cell(i, j) for j in self.at_j] for i in self.at_i], h_buff=h_buff, v_buff=v_buff, **kw)

    def entry(self, i, j=0):
        """The number in row i, column j of the array, or None if it is one of those skipped."""
        n = lambda k, shown, size: k if k >= 0 else k + shown[-1] + 1
        i, j = n(i, self.at_i, 0), n(j, self.at_j, 0)
        return self.rows[self.at_i.index(i)][self.at_j.index(j)] if i in self.at_i and j in self.at_j else None


# ---------- numbers and vectors
def inverse_interpolate(a, b, x): return (np.asarray(x) - a) / (b - a) if np.ndim(x) else (x - a) / (b - a)
def clip(x, lo, hi): return np.clip(x, lo, hi) if np.ndim(x) else min(max(x, lo), hi)
def get_norm(v): return float(np.linalg.norm(v))
def midpoint(a, b): return (pt(a) + pt(b)) / 2
def angle_of_vector(v): return math.atan2(v[1], v[0])
def choose(n, k): return math.comb(n, k)
def compass_directions(n=4, start=RIGHT): return np.array([rotate_vector(start, k * TAU / n) for k in range(n)])


def normalize(v, fall_back=None):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.zeros_like(v) if fall_back is None else np.asarray(fall_back, float)


def rotate_vector(v, angle):
    """A 2D or 3D vector turned about the z axis."""
    v, c, s = np.array(v, float), math.cos(angle), math.sin(angle)
    v[0], v[1] = c * v[0] - s * v[1], s * v[0] + c * v[1]
    return v


def angle_between_vectors(a, b):
    a, b = normalize(a), normalize(b)
    return math.acos(min(1.0, max(-1.0, float(np.dot(a, b)))))


def average_color(*colors):
    """Averaged as light, so blue and yellow give a light grey, not mud."""
    return tuple(np.sqrt(np.mean([np.square(rgb(c)) for c in colors], 0)))
