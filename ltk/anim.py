"""Animations: each one writes segments onto property tracks. Nothing runs per frame."""
import difflib
import functools
import inspect
import math
from collections import Counter

import numpy as np

from .geom import ID, apply, inv, mul, scale_of
from .mob import (CLOCK, DOWN, INF, ORIGIN, TAU, UP, YELLOW, Group, Live, Mob, Timed, ValueTracker, _flat, lerp, linear, pt,
                  rgb, smooth, there_and_back)


def windows(n, t0, T, lag):
    """Staggered [start, end] for n items sharing T seconds: item i+1 starts when item i is `lag` done."""
    d = T / (1 + lag * max(0, n - 1))
    return [(t0 + i * lag * d, t0 + i * lag * d + d) for i in range(n)]


def own_time(f):
    """For a method that makes an animation with a run_time of its own: unless the caller gave one, play(run_time=) may change it."""
    sig = inspect.signature(f)

    @functools.wraps(f)
    def g(*a, **k):
        x = f(*a, **k)
        if "run_time" not in sig.bind(*a, **k).arguments:
            x.own = None
        return x
    return g


class Anim:
    run_time, rate_func, lag_ratio = 1.0, staticmethod(smooth), 0.0

    def __init__(self, *mobs, run_time=None, rate_func=None, lag_ratio=None, path_arc=0.0, time_span=None, **kw):
        self.mobs = [as_mob(m) for m in mobs]
        self.own = run_time  # an explicit run_time wins over play(run_time=); a pair of cues ("a -> b") wins over both
        self.time_span = time_span
        self.path_arc = path_arc
        if run_time is not None:
            self.run_time = run_time
        if rate_func is not None:
            self.rate_func = rate_func
        if lag_ratio is not None:
            self.lag_ratio = lag_ratio
        self.setup(**kw)

    def setup(self, **kw):
        if kw:
            ok = [p for p in inspect.signature(self.setup).parameters] + ["run_time", "rate_func", "lag_ratio", "path_arc", "time_span"]
            raise TypeError(f"{type(self).__name__} has no option {', '.join(kw)}; it takes {', '.join(p for p in ok if p != 'kw')}")

    def set_anim_args(self, **kw):
        for k, v in kw.items():
            if k not in ("run_time", "rate_func", "lag_ratio", "path_arc", "time_span"):
                raise TypeError(f"animations have no option {k}; they take run_time, rate_func, lag_ratio, path_arc, time_span")
            setattr(self, k, v)
            if k == "run_time":
                self.own = v
        return self

    def go(self, sc, t0, T=None):
        """Write the tracks, starting at t0. Returns the end time."""
        if self.time_span:
            t0, t1 = t0 + self.time_span[0], t0 + self.time_span[1]
        else:
            t1 = t0 + (T if T is not None else self.run_time)
        keep, sc.t = sc.t, t0
        self.run(sc, t0, t1 - t0)
        sc.t = keep
        return t1

    def leaves(self):
        return [l for m in self.mobs for l in m.leaves()]

    def each(self, leaves, t0, T):
        return zip(leaves, windows(len(leaves), t0, T, self.lag_ratio))


def as_mob(m):
    if isinstance(m, (list, tuple)):
        return Group(*m)
    if not isinstance(m, Timed):
        raise TypeError(f"expected a mob to animate, got {type(m).__name__}: {str(m)[:60]}")
    return m


def as_anim(a):
    if isinstance(a, Anim):
        return a
    if isinstance(a, (list, tuple)):
        return AnimationGroup(*a)
    if callable(a) and not isinstance(a, Mob):
        return as_anim(a())
    if isinstance(a, Mob):  # a bare mob: bring it in
        return FadeIn(a)
    raise TypeError(f"not an animation: {a!r}. Use FadeIn(x), x.animate.shift(UP), tracker.to(3), ...")


# ---------- changing what's there
def _zoom_ease(frame, v, t, ease):
    """Camera zooms multiply: 1000x passes 10x a third of the way in, and the point zoomed into stays put."""
    r = scale_of(v) / scale_of(frame.tr["m"].at(t) if frame.tr and "m" in frame.tr else frame.s.get("m", ID))
    return ease if abs(r - 1) < 1e-6 or r <= 0 else lambda e: (r ** ease(e) - 1) / (r - 1)


class Animate(Anim):
    """mob.animate.shift(UP).set_color(RED): every property the calls change, tweened from now to then."""

    def __init__(self, mob):
        super().__init__(mob)
        self.calls = []

    def __call__(self, **kw):
        return self.set_anim_args(**kw)

    def __getattr__(self, name):
        if name.startswith("_") or name in ("mobs", "calls"):
            raise AttributeError(name)
        if not callable(getattr(self.mobs[0], name, None)):
            near = difflib.get_close_matches(name, [n for n in dir(self.mobs[0]) if n[0] != "_"], 3, 0.6)
            why = "for a number that changes: x = ValueTracker(0); DecimalNumber(x); x.to(5)" if name.endswith("_value") else \
                "did you mean " + " / ".join(near) + "?" if near else ""
            raise AttributeError(f"{type(self.mobs[0]).__name__} has no method {name!r} to animate{'; ' if why else ''}{why}")

        def call(*a, **k):
            self.calls.append((name, a, k))
            return self
        return call

    def run(self, sc, t0, T):
        mob = self.mobs[0]
        fam = [mob] if isinstance(mob, ValueTracker) else mob.family()
        before = {m: dict(m.s) for m in fam}
        CLOCK.ops = ops = {}
        try:
            for name, a, k in self.calls:
                getattr(mob, name)(*a, **k)
        finally:
            CLOCK.ops = None
        after = {m: m.s for m in fam}
        for m in fam:
            m.s = before[m]
        changed = [m for m in fam if any(after[m].get(k, m.DEF.get(k)) is not before[m].get(k, m.DEF.get(k)) for k in after[m])]
        if isinstance(mob, Mob):
            sc.stage(mob, t0)
        elif not changed:
            return
        for m, (a, b) in self.each(changed, t0, T):
            for k, v in after[m].items():
                if v is not before[m].get(k, m.DEF.get(k)):
                    m.key(k, a, b, v, _zoom_ease(m, v, a, self.rate_func) if k == "m" and hasattr(m, "is_frame") else self.rate_func,
                          self._path(m, k, v, ops.get(m), a) if k == "m" else None)

    def _path(self, m, k, v, ops, t0):
        start = m.tr[k].at(t0) if m.tr and k in m.tr else m.s.get(k, ID)
        if ops and any(hasattr(o, "turn") for o in ops):
            def fn(e):
                x = start
                for o in ops:
                    x = mul(o(e), x)
                return x
            return fn
        return arc_path(start, v, self.path_arc)


def aim(anims):
    """Things that move together aim at where the others are now, not at where they will end up, so a pair can trade places."""
    acts = [a for a in _acts(anims)]
    for a in acts:
        for i, (name, args, kw) in enumerate(a.calls):
            if not any(isinstance(x, Mob) for x in (*args, *kw.values())):
                continue
            busy = {m for o in acts if o is not a and isinstance(o.mobs[0], Mob) for m in o.mobs[0].family()}
            snap = lambda x: x.copy() if isinstance(x, Mob) and not busy.isdisjoint(x.family()) else x
            a.calls[i] = (name, tuple(map(snap, args)), {k: snap(v) for k, v in kw.items()})


def _acts(anims):
    for a in anims:
        if isinstance(a, Animate):
            yield a
        elif isinstance(a, AnimationGroup) and not isinstance(a, Succession):
            yield from _acts(a.anims)


def enter(sc, mobs, t):
    """Bring mobs on at t. One that is still on its way out turns round: what was left of its exit is dropped."""
    for m in (l for x in mobs for l in x.leaves()):
        if m.ons and m.ons[-1][0] < t < m.ons[-1][1] < INF:
            m.ons[-1][1] = t
            for k, tr in (m.tr or {}).items():
                i = len(tr.t0s)
                while i and tr.t0s[i - 1] > t:
                    i -= 1
                if i and (i < len(tr.t0s) or tr.segs[i - 1].t1 > t):
                    del tr.t0s[i:], tr.segs[i:]
                    m.key(k, t, t, m.s.get(k, m.DEF.get(k)))
    for m in mobs:
        sc.stage(m, t)


def fresh(leaves, t):
    """The leaves not on screen yet; all of them if none or every one is. So Write(eq) after parts of eq arrived brings in the rest."""
    new = [m for m in leaves if not (m.ons and m.ons[-1][0] <= t < m.ons[-1][1])]
    return new or leaves


def over(m, k, a, b, f):
    """An emphasis on top of whatever m is doing: over [a, b], k is f(u, x), with u in 0..1 and x what it would be anyway."""
    y, tr = m.s.get(k, m.DEF.get(k)), m.tr and m.tr.get(k)
    was = next((g for g in reversed(tr.segs) if g.t0 <= a), None) if tr else None
    if was is None or was.t1 <= a:
        return m.key(k, a, b, y, linear, lambda u: f(u, y))
    m.key(k, a, b, y, linear, lambda u: f(u, was.at(a + u * (b - a))))
    if was.t1 > b:
        m.key(k, b, was.t1, y, linear, lambda u: was.at(b + u * (was.t1 - b)))


def hold(m, k, t0, a, v):
    """In a stagger everything is on stage from t0; until its own turn at `a` a piece waits at its starting value."""
    if a > t0:
        m.key(k, t0, t0, v)


def arc_path(a, b, angle):
    """Interpolate two placements, with the position swinging along an arc of `angle`."""
    if not angle:
        return None
    p, q = complex(a[4], a[5]), complex(b[4], b[5])
    if abs(q - p) < 1e-9:
        return None
    half = angle / 2
    c = (p + q) / 2 + 1j * (q - p) / 2 / math.tan(half)  # center of the arc

    def fn(e):
        z = c + (p - c) * complex(math.cos(e * angle), math.sin(e * angle))
        return lerp(a, b, e)[:4] + (z.real, z.imag)
    return fn


class TrackTo(Anim):
    def __init__(self, tracker, value, run_time=None, rate_func=smooth, time_span=None, path_arc=0.0, through=None):
        super().__init__(tracker, run_time=run_time, rate_func=rate_func, time_span=time_span, path_arc=path_arc)
        self.through = None if through is None else np.asarray(through)
        if through is not None:
            value = self.through[-1] if self.through.ndim > 1 else self.through[-1].item()
        if run_time is None and through is not None:
            self.run_time = 2.0
        self.value = np.asarray(value, float) if isinstance(value, (list, tuple)) else value

    def run(self, sc, t0, T):
        x, path, vs = self.mobs[0], None, self.through
        if vs is not None:
            def path(e):
                u = min(max(e, 0.0), 1.0) * (len(vs) - 1)
                i = min(int(u), max(len(vs) - 2, 0))
                v = vs[i] + (vs[min(i + 1, len(vs) - 1)] - vs[i]) * (u - i)
                return v if vs.ndim > 1 else v.item()
        elif self.path_arc:
            a, b, flat = x.get("v"), self.value, not np.ndim(self.value)
            if flat and not (np.iscomplexobj(a) or np.iscomplexobj(b)):
                raise TypeError("path_arc needs a tracker that holds a complex number or a point: ValueTracker(1 + 0j)")
            xy = lambda v: (0, 0, 0, 0, complex(v).real, complex(v).imag) if flat else (0, 0, 0, 0, *np.asarray(v, float)[:2])
            arc = arc_path(xy(a), xy(b), self.path_arc)
            if arc:
                path = lambda e: complex(*arc(e)[4:]) if flat else np.array([*arc(e)[4:], *lerp(np.asarray(a, float), b, e)[2:]])
        x.key("v", t0, t0 + T, self.value, self.rate_func, path)


class Rotate(Anim):
    def setup(self, angle=math.pi, about_point=None, about_edge=None):
        self.args = (angle, about_point, about_edge)

    def __init__(self, mob, angle=math.pi, about_point=None, about_edge=None, **kw):
        super().__init__(mob, angle=angle, about_point=about_point, about_edge=about_edge, **kw)

    def run(self, sc, t0, T):
        a = Animate(self.mobs[0])
        a.rate_func, a.lag_ratio = self.rate_func, self.lag_ratio
        a.rotate(*self.args)
        a.run(sc, t0, T)


class Rotating(Rotate):
    rate_func, run_time = staticmethod(linear), 5.0


class MoveAlongPath(Anim):
    def __init__(self, mob, path, **kw):
        super().__init__(mob, **kw)
        self.path = path

    def run(self, sc, t0, T):
        mob, g, M = self.mobs[0], *(self.path.leaves()[0].get(k) for k in ("geom", "m"))
        c = mob.get_center()
        sc.stage(mob, t0)
        at = lambda e: apply(M, g.at(e)) - c[:2]
        for m in mob.leaves():
            m0 = m.get("m")
            f = lambda e, m0=m0: m0[:4] + (m0[4] + float(at(e)[0]), m0[5] + float(at(e)[1]))
            m.key("m", t0, t0 + T, f(1.0), self.rate_func, f)


# ---------- coming and going
class FadeIn(Anim):
    """FadeIn(m, UP): fades in while drifting up into place. scale=2 shrinks in from twice the size."""
    out = False

    def __init__(self, *mobs, **kw):
        shift = kw.pop("shift", None)
        mobs = list(mobs)
        if len(mobs) > 1 and isinstance(mobs[-1], np.ndarray):
            shift = mobs.pop()
        super().__init__(*mobs, shift=shift, **kw)

    def setup(self, shift=None, scale=1.0, target_position=None, from_point=None):
        self.v, self.k = pt(shift if shift is not None else ORIGIN), scale
        self.p = target_position if target_position is not None else from_point

    def run(self, sc, t0, T):
        ls = self.leaves()
        if not self.out:
            ls = fresh(ls, t0)
            enter(sc, self.mobs, t0)
        moved = self.v.any() or self.k != 1.0 or self.p is not None
        if moved and ls:
            c = Group(*ls).get_center()
            k = self.k if self.p is None else 1e-3
            v = self.v if self.p is None else pt(self.p) - c
            if not self.out and self.p is None:
                v = -v
            away = (k, 0.0, 0.0, k, c[0] - k * c[0] + v[0], c[1] - k * c[1] + v[1])
        for m, (a, b) in self.each(ls, t0, T):
            m0 = m.s.get("m", ID)
            if self.out:
                m.key("fade", a, b, 0.0, self.rate_func)
                if moved:
                    m.key("m", a, b, mul(away, m0), self.rate_func)
                    m.key("m", t0 + T, t0 + T, m0)
                m.key("fade", t0 + T, t0 + T, 1.0)
            else:
                hold(m, "fade", t0, a, 0.0)
                m.key("fade", a, b, 1.0, self.rate_func, a=0.0)
                if moved:
                    m.key("m", a, b, m0, self.rate_func, a=mul(away, m0))
        if self.out:
            for m in self.mobs:
                sc.unstage(m, t0 + T)


class FadeOut(FadeIn):
    out = True


class FadeInFromPoint(FadeIn):
    def __init__(self, mob, point, **kw): super().__init__(mob, from_point=point, **kw)


class FadeOutToPoint(FadeOut):
    def __init__(self, mob, point, **kw): super().__init__(mob, target_position=point, **kw)


class Write(Anim):
    """Outline draws, then the fill arrives, glyph by glyph."""
    rate_func = staticmethod(linear)

    def run(self, sc, t0, T):
        ls = fresh(self.leaves(), t0)
        enter(sc, self.mobs, t0)
        for m, (a, b) in self.each(ls, t0, T):
            hold(m, "wr", t0, a, 0.0)
            m.key("wr", a, b, 1.0, self.rate_func, a=0.0)

    def natural(self):
        return self.own if self.own is not None else 1.0 if len(self.leaves()) < 15 else 2.0

    def go(self, sc, t0, T=None):
        n = max(1, len(self.leaves()))
        self.run_time = self.natural()
        if "lag_ratio" not in self.__dict__:
            self.lag_ratio = min(4 / (n + 1), 0.2)
        return super().go(sc, t0, T)


class ShowCreation(Anim):
    """Draws the outline from start to end."""
    ends = ((0.0, 0.0), (0.0, 1.0))

    def run(self, sc, t0, T):
        ls = self.leaves()
        if "lag_ratio" not in self.__dict__:
            self.lag_ratio = min(0.5, 4 / (len(ls) + 1)) if len(ls) > 1 else 0.0
        enter(sc, self.mobs, t0)
        for m, (a, b) in self.each(ls, t0, T):
            hold(m, "trim", t0, a, self.ends[0])
            m.key("trim", a, b, self.ends[1], self.rate_func, a=self.ends[0])


Create = ShowCreation


class Uncreate(ShowCreation):
    ends = ((0.0, 1.0), (0.0, 0.0))

    def run(self, sc, t0, T):
        super().run(sc, t0, T)
        for m in self.leaves():
            m.key("trim", t0 + T, t0 + T, (0.0, 1.0))
        for m in self.mobs:
            sc.unstage(m, t0 + T)


class GrowFromPoint(Anim):
    def __init__(self, mob, point=None, **kw):
        super().__init__(mob, **kw)
        self.point = point

    def where(self): return pt(self.point)

    def run(self, sc, t0, T):
        p, k = self.where(), 1e-3
        away = (k, 0.0, 0.0, k, p[0] - k * p[0], p[1] - k * p[1])
        enter(sc, self.mobs[:1], t0)
        for m, (a, b) in self.each(self.leaves(), t0, T):
            m0 = m.s.get("m", ID)
            hold(m, "m", t0, a, mul(away, m0))
            m.key("m", a, b, m0, self.rate_func, a=mul(away, m0))


class GrowFromCenter(GrowFromPoint):
    def where(self): return self.mobs[0].get_center()


class GrowFromEdge(GrowFromPoint):
    def where(self): return self.mobs[0].get_corner(self.point)


class GrowArrow(GrowFromPoint):
    def where(self): return self.mobs[0].get_start()


class ShowIncreasingSubsets(Anim):
    """Items pop in one after another over run_time."""
    rate_func = staticmethod(linear)

    def run(self, sc, t0, T):
        subs = self.mobs[0].subs
        for i, m in enumerate(subs):
            sc.stage(m, t0 + T * i / len(subs))


class ShowSubmobjectsOneByOne(Anim):
    def run(self, sc, t0, T):
        subs, n = self.mobs[0].subs, len(self.mobs[0].subs)
        for i, m in enumerate(subs):
            sc.stage(m, t0 + T * i / n)
            if i < n - 1:
                sc.unstage(m, t0 + T * (i + 1) / n)


# ---------- turning one thing into another
_STYLE = ("fill", "stroke", "sw", "op", "back", "glow", "dash", "z", "grad")


def _snap(m, t):
    """What m looks like at t (its values may be mid-animation)."""
    return {k: (m.tr[k].at(t) if m.tr and k in m.tr else m.s.get(k, m.DEF.get(k))) for k in set(m.s) | {"m", "geom"}}


def _ghost(m, t):
    """A copy of m as it looks at t."""
    g = m.copy()
    for x, y in zip(g.leaves(), () if isinstance(m, Live) else m.leaves()):
        if not isinstance(y, Live):
            x.s.update(_snap(y, t))
    return g


def _flow(src, m, a, b, ease, arc, dst=None, keys=("m",) + _STYLE + ("fade", "trim", "wr"), t0=INF):
    """m arrives at dst (default: its own look) over [a, b], looking like src (a _snap) from t0 until then."""
    dst = dst or {k: m.s.get(k, m.DEF.get(k)) for k in set(m.s) | set(src)}
    if not isinstance(m, Live) and src.get("geom") is not None and not (src["geom"] == dst["geom"]):
        hold(m, "geom", t0, a, src["geom"])
        m.key("geom", a, b, dst["geom"], ease, a=src["geom"])
    for k in keys:
        x, y = src.get(k, m.DEF.get(k)), dst.get(k, m.DEF.get(k))
        if x != y or (m.tr and k in m.tr):
            hold(m, k, t0, a, x)
            m.key(k, a, b, y, ease, arc_path(x, y, arc) if k == "m" else None, a=x)


def pairs(A, B):
    """Match unequal lists in order: every b gets a source; leftover a's come back separately."""
    n, m = len(A), len(B)
    if not n or not m:
        return [], list(A)
    if n <= m:
        return [(A[i * n // m], B[i]) for i in range(m)], []
    used = [i * n // m for i in range(m)]
    return [(A[u], b) for u, b in zip(used, B)], [a for i, a in enumerate(A) if i not in set(used)]


class ReplacementTransform(Anim):
    """a turns into b; b is what's on screen afterwards."""
    keep_source = False

    def __init__(self, a, b, **kw):
        super().__init__(a, b, **kw)

    def match(self):
        P, extra = pairs(self.mobs[0].leaves(), self.mobs[1].leaves())
        return P, extra, []

    def unlike(self):
        """A shape and a line of text: morphing would send a full-size copy of the shape to every glyph, so cross-fade."""
        a, b = ([hasattr(l, "char") for l in m.leaves()] for m in self.mobs)
        return (all(a) and not any(b) and len(a) > 2 * len(b)) or (all(b) and not any(a) and len(b) > 2 * len(a))

    def run(self, sc, t0, T):
        A, B = self.mobs
        P, gone, new = self.match()
        snaps, uses = {a: _snap(a, t0) for a, _ in P}, Counter(a for a, _ in P)
        for a, s in snaps.items():  # n copies on top of each other must look like the one see-through original
            for k in ("fill", "stroke"):
                if uses[a] > 1 and s.get(k) and 0 < s[k][3] * s.get("op", 1.0) < 1:
                    op = s.get("op", 1.0)
                    s[k] = s[k][:3] + ((1 - (1 - s[k][3] * op) ** (1 / uses[a])) / op,)
        if isinstance(A, Live) or any(isinstance(a, Live) or isinstance(b, Live) for a, b in P) or self.unlike():
            return FadeTransform(A, B, run_time=T, rate_func=self.rate_func, keep_source=self.keep_source).run(sc, t0, T)
        if not self.keep_source:
            sc.unstage(A, t0)
        ghosts = []
        for a in gone:
            if self.keep_source:
                continue
            ghosts.append(_ghost(a, t0))
        sc.stage(B, t0)
        for (a, b), (x, y) in self.each(P, t0, T):
            _flow(snaps[a], b, x, y, self.rate_func, self.path_arc, t0=t0)
        if ghosts:
            FadeOut(Group(*[sc.stage(g, t0) or g for g in ghosts]), run_time=T).run(sc, t0, T * (0.6 if new else 1))
        if new:
            f = FadeIn(Group(*new))
            f.run(sc, t0 + 0.4 * T, 0.6 * T)
            for b in new:
                b.key("fade", t0, t0, 0.0)
                b.key("fade", t0 + 0.4 * T, t0 + T, 1.0, a=0.0)


class TransformFromCopy(ReplacementTransform):
    """A copy of a flies into place as b; a stays put. The signature move: shows where a term came from."""
    keep_source = True


class Transform(ReplacementTransform):
    """a changes to look like b; a is still the thing on screen."""

    def run(self, sc, t0, T):
        A, B = self.mobs
        la, lb = A.leaves(), B.leaves()
        for b in lb:
            b.used = True
        if len(la) == len(lb) and not any(isinstance(x, Live) for x in la + lb):
            sc.stage(A, t0)
            for (a, b), (x, y) in self.each(list(zip(la, lb)), t0, T):
                src, dst = _snap(a, t0), {k: b.get(k) for k in set(b.s) | set(a.s)}
                _flow(src, a, x, y, self.rate_func, self.path_arc, dst)
                if hasattr(b, "char"):
                    a.char = b.char
            if hasattr(B, "tex") and hasattr(A, "tex"):
                A._was("tex", "layout")
                A.tex, A.layout = B.tex, B.layout
            return
        new = B.copy()
        ReplacementTransform(A, new, rate_func=self.rate_func, lag_ratio=self.lag_ratio, path_arc=self.path_arc).run(sc, t0, T)
        if A.drawable():
            A.key("geom", t0, t0, None)
        A._was("subs", "tex", "layout", "_glyphmobs")
        A.subs = [new]
        if hasattr(new, "_glyphmobs") and hasattr(A, "_glyphmobs"):  # A["x"] finds the new symbols
            A.tex, A.layout, A._glyphmobs = new.tex, new.layout, new._glyphmobs


class MoveToTarget(Transform):
    def __init__(self, mob, **kw):
        super().__init__(mob, mob.target, **kw)


class TransformMatching(ReplacementTransform):
    """Equal symbols glide to their new places; the rest fades. key_map={"x": "y"} pairs parts that change."""

    def __init__(self, a, b, key_map=None, matched_pairs=(), **kw):
        super().__init__(a, b, **kw)
        self.key_map, self.pairs = key_map or {}, matched_pairs

    def match(self):
        A, B = self.mobs
        la, lb = A.leaves(), B.leaves()
        P, ua, ub = [], set(), set()

        def link(xs, ys):
            q, _ = pairs(xs, ys)
            for a, b in q:
                if b not in ub:
                    P.append((a, b))
                    ub.add(b)
            ua.update(xs)
        for a, b in self.pairs:
            link(a.leaves(), b.leaves())
        for k, v in self.key_map.items():
            for x, y in zip(A[k], B[v]):
                link(x.leaves(), y.leaves())
        key = lambda m: getattr(m, "char", None) or (m.s.get("geom") and len(m.s["geom"].pts), m.s["geom"].verbs)
        ra, rb = [m for m in la if m not in ua], [m for m in lb if m not in ub]
        for i, j, n in difflib.SequenceMatcher(None, [key(m) for m in ra], [key(m) for m in rb], False).get_matching_blocks():
            for a, b in zip(ra[i:i + n], rb[j:j + n]):
                P.append((a, b))
                ua.add(a)
                ub.add(b)
        for b in [m for m in rb if m not in ub]:  # same symbol elsewhere in the line
            for a in ra:
                if a not in ua and key(a) == key(b) and getattr(a, "char", "") not in ("", "(", ")", ",", "."):
                    P.append((a, b))
                    ua.add(a)
                    ub.add(b)
                    break
        return P, [m for m in la if m not in ua], [m for m in lb if m not in ub]


TransformMatchingTex = TransformMatchingShapes = TransformMatchingStrings = TransformMatching


class FadeTransform(Anim):
    """Cross-fade two unlike things while one moves and stretches onto the other."""

    def __init__(self, a, b, keep_source=False, stretch=True, **kw):
        super().__init__(a, b, **kw)
        self.keep_source, self.stretch = keep_source, stretch

    def run(self, sc, t0, T):
        A, B = self.mobs
        a, b = A.bbox(), B.bbox()

        def onto(p, q):  # the map taking box p to box q
            kx, ky = max(q[2] - q[0], 1e-2) / max(p[2] - p[0], 1e-2), max(q[3] - q[1], 1e-2) / max(p[3] - p[1], 1e-2)
            if not self.stretch:
                kx = ky = min(kx, ky)
            return (kx, 0.0, 0.0, ky, (q[0] + q[2]) / 2 - kx * (p[0] + p[2]) / 2, (q[1] + q[3]) / 2 - ky * (p[1] + p[3]) / 2)
        ghost = _ghost(A, t0)
        if not self.keep_source:
            sc.unstage(A, t0)
        sc.stage(ghost, t0)
        fwd, back = onto(a, b), onto(b, a)
        for m in ghost.leaves():
            m0 = m.s.get("m", ID)
            m.key("m", t0, t0 + T, mul(fwd, m0), self.rate_func, arc_path(m0, mul(fwd, m0), self.path_arc))
            m.key("fade", t0, t0 + T, 0.0, lambda u, f=self.rate_func: min(1.0, 1.4 * f(u)))
        sc.unstage(ghost, t0 + T)
        sc.stage(B, t0)
        for m in B.leaves():
            m0 = m.s.get("m", ID)
            m.key("m", t0, t0 + T, m0, self.rate_func, arc_path(mul(back, m0), m0, self.path_arc), a=mul(back, m0))
            m.key("fade", t0, t0 + T, 1.0, lambda u, f=self.rate_func: max(0.0, 1.4 * f(u) - 0.4), a=0.0)


class FadeTransformPieces(Anim):
    def __init__(self, a, b, **kw):
        super().__init__(a, b, **kw)

    def run(self, sc, t0, T):
        P, _ = pairs(self.mobs[0].subs, self.mobs[1].subs)
        for a, b in P:
            FadeTransform(a, b, path_arc=self.path_arc, rate_func=self.rate_func).run(sc, t0, T)


class Restore(Anim):
    def run(self, sc, t0, T):
        mob = self.mobs[0]
        if not hasattr(mob, "_saved"):
            raise ValueError(f"Restore({mob!r}): nothing saved; call .save_state() on it first")
        was = [m for m, _ in mob._saved]
        if was != mob.leaves():  # its parts have been replaced since: turn back into copies of the old ones
            old = Group(*[m.copy() for m in was])
            for n, (_, s) in zip(old.subs, mob._saved):
                n.s.update(s)
            return Transform(mob, old, rate_func=self.rate_func, lag_ratio=self.lag_ratio, path_arc=self.path_arc).run(sc, t0, T)
        a = Animate(mob)
        a.rate_func, a.lag_ratio, a.path_arc = self.rate_func, self.lag_ratio, self.path_arc
        a.restore()
        a.run(sc, t0, T)


class Swap(Anim):
    """Swap(a, b) trades places; Swap(a, b, c) moves each to where the next one was."""
    path_arc = math.pi / 2

    def run(self, sc, t0, T):
        to = [m.get_center() for m in self.mobs[1:] + self.mobs[:1]]
        for m, p in zip(self.mobs, to):
            x = Animate(m).move_to(p)
            x.path_arc, x.rate_func = math.pi / 2, self.rate_func
            x.run(sc, t0, T)


CyclicReplace = Swap


# ---------- pointing at things
class Indicate(Anim):
    """A quick swell and tint, then back."""

    def setup(self, scale=1.2, color=YELLOW, scale_factor=None):
        self.k, self.color = scale_factor or scale, color

    def run(self, sc, t0, T):
        c, k = self.mobs[0].get_center(), self.k
        big, col = (k, 0.0, 0.0, k, c[0] - k * c[0], c[1] - k * c[1]), rgb(self.color)
        sc.stage(self.mobs[0], t0)
        for m, (a, b) in self.each(self.leaves(), t0, T):
            over(m, "m", a, b, lambda u, x: lerp(x, mul(big, x), there_and_back(u)))
            for p in ("fill", "stroke"):
                if m.s.get(p):
                    over(m, p, a, b, lambda u, x: x and lerp(x, col + (x[3],), there_and_back(u)))


def _box(m, buff, color, width):
    from .shapes import SurroundingRectangle
    return SurroundingRectangle(m, buff=buff, color=color, stroke_width=width, corner_radius=0.05)


class FlashAround(Anim):
    """A bright streak runs once around the thing."""
    run_time = 1.6

    def setup(self, color=YELLOW, stroke_width=4.0, time_width=1.0, buff=0.1):
        self.o = (color, stroke_width, time_width, buff)

    def path(self, m):
        color, w, _, buff = self.o
        return _box(m, buff, color, w)

    def run(self, sc, t0, T):
        for m in self.mobs:
            ShowPassingFlash(self.path(m), time_width=self.o[2]).run(sc, t0, T)


class FlashUnder(FlashAround):
    def path(self, m):
        from .shapes import Underline
        return Underline(m, buff=self.o[3], color=self.o[0], stroke_width=self.o[1])


class ShowPassingFlash(Anim):
    """A tapered bright band runs along the outline of (a copy of) the thing."""
    run_time = 1.5

    def setup(self, time_width=0.5, color=None, stroke_width=None):
        self.tw, self.color, self.w = time_width, color, stroke_width

    def run(self, sc, t0, T):
        tw = min(self.tw, 0.98) if self.tw < 1 else 0.98 * self.tw / (0.2 + self.tw)
        for src in self.leaves():
            m = (src.now() if isinstance(src, Live) else src).copy()
            for m in m.leaves():
                if self.color:
                    m.set_stroke(self.color)
                w = self.w or m.s.get("sw") or 4.0
                w = w if isinstance(w, float) or isinstance(w, int) else max(w)
                m.s.update(fill=None, sw=(0.0, w * 0.8, w * 1.2, w * 0.8, 0.0))
                if not m.s.get("stroke"):
                    m.s["stroke"] = rgb(YELLOW) + (1.0,)
                sc.stage(m, t0)
                m.key("trim", t0, t0 + T, (1.0, 1.0), self.rate_func,
                      lambda e: (max(0.0, e * (1 + tw) - tw), min(1.0, e * (1 + tw))), a=(0.0, 0.0))
                sc.unstage(m, t0 + T)


VShowPassingFlash = ShowPassingFlash


class ShowCreationThenFadeOut(Anim):
    run_time = 2.0

    def run(self, sc, t0, T):
        ShowCreation(*self.mobs).run(sc, t0, T * 0.6)
        keep, sc.t = sc.t, t0 + 0.7 * T
        FadeOut(*self.mobs).run(sc, t0 + 0.7 * T, T * 0.3)
        sc.t = keep


class ShowCreationThenFadeAround(Anim):
    run_time = 2.0

    def run(self, sc, t0, T):
        for m in self.mobs:
            ShowCreationThenFadeOut(_box(m, 0.1, YELLOW, 3)).run(sc, t0, T)


class CircleIndicate(Anim):
    def setup(self, color=YELLOW, buff=0.15):
        self.color, self.buff = color, buff

    def run(self, sc, t0, T):
        from .shapes import Circle
        for m in self.mobs:
            r = math.hypot(m.get_width(), m.get_height()) / 2 + self.buff
            c = Circle(radius=r, color=self.color, stroke_width=3).move_to(m)
            sc.stage(c, t0)
            c.key("fade", t0, t0 + T, 0.0, there_and_back, lambda e: e)
            c.key("m", t0, t0 + T, c.s["m"], there_and_back, lambda e, m=c.s["m"]: mul(m, (1.3 - 0.3 * e, 0, 0, 1.3 - 0.3 * e, 0, 0)))
            sc.unstage(c, t0 + T)


class Flash(Anim):
    """Short rays burst from a point."""

    def __init__(self, point, color=YELLOW, line_length=0.25, num_lines=12, flash_radius=0.15, line_stroke_width=3, **kw):
        super().__init__(**kw)
        self.o = (point, color, line_length, num_lines, flash_radius, line_stroke_width)

    def run(self, sc, t0, T):
        from .shapes import Line
        p, color, L, n, r, w = self.o
        p = pt(p)
        for k in range(n):
            u = np.array([math.cos(TAU * k / n), math.sin(TAU * k / n), 0])
            m = Line(p + r * u, p + (r + L) * u, color=color, stroke_width=w)
            sc.stage(m, t0)
            m.key("trim", t0, t0 + T, (1.0, 1.0), linear, lambda e: (smooth(max(0.0, 2 * e - 1)), smooth(min(1.0, 2 * e))), a=(0.0, 0.0))
            sc.unstage(m, t0 + T)


class WiggleOutThenIn(Anim):
    run_time = 2.0

    def run(self, sc, t0, T):
        c = self.mobs[0].get_center()
        for m in self.leaves():
            def f(e, m0):
                k, th = 1 + 0.1 * there_and_back(e), 0.03 * TAU * math.sin(6 * TAU * e) * there_and_back(e)
                a, b = k * math.cos(th), k * math.sin(th)
                return mul((a, -b, b, a, c[0] - a * c[0] + b * c[1], c[1] - b * c[0] - a * c[1]), m0)
            over(m, "m", t0, t0 + T, f)


class ApplyWave(Anim):
    run_time = 2.0

    def setup(self, direction=UP, amplitude=0.2):
        self.v = amplitude * pt(direction)

    def run(self, sc, t0, T):
        for m, (a, b) in zip(self.leaves(), windows(len(self.leaves()), t0, T, 0.1)):
            over(m, "m", a, b, lambda u, x: x[:4] + (x[4] + there_and_back(u) * self.v[0], x[5] + there_and_back(u) * self.v[1]))


class Dim(Anim):
    """Dim(x, y): push things back to 25% (to=...) of their opacity so the eye goes elsewhere. Undim brings them back."""

    def setup(self, to=0.25):
        self.to = to

    def run(self, sc, t0, T):
        for m in self.leaves():
            full = m.__dict__.setdefault("undimmed", m.s.get("op", 1.0))
            m.key("op", t0, t0 + T, self.to * full, self.rate_func)


class Undim(Dim):
    def setup(self, to=1.0):
        self.to = to

    def run(self, sc, t0, T):
        super().run(sc, t0, T)
        for m in self.leaves():
            del m.undimmed


# ---------- combining
class AnimationGroup(Anim):
    lag_ratio = 0.0

    def __init__(self, *anims, run_time=None, lag_ratio=None, time_span=None, **kw):
        self.kw = kw
        self.anims = [as_anim(a) for a in _flat(anims)]
        for a in self.anims:
            a.set_anim_args(**kw)
        super().__init__(run_time=run_time, lag_ratio=lag_ratio, time_span=time_span)

    def spans(self):
        t, out = 0.0, []
        for a in self.anims:
            d = a.time_span[1] if a.time_span else a.natural() if hasattr(a, "natural") else a.run_time
            out.append((t, d))
            t += self.lag_ratio * d
        return out

    def natural(self):
        return self.own if self.own is not None else max((t + d for t, d in self.spans()), default=0.0)

    def go(self, sc, t0, T=None):
        T = T if T is not None else (self.time_span[1] - self.time_span[0] if self.time_span else self.natural())
        t0 += self.time_span[0] if self.time_span else 0
        sp = self.spans()
        k = T / max(max((t + d for t, d in sp), default=1.0), 1e-9)
        for a, (t, d) in zip(self.anims, sp):
            ts, a.time_span = a.time_span, None
            a.go(sc, t0 + k * (t + (ts[0] if ts else 0)), k * (d - (ts[0] if ts else 0)))
            a.time_span = ts
        return t0 + T


class LaggedStart(AnimationGroup):
    lag_ratio = 0.05


class Succession(AnimationGroup):
    lag_ratio = 1.0


class LaggedStartMap(LaggedStart):
    """LaggedStartMap(FadeIn, group, shift=UP, lag_ratio=.2): one animation per submob."""

    def __init__(self, cls, group, run_time=None, lag_ratio=None, time_span=None, **kw):
        super().__init__(*[cls(m, **kw) for m in group], run_time=run_time, lag_ratio=lag_ratio, time_span=time_span)


class Wait(Anim):
    def __init__(self, run_time=1.0): super().__init__(run_time=run_time)
    def run(self, sc, t0, T): pass
