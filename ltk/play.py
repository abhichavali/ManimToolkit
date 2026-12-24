"""Chance, algorithms and machines: things that go step by step. The clock t is a ValueTracker that counts steps (or samples).

Algorithms: run = Run(your_sort, [5, 2, 8, 1], watch="i j")     # your own Python function, recorded as it works
            run.bars(t), run.cells(t) draw it at step t; run.compares(t), run.T; s.play(t.to(run.T, run_time=8, rate_func=linear))
Grids:      found = search(maze(31, 15), "bfs"); Board(found, t); also life(start, n), rule(30, n), evolve(f, start, n), bits("text")
            Board(frames, t, colors=[..]) shows any (steps, rows, columns) array of small numbers
Chance:     Pile(samples, t) drops samples into a histogram; .curve(p) is what to expect. Galton(rows, n, t). Bars(lambda: probs)
            Split(prior, given) is a square cut into P(A) by P(B|A): .animate.set(prior=..), .animate.keep(j), .animate.given(j)
            Die(5) Coin("H").toss("T") Card("Qh") Spinner([.5, .3, .2]).spin(2)
Machines:   Machine({("even", "1"): "odd", ..}, accept="even").read("1101", t); Pointer(cells, "lo", 0).to(3); Stack().push("A")
Numbers:    MatProduct(A, B, t) works out one entry per unit of t; net = train(X, y); Field(net, t, axes=ax); Neurons(net, t, x=..)
`python -m ltk.play` checks them."""
import hashlib
import heapq
import math
import sys

import numpy as np

from .anim import own_time, AnimationGroup, FadeIn, FadeOut, Rotate
from .geom import Geom, L, M, Z
from .mob import (BLACK, BLUE, BLUE_E, DOWN, GREEN, GREY_A, GREY_B, GREY_C, INF, LEFT, ORIGIN, RED, RIGHT, TAU, TEAL, UP, WHITE,
                  YELLOW, Group, Live, Mob, ValueTracker, color_gradient, interpolate_color, linear, live, pt, rgb, smooth)
from .models import Network, _label
from .shapes import Arrow, Circle, Dot, Line, Rectangle, RoundedRectangle, Sector, Shape, Tex, Text, _arc_pts, _nice
from .sim import _Clocked

__all__ = ["Run", "Board", "search", "maze", "life", "rule", "evolve", "bits", "Bars", "Pile", "Galton", "Split", "Die", "Coin", "Card", "Spinner",
           "Pointer", "Stack", "Machine", "MatProduct", "train", "Net", "Neurons"]


def _rects(x0, y0, x1, y1):
    """Many rectangles as one outline."""
    q = np.stack([np.stack([x0, y0], -1), np.stack([x1, y0], -1), np.stack([x1, y1], -1), np.stack([x0, y1], -1)], 1).reshape(-1, 2)
    return Geom(q, bytes([M, L, L, L, Z]) * (len(q) // 4))


def _word(x, size, **kw):
    return Tex(x, font_size=size, **kw) if str(x) in ("-", "+") else _label(x, size, **kw)


def _on_line(m, y):
    """Put a label's baseline at height y."""
    g = next((x for x in m.family() if isinstance(x, Tex)), None)
    if g is None:
        return m.set_y(y + 0.12)
    k, b = g.subs[0].get("m"), g.layout.glyphs[0].bbox
    return m.shift((0, y - k[5] + k[3] * (b[1] + b[3]) / 2, 0))


def _read(t): return float(t() if callable(t) else t)


# ================================================================ algorithms, recorded
class _Num(float):
    """A value that tells the run whenever it is compared."""
    __slots__ = ("id", "run")
    __hash__ = float.__hash__
    def __lt__(self, o): return self.run._cmp(self, o) and float.__lt__(self, o)
    def __gt__(self, o): return self.run._cmp(self, o) and float.__gt__(self, o)
    def __le__(self, o): return self.run._cmp(self, o) and float.__le__(self, o)
    def __ge__(self, o): return self.run._cmp(self, o) and float.__ge__(self, o)
    def __eq__(self, o): return self.run._cmp(self, o) and float.__eq__(self, o)
    def __ne__(self, o): return self.run._cmp(self, o) and float.__ne__(self, o)


class _List(list):
    """A list that tells the run whenever it changes."""
    def __setitem__(self, i, v):
        super().__setitem__(i, v)
        self.run._log("set", list(range(len(self)))[i] if isinstance(i, slice) else [i % len(self)])

    def append(self, v): super().append(v); self.run._log("set", [len(self) - 1])
    def insert(self, i, v): super().insert(i, v); self.run._log("set", [min(i, len(self) - 1)])

    def pop(self, i=-1):
        v = super().pop(i)
        self.run._log("set", [])
        return v


class Run:
    """Run(f, values, *more): calls f(list, *more) once, recording every comparison and every change of the list. Write f as ordinary
    in-place Python. watch="lo hi mid" also records those local variables of f, as pointers. .result is what f returned, .T the steps,
    .compares(t) and .moves(t) the counts, .steps[k] = dict(vals, cmp, set, vars)."""

    def __init__(self, f, values, *more, watch=(), most=20000):
        self.watch, self.most = watch.split() if isinstance(watch, str) else list(watch), most
        self.a = _List()
        for i, v in enumerate(values):
            try:
                x = _Num(v)
            except (TypeError, ValueError):
                raise ValueError(f"Run needs numbers, not {v!r}: number the items and label the picture yourself") from None
            x.id, x.run = i, self
            list.append(self.a, x)
        self.a.run, self.n, self.steps, self._vars = self, len(self.a), [], {}
        self._log("start", [])
        out = f(self.a, *more)
        self.result = float(out) if isinstance(out, _Num) else out
        self._log("end", [])
        self._join()
        self.T = len(self.steps) - 1
        self._c = np.cumsum([bool(s["cmp"]) for s in self.steps])
        self._m = np.cumsum([bool(s["set"]) for s in self.steps])

    def _where(self, x):
        i = getattr(x, "id", None)
        return next((k for k, y in enumerate(list.__iter__(self.a)) if getattr(y, "id", None) == i), None) if i is not None else None

    def _cmp(self, x, o):
        self._log("cmp", [k for k in (self._where(x), self._where(o)) if k is not None])
        return True

    def _log(self, kind, at):
        if len(self.steps) > self.most:
            raise ValueError(f"Run: more than {self.most} steps: does it stop? Use a shorter list, or most=")
        if self.watch:
            f = sys._getframe(2)
            while f and f.f_globals.get("__name__") == __name__ and f.f_code.co_name in ("_cmp", "_log", *_List.__dict__, *_Num.__dict__):
                f = f.f_back
            while f and f.f_code.co_name != "<module>" and not any(k in f.f_locals for k in self.watch):
                f = f.f_back
            if f and kind != "start":
                self._vars.update({k: float(f.f_locals[k]) for k in self.watch if isinstance(f.f_locals.get(k), (int, float, np.integer))})
        items = list(list.__iter__(self.a))
        self.steps.append(dict(vals=[float(x) for x in items], ids=[getattr(x, "id", None) for x in items], cmp=at if kind == "cmp" else [],
                               set=at if kind == "set" else [], vars=dict(self._vars)))

    def _join(self):
        """a[i], a[j] = a[j], a[i] is two writes and one step."""
        out, i, S = [], 0, self.steps
        while i < len(S):
            s = S[i]
            if s["set"] and i + 1 < len(S) and S[i + 1]["set"] and out and (
                    s["vals"] == out[-1]["vals"] == S[i + 1]["vals"] or sorted(s["vals"]) != sorted(out[-1]["vals"]) == sorted(S[i + 1]["vals"])):
                s, i = {**S[i + 1], "set": s["set"] + S[i + 1]["set"]}, i + 1
            out.append(s)
            i += 1
        self.steps = out

    def _k(self, t): return int(min(max(t, 0), self.T) + 1e-9)
    def compares(self, t): return int(self._c[self._k(t)])
    def moves(self, t): return int(self._m[self._k(t)])

    def when(self, k):
        """The step at which k comparisons have been made: r.bars(lambda: r.when(c())) runs on a clock that counts comparisons."""
        return float(np.interp(k, *np.unique(self._c, return_index=True))) if k < self._c[-1] else self._c.searchsorted(self._c[-1]) + min(k - self._c[-1], self.T)

    def _at(self, t):
        """The step under way at time t, the one before it, and how far along."""
        t = min(max(t, 0.0), float(self.T))
        k = math.ceil(t - 1e-9)
        return self.steps[max(k - 1, 0)], self.steps[k], smooth(min(max(t - (k - 1), 0.0), 1.0)) if k else 1.0

    def _slots(self, a, b, e):
        """[(value, id, x)] with x a fractional index: things that moved glide."""
        if len(set(b["ids"])) < len(b["ids"]) or None in b["ids"] or set(a["ids"]) != set(b["ids"]):
            return [(v, None, float(i)) for i, v in enumerate(b["vals"] if e > 0.5 else a["vals"])]
        was = {x: i for i, x in enumerate(a["ids"])}
        return [(v, x, was[x] + (i - was[x]) * e) for i, (v, x) in enumerate(zip(b["vals"], b["ids"]))]

    def bars(self, t, width=12.0, height=4.5, color=(BLUE_E, TEAL), gap=0.18, origin=2.2 * DOWN, span=None):
        """Heights are values. Yellow: being compared; red: just moved. span="lo hi" (watched variables) darkens what is outside lo..hi."""
        lo, hi = min(0.0, min(self.steps[0]["vals"])), max(self.steps[0]["vals"])
        shades = [rgb(c) for c in color_gradient(color, 24)] if isinstance(color, (tuple, list)) else [rgb(color)] * 24
        o, span = pt(origin), span.split() if isinstance(span, str) else span
        dark = [tuple(0.38 * x for x in c) for c in shades]

        def draw():
            a, b, e = self._at(_read(t))
            r = [b["vars"][k] for k in span] if span and all(k in b["vars"] for k in span) and b is not self.steps[-1] else (-INF, INF)
            slots, w, by = self._slots(a, b, e), width / max(self.n, 1), {}
            for v, i, x in slots:
                near = round(x) if i is None else b["ids"].index(i)
                c = rgb(YELLOW) if near in b["cmp"] else rgb(RED) if near in b["set"] else (shades if r[0] <= near <= r[1] else dark)[int(23.9 * (v - lo) / max(hi - lo, 1e-9))]
                by.setdefault(c, []).append((o[0] - width / 2 + (x + gap / 2) * w, o[1], o[0] - width / 2 + (x + 1 - gap / 2) * w,
                                             o[1] + height * max(v - lo, 0.01 * (hi - lo)) / (hi - lo)))
            order = sorted(by, key=lambda c: c in (rgb(YELLOW), rgb(RED)))
            return Group(*[Shape(_rects(*np.array(by[c]).T), color=c, stroke_width=0, fill_opacity=1) for c in order])
        return live(draw)

    def cells(self, t, size=0.95, color=BLUE, origin=ORIGIN, span=None, index=False, colors=None):
        """Boxes with numbers, and the watched variables as pointers under them. span="lo hi" dims what is outside lo..hi."""
        o, n, fs = pt(origin), self.n, 46 * size / 0.95
        text = {v: Tex(_nice(v), font_size=fs).set_max_width(0.8 * size) for s in self.steps for v in s["vals"]}
        tint = colors or {}
        names = {k: Tex(k if len(k) == 1 else Rf"\text{{{k}}}", font_size=max(40, 0.9 * fs), color=tint.get(k, c))
                 for k, c in zip(self.watch, (YELLOW, TEAL, "#FF862F", "#D147BD", GREEN) * 3)}
        span = span.split() if isinstance(span, str) else span
        X = lambda i: o[0] + (i - (n - 1) / 2) * size
        nums = [Tex(str(i), font_size=30, color=GREY_C).move_to((X(i), o[1] + size / 2 + 0.25, 0)) for i in range(n)] if index else []

        def places(vs):
            """Where each pointer stands: side by side under a cell they share."""
            out, under = {}, {}
            for k, v in vs.items():
                under.setdefault(round(v), []).append(k)
            for v, ks in under.items():
                w = [names[k].get_width() + 0.2 for k in ks]
                left = X(min(max(v, -0.9), n - 0.1)) - sum(w) / 2
                for k, z, before in zip(ks, w, np.cumsum([0] + w)):
                    out[k] = left + before + z / 2, X(v) + min(max(left + before + z / 2 - X(v), -0.4 * size), 0.4 * size) if 0 <= v < n else left + before + z / 2
            return out

        def draw():
            a, b, e = self._at(_read(t))
            V = {k: a["vars"].get(k, v) + (v - a["vars"].get(k, v)) * e for k, v in b["vars"].items()}
            out = Group(*[m.copy() for m in nums])
            lit = lambda x: 1.0 if not span or not all(k in V for k in span) else min(1, max(0, x - V[span[0]] + 1)) * min(1, max(0, V[span[1]] + 1 - x))
            for i in range(len(b["vals"])):
                c = YELLOW if i in b["cmp"] else RED if i in b["set"] else color
                k = 0.25 + 0.75 * lit(i)
                out.add(Rectangle(size, size, color=c if c == color else GREY_B, stroke_width=2, fill_color=c, fill_opacity=0.25 if c == color else 0.25 + 0.3 * e).move_to((X(i), o[1], 0)).set_opacity(k))
            for v, i, x in self._slots(a, b, e):
                far = 0.0 if i is None else b["ids"].index(i) - a["ids"].index(i)
                out.add(text[v].copy().move_to((X(x), o[1] + np.sign(far) * size * 1.0 * 4 * e * (1 - e), 0)).set_opacity(0.25 + 0.75 * lit(x)))
            was, will = places(a["vars"]), places(b["vars"])
            for k in V:
                x, tip = (p + (q - p) * e for p, q in zip(was.get(k, will[k]), will[k]))
                y, c = o[1] - size / 2 - 0.08, names[k].get_color()
                out.add(Arrow((x + (tip - x) * 0.5, y - 0.5, 0), (tip, y, 0), buff=0, color=c, thickness=4), names[k].copy().move_to((x, y - 0.78, 0)))
            return out
        return live(draw)


class Pointer(Live):
    """A labeled arrow at cell i of a Cells row (or any group in a row): lo = Pointer(c, "lo", 0); s.play(lo.to(3))."""

    def __init__(self, cells, name="", i=0, side=DOWN, color=YELLOW, font_size=44):
        self.i, self.cells_, self.side = ValueTracker(float(i)), getattr(cells, "boxes", cells), side
        lab = Tex(name if len(name) < 2 or "\\" in name else Rf"\text{{{name}}}", font_size=font_size, color=color) if name else None

        def draw():
            n, x = len(self.cells_.subs), self.i()
            k = min(max(int(math.floor(x)), 0), max(n - 2, 0))
            a = self.cells_[k].get_corner(side)
            p = a + (self.cells_[min(k + 1, n - 1)].get_corner(side) - a) * (x - k) + 0.08 * np.asarray(side)
            g = Group(Arrow(p + 0.55 * np.asarray(side), p, buff=0, color=color, thickness=4))
            return g.add(lab.copy().next_to(p + 0.55 * np.asarray(side), side, 0.12)) if lab else g
        super().__init__(draw)

    def to(self, i, **kw): return self.i.to(float(i), **kw)


class Stack(Group):
    """st = Stack(); s.play(st.push("A")); s.play(st.pop()). Things pile up from the bottom; pop() takes the last one in, pop(0) the
    first (a queue: use direction=LEFT). .top is the last one, .items all of them."""

    def __init__(self, items=(), width=1.8, height=0.7, direction=UP, origin=2.6 * DOWN, color=BLUE, font_size=40, buff=0.08):
        self.w, self.h, self.dir, self.hue, self.fs, self.buff, self.items = width, height, np.asarray(direction, float), color, font_size, buff, []
        self.o = pt(origin)
        self.step = self.dir * ((height if abs(self.dir[1]) else width) + buff)
        side = np.array([abs(self.dir[1]), abs(self.dir[0]), 0]) * (width if abs(self.dir[1]) else height) * 0.6
        self.floor = Line(self.o - side - self.step * 0.55, self.o + side - self.step * 0.55, color=GREY_B, stroke_width=3)
        super().__init__(self.floor)
        for x in items:
            self._make(x)

    def _make(self, x):
        m = x if isinstance(x, Mob) else Group(RoundedRectangle(self.w, self.h, 0.1, color=self.hue, stroke_width=2, fill_opacity=0.3), _label(x, self.fs).set_max_width(0.85 * self.w))
        m.move_to(self.floor.get_center() + self.step * (len(self.items) + 0.55))
        self.items.append(m)
        self.add(m)
        return m

    top = property(lambda self: self.items[-1])
    def push(self, x, **kw): return FadeIn(self._make(x), -self.dir, **kw)

    def pop(self, i=-1, **kw):
        m = self.items.pop(i)
        self.remove(m)
        later = self.items[i:] if i >= 0 else []
        out = FadeOut(m, self.dir if i < 0 else -self.dir, **kw)
        return AnimationGroup(out, *[x.animate(**kw).shift(-self.step) for x in later]) if later else out


# ================================================================ grids of states
class Board(_Clocked):
    """A grid of states over steps: Board(frames, t), frames (steps, rows, columns) of small integers, row 0 on top, or a search(),
    or a function of t giving one grid. colors[k] paints state k. t in between two steps blends them. .cell(r, c) is where a cell is,
    .box(r, c) an outline around it."""

    def __init__(self, frames, t=0, colors=None, height=6.4, width=None, gap=0.08):
        super().__init__()
        self._clock(t)
        got = getattr(frames, "frames", frames)
        self.f = got if callable(got) else None
        self.a = None if self.f else np.asarray(got if np.ndim(got) == 3 else [got]).astype(int)
        first = np.asarray(self.f(self.values())) if self.f else self.a[0]
        self.r, self.c = first.shape
        colors = colors or getattr(frames, "colors", None) or ["#161616", YELLOW, TEAL, RED, BLUE, GREEN]
        self.lut = np.array([rgb(c) for c in colors], np.float32)
        if (top := int(first.max() if self.f else self.a.max())) >= len(self.lut):
            raise ValueError(f"Board: state {top} has no color; colors= has {len(self.lut)}")
        k = min(height / self.r, (width or 13.2) / self.c)
        self.size, self.gap = (self.c * k, self.r * k), gap
        self._shape(Geom.rect(*self.size), WHITE, 1.0, 0)

    def grid(self, t):
        """(rows, columns, 3) of colors at time t."""
        if self.f:
            return self.lut[np.asarray(self.f(t)).astype(int)]
        t = min(max(t, 0.0), len(self.a) - 1.0)
        k = min(int(t), max(len(self.a) - 2, 0))
        e, a = t - k, self.lut[self.a[k]]
        return a if e < 1e-6 or len(self.a) < 2 else a + (self.lut[self.a[k + 1]] - a) * np.float32(e)

    def cell(self, r, c):
        (W, H), m = self.size, self.get("m")
        x, y = W * ((c + 0.5) / self.c - 0.5), H * (0.5 - (r + 0.5) / self.r)
        return np.array([m[0] * x + m[1] * y + m[4], m[2] * x + m[3] * y + m[5], 0.0])

    def box(self, r, c, color=YELLOW, **kw):
        return Rectangle(self.size[0] / self.c * self.get("m")[0], self.size[1] / self.r * self.get("m")[3], color=color, **{"stroke_width": 3, **kw}).move_to(self.cell(r, c))

    def paint(self, canvas, view):
        import skia
        W, H = self.size
        g = (np.clip(self.grid(self.values()), 0, 1) * 255 + 0.5).astype(np.uint8)
        im = skia.Image.fromarray(np.ascontiguousarray(np.dstack([g, np.full(g.shape[:2], 255, np.uint8)])[::-1]), colorType=skia.kRGBA_8888_ColorType)
        canvas.drawImageRect(im, skia.Rect.MakeLTRB(-W / 2, -H / 2, W / 2, H / 2), skia.SamplingOptions(skia.FilterMode.kNearest), skia.Paint())
        k = W / self.c
        if self.gap and k * view.px * abs(self.get("m")[0]) > 5:
            xs, ys = np.arange(self.c + 1) * k - W / 2, np.arange(self.r + 1) * k - H / 2
            p = np.concatenate([np.stack([np.stack([xs, 0 * xs - H / 2], 1), np.stack([xs, 0 * xs + H / 2], 1)], 1),
                                np.stack([np.stack([0 * ys - W / 2, ys], 1), np.stack([0 * ys + W / 2, ys], 1)], 1)]).reshape(-1, 2)
            from .geom import skpath
            canvas.drawPath(skpath(p, bytes([M, L]) * (len(p) // 2)), skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=self.gap * k, Color=skia.ColorBLACK))


class Search:
    """What search() found. .path the cells of the route, .cost its length, .order cells as they were settled, .found the step at which
    the goal was reached (then the route is drawn, up to .T), .count(t) how many were settled by step t."""
    colors = ["#1A1A1A", "#4A525E", YELLOW, WHITE, GREEN, RED, "#3A2A20", "#4A3425", "#5A3E2A"] + color_gradient(["#1C758A", "#29ABCA", "#644172"], 40)

    def count(self, t): return int(min(max(t, 0), len(self.order)))


def search(grid, how="bfs", start=None, goal=None):
    """Look for a way through a grid of text rows: '#' wall, '.' or ' ' open, 2-9 slow ground (its cost), S and G the ends (default: corners).
    how: "bfs", "dfs", "dijkstra", "astar" (knows the distance to the goal), "greedy" (only cares about it). One cell is settled per step.
    Colors: yellow is the frontier, blue to purple the settled cells by distance, white the route."""
    G = [list(r) for r in (grid.strip("\n").split("\n") if isinstance(grid, str) else grid)]
    R, C = len(G), max(map(len, G))
    G = [r + ["#"] * (C - len(r)) for r in G]
    find = lambda ch: next(((r, c) for r in range(R) for c in range(C) if G[r][c] == ch), None)
    free = [(r, c) for r in range(R) for c in range(C) if G[r][c] != "#"]
    start, goal = start or find("S") or free[0], goal or find("G") or free[-1]
    cost = lambda p: float(G[p[0]][p[1]]) if G[p[0]][p[1]].isdigit() else 1.0
    far = lambda p: abs(p[0] - goal[0]) + abs(p[1] - goal[1])
    rank = {"bfs": lambda d, p, k: k, "dfs": lambda d, p, k: -k, "dijkstra": lambda d, p, k: d, "astar": lambda d, p, k: d + far(p) * 1.0001, "greedy": lambda d, p, k: far(p)}
    if how not in rank:
        raise ValueError(f"search: how={how!r}; use {', '.join(rank)}")
    base = np.array([[1 if x == "#" else 6 + min(int(x) - 2, 6) // 3 if x.isdigit() and x > "1" else 0 for x in r] for r in G], np.uint8)
    base[start], base[goal] = 4, 5
    seen, back, done, order, k = {start: 0.0}, {}, set(), [], 0
    heap, now, states = [(0, 0, start)], base.copy(), []
    states.append(now.copy())
    while heap:
        _, _, p = heapq.heappop(heap)
        if p in done:
            continue
        done.add(p)
        order.append(p)
        now[p] = 9
        for q in ((p[0], p[1] + 1), (p[0] + 1, p[1]), (p[0], p[1] - 1), (p[0] - 1, p[1])):
            if 0 <= q[0] < R and 0 <= q[1] < C and G[q[0]][q[1]] != "#" and q not in done:
                d = seen[p] + cost(q)
                if q not in seen or how == "dfs" or d < seen[q] and how in ("dijkstra", "astar"):
                    seen[q], back[q] = d, p
                    k += 1
                    heapq.heappush(heap, (rank[how](d, q, k), k, q))
                    now[q] = 2
        now[start], now[goal] = 4, 5
        states.append(now.copy())
        if p == goal:
            break
    out = Search()
    out.order, out.dist, out.found, out.start, out.goal, out.path, out.cost = order, seen, len(order), start, goal, [], None
    F = np.stack(states)
    top = max(seen[p] for p in order) or 1.0
    shade = np.zeros((R, C), np.uint8)
    for p in order:
        shade[p] = 9 + int(39.9 * seen[p] / top)
    F = np.where(F == 9, shade[None], F)
    if goal in done:
        p, path = goal, [goal]
        while p != start:
            p = back[p]
            path.append(p)
        out.path, out.cost = path[::-1], sum(cost(p) for p in path[:-1])
        extra = [F[-1].copy()]
        for p in out.path[1:-1]:
            f = extra[-1].copy()
            f[p] = 3
            extra.append(f)
        F = np.concatenate([F, np.stack(extra[1:])]) if len(extra) > 1 else F
    out.frames, out.T, out.n = F, len(F) - 1, len(order)
    return out


def maze(cols=31, rows=15, loops=0.06, seed=0):
    """A random maze as text rows for search(), S top left and G bottom right. loops: how many extra openings (0: one way only)."""
    r = np.random.default_rng(seed)
    cols, rows = cols | 1, rows | 1
    g = np.ones((rows, cols), bool)
    todo = [(1, 1)]
    g[1, 1] = False
    while todo:
        y, x = todo[-1]
        near = [(y + a, x + b) for a, b in ((0, 2), (2, 0), (0, -2), (-2, 0)) if 0 < y + a < rows and 0 < x + b < cols and g[y + a, x + b]]
        if not near:
            todo.pop()
            continue
        v, u = near[r.integers(len(near))]
        g[v, u] = g[(y + v) // 2, (x + u) // 2] = False
        todo.append((v, u))
    for y in range(1, rows - 1):
        for x in range(1, cols - 1):
            if g[y, x] and (y + x) % 2 and r.random() < loops:
                g[y, x] = False
    T = [["#" if w else "." for w in row] for row in g]
    T[1][1], T[-2][-2] = "S", "G"
    return ["".join(x) for x in T]


def evolve(f, start, n):
    """n steps of any rule on a grid: f(array) -> the next array. Returns (n + 1, rows, columns) for Board."""
    a = [np.asarray(start)]
    for _ in range(n):
        a.append(np.asarray(f(a[-1])))
    return np.stack(a)


def life(start, n=100, wrap=True):
    """Conway's Game of Life from an array, rows of text ('#' or 'O' alive), or a (rows, columns) size for a random start."""
    if isinstance(start, str) or isinstance(start, (list, tuple)) and isinstance(start[0], str):
        rows = start.strip("\n").split("\n") if isinstance(start, str) else start
        start = np.array([[x in "#O" for x in r.ljust(max(map(len, rows)))] for r in rows])
    elif isinstance(start, tuple):
        start = np.random.default_rng(0).random(start) < 0.3

    def step(a):
        b = a if wrap else np.pad(a, 1)
        n8 = sum(np.roll(b, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j)
        return (n8 if wrap else n8[1:-1, 1:-1]) + a * 10
    return evolve(lambda a: np.isin(step(a), (3, 12, 13)).astype(int), np.asarray(start).astype(int), n)


def rule(number, n=60, start=None):
    """An elementary cellular automaton (rule 30, 90, 110): frames that fill in row by row, one per step."""
    w = 2 * n + 1
    a = np.zeros((n + 1, w), int)
    a[0] = np.eye(1, w, n, dtype=int)[0] if start is None else start
    for k in range(n):
        p = np.pad(a[k], 1)
        a[k + 1] = (number >> (4 * p[:-2] + 2 * p[1:-1] + p[2:])) & 1
    return np.stack([np.where(np.arange(n + 1)[:, None] <= k, a, 0) for k in range(n + 1)])


def bits(x, n=None, digest=None):
    """The bits of a number (n of them), a text, or its hash: bits(13, 8), bits("hi"), bits("hi", digest="sha256").reshape(16, 16)."""
    if isinstance(x, (int, np.integer)):
        return np.array([x >> k & 1 for k in range((n or max(int(x).bit_length(), 1)) - 1, -1, -1)])
    b = x if isinstance(x, bytes) else str(x).encode()
    return np.unpackbits(np.frombuffer(getattr(hashlib, digest)(b).digest() if digest else b, np.uint8)).astype(int)


# ================================================================ chance
class Bars(Live):
    """A distribution that answers to trackers: Bars(lambda: p(x()), labels=["a", "b"]). numbers: decimals to write on top ("%" for percent).
    y_max fixes the scale (default: the largest value now). .top(i) is a point above bar i. origin: the middle of the base line."""

    def __init__(self, f, labels=None, width=8.0, height=3.5, y_max=1.0, color=(BLUE, TEAL), numbers=None, origin=1.5 * DOWN, gap=0.25, font_size=40):
        self.f, self.o, self.w, self.h, self.y_max = f, pt(origin), width, height, y_max
        n = len(np.asarray(f() if callable(f) else f, float))
        hues = [rgb(c) for c in color] if isinstance(color, list) and len(color) == n else [rgb(c) for c in color_gradient(color, n)] if isinstance(color, (list, tuple)) else [rgb(color)] * n
        w = width / n
        self.names = [(x if isinstance(x, Mob) else _label(x, font_size)).set_max_width(0.95 * w) for x in labels or ()]
        for i, m in enumerate(self.names):
            _on_line(m.move_to(self.o + [(i + 0.5) * w - width / 2, 0, 0]), self.o[1] - 0.16 - 0.007 * font_size)

        def draw():
            v = self.now_values()
            h = np.maximum(v / (self.y_max or max(v.max(), 1e-9)) * height, 0.0)
            x = self.o[0] - width / 2 + np.arange(n) * w
            out = Group(*[Rectangle(w * (1 - gap), max(float(b), 1e-3), color=c, stroke_width=0, fill_opacity=0.9).move_to((a + w / 2, self.o[1] + b / 2, 0)) for a, b, c in zip(x, h, hues)],
                        Line(self.o - [width / 2, 0, 0], self.o + [width / 2, 0, 0], color=GREY_B, stroke_width=2), *[m.copy() for m in self.names])
            if numbers is not None:
                from .shapes import _number
                fs = min(40, 60 * w)
                for a, b, z in zip(x, h, v):
                    out.add((_number(100 * z, 0, fs, unit="%") if numbers == "%" else _number(z, numbers, fs)).move_to((a + w / 2, self.o[1] + b + 0.28, 0)))
            return out
        super().__init__(draw)

    def now_values(self): return np.asarray(self.f() if callable(self.f) else self.f, float)

    def top(self, i):
        v = self.now_values()
        return self._out(self.o + [(i + 0.5) * self.w / len(v) - self.w / 2, v[i] / (self.y_max or v.max()) * self.h, 0])


class Pile(Live):
    """Samples land one by one and pile up: Pile(np.random.default_rng(1).normal(size=5000), t), t = how many have landed. The pile grows
    until it reaches `height`, then shrinks to fit, so you see it settle. Whole numbers get a column each; else bins= is a count or the edges.
    .curve(p) is what's expected after as many samples: p is a density f(x), or one probability per column. .x(v) is the point at value v.
    block: the height of one sample while there's room. drops: how many are in the air (0: none). origin: the middle of the base line."""

    def __init__(self, values, t, bins=None, width=11.0, height=5.0, origin=2.8 * DOWN, color=BLUE, block=None, drops=3, labels=None, font_size=36, when=None, dots=False, drops_color=None):
        v, self.drops_color = np.asarray(values, float), drops_color
        self.v, self.t, self.w, self.h, self.o, self.drops, self.dots, self.hue = v, t, width, height, pt(origin), drops, dots, rgb(color)
        whole = bins is None and np.allclose(v, np.round(v)) and np.ptp(v) <= 60
        self.edges = np.arange(v.min() - 0.5, v.max() + 1) if whole else np.asarray(bins, float) if np.ndim(bins) else np.linspace(*_round_out(v), (bins or 40) + 1)
        n = self.n = len(self.edges) - 1
        self.idx = np.clip(np.searchsorted(self.edges, v, "right") - 1, 0, n - 1)
        self.bw, self.block = width / n, block or min(0.35, 0.9 * width / n if whole else 0.12)
        self.when = np.arange(1, len(v) + 1, dtype=float) if when is None else np.asarray(when, float)
        ticks = list(labels) if labels is not None else [_nice(x) for x in (self.edges[1:] + self.edges[:-1]) / 2] if whole else None
        self.names = Group()
        if ticks:
            skip = max(1, math.ceil(0.5 / self.bw)) if labels is None else 1
            for i, x in enumerate(ticks):
                if x is not None and i % skip == 0:
                    self.names.add((x if isinstance(x, Mob) else _label(x, font_size)).set_max_width(0.95 * self.bw * skip).move_to(self.x(i, True)))
                    _on_line(self.names.subs[-1], self.o[1] - 0.16 - 0.007 * font_size)
        elif ticks is None:
            step = 10 ** math.floor(math.log10(np.ptp(self.edges))) * (1 if np.ptp(self.edges) / 10 ** math.floor(math.log10(np.ptp(self.edges))) > 4 else 0.5)
            for x in np.arange(math.ceil(self.edges[0] / step - 1e-9), math.floor(self.edges[-1] / step + 1e-9) + 1) * step:
                self.names.add(Tex(_nice(x), font_size=font_size).move_to(self.x(x)).set_y(self.o[1] - 0.15, UP))
        super().__init__(self._draw)

    def x(self, v, column=False):
        """The point on the base line at value v (or in the middle of column number v)."""
        u = (v + 0.5) / self.n if column else (v - self.edges[0]) / (self.edges[-1] - self.edges[0])
        return self.o + np.array([(u - 0.5) * self.w, 0, 0])

    def landed(self, t=None):
        """How many have landed in each column."""
        return np.bincount(self.idx[:np.searchsorted(self.when, _read(self.t) if t is None else t, "right")], minlength=self.n)

    def unit(self, c): return min(self.block, self.h / max(c.max(), 1))

    def _air(self, t, c, u):
        """Where the samples still falling are."""
        k = int(np.searchsorted(self.when, t, "right"))
        if not self.drops:
            return np.zeros((0, 2))
        F = max(self.drops, 0.03 * t)
        i = np.arange(k, min(k + int(F) + 1, len(self.v)))
        e = 1 - (self.when[i] - t) / F
        i, e = i[e > 0], e[e > 0]
        top = self.o[1] + self.h + 0.6
        rest = self.o[1] + (c[self.idx[i]] + 0.5) * u
        return np.stack([self.o[0] + ((self.idx[i] + 0.5) / self.n - 0.5) * self.w, top - (top - rest) * e ** 2], 1)

    def _back(self): return []

    def _draw(self):
        t = _read(self.t)
        c = self.landed(t)
        u, x0 = self.unit(c), self.o[0] - self.w / 2 + np.arange(self.n) * self.bw
        g, r = min(0.08 * self.bw, 0.04), min(u, self.bw) * 0.46
        out = Group(*self._back())
        if u > 0.07 and c.sum() < 1500:                          # still countable: one block each
            i, j = np.repeat(np.arange(self.n), c), np.concatenate([np.arange(k) for k in c]) if c.sum() else np.zeros(0, int)
            if len(i) and self.dots:
                out.add(_spots(np.stack([x0[i] + self.bw / 2, self.o[1] + (j + 0.5) * u], 1), r, self.hue))
            elif len(i):
                out.add(Shape(_rects(x0[i] + g, self.o[1] + j * u + 0.012, x0[i] + self.bw - g, self.o[1] + (j + 1) * u - 0.012), color=self.hue, stroke_width=0, fill_opacity=0.9))
        else:
            k = np.flatnonzero(c)
            out.add(Shape(_rects(x0[k] + g, self.o[1] + 0 * k, x0[k] + self.bw - g, self.o[1] + c[k] * u), color=self.hue, stroke_width=0, fill_opacity=0.9))
        a = self._air(t, c, u)
        if len(a):
            out.add(_spots(a, max(min(r, 0.09), 0.05), rgb(YELLOW if self.drops_color is None else self.drops_color)))
        return out.add(Line(self.o - [self.w / 2, 0, 0], self.o + [self.w / 2, 0, 0], color=GREY_B, stroke_width=2), *[m.copy() for m in self.names])

    def curve(self, p, color=YELLOW, stroke_width=3.5, **kw):
        def build():
            c = self.landed()
            k = c.sum() * self.unit(c)
            if callable(p):
                x = np.linspace(self.edges[0], self.edges[-1], 300)
                y = np.asarray(p(x), float) * (self.edges[1] - self.edges[0]) * k
                q = np.stack([self.o[0] + ((x - x[0]) / (x[-1] - x[0]) - 0.5) * self.w, self.o[1] + y], 1)
                return Shape(Geom.line(q), color=color, stroke_width=stroke_width, **kw)
            x = self.o[0] - self.w / 2 + np.arange(self.n + 1) * self.bw
            y = self.o[1] + np.asarray(p, float) * k
            return Shape(Geom.line(np.stack([np.repeat(x, 2)[1:-1], np.repeat(y, 2)], 1)), color=color, stroke_width=stroke_width, **kw)
        return live(build)


def _spots(p, r, color):
    m = Shape(Geom(np.repeat(p, 2, 0) + np.tile([[0, 0], [1e-4, 0]], (len(p), 1)), bytes([M, L]) * len(p)), color=color, stroke_width=r * 200)
    m.s["cap"] = 1.0
    return m


def _round_out(v):
    a, b = np.percentile(v, [0.05, 99.95])
    k = 10 ** math.floor(math.log10(max(b - a, 1e-9))) / 2
    return math.floor(a / k) * k, math.ceil(b / k) * k


class Galton(Pile):
    """Balls bounce through rows of pegs, left or right each time (p = chance of right), and pile up below: Galton(10, 400, t), t = balls let
    go. .values are the columns, .curve(..) the expected pile, .odds the exact binomial probabilities."""

    def __init__(self, rows=10, n=400, t=0, p=0.5, width=8.0, height=2.6, origin=3.3 * DOWN, pegs=3.6, seed=0, flight=5.0, **kw):
        turns = np.random.default_rng(seed).random((n, rows)) < p
        self.at_ = np.concatenate([np.zeros((n, 1)), np.cumsum(turns, 1)], 1) - np.arange(rows + 1) / 2      # in columns from the middle
        self.rows, self.pegs, self.peg, start = rows, pegs, None, np.arange(n, dtype=float)
        self.flight = np.maximum(flight, 0.05 * start)
        self.odds = np.array([math.comb(rows, k) * p ** k * (1 - p) ** (rows - k) for k in range(rows + 1)])
        super().__init__(turns.sum(1), t, np.arange(-0.5, rows + 1), width, height, origin, when=start + self.flight, dots=True, labels=kw.pop("labels", []), **kw)
        dy = pegs / rows
        q = [(self.o[0] + (k - r / 2) * self.bw, self.o[1] + height + 0.3 + pegs - (r + 0.5) * dy) for r in range(rows) for k in range(r + 1)]
        self.peg = _spots(np.array(q), 0.045, rgb(GREY_B))
        self._memo = None

    def _back(self): return [self.peg.copy()] if self.peg else []

    def _air(self, t, c, u):
        i = np.flatnonzero((self.when > t) & (np.arange(len(self.v)) < t))
        e = (t - i) / self.flight[i] * (self.rows + 2)           # one unit per row, the last two to fall to the pile
        r = np.minimum(e.astype(int), self.rows)
        f, dy = e - r, self.pegs / self.rows
        y0 = self.o[1] + self.h + 0.3 + self.pegs
        a, b = self.at_[i, np.maximum(r - 1, 0)], self.at_[i, r]
        x = a + (b - a) * np.minimum(f, 1)
        y = y0 - (r - 0.5) * dy - np.where(r > 0, dy * f * f - 0.28 * dy * 4 * f * (1 - f), dy * f - 0.5 * dy) + 0.09
        last = r == self.rows
        rest = self.o[1] + (c[self.idx[i]] + 0.5) * u
        top = y0 - (self.rows - 0.5) * dy + 0.09
        y = np.where(last, top - (top - rest) * (f / 2) ** 2, y)
        return np.stack([self.o[0] + x * self.bw, y], 1)


class Split(Group):
    """A unit square cut by chance: column i is as wide as prior[i], and inside it piece j is as tall as given[i][j], so areas are joint
    probabilities. Split([.1, .9], [[.9, .1], [.2, .8]], names=["ill", "well"], parts=["+", "-"]). .animate.set(prior=, given=) moves the cuts,
    .animate.keep(0) fades all but outcome 0, .animate.given(0) then stretches what's left into a whole square: Bayes' rule.
    sq[i, j] is a piece, .area(i, j) its probability, .posterior(j) the answer. given may be just the chances of the first outcome."""

    def __init__(self, prior, given, size=5.0, names=(), parts=(), colors=(BLUE, RED, GREEN, YELLOW), font_size=42, buff=0.03):
        self.frame_, self.buff, self.state = Rectangle(size, size, stroke_width=0, fill_opacity=0.001, color=BLACK), buff, None
        self.p, self.q = self._clean(prior, given)
        n, m = self.q.shape
        colors = list(colors) if len(colors) >= n else [rgb(c) for c in color_gradient(colors, n)]
        self.cells = [[Rectangle(1, 1, color=interpolate_color(BLACK, colors[i], 1 - 0.62 * j / max(m - 1, 1)), fill_opacity=1, stroke_width=0) for j in range(m)] for i in range(n)]
        self.names = [_word(x, font_size, color=c).set_backstroke(BLACK, 6) for x, c in zip(names, colors)]
        self.parts = [[_word(x, font_size).set_backstroke(BLACK, 5) for x in parts] for _ in range(n)] if parts else []
        super().__init__(self.frame_, *[c for col in self.cells for c in col], *self.names, *[x for col in self.parts for x in col])
        self._lay()

    @staticmethod
    def _clean(prior, given):
        p, q = np.asarray(prior, float), np.asarray(given, float)
        p = np.array([p, 1 - p]) if p.ndim == 0 else p
        q = np.stack([q, 1 - q], 1) if q.ndim == 1 else q
        if abs(p.sum() - 1) > 1e-6 or np.abs(q.sum(1) - 1).max() > 1e-6 or len(p) != len(q):
            raise ValueError("Split: prior and every row of given must add up to 1, one row per column")
        return p, q

    def _lay(self):
        x0, y0, x1, y1 = self.frame_.bbox()
        W, H = x1 - x0, y1 - y0
        k = self.state[1] if self.state else None
        p = self.posterior(k) if self.state and self.state[0] == "given" else self.p
        xs = np.r_[0, np.cumsum(p)]
        for i, col in enumerate(self.cells):
            ys = 1 - np.r_[0, np.cumsum(self.q[i])]
            for j, m in enumerate(col):
                a, b, c, d = xs[i], xs[i + 1], ys[j + 1], ys[j]
                if self.state and self.state[0] == "given":
                    c, d = (0, 1) if j == k else (0, 0) if j > k else (1, 1)
                g = min(self.buff / 2, 0.45 * (b - a) * W, 0.45 * (d - c) * H)
                m.put("m", (max((b - a) * W - 2 * g, 1e-4), 0.0, 0.0, max((d - c) * H - 2 * g, 1e-4), x0 + (a + b) / 2 * W, y0 + (c + d) / 2 * H))
                m.put("op", 1.0 if k is None or j == k else 0.0 if self.state[0] == "given" else 0.12)
                if self.parts:
                    t = self.parts[i][j]
                    t.move_to((x0 + (a + b) / 2 * W, y0 + (c + d) / 2 * H, 0))
                    t.set_opacity(m.get("op") if (b - a) * W > t.get_width() + 0.1 and (d - c) * H > t.get_height() + 0.1 else 0.0)
        X, gap = [x0 + (xs[i] + xs[i + 1]) / 2 * W for i in range(len(self.names))], 0.25
        for _ in range(8):                                       # narrow columns: names step apart
            for i in range(len(X) - 1):
                need = (self.names[i].get_width() + self.names[i + 1].get_width()) / 2 + gap - (X[i + 1] - X[i])
                if need > 0:
                    X[i], X[i + 1] = X[i] - need / 2, X[i + 1] + need / 2
        for x, t in zip(X, self.names):
            _on_line(t.set_x(x), y1 + 0.24)
        return self

    def set(self, prior=None, given=None):
        self.p, self.q = self._clean(self.p if prior is None else prior, self.q if given is None else given)
        return self._lay()

    def keep(self, j):
        self.state = None if j is None else ("keep", j)
        return self._lay()

    def given(self, j):
        self.state = None if j is None else ("given", j)
        return self._lay()

    def __getitem__(self, ij): return self.cells[ij[0]][ij[1]] if isinstance(ij, tuple) else Group(*self.cells[ij])
    def area(self, i, j): return float(self.p[i] * self.q[i, j])

    def posterior(self, j):
        a = self.p * self.q[:, j]
        return a / a.sum()


PIPS = {1: [4], 2: [2, 6], 3: [2, 4, 6], 4: [0, 2, 6, 8], 5: [0, 2, 4, 6, 8], 6: [0, 2, 3, 5, 6, 8]}


def Die(value=6, size=1.0, color="#F4F0E6", pip="#1A1A1A"):
    """A die showing 1-6. Give it a function and it stays live: Die(lambda: rolls[int(t())])."""
    if callable(value):
        return live(lambda: Die(int(value()), size, color, pip))
    if value not in PIPS:
        raise ValueError(f"Die({value!r}): a die shows 1 to 6")
    return Group(RoundedRectangle(size, size, 0.16 * size, color=color, stroke_width=0, fill_opacity=1),
                 *[Dot(((k % 3 - 1) * 0.27 * size, (1 - k // 3) * 0.27 * size, 0), radius=0.09 * size, color=pip) for k in PIPS[value]])


class Coin(Live):
    """Coin("H") or Coin("T"). s.play(coin.toss("T")) throws it up and it lands on that side."""

    def __init__(self, side="H", radius=0.5, faces=("H", "T"), colors=("#E1A158", "#9FB4C0")):
        self.a, self.y = ValueTracker(0.0 if side == faces[0] else math.pi), ValueTracker(0.0)
        self.faces = faces
        text = [_label(f, 96 * radius, color=BLACK).set_max_width(1.3 * radius) for f in faces]

        def draw():
            c = math.cos(self.a())
            k = 0 if c > 0 else 1
            g = Group(Circle(radius, color=interpolate_color(colors[k], WHITE, 0.45), fill_color=colors[k], fill_opacity=1, stroke_width=3), text[k].copy())
            return g.stretch(max(abs(c), 0.03), 1, about_point=ORIGIN).shift((0, self.y(), 0))
        super().__init__(draw)

    @own_time
    def toss(self, side="H", height=1.6, turns=3, run_time=1.0):
        a = self.a.s["v"]
        goal = a + TAU * turns + (0 if (math.cos(a) > 0) == (side == self.faces[0]) else math.pi)
        return AnimationGroup(self.a.to(goal, run_time=run_time, rate_func=linear), self.y.to(height, run_time=run_time, rate_func=lambda u: 4 * u * (1 - u)))


def Card(name=None, height=1.7):
    """A playing card: Card("Qh"), Card("10s"); Card() is face down. Suits: s h d c."""
    w = height * 0.7
    if name is not None and (len(name) < 2 or name[-1].lower() not in "shdc"):
        raise ValueError(f"Card({name!r}): write the rank, then s, h, d or c: Card('Qh'), Card('10s')")
    if name is None:
        return Group(RoundedRectangle(w, height, 0.08 * height, color=WHITE, stroke_width=1.5, fill_color=BLUE_E, fill_opacity=1),
                     RoundedRectangle(w * 0.84, height * 0.88, 0.05 * height, color=GREY_A, stroke_width=1.5))
    suit = {"s": R"\spadesuit", "h": R"\heartsuit", "d": R"\diamondsuit", "c": R"\clubsuit"}[name[-1].lower()]
    c = "#C8332B" if name[-1].lower() in "hd" else "#1A1A1A"
    face = RoundedRectangle(w, height, 0.08 * height, color=GREY_B, stroke_width=1, fill_color="#F7F4EC", fill_opacity=1)
    big = Tex(suit, font_size=56 * height, color=c)[0]
    rim = max((q for q, _ in big.get("geom").contours()), key=lambda q: np.ptp(q[:, 0]))      # the outer edge: hearts are solid
    big = Shape(Geom.line(rim, True), color=c, stroke_width=0, fill_opacity=1).set_height(0.42 * height).move_to((0.05 * height, -0.13 * height, 0))
    n = Text(name[:-1].upper(), font_size=26 * height, color=c)
    return Group(face, big, n.move_to((-w / 2 + 0.09 * height + n.get_width() / 2, height / 2 - 0.09 * height - n.get_height() / 2, 0)))


class Spinner(Group):
    """A wheel with sectors as large as their chances: sp = Spinner([.5, .3, .2], labels=["a", "b", "c"]); s.play(sp.spin(2)) stops in sector 2."""

    def __init__(self, weights, labels=(), radius=2.0, colors=(BLUE, "#B5524A", GREEN, "#C78D46", "#715582", TEAL), font_size=48, seed=0):
        w = np.asarray(weights, float) / np.sum(weights)
        self.ends, self.rng, self.now_ = np.r_[0, np.cumsum(w)] * TAU, np.random.default_rng(seed), 0.0
        self.wheel, r = Group(), radius
        for i, (a, b) in enumerate(zip(self.ends, self.ends[1:])):
            self.wheel.add(Sector(TAU / 4 - b, b - a, r, color=colors[i % len(colors)]).set_stroke(BLACK, 2))
            if i < len(labels):
                m = TAU / 4 - (a + b) / 2
                self.wheel.add(_label(labels[i], font_size).move_to((0.64 * r * math.cos(m), 0.64 * r * math.sin(m), 0)))
        self.wheel.add(Circle(r, color=WHITE, stroke_width=2))
        self.tip = Shape(Geom.line([(-0.16, r + 0.34), (0.16, r + 0.34), (0, r - 0.08)], True), color=YELLOW, fill_opacity=1, stroke_width=0)
        super().__init__(self.wheel, self.tip)

    @own_time
    def spin(self, k, turns=4, run_time=3.0, **kw):
        a, b = self.ends[k], self.ends[k + 1]
        goal = a + (b - a) * self.rng.uniform(0.2, 0.8)
        d = TAU * turns + (goal - self.now_) % TAU
        self.now_ = goal
        rim = self.wheel.subs[-1]
        return Rotate(self.wheel, d, about_point=rim.get_center(), run_time=run_time, rate_func=kw.pop("rate_func", lambda u: 1 - (1 - u) ** 3), **kw)


# ================================================================ machines
class Machine(Group):
    """A finite automaton: Machine({("even", "0"): "even", ("even", "1"): "odd", ..}, accept="even"). The first state is the start.
    .run("1101") is the list of states it passes through, .accepts(word) the verdict, .read(word, t) draws it reading (t = symbols read).
    layout as in Network, or {name: (x, y)}; m[state] is a state's node."""

    def __init__(self, rules, accept=(), start=None, layout="circle", radius=0.62, color=BLUE, font_size=40, **kw):
        self.rules = {(a, str(x)): b for (a, x), b in rules.items()}
        names = list(dict.fromkeys(s for (a, _), b in rules.items() for s in (a, b)))
        self.accept = set(accept) if isinstance(accept, (list, tuple, set)) else {accept}
        self.start = start if start is not None else names[0]
        pairs = {frozenset((a, b)) for (a, _), b in rules.items()}
        if layout == "circle" and (len(names) < 3 or len(names) == 3 and frozenset((names[0], names[2])) not in pairs):
            layout = {n: ((i - (len(names) - 1) / 2) * 3.8, 0) for i, n in enumerate(names)}
        labels = {}
        for (a, x), b in self.rules.items():
            labels.setdefault((a, b), []).append(x)
        big = max(_label(n, font_size).get_width() for n in names) / 2 + 0.18
        self.net = Network([(a, b, ", ".join(xs)) for (a, b), xs in labels.items() if a != b], nodes=names, layout=layout, directed=True, radius=max(radius, big), shape="circle",
                           color=color, font_size=font_size, **kw)
        for t in self.net.tags:
            t.scale(font_size / 26 * 0.95)
        self.net._put_tags()
        for t in self.net.tags:                                  # a little more air from the arcs
            (a, b), c = t.ends, t.get_center()[:2]
            p, q = self.net[a].at(), self.net[b].at()
            off = c - p - (q - p) * ((c - p) @ (q - p)) / max((q - p) @ (q - p), 1e-9)
            t.shift(pt(off / max(np.hypot(*off), 1e-9) * 0.12))
        self.extra, self.loops = Group(), {}
        mid = self.net.nodes.get_center()
        for (a, b), xs in labels.items():
            if a == b:
                n = self.net[a]
                r, up = n.half[0], 1 if n.at()[1] >= mid[1] - 1e-6 else -1
                c = pt(n.at())
                p, q = (c + r * np.array([math.cos(w), up * math.sin(w), 0]) for w in (TAU / 4 + 0.42, TAU / 4 - 0.42))
                loop = Arrow(p, q, buff=0.03, path_arc=-4.6 * up, color=GREY_B, thickness=2.5)
                self.loops[a] = _arc_pts(p, q, -4.6 * up) - n.at()
                self.extra.add(loop, _label(", ".join(xs), font_size * 0.95).next_to(loop, up * UP, 0.12))
        for a in self.accept:
            self.extra.add(Circle(self.net[a].half[0] - 0.09, arc_center=self.net[a].at(), color=color, stroke_width=2))
        n = self.net[self.start]
        self.extra.add(Arrow(pt(n.at()) + (n.half[0] + 0.85) * LEFT, pt(n.at()) + n.half[0] * LEFT, buff=0.04, color=GREY_B, thickness=2.5))
        super().__init__(self.net, self.extra)

    def __getitem__(self, i): return self.net[i]

    def run(self, word):
        s = [self.start]
        for x in word:
            if (s[-1], str(x)) not in self.rules:
                raise KeyError(f"Machine: no rule for {x!r} in state {s[-1]!r}")
            s.append(self.rules[s[-1], str(x)])
        return s

    def accepts(self, word): return self.run(word)[-1] in self.accept

    def read(self, word, t, at=3.0 * DOWN, size=0.8, color=YELLOW):
        """The word on a tape, read left to right, and a light moving from state to state."""
        S, n = self.run(word), len(word)
        syms = [Tex(Rf"\text{{{x}}}", font_size=46 * size / 0.8) for x in word]
        o = pt(at) - [(n - 1) / 2 * size, 0, 0]

        def draw():
            x = min(max(_read(t), 0.0), float(n))
            k = min(int(x + 1e-9), n)
            e = smooth(min(max((x - k) * 1.6 - 0.3, 0.0), 1.0))
            out = Group()
            for i, m in enumerate(syms):
                p, on = o + [i * size, 0, 0], i == k and x > k + 1e-6
                out.add(Rectangle(size, size, color=color if on else GREY_C, stroke_width=3 if on else 1.5, fill_color=color, fill_opacity=0.2 if on else 0.001).move_to(p),
                        m.copy().move_to(p).set_opacity(0.3 if i < k else 1.0))
            a, b = S[k], S[min(k + 1, n)]
            here, p = self.net[a].body.get_width() / 2, None
            if e and a != b:
                c = _arc_pts(self.net[a].at(), self.net[b].at(), self.net.arcs[self.net._edge_i(a, b)])
                r = here / np.hypot(*np.diff(c, axis=0).T).sum()
                p = Geom.line(c).at(r + (1 - 2 * r) * e)
            elif e:
                p = self.net[a].at() + Geom.line(self.loops[a]).at(e) * here / self.net[a].half[0]
            glow = [Circle(here, arc_center=pt(self.net[s].at()), color=color, stroke_width=5, fill_opacity=0.18, opacity=w) for s, w in ((a, 1 - e), (b, e)) if w > 0.02]
            return out.add(*glow, *([Dot(pt(p), radius=0.13, color=color)] if 0 < e < 1 else []))
        return live(draw)


class MatProduct(Live):
    """A times B worked out in front of you: t = how many entries are done, row by row. The row and column in play are boxed and their products
    add up on the line below. MatProduct([[1, 2], [3, 4]], [[5, 6], [7, 8]], t). .C is the answer."""

    def __init__(self, A, B, t, font_size=52, gap=0.9, origin=0.6 * UP, colors=(BLUE, "#FF862F", YELLOW), work=True):
        A, B = np.atleast_2d(np.asarray(A)), np.asarray(B)
        B = B[:, None] if B.ndim == 1 else B
        if A.shape[1] != B.shape[0]:
            raise ValueError(f"MatProduct: {A.shape} times {B.shape} does not fit")
        self.C = C = A @ B
        num = lambda v, c=WHITE: Tex(_nice(float(v)), font_size=font_size, color=c)
        k = font_size / 48
        sx = max(num(v).get_width() for X in (A, B, C) for v in X.ravel()) + 0.55 * k
        sy, x, spots, frame = 0.85 * k, 0.0, [], Group()
        for X in (A, B, C):
            r, c = X.shape
            P = np.array([[(x + (j + 0.5) * sx, ((r - 1) / 2 - i) * sy, 0) for j in range(c)] for i in range(r)])
            for sd in (0, 1):
                e, h, w = x - 0.08 + sd * (c * sx + 0.16), r * sy / 2 + 0.08, 0.16 * (1 if sd == 0 else -1)
                frame.add(Shape(Geom.line([(e + w, h), (e, h), (e, -h), (e + w, -h)]), stroke_width=3))
            spots.append(P)
            x += c * sx + gap * (1.0 if X is not B else 1.0)
            if X is B:
                frame.add(Tex("=", font_size=font_size).move_to((x - gap / 2, 0, 0)))
        shift = pt(origin) - [(x - gap) / 2, 0, 0]
        spots, frame = [P + shift for P in spots], frame.shift(shift)
        nums = [[num(v, c).move_to(p) for v, p in zip(X.ravel(), P.reshape(-1, 3))] for X, P, c in zip((A, B, C), spots, (colors[0], colors[1], WHITE))]
        n, m, q = A.shape[0], A.shape[1], B.shape[1]
        low = shift[1] - max(A.shape[0], B.shape[0]) * sy / 2 - 0.9
        s = lambda v: _nice(float(v)) if v >= 0 else f"({_nice(float(v))})"
        lines = {}

        def line(i, j):
            if (i, j) not in lines:
                eq = Group()
                for a in range(m):
                    eq.add(Group(*([Tex("+", font_size=font_size)] if a else []), Tex(s(A[i, a]), font_size=font_size, color=colors[0]), Tex(R"\cdot", font_size=font_size),
                                 Tex(s(B[a, j]), font_size=font_size, color=colors[1])).arrange(RIGHT, 0.16))
                eq.add(Group(Tex("=", font_size=font_size), Tex(_nice(float(C[i, j])), font_size=font_size, color=colors[2])).arrange(RIGHT, 0.2))
                lines[i, j] = eq.arrange(RIGHT, 0.2).move_to((shift[0] + (x - gap) / 2, low, 0))
            return lines[i, j]

        def draw():
            u = min(max(_read(t), 0.0), float(n * q))
            k = min(int(u + 1e-9), n * q)
            f = u - k
            out = Group(frame.copy(), *[z.copy() for z in nums[0] + nums[1]], *[nums[2][z].copy() for z in range(k)])
            if k >= n * q or (u <= 1e-9):
                return out
            i, j = divmod(k, q)
            g = smooth(min(f / 0.2, 1.0))
            pi, pj = divmod(max(k - 1, 0), q)
            row, col = spots[0][pi].mean(0) + (spots[0][i].mean(0) - spots[0][pi].mean(0)) * g, spots[1][:, pj].mean(0) + (spots[1][:, j].mean(0) - spots[1][:, pj].mean(0)) * g
            out.add(RoundedRectangle(m * sx - 0.06, sy - 0.08, 0.1, color=colors[2], stroke_width=3).move_to(row), RoundedRectangle(sx - 0.1, m * sy - 0.04, 0.1, color=colors[2], stroke_width=3).move_to(col))
            done = (f - 0.2) / 0.55 * m
            eq = line(i, j)
            for a in range(m):
                w = min(max(done - a, 0.0), 1.0)
                if w > 0:
                    if work:
                        out.add(eq[a].copy().set_opacity(w))
                    if w < 1 or a == m - 1 and f < 0.75:
                        out.add(*[Rectangle(sx * 0.9, sy * 0.84, color=colors[2], stroke_width=0, fill_opacity=0.28).move_to(z) for z in (spots[0][i, a], spots[1][a, j])])
            w = smooth(min(max((f - 0.75) / 0.2, 0.0), 1.0))
            if w > 0:
                out.add(*([eq[m].copy().set_opacity(w)] if work else []), nums[2][k].copy().set_color(colors[2]).set_opacity(w))
            return out
        super().__init__(draw)


# ================================================================ networks that learn
class Net:
    """What train() returns: weights at every step kept. net(x, y, t) for two inputs (arrays welcome, so Field(net, t, axes=ax) works), or
    net(x, t) for one; .out(X, t) for rows of inputs; .loss(t); .layers(x, t) every activation; .W(t), .b(t)."""

    def _k(self, t):
        s = np.interp(min(max(t, 0), self.T), self.ts, np.arange(len(self.ts)))
        i = min(int(s), len(self.ts) - 2)
        return i, s - i

    def _mix(self, H, t):
        i, e = self._k(t)
        return [a + (b - a) * e for a, b in zip(H[i], H[i + 1])]

    def W(self, t): return self._mix(self._w, t)
    def b(self, t): return self._mix(self._b, t)
    def loss(self, t): return np.interp(t, self.ts, self.losses)

    def layers(self, x, t):
        return _forward(self.W(t), self.b(t), np.asarray(x, float), self.kind)

    def out(self, X, t): return self.layers(X, t)[-1]

    def __call__(self, *a):
        *x, t = a
        x = np.broadcast_arrays(*[np.asarray(z, float) for z in x])
        y = self.out(np.stack(x, -1), t)
        return y[..., 0] if y.shape[-1] == 1 else y


def _forward(W, B, x, kind):
    out = [x]
    for k, (w, b) in enumerate(zip(W, B)):
        z = out[-1] @ w + b
        if k < len(W) - 1:
            z = np.tanh(z)
        elif kind == "class":
            z = np.exp(z - z.max(-1, keepdims=True))
            z = z / z.sum(-1, keepdims=True)
        elif kind == "yes":
            z = 1 / (1 + np.exp(-np.clip(z, -40, 40)))
        out.append(z)
    return out


def train(X, y, hidden=(8, 8), steps=2000, rate=0.02, seed=0, frames=300):
    """Teach a small network and keep the whole history: t counts training steps. X (n, d); y of 0s and 1s (it learns the chance of 1), of
    0..k-1 (one output each), or real numbers (it fits them). hidden: sizes of the tanh layers."""
    X, y = np.asarray(X, float), np.asarray(y)
    X = X[:, None] if X.ndim == 1 else X
    whole = np.issubdtype(y.dtype, np.integer) or y.dtype == bool
    kind = "yes" if whole and y.max() <= 1 else "class" if whole else "real"
    Y = np.eye(int(y.max()) + 1)[y] if kind == "class" else y.reshape(len(X), -1).astype(float)
    r, sizes = np.random.default_rng(seed), [X.shape[1], *hidden, Y.shape[1]]
    W = [r.normal(0, math.sqrt(1 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
    B = [r.normal(0, 0.5, b) if k < len(sizes) - 2 else np.zeros(b) for k, b in enumerate(sizes[1:])]
    P, m, v = W + B, [0 * p for p in W + B], [0 * p for p in W + B]
    keep = np.unique(np.round(steps * np.linspace(0, 1, frames) ** 1.6).astype(int))   # more of them early, when it moves fast
    net, n = Net(), len(X)
    net.ts, net._w, net._b, net.losses, net.sizes, net.kind, net.T, net.X, net.y = keep.astype(float), [], [], [], sizes, kind, float(steps), X, y
    want = set(keep.tolist())
    for k in range(steps + 1):
        A = _forward(P[:len(W)], P[len(W):], X, kind)
        if k in want:
            p = np.clip(A[-1], 1e-9, 1 - 1e-9) if kind != "real" else A[-1]
            net.losses.append(float({"yes": lambda: -(Y * np.log(p) + (1 - Y) * np.log(1 - p)).mean(), "class": lambda: -(Y * np.log(p)).sum(1).mean(), "real": lambda: ((p - Y) ** 2).mean()}[kind]()))
            net._w.append([p.copy() for p in P[:len(W)]])
            net._b.append([p.copy() for p in P[len(W):]])
        d, g = (A[-1] - Y) / n, [None] * len(P)
        for i in range(len(W) - 1, -1, -1):
            g[i], g[len(W) + i] = A[i].T @ d, d.sum(0)
            if i:
                d = (d @ P[i].T) * (1 - A[i] ** 2)
        for i, q in enumerate(g):                                # Adam
            m[i], v[i] = 0.9 * m[i] + 0.1 * q, 0.999 * v[i] + 0.001 * q * q
            P[i] = P[i] - rate * (m[i] / (1 - 0.9 ** (k + 1))) / (np.sqrt(v[i] / (1 - 0.999 ** (k + 1))) + 1e-8)
    net.grad = g
    return net


class Neurons(Live):
    """A network as circles and lines. Neurons(net, t, x=lambda: (a(), b())) lights the activations for that input; Neurons([3, 5, 2]) is
    just the drawing (weights= a list of arrays, x= activations per layer, optional). Lines: blue positive, red negative, wider when larger.
    .at(layer, k) is a neuron's place. More than `most` in a layer are cut short with dots."""

    def __init__(self, net, t=0, x=None, width=6.0, height=4.5, radius=0.24, origin=ORIGIN, weights=None, most=10, colors=(BLUE, RED), labels=None, font_size=36):
        sizes = net.sizes if isinstance(net, Net) else list(net)
        o, n = pt(origin), len(sizes)
        r = np.random.default_rng(0)
        W0 = [np.asarray(w, float) for w in weights] if weights is not None else None if isinstance(net, Net) else [r.normal(0, 0.8, (a, b)) for a, b in zip(sizes, sizes[1:])]
        show = [min(s, most) for s in sizes]
        gap = min(height / max(max(show) - 1, 1), 1.1)
        radius = min(radius, 0.42 * gap)
        self.places = [np.array([(o[0] + width * (l / max(n - 1, 1) - 0.5), o[1] + ((k - 1) / 2 - i) * gap, 0) for i in range(k)]) for l, k in enumerate(show)]
        tags = [_label(s, font_size).next_to(self.places[l][i], LEFT if l == 0 else RIGHT, radius + 0.15) for l, col in (labels or {}).items() for i, s in enumerate(col)]
        ax = lambda l: self.places[l][:, :2]

        def draw():
            T = _read(t)
            W = W0 if W0 is not None else net.W(T)
            A = None if x is None else net.layers(np.asarray(x() if callable(x) else x, float), T) if isinstance(net, Net) else (x() if callable(x) else x)
            out, bins = Group(), {}
            for l, w in enumerate(W):
                w = w[:show[l], :show[l + 1]]
                k = np.clip(np.abs(w) / max(1.2, np.abs(w).max()), 0, 1)
                p, q = np.repeat(ax(l), show[l + 1], 0), np.tile(ax(l + 1), (show[l], 1))
                for z, s, a, b in zip((k.ravel() * 5.99).astype(int), w.ravel() > 0, p, q):
                    bins.setdefault((z, bool(s)), []).append((a, b))
            for (z, s), seg in sorted(bins.items()):
                out.add(Shape(Geom.multiline(seg), color=colors[0] if s else colors[1], stroke_width=0.6 + 0.75 * z, opacity=0.18 + 0.15 * z))
            for l, P in enumerate(self.places):
                for i, p in enumerate(P):
                    a = None if A is None else float(np.ravel(A[l])[i])
                    lit = 0.0 if a is None else min(abs(a), 1.0)
                    out.add(Circle(radius, arc_center=p, color=WHITE, stroke_width=2, fill_color=interpolate_color(BLACK, WHITE if a is None or a >= 0 else colors[1], lit), fill_opacity=1))
                if show[l] < sizes[l]:
                    out.add(Tex(R"\vdots", font_size=40).move_to(P[-1] + (radius + 0.4) * DOWN))
            return out.add(*[m.copy() for m in tags])
        super().__init__(draw)

    def at(self, layer, k): return self._out(self.places[layer][k])


# ================================================================ self-check: python -m ltk.play
def _check():
    import time
    t0 = time.time()

    def bubble(a):
        for i in range(len(a)):
            for j in range(len(a) - 1 - i):
                if a[j] > a[j + 1]:
                    a[j], a[j + 1] = a[j + 1], a[j]

    def merge(a, lo=0, hi=None):
        hi = len(a) if hi is None else hi
        if hi - lo < 2:
            return
        m = (lo + hi) // 2
        merge(a, lo, m), merge(a, m, hi)
        x, y, k = a[lo:m], a[m:hi], lo
        while x and y:
            a[k] = x.pop(0) if x[0] <= y[0] else y.pop(0)
            k += 1
        for v in x + y:
            a[k] = v
            k += 1

    def find(a, goal):
        lo, hi = 0, len(a) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if a[mid] == goal:
                return mid
            lo, hi = (mid + 1, hi) if a[mid] < goal else (lo, mid - 1)
    v = np.random.default_rng(1).permutation(24).tolist()
    inv = sum(v[i] > v[j] for i in range(24) for j in range(i + 1, 24))
    b = Run(bubble, v)
    assert b.compares(b.T) == 24 * 23 // 2 and b.moves(b.T) == inv and b.steps[-1]["vals"] == sorted(v), (b.moves(b.T), inv)
    m = Run(merge, v)
    assert all(b.compares(b.when(k)) == k for k in range(b.compares(b.T) + 1))
    assert m.steps[-1]["vals"] == sorted(v) and m.compares(m.T) <= 24 * math.ceil(math.log2(24)) and m.moves(m.T) <= 24 * 4 + 16
    f = Run(find, list(range(0, 64, 2)), 46, watch="lo hi mid")
    assert f.result == 23 and f.steps[-1]["vars"]["mid"] == 23 and f.compares(f.T) <= 2 * 6
    # searches: the shortest way, and what each knows
    g = maze(41, 21, 0.1, seed=3)
    R = {h: search(g, h) for h in ("bfs", "dijkstra", "astar", "dfs", "greedy")}
    assert R["bfs"].cost == R["dijkstra"].cost == R["astar"].cost <= min(R["dfs"].cost, R["greedy"].cost) and R["astar"].n <= R["bfs"].n
    assert all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(R["bfs"].path, R["bfs"].path[1:]))
    w = search(["S9G", "...", "###"], "dijkstra")
    assert w.cost == 4 and search(["S9G", "...", "###"], "bfs").cost == 10 and search(["S#G"]).path == []
    glider = np.zeros((12, 12), int)
    glider[[0, 1, 2, 2, 2], [1, 2, 0, 1, 2]] = 1
    assert (life(glider, 4)[4] == np.roll(glider, (1, 1), (0, 1))).all()
    assert (rule(90, 32)[-1][16].sum(), rule(90, 32)[-1][31].sum()) == (2, 32) and rule(30, 5)[-1][3].sum() == 6
    assert bits(13, 8).tolist() == [0, 0, 0, 0, 1, 1, 0, 1] and bits("abc", digest="sha256")[:8].tolist() == bits(0xBA, 8).tolist()
    # chance
    G = Galton(12, 20000, 0)
    n = G.landed(1e9)
    assert n.sum() == 20000 and ((n - 20000 * G.odds) ** 2 / (20000 * G.odds)).sum() < 32.9          # chi-squared, 12 degrees, 0.1%
    x = np.random.default_rng(0).normal(size=4000)
    P = Pile(x, 4000, bins=np.linspace(-4, 4, 41))
    assert P.landed().sum() == 4000 and P.landed(10).sum() == 10 and abs(P.landed()[20:25].sum() / 4000 - 0.3413) < 0.03
    s = Split(0.01, [0.9, 0.09])
    assert abs(s.posterior(0)[0] - 0.009 / (0.009 + 0.0891)) < 1e-12 and abs(sum(s.area(i, j) for i in (0, 1) for j in (0, 1)) - 1) < 1e-12
    k = s[1, 0].bbox()
    assert abs((k[2] - k[0] + s.buff) * (k[3] - k[1] + s.buff) / 25 - s.area(1, 0)) < 1e-6
    # machines
    M3 = Machine({(str(a), str(x)): str((2 * a + x) % 3) for a in range(3) for x in (0, 1)}, accept="0")
    assert all(M3.accepts(f"{i:b}") == (i % 3 == 0) for i in range(1, 60))
    assert (MatProduct([[1, 2], [3, 4]], [[5, 6], [7, 8]], 0).C == [[19, 22], [43, 50]]).all()
    # learning: gradients are right, and it separates a ring from its middle
    r = np.random.default_rng(2)
    X = r.normal(size=(200, 2))
    y = (np.hypot(*X.T) > 1.1).astype(int)
    net = train(X, y, steps=0)
    h, d, W, B = 1e-5, [], net._w[0], net._b[0]
    for e in (h, -h):
        U = [w.copy() for w in W]
        U[0][1, 3] += e
        p = _forward(U, B, X, "yes")[-1][:, 0]
        d.append(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
    assert abs((d[0] - d[1]) / (2 * h) - net.grad[0][1, 3]) < 1e-7
    net = train(X, y, steps=1500)
    assert ((net(*X.T, 1500) > .5) == y).mean() > 0.97 and net.loss(1500) < 0.1 * net.loss(0)
    print(f"play ok ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    _check()
