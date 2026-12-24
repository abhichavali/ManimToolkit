"""Things with a body, so that a number has something to be about: line drawings of everyday objects, a crowd whose people sort, stack and change
color, money in piles, scales, a tank, a dial, a clock, a lamp. Anything that takes a value takes a ValueTracker or a function too."""
import math

import numpy as np

from .anim import own_time
from .geom import C, Geom, L, M, Z, apply, inv, skpath
from .mob import (BLACK, BLUE, CLOCK, DEG, DOWN, GOLD, GREY_B, GREY_D, INF, ORIGIN, PI, TAU, UP, WHITE, YELLOW, Group, Live, ValueTracker, interpolate_color, linear, pt, rgb, smooth)
from .shapes import Arc, Circle, Dot, GlowDot, Line, Polyline, Rectangle, Tex, Text
from .sim import _Clocked

__all__ = ["Thing", "THINGS", "Crowd", "Coins", "Scales", "Tank", "Dial", "Clock", "Bulb", "Gear", "Keyboard", "wavelength", "kelvin"]

_c = lambda x, y, r: f"M{x - r} {y}a{r} {r} 0 1 0 {2 * r} 0a{r} {r} 0 1 0 {-2 * r} 0Z"
_gear = lambda n=8, a=6.6, b=9.2: "M" + "L".join(f"{12 + r * math.cos(q):.2f} {12 + r * math.sin(q):.2f}" for i in range(n) for r, d in ((a, -.33), (b, -.2), (b, .2), (a, .33))
                                              for q in [TAU * (i + d) / n]) + "Z"
_ray = lambda n, a, b: "".join(f"M{12 + a * math.cos(q):.2f} {12 + a * math.sin(q):.2f}L{12 + b * math.cos(q):.2f} {12 + b * math.sin(q):.2f}" for i in range(n) for q in [TAU * i / n])
_orbit = lambda deg, a=10.5, b=4: f"M{12 - a * math.cos(deg * DEG):.2f} {12 - a * math.sin(deg * DEG):.2f}" + "".join(
    f"a{a} {b} {deg} 1 0 {k * 2 * a * math.cos(deg * DEG):.2f} {k * 2 * a * math.sin(deg * DEG):.2f}" for k in (1, -1)) + "Z"
# Drawn for this toolkit on a 24 x 24 sheet, y down. "*" in front: filled solid. "-": filled black, to cover what is behind it.
THINGS = {
    "person": [_c(12, 6.5, 4), "M4 22v-1.5a6.5 6.5 0 0 1 6.5-6.5h3a6.5 6.5 0 0 1 6.5 6.5v1.5Z"],
    "house": ["M5 10V21H19V10", "M2.5 11.5L12 3L21.5 11.5", "M10 21V15H14V21"],
    "building": ["M5 22V3H19V22Z", "M8.5 7h2M13.5 7h2M8.5 11h2M13.5 11h2M8.5 15h2M13.5 15h2M10.5 22v-3.5h3V22"],
    "phone": ["M8 2h8a2 2 0 0 1 2 2v16a2 2 0 0 1-2 2h-8a2 2 0 0 1-2-2v-16a2 2 0 0 1 2-2Z", "M10.5 19.5h3"],
    "laptop": ["M5 4.5h14a1 1 0 0 1 1 1v10.5H4V5.5a1 1 0 0 1 1-1Z", "M4 16L1.8 19.5H22.2L20 16"],
    "server": ["M4 3h16v5H4Z", "M4 9.5h16v5H4Z", "M4 16h16v5H4Z", "M10 5.5h7M10 12h7M10 18.5h7", "*" + _c(7, 5.5, .7), "*" + _c(7, 12, .7), "*" + _c(7, 18.5, .7)],
    "router": ["M3 14h18v5.5H3Z", "M7 14V6M17 14V6", "*" + _c(7, 16.8, .7), "*" + _c(10, 16.8, .7), "*" + _c(13, 16.8, .7)],
    "envelope": ["M3 6h18v12H3Z", "M3 6l9 7l9-7"],
    "lock": ["M5.5 11h13v10h-13Z", "M8 11V7.5a4 4 0 0 1 8 0V11", "*" + _c(12, 15.3, 1.2), "M12 15.5v2.5"],
    "key": [_c(7.5, 12, 4.5), "M12 12h10M18 12v3.5M21 12v3"],
    "bulb": ["M9 17.5c0-2.5-3.5-4-3.5-8.5a6.5 6.5 0 0 1 13 0c0 4.5-3.5 6-3.5 8.5Z", "M9.5 20h5M10.5 22.3h3"],
    "battery": ["M2.5 7h16.5v10H2.5Z", "M19 10h2.5v4H19", "*M4.5 9h4v6h-4Z", "*M10 9h4v6h-4Z"],
    "car": ["M2.5 16.5v-3.8l3.5-.9L8.8 7h6.7l3.3 4.7l2.7 1v3.8Z", "M7.5 11.5L9.7 8.5H14.8L17 11.5Z", "-" + _c(7.3, 16.5, 2.2), "-" + _c(17, 16.5, 2.2)],
    "boat": ["M3 16h18l-3 5H6Z", "M12 16V3l7 10.5h-7", "M12 6.5L6 13.5h6"],
    "rocket": ["M12 2c3.7 3 4.7 7 4.7 11v4H7.3v-4c0-4 1-8 4.7-11Z", _c(12, 9.5, 1.8), "M7.3 12L4 16v4l3.3-2M16.7 12L20 16v4l-3.3-2", "M10 19.5l2 3l2-3"],
    "satellite": ["M9 9h6v6H9Z", "M9 12H7.5M15 12h1.5", "M1.5 9.5h6v5h-6ZM4.5 9.5v5M16.5 9.5h6v5h-6ZM19.5 9.5v5", "M12 9V6.5", _c(12, 5, 1.5)],
    "antenna": ["M12 11v11M8.5 22h7", _c(12, 9.5, 1.5), "M8.3 13.2a5.2 5.2 0 0 1 0-7.4M15.7 5.8a5.2 5.2 0 0 1 0 7.4M5.5 16a9.2 9.2 0 0 1 0-13M18.5 3a9.2 9.2 0 0 1 0 13"],
    "tree": [_c(12, 8.5, 6.5), "M12 22V10M12 14l3-3M12 12.5l-2.5-2.5"],
    "leaf": ["M4 20C3 10 9 4 20 4c0 11-6 17-16 16Z", "M4 20L14 10M8.5 15.5v-4M11.5 12.5h3.5"],
    "fish": ["M2.5 12c4-6.5 10.5-6.5 14.5-1.5L21.5 7v10l-4.5-3.5C13 18.5 6.5 18.5 2.5 12Z", "*" + _c(7, 11, .8)],
    "cloud": ["M6.5 18.5a4.5 4.5 0 0 1-.3-9a6.2 6.2 0 0 1 11.8 1a4 4 0 0 1-.2 8Z"],
    "sun": [_c(12, 12, 4.5), _ray(8, 7, 10)],
    "moon": ["M14.5 3a9 9 0 1 0 6.5 12a7.5 7.5 0 0 1-6.5-12Z"],
    "drop": ["M12 2.5c3.5 4.8 6.2 8 6.2 11.5a6.2 6.2 0 0 1-12.4 0c0-3.5 2.7-6.7 6.2-11.5Z"],
    "flame": ["M12 2c1 4.5 5.5 6.5 5.5 12a5.5 5.5 0 0 1-11 0c0-2.7 1.4-4.3 2.2-6c.8 1 1.3 1.7 1.6 2.7C12 8.5 12.7 5.5 12 2Z", "M12 21.5a2.5 2.5 0 0 1-2.5-2.7c0-1.8 1.7-2.5 2.5-4.3c.8 1.8 2.5 2.5 2.5 4.3a2.5 2.5 0 0 1-2.5 2.7Z"],
    "heart": ["M12 20.5C5 15.5 3 12 3 8.7A4.7 4.7 0 0 1 12 7a4.7 4.7 0 0 1 9 1.7c0 3.3-2 6.8-9 11.8Z"],
    "eye": ["M1.5 12c3-5 6.5-7 10.5-7s7.5 2 10.5 7c-3 5-6.5 7-10.5 7s-7.5-2-10.5-7Z", _c(12, 12, 3.4), "*" + _c(12, 12, 1.4)],
    "ear": ["M6.5 10a5.5 5.5 0 0 1 11 0c0 3.5-2.8 4.5-3.3 7.2a3.4 3.4 0 0 1-6.5.8", "M9.5 10.5a2.5 2.5 0 0 1 5 0c0 2-2 2-2.2 4"],
    "flask": ["M9 3h6M10.2 3v6.5L4.8 19.5a1.2 1.2 0 0 0 1 1.7h12.4a1.2 1.2 0 0 0 1-1.7L13.8 9.5V3", "M7.2 15.2h9.6"],
    "magnet": ["M4.5 3v9a7.5 7.5 0 0 0 15 0V3h-4.7v9a2.8 2.8 0 0 1-5.6 0V3Z", "M4.5 7.5h4.7M14.8 7.5h4.7"],
    "book": ["M12 6C9 4 6 4 3 5v14c3-1 6-1 9 1c3-2 6-2 9-1V5c-3-1-6-1-9 1Z", "M12 6v14"],
    "camera": ["M3 8h4l2-3h6l2 3h4v11.5H3Z", _c(12, 13.2, 3.6)],
    "globe": [_c(12, 12, 9), "M3 12h18", "M12 3c5 5 5 13 0 18c-5-5-5-13 0-18Z"],
    "gear": [_gear(), _c(12, 12, 3)],
    "bell": ["M6 17V11a6 6 0 0 1 12 0v6l1.8 2.5H4.2Z", "M10.3 21.8h3.4", "M12 5V3"],
    "bag": ["M9 3.5h6l-1.7 4c4.2 2 6.4 5.5 6.4 9a4.7 4.7 0 0 1-4.7 4.7h-6a4.7 4.7 0 0 1-4.7-4.7c0-3.5 2.2-7 6.4-9Z", "M10.3 7.5h3.4"],
    "box": ["M12 3l8.5 4.5v9L12 21l-8.5-4.5v-9Z", "M3.5 7.5l8.5 4.5l8.5-4.5M12 12v9"],
    "cell": [_c(12, 12, 10), _c(13.5, 11, 3.6), "*" + _c(14.3, 10.5, 1.2), "M4.8 10c1.2-1.4 2.4 1.4 3.6 0M6 15.5c1.4 1.6 3 1.6 4.2 0", _c(16, 17.8, 1)],
    "bacterium": ["M8.5 7h7a5 5 0 0 1 0 10h-7a5 5 0 0 1 0-10Z", "M3.5 12c-1.2-1.6-1.6 1.6-2.8 0", "M9 7V4.6M12 7V4.6M15 7V4.6M9 17v2.4M12 17v2.4M15 17v2.4", "M7 12c.9-1.6 1.7 1.6 2.6 0s1.7 1.6 2.6 0s1.7 1.6 2.6 0s1.7 1.6 2.6 0"],
    "antibody": ["M10.8 22v-8.8L4.6 5.8l1.9-1.6L12 10.8l5.5-6.6l1.9 1.6l-6.2 7.4V22Z", "M2.6 7.8l4.6 5.5M21.4 7.8l-4.6 5.5"],
    "pill": ["M5.8 13.4L13.4 5.8a3.4 3.4 0 0 1 4.8 4.8L10.6 18.2a3.4 3.4 0 0 1-4.8-4.8Z", "M9.6 9.6l4.8 4.8"],
    "syringe": ["M9 6h6v11H9Z", "M12 17v5.5M12 6V2.5M9 2.5h6", "M9 9h2.5M9 11.5h2.5M9 14h2.5"],
    "atom": ["*" + _c(12, 12, 1.7), _orbit(0), _orbit(60), _orbit(120)],
    "thermometer": ["M10 13.5V5a2 2 0 0 1 4 0v8.5a4.6 4.6 0 1 1-4 0Z", "*" + _c(12, 17.5, 2.4), "M12 17.5V8"],
    "hourglass": ["M7.5 3v3.5c0 3 3.7 4 3.7 5.5s-3.7 2.5-3.7 5.5V21h9v-3.5c0-3-3.7-4-3.7-5.5s3.7-2.5 3.7-5.5V3Z", "M5.5 3h13M5.5 21h13"],
    "mountain": ["M1.5 20L9 6l4.6 8.2L16 10l6.5 10Z", "M6.5 10.7l2.5 1.6l2.3-2.2"],
    "factory": ["M3 21V10.5l6 4v-4l6 4V4h4v17Z", "M6 18h2.2M10.6 18h2.2M15.2 18h2.2"],
    "plane": ["M12 2c1 0 1.6 1.6 1.6 3.5v4L22 14.5v2l-8.4-2.5v4.5l2.4 2V22l-4-1l-4 1v-1.5l2.4-2V14L2 16.5v-2l8.4-5v-4C10.4 3.6 11 2 12 2Z"],
    "train": ["M5 4.5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2V16a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2Z", "M7.5 5.8h9v5.7h-9Z", "*" + _c(8.5, 14.8, 1), "*" + _c(15.5, 14.8, 1), "M8 18l-2.5 4M16 18l2.5 4M7 20h10"],
    "bicycle": [_c(5.5, 16, 4.2), _c(18.5, 16, 4.2), "M5.5 16l4-7.5h6L18.5 16M5.5 16H12l3.5-7.5M12 16L9.2 7.3M7.7 7.3h3M15.5 8.5l-.8-2.8h2.8"],
    "robot": ["M5 8h14v11.5H5Z", _c(9, 12.6, 1.6), _c(15, 12.6, 1.6), "M9 16.5h6M12 8V5.2", "*" + _c(12, 4.2, 1.1), "M5 12H3v4h2M19 12h2v4h-2"],
    "chip": ["M6 6h12v12H6Z", "M9.5 9.5h5v5h-5Z", "M9 6V3M12 6V3M15 6V3M9 18v3M12 18v3M15 18v3M6 9H3M6 12H3M6 15H3M18 9h3M18 12h3M18 15h3"],
    "database": ["M4.5 6c0-4 15-4 15 0V18c0 4-15 4-15 0Z", "M4.5 6c0 4 15 4 15 0M4.5 12c0 4 15 4 15 0"],
    "document": ["M6 2.5h8l4.5 4.5v14.5H6Z", "M14 2.5V7h4.5", "M9 11.5h6.5M9 14.5h6.5M9 17.5h4"],
    "microphone": ["M9 5.5a3 3 0 0 1 6 0v6a3 3 0 0 1-6 0Z", "M6 11v.5a6 6 0 0 0 12 0V11M12 17.5v4M8.5 21.5h7"],
    "speaker": ["M3 9h4l5.5-4.5v15L7 15H3Z", "M15.5 9a4 4 0 0 1 0 6M18 6.3a8 8 0 0 1 0 11.4"],
    "shield": ["M12 2.5l8 3v6c0 5-3.4 8.3-8 10c-4.6-1.7-8-5-8-10v-6Z"],
    "planet": [_c(12, 12, 5.5), "M7 14.3c-3 1.4-5.1 2.9-4.7 3.6c.6 1.2 6-.6 11.5-3.6s9.2-6.6 8.6-7.8c-.4-.8-2.6-.3-5.5.8"],
    "virus": [_c(12, 12, 5.5), _ray(10, 5.5, 8.5), "*" + _c(10.3, 10.8, .9), "*" + _c(13.8, 11.3, .9), "*" + _c(11.8, 14.2, .9)],
}


def Thing(name, color=WHITE, height=1.5, fill=None, stroke_width=2.5):
    """A line drawing of an everyday object: Thing("phone"), Thing("house", BLUE, fill=BLUE_E). THINGS lists the names. Pieces: thing[0]..."""
    from .maps import SVG
    if name not in THINGS:
        import difflib
        near = difflib.get_close_matches(name, THINGS, 3, 0.5)
        raise ValueError(f"no drawing called {name!r}{' (did you mean ' + ', '.join(near) + '?)' if near else ''}; there are {', '.join(THINGS)}. SVG(path data or file) takes your own")
    parts = THINGS[name]
    g = SVG("<svg>" + "".join(f'<path d="{p.lstrip("*-")}" fill="none" stroke="#fff"/>' for p in parts) + "</svg>", height=height, color=color, stroke_width=stroke_width)
    for p, m in zip(parts, g):
        if p[0] in "*-":
            m.set_fill(BLACK if p[0] == "-" else color, 1)
        elif p is parts[0] or name == "person":
            m.set_fill(fill or BLACK, 0 if fill is None else 1)
    return g.scale(height / g.get_height()).center()


# ---------- people
_BODY = None


def _body():
    """One person as an outline to be filled, 1 high and centered: (points, verbs)."""
    global _BODY
    if _BODY is None:
        q = np.linspace(0, TAU, 13)[:-1]
        head = np.stack([0.17 * np.cos(q), 0.31 + 0.17 * np.sin(q)], 1)
        a = np.linspace(0, PI, 9)
        body = np.concatenate([[[0.33, -0.5]], np.stack([0.33 * np.cos(a), -0.23 + 0.31 * np.sin(a)], 1), [[-0.33, -0.5]]])
        _BODY = np.concatenate([head, body]).astype(np.float32), bytes([M] + [L] * 11 + [Z] + [M] + [L] * 10 + [Z])
    return _BODY


class Crowd(_Clocked):
    """n people or dots in a block, each of whom you can follow. The methods are animations, and a crowd stays where the last one left it:
    s.play(crowd.sort(ill, color={True: RED})), crowd.stack(money, axes=ax), crowd.recolor(who, YELLOW), crowd.scatter(points), crowd.line_up().
    who: a mask, indices, or a function of the number. .at(i) is where someone stands, .block(label) a rectangle around a group."""

    def __init__(self, n=100, width=6.0, cols=None, color=BLUE, look="dot", size=0.72, height=None):
        super().__init__()
        if look not in ("dot", "person"):
            raise ValueError(f"look is 'dot' or 'person', not {look!r}")
        tall = 1.0 if look == "dot" else 1.35
        cols = cols or max(1, round(math.sqrt(n * width * tall / (height or width * 0.6))))
        self.n, self.look, self.d, self.tall, self.fat = n, look, width / cols, tall, size
        self.k = ValueTracker(0)
        self._clock(self.k)
        i = np.arange(n)
        rows = -(-n // cols)
        grid = np.stack([(i % cols - (cols - 1) / 2) * self.d, ((rows - 1) / 2 - i // cols) * self.d * tall], 1).astype(np.float32)
        colors = [rgb(color)] * n if isinstance(color, (str, tuple)) else [rgb(c) for c in color]
        if len(colors) != n:
            raise ValueError(f"{n} people, {len(colors)} colors")
        self.states, self.rows, self.groups = [(grid, np.array(colors, np.float32), np.zeros(n, np.float32))], rows, {}
        self._shape(self._around(grid), WHITE, 1.0, 0)

    def values(self): return float(self.k())

    def _around(self, p):
        a, b = p.min(0) - self.d / 2, p.max(0) + self.d / 2 * np.array([1, self.tall])
        g = Geom.rect(float(b[0] - a[0]), float(b[1] - a[1]))
        g.pts = g.pts + (a + b) / 2
        return g

    def _who(self, who):
        if callable(who):
            who = [bool(who(i)) for i in range(self.n)]
        w = np.asarray(who)
        if w.dtype == bool:
            if len(w) != self.n:
                raise ValueError(f"a mask of {len(w)} for {self.n} people")
            return w
        out = np.zeros(self.n, bool)
        out[w.astype(int)] = True
        return out

    def _next(self, p=None, c=None, run_time=2.0, lag=0.5, order=None):
        q, d, _ = self.states[-1]
        p, c = q if p is None else np.asarray(p, np.float32), d if c is None else c
        rank = np.argsort(np.argsort(order if order is not None else np.arange(self.n), kind="stable"), kind="stable") / max(self.n - 1, 1) * lag
        self.states.append((p, np.asarray(c, np.float32), rank.astype(np.float32)))
        if p is not q:
            self.put("geom", self._around(p))
        return self.k.to(len(self.states) - 1, run_time=run_time, rate_func=linear)

    def _colors(self, labels, color):
        c = self.states[-1][1].copy()
        for k, v in (color or {}).items():
            c[labels == k] = rgb(v)
        return c

    def _in(self, p):
        """Scene points as places in the crowd's own coordinates."""
        return apply(inv(self.get("m")), np.atleast_2d(np.asarray(p, float))[:, :2])

    # ---- animations
    @own_time
    def recolor(self, who, color, run_time=1.0):
        """These people take a color, one after another."""
        w, c = self._who(who), self.states[-1][1].copy()
        c[w] = rgb(color)
        return self._next(c=c, run_time=run_time)

    @own_time
    def sort(self, by, color=None, at=None, gap=None, order=None, run_time=2.0):
        """Everyone walks to their group. by: a label for each person (or a mask, or a function of the number); order: the labels from left to right;
        at: the centers, else the groups stand side by side in blocks as tall as the crowd was, so their widths compare."""
        labels = np.array([by(i) for i in range(self.n)]) if callable(by) else np.asarray(by)
        if len(labels) != self.n:
            raise ValueError(f"{len(labels)} labels for {self.n} people")
        names = list(order) if order is not None else sorted(set(labels.tolist()), key=lambda v: (v is not True and v != True, v) if labels.dtype == bool else v)  # noqa: E712
        groups = {k: np.flatnonzero(labels == k) for k in names}
        p, x, d, blocks = self.states[-1][0].copy(), 0.0, self.d, []
        for k, idx in groups.items():
            m = len(idx)
            rows = self.rows if at is None else max(1, round(math.sqrt(m / self.tall)))
            i, cols = np.arange(m), max(1, -(-m // rows))
            q = np.stack([i // rows * d, -(i % rows) * d * self.tall], 1) if at is None else np.stack([i % cols * d, -(i // cols) * d * self.tall], 1)
            blocks.append((idx, q, cols))
        if at is None:
            gap = d * 2 if gap is None else gap
            total = sum(c * d for _, _, c in blocks) + gap * (len(blocks) - 1)
            mid = self.states[0][0]
            x, top = float(mid[:, 0].min() + mid[:, 0].max()) / 2 - total / 2 + d / 2, float(mid[:, 1].max())
            for idx, q, c in blocks:
                p[idx] = q + [x, top]
                x += c * d + gap
        else:
            for (idx, q, c), center in zip(blocks, self._in([pt(a) for a in at])):
                if len(idx):
                    p[idx] = q - (q.min(0) + q.max(0)) / 2 + center
        self.groups = {k: idx for k, (idx, *_) in zip(names, blocks)}
        return self._next(p, self._colors(labels, color), run_time)

    @own_time
    def stack(self, values, axes=None, color=None, side=None, width=None, floor=None, run_time=2.5):
        """A histogram made of people: everyone stands in the column of their value (on these axes, or this number line, if given), one on top of the other. side: how many abreast."""
        v = np.asarray(values)
        names = sorted(set(v.tolist()))
        if axes is not None:
            q = self._in([axes.c2p(float(k), 0) if hasattr(axes, "c2p") else axes.n2p(float(k)) for k in names])
            xs, base = q[:, 0], float(q[0, 1])
        else:
            w, box = width or self.n and (np.ptp(self.states[0][0][:, 0]) + self.d), self.states[0][0]
            xs, base = (np.arange(len(names)) - (len(names) - 1) / 2) * w / len(names), float(box[:, 1].min()) - self.d / 2
        base = base if floor is None else float(self._in([(0, floor)])[0, 1])
        step = float(np.min(np.diff(xs))) if len(xs) > 1 else 6 * self.d
        side = side or max(1, int(step * 0.85 / self.d))
        p = self.states[-1][0].copy()
        for k, x in zip(names, xs):
            idx = np.flatnonzero(v == k)
            i = np.arange(len(idx))
            p[idx] = np.stack([x + (i % side - (side - 1) / 2) * self.d, base + (i // side + 0.5) * self.d * self.tall], 1)
        self.groups = {k: np.flatnonzero(v == k) for k in names}
        return self._next(p, self._colors(v, color), run_time, order=v)

    @own_time
    def scatter(self, points, run_time=2.0):
        """Everyone walks to a point of their own (n of them, in the scene)."""
        return self._next(self._in(points), None, run_time)

    @own_time
    def line_up(self, run_time=2.0):
        """Back to the block."""
        self.groups = {}
        return self._next(self.states[0][0], None, run_time)

    # ---- where
    def _now(self):
        u = min(max(self.values(), 0.0), len(self.states) - 1)
        j = min(int(u), len(self.states) - 2)
        if j < 0:
            return self.states[0][:2]
        (p, c, _), (q, d, lag) = self.states[j], self.states[j + 1]
        e = np.clip(((u - j) * (1 + lag.max()) - lag), 0, 1)[:, None]
        e = e * e * (3 - 2 * e)
        return p + (q - p) * e, c + (d - c) * e

    def at(self, i): return np.append(apply(self.get("m"), self._now()[0][i][None])[0], 0.0)

    def block(self, label=None, buff=0.08, **kw):
        """A rectangle around everyone (or a group of the last sort), where they'll stand after it: for a frame, or to put a label next to."""
        p = self.states[-1][0]
        if label is not None:
            if label not in self.groups:
                raise ValueError(f"no group {label!r}; the last sort made {', '.join(map(repr, self.groups)) or 'none'}")
            p = p[self.groups[label]]
        a, b = p.min(0) - [self.d / 2, self.d * self.tall / 2], p.max(0) + [self.d / 2, self.d * self.tall / 2]
        (x0, y0), (x1, y1) = apply(self.get("m"), np.array([a, b]))
        return Rectangle(x1 - x0 + 2 * buff, y1 - y0 + 2 * buff, **{"color": YELLOW, "stroke_width": 2, **kw}).move_to(((x0 + x1) / 2, (y0 + y1) / 2, 0))

    def paint(self, canvas, view):
        import skia
        p, c = self._now()
        keys, which = np.unique((c * 255).round().astype(np.int32) @ [65536, 256, 1], return_inverse=True)
        for k in range(len(keys)):
            i = np.flatnonzero(which == k)
            paint = skia.Paint(AntiAlias=True, Color4f=skia.Color4f(*[float(x) for x in c[i[0]]], 1.0))
            if self.look == "dot":
                paint.setStyle(skia.Paint.kStroke_Style)
                paint.setStrokeCap(skia.Paint.kRound_Cap)
                paint.setStrokeWidth(self.fat * self.d)
                q = np.repeat(p[i], 2, 0)
                q[1::2, 0] += 1e-4
                canvas.drawPath(skpath(q, bytes([M, L]) * len(i)), paint)
            else:
                body, verbs = _body()
                q = (body[None] * self.d * self.tall * self.fat * 1.25 + p[i][:, None]).reshape(-1, 2)
                canvas.drawPath(skpath(q, verbs * len(i)), paint)


def _val(x): return float(x() if callable(x) else x)


class Coins(_Clocked):
    """An amount of money as coins in stacks: Coins(x, per=10) follows a tracker, and the last coin may be a part of one. room: the largest amount
    it has to hold (its box is made for that, and its lower left corner stays put)."""

    def __init__(self, amount, per=10, room=None, width=0.9, thick=0.16, gap=0.14, color=GOLD):
        super().__init__()
        self._clock(amount if callable(amount) else (lambda: amount))
        self.per, self.w, self.h, self.gap, self.color = per, width, thick, gap, color
        most = room or max(_val(amount), 1)
        stacks = math.ceil(most / per)
        W, H = stacks * (width + gap) - gap, thick * min(per, math.ceil(most))
        self.corner = -W / 2, -H / 2
        self._shape(Geom.rect(W, H), WHITE, 1.0, 0)

    def paint(self, canvas, view):
        import skia
        v, (x0, y0), w, h = max(self.values(), 0.0), self.corner, self.w, self.h
        face, edge = rgb(self.color), rgb(interpolate_color(self.color, BLACK, 0.55))
        fill, line = (skia.Paint(AntiAlias=True, Color4f=skia.Color4f(*c, 1.0)) for c in (face, edge))
        n = min(int(math.ceil(v - 1e-9)), 4000)
        for i in range(n):
            part = min(1.0, v - i)
            x, y = x0 + i // self.per * (w + self.gap), y0 + i % self.per * h
            r = 0.35 * h
            canvas.drawRoundRect(skia.Rect.MakeLTRB(x, y, x + w, y + h * part), r, min(r, h * part / 2), line)
            canvas.drawRoundRect(skia.Rect.MakeLTRB(x + 0.012, y + 0.012, x + w - 0.012, y + max(h * part - 0.012, 0.013)), r, min(r, h * part / 2), fill)
            for k in range(1, 8):          # the milled edge
                u = x + w * (0.5 + 0.46 * math.sin((k - 4) / 4 * PI / 2))
                canvas.drawRect(skia.Rect.MakeLTRB(u - 0.006, y + 0.2 * h, u + 0.006, y + max(0.8 * h * part, 0.2 * h)), line)


class Scales(Live):
    """A balance that leans to the heavier side: Scales(a, b), with numbers, trackers or functions. sc.hold(0, boxes) stands something on the left pan, where it
    rides along; sc.pan(1) is the middle of the right one. soft: how big a difference counts as a lot."""

    def __init__(self, left=1.0, right=1.0, width=4.4, height=2.8, color=GREY_B, soft=None, most=16 * DEG):
        self.w, self.h = width, height
        size = soft or max(abs(_val(left)), abs(_val(right)), 1e-9)
        self.lean = lambda: most * math.tanh(1.6 * (_val(left) - _val(right)) / size)

        def draw():
            a, top, g = self.lean(), np.array([0, height / 2, 0]), Group()
            for k in (0, 1):
                e, p = self._end(k, a), self._pan(k, a)
                r = 0.24 * width
                g.add(Line(e, p + [-r, 0, 0], color=color, stroke_width=1.5), Line(e, p + [r, 0, 0], color=color, stroke_width=1.5),
                      Polyline([p + [r * math.cos(q), 0.16 * r * 2 * math.sin(q), 0] for q in np.linspace(-PI, 0, 24)] + [p + [-r, 0, 0]], color=WHITE, stroke_width=2.5))
            return g.add(Line((0, -height / 2, 0), top, color=color, stroke_width=4), Line((-0.6, -height / 2, 0), (0.6, -height / 2, 0), color=color, stroke_width=4),
                         Line(self._end(0, a), self._end(1, a), color=WHITE, stroke_width=4), Dot(top, 0.08, color=WHITE))
        super().__init__(draw)

    def _end(self, k, a):
        s = -1 if k == 0 else 1
        return np.array([s * self.w / 2 * math.cos(a), self.h / 2 + s * self.w / 2 * math.sin(a), 0.0])

    def _pan(self, k, a): return self._end(k, a) + [0, -0.62 * self.h, 0]
    def pan(self, k): return self._out(self._pan(k, self.lean()))

    def hold(self, k, mob):
        """Stand something on a pan (0 left, 1 right). It goes up and down with it from now on, and can still be faded, moved or changed."""
        level = self._out(self._pan(k, 0.0))
        mob.move_to(level, DOWN)
        ride = lambda m: m.shift(self.pan(k) - level)
        ride.drawing = True  # it adds, so it must not also run while the scene is being built
        mob.upd.append([CLOCK.scene.t, INF, ride])
        CLOCK.scene._updating(mob)
        return mob


class Tank(Live):
    """A container filled to a level between 0 and 1 (a number, tracker or function). .surface() is the middle of the water's surface."""

    def __init__(self, level=0.5, width=2.0, height=3.0, color=BLUE, wall=WHITE):
        self.f = lambda: (min(max(_val(level), 0.0), 1.0) - 0.5) * height
        w, h = width / 2, height / 2

        def draw():
            y = self.f()
            g = Group(Rectangle(width, max(y + h, 1e-3), color=color, fill_color=color, fill_opacity=0.45, stroke_width=0).move_to((0, -h, 0), DOWN))
            if y > -h + 1e-3:
                g.add(Line((-w, y, 0), (w, y, 0), color=interpolate_color(color, WHITE, 0.4), stroke_width=3))
            return g.add(Polyline([(-w, h, 0), (-w, -h, 0), (w, -h, 0), (w, h, 0)], color=wall, stroke_width=3))
        super().__init__(draw)

    def surface(self): return self._out(np.array([0, self.f(), 0]))


class Dial(Live):
    """A gauge with a needle: Dial(x, 0, 100, label="%"). hot: a value from which the scale is red."""

    def __init__(self, value, lo=0.0, hi=1.0, radius=1.2, label=None, hot=None, color=WHITE, ticks=5):
        turn = lambda v: (225 - 270 * min(max((v - lo) / (hi - lo), 0), 1)) * DEG
        name = None if label is None else label if not isinstance(label, str) else Text(label, font_size=30 * radius)
        ring = [Arc(turn(hi if hot is None else hot), turn(lo) - turn(hi if hot is None else hot), radius=radius, color=GREY_B, stroke_width=3)]
        if hot is not None:
            ring.append(Arc(turn(hi), turn(hot) - turn(hi), radius=radius, color="#FC6255", stroke_width=5))
        for i in range(ticks):
            v = lo + (hi - lo) * i / (ticks - 1)
            q = np.array([math.cos(turn(v)), math.sin(turn(v)), 0])
            ring += [Line(0.88 * radius * q, radius * q, color=GREY_B, stroke_width=2), Tex(f"{v:g}", font_size=26 * radius, color=GREY_B).move_to(1.24 * radius * q)]
        if name is not None:
            ring.append(name.move_to((0, -0.55 * radius, 0)))

        def draw():
            q = turn(_val(value))
            d, n = np.array([math.cos(q), math.sin(q), 0]), np.array([-math.sin(q), math.cos(q), 0])
            return Group(*[m.copy() for m in ring], Polyline([0.05 * radius * n, 0.82 * radius * d, -0.05 * radius * n, 0.05 * radius * n], color=color, fill_color=color, fill_opacity=1, stroke_width=1),
                         Dot(ORIGIN, 0.08 * radius, color=color))
        super().__init__(draw)


class Clock(Live):
    """A clock face at an hour: Clock(9.5), Clock(tracker); it goes round by itself with Clock(lambda: 12 * now())."""

    def __init__(self, hours=0.0, radius=1.0, color=WHITE, marks=12):
        face = [Circle(radius, color=color, stroke_width=3)]
        for i in range(marks):
            q = np.array([math.sin(TAU * i / marks), math.cos(TAU * i / marks), 0])
            face.append(Line((0.8 if i % max(marks // 4, 1) == 0 else 0.88) * radius * q, 0.95 * radius * q, color=GREY_B, stroke_width=2))

        def draw():
            h = _val(hours)
            hand = lambda turns, k, w: Line(ORIGIN, k * radius * np.array([math.sin(TAU * turns), math.cos(TAU * turns), 0]), color=color, stroke_width=w)
            return Group(*[m.copy() for m in face], hand(h / 12, 0.5, 6), hand(h, 0.78, 3.5), Dot(ORIGIN, 0.05 * radius, color=color))
        super().__init__(draw)


class Bulb(Live):
    """A lamp that shines as brightly as a value between 0 and 1: Bulb(on) with a tracker or function, or Bulb(1)."""

    def __init__(self, on=1.0, height=1.5, color=YELLOW):
        body = Thing("bulb", height=height)

        def draw():
            v = min(max(_val(on), 0.0), 1.0)
            glass = body.copy()
            glass[0].set_fill(interpolate_color(GREY_D, color, v), 0.15 + 0.75 * v)
            glass[0].set_stroke(interpolate_color(WHITE, color, v), 2.5)
            return Group(GlowDot((0, 0.15 * height, 0), color=color, radius=1.5 * height, opacity=0.85 * v), glass) if v > 0.01 else Group(glass)
        super().__init__(draw)


# ---------- self-check: python -m ltk.props
class Gear(Live):
    """A toothed wheel, turned by a tracker, a number or a function (radians). g.mate(24, angle=0) is another wheel, with 24 teeth, that meshes with
    it on that side and is driven by it: slower or faster by the ratio of the teeth, and the other way round. size is the length of a tooth's share of the rim."""

    def __init__(self, teeth=12, turn=0.0, size=0.4, color=BLUE, at=ORIGIN, mark=True):
        self.teeth, self.turn, self.size, self.at = teeth, turn, size, pt(at)
        self.radius = teeth * size / TAU
        r, h = self.radius, size / 3.4
        q = np.concatenate([(k + np.array([-0.27, -0.13, 0.13, 0.27])) for k in range(teeth)]) * TAU / teeth
        rad = np.tile([r - h, r + 0.85 * h, r + 0.85 * h, r - h], teeth)

        def draw():
            a = _val(turn)
            P = np.stack([rad * np.cos(q + a), rad * np.sin(q + a), 0 * q], 1) + self.at
            arm = np.array([math.cos(a), math.sin(a), 0])
            return Group(Polyline([*P, P[0]], color=color, stroke_width=2.5, fill_color=interpolate_color(color, BLACK, 0.65), fill_opacity=1),
                         Circle(max(0.12 * r, 0.06), color=color, stroke_width=2.5, fill_color=BLACK, fill_opacity=1).move_to(self.at),
                         *([Dot(self.at + 0.62 * r * arm, radius=max(0.05, 0.07 * r), color=WHITE)] if mark else []))
        super().__init__(draw)

    def mate(self, teeth, angle=0.0, color=None, **kw):
        at = apply(self.get("m"), self.at[None, :2])[0]
        d = self.radius + teeth * self.size / TAU
        n, turn = self.teeth, self.turn
        # where the two touch, a tooth of one faces a gap of the other
        other = lambda: angle + PI - (PI - (angle - _val(turn)) * n) / teeth
        return Gear(teeth, other, self.size, color or YELLOW, (at[0] + d * math.cos(angle), at[1] + d * math.sin(angle), 0), **kw)


class Keyboard(Group):
    """Piano keys: Keyboard("C4", 2) is two octaves from middle C. k.press("C4", "E4", "G4") is an animation, k.release() another; k["A4"] is a key and
    k.freq("A4") = 440 its pitch, for Sound([k.freq(n) for n in chord])."""
    NOTES = "C C# D D# E F F# G G# A A# B".split()

    def __init__(self, start="C4", octaves=1, width=8.0, labels=False):
        first = self._number(start)
        while "#" in self.NOTES[first % 12]:
            first -= 1
        ns = list(range(first, first + 12 * octaves + 1))
        white = [n for n in ns if "#" not in self.NOTES[n % 12]]
        w = width / len(white)
        self.keys, self.held = {}, set()
        for i, n in enumerate(white):
            self.keys[n] = Rectangle(w, 4.6 * w, color="#000000", stroke_width=2, fill_color="#EEEEEE", fill_opacity=1).move_to(((i + 0.5) * w - width / 2, 0, 0))
        for n in ns:
            if n not in self.keys and n < ns[-1]:
                self.keys[n] = Rectangle(0.58 * w, 2.9 * w, color="#000000", stroke_width=2, fill_color="#181818", fill_opacity=1).move_to((self.keys[n - 1].get_right()[0], 0.85 * w, 0))
        super().__init__(*[self.keys[n] for n in white], *[self.keys[n] for n in ns if n in self.keys and n not in white])
        if labels:
            self.add(*[Text(self.NOTES[n % 12], font_size=60 * w, color="#000000").move_to(self.keys[n].get_bottom() + 0.5 * w * UP) for n in white])

    def _number(self, name):
        name = str(name).replace("♯", "#")
        for a, b in (("Db", "C#"), ("Eb", "D#"), ("Gb", "F#"), ("Ab", "G#"), ("Bb", "A#")):
            name = name.replace(a, b)
        if name[:-1] not in self.NOTES or not name[-1].isdigit():
            raise ValueError(f"{name!r} is not a note: write C4, F#3 or Bb5")
        return self.NOTES.index(name[:-1]) + 12 * int(name[-1])

    def __getitem__(self, name):
        if not isinstance(name, str):
            return super().__getitem__(name)
        n = self._number(name)
        if n not in self.keys:
            raise ValueError(f"{name} is not on this keyboard")
        return self.keys[n]

    def freq(self, name): return 440.0 * 2 ** ((self._number(name) - self._number("A4")) / 12)

    def press(self, *names, color=YELLOW, run_time=0.15):
        self.held |= {self._number(x) for x in names}
        return [self[x].animate(run_time=run_time).set_fill(color) for x in names]

    def release(self, *names, run_time=0.25):
        gone = {self._number(x) for x in names} or set(self.held)
        self.held -= gone
        return [self.keys[n].animate(run_time=run_time).set_fill("#181818" if "#" in self.NOTES[n % 12] else "#EEEEEE") for n in sorted(gone)]


def _light(nm, power):
    """The color on a screen of light with this power at each wavelength: CIE 1931, by the fit of Wyman, Sloan and Shirley (2013)."""
    def bell(m, a, b): return np.exp(-0.5 * ((nm - m) / np.where(nm < m, a, b)) ** 2)
    x = 1.056 * bell(599.8, 37.9, 31.0) + 0.362 * bell(442.0, 16.0, 26.7) - 0.065 * bell(501.1, 20.4, 26.2)
    y = 0.821 * bell(568.8, 46.9, 40.5) + 0.286 * bell(530.9, 16.3, 31.1)
    z = 1.217 * bell(437.0, 11.8, 36.0) + 0.681 * bell(459.0, 26.0, 13.8)
    c = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]]) @ np.array([np.sum(k * power) for k in (x, y, z)])
    return np.maximum(c, 0)            # more colorful than a screen can be: the nearest it can show


def _screen(c): return "#" + "".join(f"{round(255 * (12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055)):02X}" for v in np.clip(c, 0, 1))


def wavelength(nm):
    """The color of light of one wavelength in nanometres (380 violet to 750 red), dimmer toward the ends, where the eye sees less."""
    c = _light(np.array([min(max(float(nm), 425.0), 660.0)]), np.ones(1))          # past these the hue hardly changes any more
    fade = min(1.0, max(0.0, (nm - 370) / 50), max(0.0, (770 - nm) / 90))
    return _screen(c / max(c.max(), 1e-9) * fade)


def kelvin(T):
    """The color of something glowing at T kelvin: 1000 deep red, 3000 a lamp, 5800 the sun, 12000 a blue star."""
    nm = np.arange(380.0, 781.0, 5)
    c = _light(nm, 1 / (nm ** 5 * np.expm1(np.minimum(1.4388e7 / (nm * float(T)), 600))) * 1e12)
    return _screen(c / c.max())


def _check():
    from .scene import Scene
    CLOCK.scene = s = Scene("props")
    for n in THINGS:
        t = Thing(n)
        assert abs(t.get_height() - 1.5) < 1e-6 and np.abs(t.get_center()).max() < 1e-6, n
    c = Crowd(100, width=5, cols=10)
    s.add(c)
    ill = np.arange(100) % 4 == 0
    s.play(c.sort(ill, color={True: YELLOW}))
    b, r = c.block(True), c.block(False)
    assert b.get_right()[0] < r.get_left()[0] and len(c.groups[True]) == 25
    assert abs(b.get_width() - 0.16 - 1.5) < 1e-5 and abs(r.get_width() - 0.16 - 4.0) < 1e-5           # 25 in tens: three columns; 75: eight
    s.play(c.line_up())
    assert np.allclose(c._now()[0], c.states[0][0], atol=1e-5) and abs(c._now()[1][0] - rgb(YELLOW)).max() < 1e-5
    x = Scales(3, 1)
    assert x.pan(0)[1] < x.pan(1)[1]
    assert abs(Tank(0.25, height=4).surface()[1] + 1) < 1e-9
    a = ValueTracker(0.3)
    g = Gear(12, a)
    m = g.mate(18, angle=0.7)
    for x in (0.3, 1.1, 5.0):          # a tooth of one always faces a gap of the other
        a.set_value(x)
        p, q = (0.7 - _val(g.turn)) * 12 / TAU, (0.7 + PI - _val(m.turn)) * 18 / TAU
        assert abs((p + q - 0.5 + 0.5) % 1 - 0.5) < 1e-9, x
    k = Keyboard("C4", 1)
    assert len(k.keys) == 13 and abs(k.freq("C4") - 261.63) < 0.01 and k["Bb4"] is k["A#4"]
    r, g_, b = rgb(kelvin(6500))[:3]
    assert min(r, g_, b) > 0.9 and rgb(kelvin(1500))[2] < 0.2 and rgb(kelvin(20000))[0] < rgb(kelvin(20000))[2]
    assert np.argmax(rgb(wavelength(650))[:3]) == 0 and np.argmax(rgb(wavelength(530))[:3]) == 1 and np.argmax(rgb(wavelength(460))[:3]) == 2
    print("props ok")


if __name__ == "__main__":
    from ltk import props
    props._check()
