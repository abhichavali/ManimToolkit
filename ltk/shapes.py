"""Things to draw: math and words, basic shapes, arrows, axes and graphs, grids, numbers, images and shaders."""
import math

import numpy as np

from . import mathtex
from .geom import C, Geom, ID, L, M, Z, apply, inv, mul
from .mob import (BLACK, BLUE, BLUE_D, CLOCK, DEG, DL, DOWN, DR, FRAME_HEIGHT, FRAME_WIDTH, GREY_B, GREY_E, INF, LEFT, ORIGIN,
                  PI, RED, RIGHT, TAU, UL, UP, UR, WHITE, YELLOW, Group, Live, Mob, ValueTracker, color_gradient, live, pt, rgb)

# ---------- text and math
T2C = {}          # the video's symbol -> color map; every Tex reads it. Set with colors({"x": BLUE})
_glyphs = {}


def colors(mapping=None, **kw):
    """One color per quantity for the whole video: colors({"f": BLUE, R"\\omega": YELLOW})."""
    T2C.update(mapping or {}, **kw)


def _glyph_geom(path, bbox):
    g = _glyphs.get(path)
    if g is None:
        raw = Geom.svg(path)
        c = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
        g = Geom(raw.pts - c, raw.verbs)
        g._bb = (bbox[0] - c[0], bbox[1] - c[1], bbox[2] - c[0], bbox[3] - c[1])
        key = (g.verbs, g.pts.round(5).tobytes())  # the same letter anywhere shares one outline
        g = _glyphs.setdefault(key, g)
        _glyphs[path] = g
    return g


class Tag:
    """Which piece of text a glyph belongs to (for lint messages and grouping)."""
    def __init__(self, name): self.name = name


class Glyph(Mob):
    char, tag = "", None


def _glyph_mobs(layout, k, color, tag=None):
    out, white = [], rgb(color)
    for g in layout.glyphs:
        m = Glyph()
        x0, y0, x1, y1 = g.bbox
        col = rgb(g.color) if getattr(g, "color", None) else white
        m.s.update(geom=_glyph_geom(g.path, g.bbox), fill=col + (1.0,),
                   m=(k, 0.0, 0.0, k, k * (x0 + x1) / 2, k * (y0 + y1) / 2))
        m.char, m.tag = g.char, tag
        out.append(m)
    return out


class Tex(Mob):
    """TeX in Computer Modern. t2c colors parts; eq["x^2"] is a group of every occurrence, eq["x^2"][0] the first."""
    kind = staticmethod(mathtex.typeset)

    def __init__(self, *tex, font_size=48, color=WHITE, t2c=None, isolate=None, **kw):
        self.tex = " ".join(tex)
        super().__init__()
        self.layout = self._set(self.tex)
        self.em = font_size / 96
        self.subs = _glyph_mobs(self.layout, self.em, color, Tag(repr(self)))
        self._glyphmobs = list(self.subs)
        parts = sorted(self._global_colors().items(), key=lambda kv: len(kv[0])) + list((t2c or {}).items())  # "df" beats "f"
        missed = []
        for part, c in parts:
            occs = self._occ(part, False)
            if not occs and part in (t2c or {}):
                missed.append(part)
            for occ in occs:
                for i in occ:
                    self.subs[i].set_color(c)
        if missed and len(missed) == len(t2c):  # one map shared by many formulas may name parts that this one lacks
            self._occ(missed[0])
        self._finish(kw)

    def _set(self, s): return mathtex.typeset(s)
    def _global_colors(self): return T2C

    def _finish(self, kw):
        self.center()
        if kw:
            do = {"opacity": self.set_opacity, "z_index": self.set_z_index, "width": self.set_width, "height": self.set_height,
                  "max_width": self.set_max_width, "fill_opacity": self.set_opacity}
            for k, v in kw.items():
                if k not in do:
                    raise TypeError(f"{type(self).__name__} has no option {k}; it takes font_size, color, t2c, {', '.join(do)}")
                do[k](v)

    def baseline(self):
        ls, gs = self._at("layout"), self._at("_glyphmobs")
        if not gs or "\n" in self.tex or "\\\\" in self.tex or getattr(self, "_o", {}).get("width"):
            return None
        m, (_, y0, _, y1) = gs[0].get("m"), ls.glyphs[0].bbox
        return m[5] - m[3] * (y0 + y1) / 2 if m[3] > 0 and abs(m[1]) + abs(m[2]) < 1e-9 else None

    def _occ(self, part, strict=True):
        try:
            return mathtex.find(self._at("layout"), part)
        except ValueError:
            if strict:
                raise
            return []

    def __getitem__(self, i):
        if isinstance(i, str):
            return Group(*[Group(*[self._at("_glyphmobs")[j] for j in occ]) for occ in self._occ(i)])
        return super().__getitem__(i)

    def part(self, name):
        """Glyphs of a named \\part{name}{...}."""
        return Group(*[self._glyphmobs[j] for j in self.layout.parts[name]])

    def set_color_by_tex(self, part, color):
        self[part].set_color(color)
        return self

    def set_color_by_tex_to_color_map(self, t2c):
        for k, v in t2c.items():
            self.set_color_by_tex(k, v)
        return self

    get_parts_by_tex = select_parts = lambda self, s: self[s]
    def get_part_by_tex(self, s, index=0): return self[s][index]

    def __repr__(self): return f"{type(self).__name__}({self.tex[:40]!r})"


MathTex = OldTex = Tex


class Text(Tex):
    """Words in Computer Modern Roman; $...$ for inline math, \\n for lines. Same part lookup: t["flip"]."""

    def __init__(self, text, font_size=48, color=WHITE, t2c=None, bold=False, italic=False, align="center", wrap=None, **kw):
        self._o = dict(bold=bold, italic=italic, align=align, width=wrap / (font_size / 96) if wrap else None)
        super().__init__(text, font_size=font_size, color=color, t2c=t2c, **kw)

    def _set(self, s): return mathtex.typeset_text(s, **self._o)
    def _global_colors(self): return {}


TexText = OldTexText = Text


def Title(text, font_size=60, underline=False, **kw):
    t = Text(text, font_size=font_size, **kw).to_edge(UP, buff=0.35)
    return Group(t, Underline(t, buff=0.1, color=GREY_B, stroke_width=(0, 3, 3, 3, 0)).scale(1.15)) if underline else t


_chars = {}


def _digit(ch):
    if ch not in _chars:
        lay = mathtex.typeset({",": "{,}", "%": R"\%", " ": R"\,", "$": R"\$"}.get(ch, ch))
        _chars[ch] = (lay, lay.width)
    return _chars[ch]


class _Number(Group):
    def baseline(self):
        if not self.subs:
            return None
        m = self.subs[0].get("m")
        return m[5] + m[3] * self.drop if m[3] > 0 and abs(m[1]) + abs(m[2]) < 1e-9 else None


def _number(v, places=2, font_size=48, color=WHITE, include_sign=False, commas=True, unit="", complex_=False):
    if isinstance(v, (complex, np.complexfloating)):
        s = f"{v.real:.{places}f}{'+' if v.imag >= 0 else '-'}{abs(v.imag):.{places}f}i"
    else:
        s = f"{v:{'+' if include_sign else ''}{',' if commas else ''}.{places}f}"
        if float(s.replace(",", "")) == 0 and s.startswith("-"):
            s = "+" * include_sign + s[1:]
    x, k, out, white, tag = 0.0, font_size / 96, [], rgb(color), Tag(f"number {s}")
    for ch in [*s, *([("{}" + unit if unit[0] in "^_" else unit)] if unit[:1] in ("\\", "^", "_") else unit)]:  # unit=R"\times" is TeX
        lay, w = _digit(ch)
        for m in _glyph_mobs(lay, k, white, tag):
            m.s["m"] = m.s["m"][:4] + (m.s["m"][4] + x, m.s["m"][5])
            out.append(m)
        x += w * k
    g = _Number(*out)
    g.drop = -out[0].s["m"][5] / k if out else 0.0
    return g


def DecimalNumber(value=0.0, num_decimal_places=2, font_size=48, color=WHITE, include_sign=False, commas=True, unit=""):
    """A number; give it a tracker or a function and it stays live: DecimalNumber(x), DecimalNumber(lambda: x() ** 2)."""
    f = lambda v: _number(v, num_decimal_places, font_size, color, include_sign, commas, unit)
    return live(lambda: f(value())) if callable(value) else f(value).center()


def Integer(value=0, font_size=48, color=WHITE, **kw):
    f = value
    return DecimalNumber((lambda: round(f())) if callable(f) else value, 0, font_size, color, **kw)


# ---------- lines and shapes
def _edge(m, toward):
    """Where the ray from m's center toward a point leaves m's bounding box."""
    c, (x0, y0, x1, y1) = m.get_center(), m.bbox()
    v = pt(toward) - c
    k = min((x1 - x0) / 2 / abs(v[0]) if abs(v[0]) > 1e-9 else INF, (y1 - y0) / 2 / abs(v[1]) if abs(v[1]) > 1e-9 else INF)
    return c + v * min(k, 1.0) if k < INF else c


def _ends(a, b, buff):
    A, B = a, b
    p = _edge(A, B) if isinstance(A, Mob) else pt(A)
    q = _edge(B, A) if isinstance(B, Mob) else pt(B)
    n = np.linalg.norm(q - p)
    if buff and n > 2 * buff:
        p, q = p + buff * (q - p) / n, q - buff * (q - p) / n
    return p, q


def _arc_pts(p, q, arc, n=40):
    if not arc:
        return np.array([p[:2], q[:2]])
    a, b = complex(p[0], p[1]), complex(q[0], q[1])
    c = (a + b) / 2 + 1j * (b - a) / 2 / math.tan(arc / 2)
    z = c + (a - c) * np.exp(1j * np.linspace(0, arc, n))
    return np.stack([z.real, z.imag], 1)


class Shape(Mob):
    def __init__(self, geom, color=WHITE, stroke_width=4.0, fill_opacity=None, **kw):
        super().__init__()
        sw = stroke_width
        self._shape(geom, color, fill_opacity or 0.0, 1.0 if isinstance(sw, tuple) else sw)
        if isinstance(sw, tuple):
            self.s["sw"] = tuple(float(x) for x in sw)
        fill = kw.pop("fill_color", None)
        if fill is not None:
            self.set_fill(fill, 1.0 if fill_opacity is None else fill_opacity)
        if any(k in kw for k in ("stroke_color", "stroke_opacity")):
            self.set_stroke(kw.pop("stroke_color", None), None, kw.pop("stroke_opacity", None))
        for k, f in (("opacity", self.set_opacity), ("z_index", self.set_z_index)):
            if k in kw:
                f(kw.pop(k))
        if kw:
            raise TypeError(f"{type(self).__name__} has no option {', '.join(kw)}")


class Line(Shape):
    def __init__(self, start=LEFT, end=RIGHT, buff=0.0, path_arc=0.0, **kw):
        super().__init__(Geom.line(_arc_pts(*_ends(start, end, buff), path_arc)), **kw)


class DashedLine(Line):
    def __init__(self, start=LEFT, end=RIGHT, dash_length=0.1, **kw):
        super().__init__(start, end, **kw)
        self.set_dash(dash_length, dash_length)


def DashedVMobject(mob, dash_length=0.1, **kw):
    """The outline of any shape, dashed."""
    m = mob.copy()
    for x in m.leaves():
        x.set_dash(dash_length, dash_length)
    return m


class Arrow(Shape):
    """Arrow(a, b): between points or mobs, stopping `buff` short. A filled outline, so it morphs and grows cleanly."""

    def __init__(self, start=LEFT, end=RIGHT, buff=0.25, thickness=4.0, path_arc=0.0, color=WHITE, stroke_width=None, tip=5.0, **kw):
        self._look = dict(buff=0.0, thickness=stroke_width or thickness, path_arc=path_arc, tip=tip)
        p, q = _ends(start, end, buff)
        w = (stroke_width or thickness) * 0.015
        if not path_arc:  # the same outline in plain floats: live() vector fields and epicycles make thousands
            (x0, y0), (x1, y1) = p[:2].tolist(), q[:2].tolist()
            ln = math.hypot(x1 - x0, y1 - y0)
            w = min(w, 0.1 * ln) if ln > 1e-9 else 1e-6
            u, v = (x1 - x0) / max(ln, 1e-12), (y1 - y0) / max(ln, 1e-12)
            th, h, k = min(tip * w * 0.87, 0.6 * ln), w / 2, tip * w / 2
            bx, by = x1 - th * u, y1 - th * v
            poly = [(x0 - v * h, y0 + u * h), (bx - v * h, by + u * h), (bx - v * k, by + u * k), (x1, y1),
                    (bx + v * k, by - u * k), (bx + v * h, by - u * h), (x0 + v * h, y0 - u * h)]
            super().__init__(Geom.line(poly, True), color=color, fill_opacity=1.0, stroke_width=0, **kw)
            return
        c = _arc_pts(p, q, path_arc)
        ln = float(np.hypot(*np.diff(c, axis=0).T).sum())
        w = min(w, 0.1 * ln) if ln > 1e-9 else 1e-6
        tw = tip * w
        th = min(tw * 0.87, 0.6 * ln)
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
        a = np.linspace(0, s[-1] - th, 24)
        shaft = np.stack([np.interp(a, s, c[:, 0]), np.interp(a, s, c[:, 1])], 1)
        d = np.gradient(shaft, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
        normals = np.stack([-d[:, 1], d[:, 0]], 1)
        base = shaft[-1]
        tipdir = (c[-1] - base) / max(np.linalg.norm(c[-1] - base), 1e-12)
        nt = np.array([-tipdir[1], tipdir[0]])
        poly = np.concatenate([shaft + normals * w / 2, [base + nt * tw / 2, c[-1], base - nt * tw / 2], (shaft - normals * w / 2)[::-1]])
        super().__init__(Geom.line(poly, True), color=color, fill_opacity=1.0, stroke_width=0, **kw)

    def _p(self, i):
        g, m = self.get("geom"), self.get("m")
        n = len(g.pts)
        q = (g.pts[0] + g.pts[-1]) / 2 if i == 0 else g.pts[n // 2]
        return np.append(apply(m, q), 0.0)

    def get_start(self): return self._p(0)
    def get_end(self): return self._p(1)

    def put_start_and_end_on(self, a, b):
        """Re-aim it: the tip and thickness keep their shape."""
        new = Arrow(a, b, **self._look)
        self.put("geom", new.s["geom"])
        self.put("m", new.s["m"])
        return self

    def apply_matrix(self, mat, about_point=ORIGIN):
        A, p = np.asarray(mat, float)[:2, :2], pt(about_point)[:2]
        f = lambda q: pt(p + A @ (q[:2] - p))
        return self.put_start_and_end_on(f(self.get_start()), f(self.get_end()))


class Vector(Arrow):
    def __init__(self, direction=RIGHT, start=ORIGIN, buff=0.0, **kw):
        super().__init__(pt(start), pt(start) + pt(direction), buff=buff, **kw)


def _corner(a, b, c=None):
    """(vertex, direction angle 1, direction angle 2) from three points A, vertex, C, or from two lines that meet."""
    if c is not None:
        p, ends = pt(b), (pt(a), pt(c))
    else:
        p1, p2, d1, d2 = a.get_start(), b.get_start(), a.get_vector(), b.get_vector()
        D = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(D) < 1e-9:
            raise ValueError("these two lines are parallel: no angle between them")
        w = p2 - p1
        p = p1 + d1 * (w[0] * d2[1] - w[1] * d2[0]) / D
        ends = [max((l.get_start(), l.get_end()), key=lambda q: round(float(np.linalg.norm(q - p)), 6) + 1e-3 * bool(np.allclose(q, l.get_end())))
                for l in (a, b)]
    return p, *(math.atan2(q[1] - p[1], q[0] - p[0]) for q in ends)


def Angle(a, b, c=None, radius=0.4, reflex=False, **kw):
    """The arc marking an angle: Angle(A, vertex, C) or Angle(line1, line2). reflex=True goes the long way round."""
    p, s, e = _corner(a, b, c)
    d = (e - s + PI) % TAU - PI
    return Arc(s, d - math.copysign(TAU, d) if reflex else d, radius, p, **kw)


def RightAngle(a, b, c=None, length=0.25, **kw):
    """The little square in a right-angled corner: RightAngle(A, vertex, C) or RightAngle(line1, line2)."""
    p, s, e = _corner(a, b, c)
    u, v = (length * np.array([math.cos(x), math.sin(x), 0.0]) for x in (s, e))
    return Polyline([p + u, p + u + v, p + v], **kw)


def CurvedArrow(start, end, path_arc=PI / 2, **kw):
    return Arrow(start, end, path_arc=path_arc, **kw)


def DoubleArrow(start, end, buff=0.25, **kw):
    p, q = _ends(start, end, buff)
    m = (p + q) / 2
    return Group(Arrow(m, p, buff=0, **kw), Arrow(m, q, buff=0, **kw))


_UNIT = Geom.arc(0, TAU, 1.0, close=True)


class Circle(Shape):
    def __init__(self, radius=1.0, arc_center=ORIGIN, **kw):
        g, c, r = Geom(_UNIT.pts * radius, _UNIT.verbs), pt(arc_center), abs(float(radius))
        g._bb = (-r, -r, r, r)
        super().__init__(g, **kw)
        self.s["m"] = (1.0, 0.0, 0.0, 1.0, float(c[0]), float(c[1]))

    def point_at_angle(self, a): return self.pfp((a / TAU) % 1.0)
    def get_radius(self): return self.get_width() / 2


class Ellipse(Shape):
    def __init__(self, width=2.0, height=1.0, **kw):
        super().__init__(Geom.arc(0, TAU, rx=width / 2, ry=height / 2, close=True), **kw)


class Arc(Shape):
    def __init__(self, start_angle=0.0, angle=TAU / 4, radius=1.0, arc_center=ORIGIN, **kw):
        g = Geom.arc(start_angle, angle if abs(angle) > 1e-6 else 1e-6, radius)
        g.pts = g.pts + pt(arc_center)[:2]
        super().__init__(g, **kw)


class Sector(Shape):
    def __init__(self, start_angle=0.0, angle=TAU / 4, radius=1.0, arc_center=ORIGIN, fill_opacity=1.0, stroke_width=0, **kw):
        g = Geom.arc(start_angle, angle if abs(angle) > 1e-6 else 1e-6, radius, close=True, center=(0, 0))
        g.pts = g.pts + pt(arc_center)[:2]
        super().__init__(g, fill_opacity=fill_opacity, stroke_width=stroke_width, **kw)


class Annulus(Shape):
    def __init__(self, inner_radius=1.0, outer_radius=2.0, fill_opacity=1.0, stroke_width=0, **kw):
        a, b = Geom.arc(0, TAU, outer_radius, close=True), Geom.arc(0, -TAU, inner_radius, close=True)
        super().__init__(Geom(np.concatenate([a.pts, b.pts]), a.verbs + b.verbs), fill_opacity=fill_opacity, stroke_width=stroke_width, **kw)


class Dot(Circle):
    def __init__(self, point=ORIGIN, radius=0.08, color=WHITE, **kw):
        super().__init__(radius, point, color=color, **{"fill_opacity": 1.0, "stroke_width": 0, **kw})


class GlowDot(Mob):
    """A soft light: alpha falls off as (1 - r)^glow_factor. GlowDot(p, color=YELLOW, radius=.2)."""

    def __init__(self, center=ORIGIN, color=YELLOW, radius=0.2, glow_factor=2.0, opacity=1.0):
        super().__init__()
        g = Geom.arc(0, TAU, radius, close=True)
        g.pts = g.pts + pt(center)[:2]
        self._shape(g, color, opacity, 0)
        self.falloff = glow_factor


def GlowDots(points, color="#5CD0B3", **kw):
    return Group(*[GlowDot(p, color=color, **kw) for p in points])


class DotCloud(Shape):
    """Thousands of round dots as one object."""

    def __init__(self, points, radius=0.03, color=WHITE, **kw):
        p = np.asarray(points, float)[:, :2]
        super().__init__(Geom(np.repeat(p, 2, 0) + np.tile([[0, 0], [1e-4, 0]], (len(p), 1)), bytes([M, L]) * len(p)),
                         color=color, stroke_width=radius * 200, **kw)
        self.s["cap"] = 1.0


class Rectangle(Shape):
    def __init__(self, width=4.0, height=2.0, corner_radius=0.0, **kw):
        super().__init__(Geom.rect(width, height, corner_radius), **kw)


class RoundedRectangle(Rectangle):
    def __init__(self, width=4.0, height=2.0, corner_radius=0.25, **kw): super().__init__(width, height, corner_radius, **kw)


class Square(Rectangle):
    def __init__(self, side_length=2.0, **kw): super().__init__(side_length, side_length, **kw)


def FullScreenRectangle(color=BLACK, fill_opacity=1.0, **kw):
    return Rectangle(FRAME_WIDTH + 0.1, FRAME_HEIGHT + 0.1, color=color, fill_opacity=fill_opacity, stroke_width=0, **kw)


class Polygon(Shape):
    def __init__(self, *points, **kw):
        points = points[0] if len(points) == 1 else points
        super().__init__(Geom.line(np.array([pt(p) for p in points]), True), **kw)

    def get_vertices(self):
        p = apply(self.get("m"), self.get("geom").pts)
        return np.column_stack([p, np.zeros(len(p))])


class Polyline(Shape):
    def __init__(self, *points, smooth=False, **kw):
        points = points[0] if len(points) == 1 else points
        p = np.array([pt(q) for q in points])
        super().__init__(Geom.smooth(p) if smooth else Geom.line(p), **kw)


class RegularPolygon(Polygon):
    def __init__(self, n=6, radius=1.0, start_angle=None, **kw):
        a = (PI / 2 if n % 2 else 0) if start_angle is None else start_angle
        super().__init__([(radius * math.cos(a + TAU * k / n), radius * math.sin(a + TAU * k / n)) for k in range(n)], **kw)


class Triangle(RegularPolygon):
    def __init__(self, **kw): super().__init__(3, **kw)


class ParametricCurve(Shape):
    def __init__(self, f, t_range=(0, 1), n=300, color=YELLOW, stroke_width=3.0, **kw):
        ts = np.linspace(t_range[0], t_range[1], n)
        super().__init__(Geom.line(np.array([pt(f(t)) for t in ts])), color=color, stroke_width=stroke_width, **kw)


def FunctionGraph(f, x_range=(-FRAME_WIDTH / 2, FRAME_WIDTH / 2), **kw):
    return ParametricCurve(lambda x: (x, f(x)), x_range[:2], **{"color": BLUE, **kw})


class SurroundingRectangle(Rectangle):
    def __init__(self, *mobs, buff=0.1, color=YELLOW, stroke_width=2.0, corner_radius=0.0, **kw):
        x0, y0, x1, y1 = Group(*mobs).bbox() if len(mobs) > 1 else mobs[0].bbox()
        super().__init__(x1 - x0 + 2 * buff, y1 - y0 + 2 * buff, corner_radius, color=color, stroke_width=stroke_width, **kw)
        self.shift(((x0 + x1) / 2, (y0 + y1) / 2, 0))


def BackgroundRectangle(m, color=BLACK, fill_opacity=0.8, buff=0.1, **kw):
    return SurroundingRectangle(m, buff=buff, color=color, fill_opacity=fill_opacity, stroke_width=0, **kw)


class Underline(Line):
    def __init__(self, m, buff=0.1, color=YELLOW, stroke_width=3.0, **kw):
        x0, y0, x1, _ = m.bbox()
        super().__init__((x0, y0 - buff), (x1, y0 - buff), color=color, stroke_width=stroke_width, **kw)


def Cross(m, color=RED, stroke_width=(0, 8, 8, 8, 0), buff=0.05):
    x0, y0, x1, y1 = m.bbox()
    return Group(*[Line(a, b, color=color, stroke_width=stroke_width) for a, b in
                   (((x0 - buff, y1 + buff), (x1 + buff, y0 - buff)), ((x0 - buff, y0 - buff), (x1 + buff, y1 + buff)))])


def Checkmark(color="#83C167", **kw):
    return Polyline((-0.2, 0), (-0.05, -0.18), (0.25, 0.25), color=color, stroke_width=7, **kw)


def Exmark(color=RED, **kw):
    return Shape(Geom.multiline([[(-0.18, -0.18), (0.18, 0.18)], [(-0.18, 0.18), (0.18, -0.18)]]), color=color, stroke_width=7, **kw)


class Brace(Shape):
    """Brace(m, DOWN): spans a mob's side. .get_tex("n") / .get_text("n terms") make its label."""

    def __init__(self, mob, direction=DOWN, buff=0.1, color=WHITE, **kw):
        d = np.asarray(direction, float) / np.linalg.norm(direction)
        self.direction = d
        a = mob.bbox() if isinstance(mob, Mob) else None
        side = abs(d[0]) > abs(d[1])
        w = (a[3] - a[1]) if side else (a[2] - a[0])
        h, w = 0.22, max(w, 0.15)
        r = min(0.3, w / 4)
        u = np.linspace(0, 1, 16)
        bz = lambda p0, p1, p2: ((1 - u) ** 2)[:, None] * p0 + (2 * u * (1 - u))[:, None] * p1 + (u * u)[:, None] * p2
        P = lambda *v: np.array(v, float)
        left = np.concatenate([bz(P(-w / 2, 0), P(-w / 2, -h / 2), P(-w / 2 + r, -h / 2)), bz(P(-r, -h / 2), P(-0.02, -h / 2), P(0, -h))])
        t = np.concatenate([0.006 + 0.03 * np.sin(u * PI / 2), 0.006 + 0.03 * np.cos(u * PI / 2)])
        line = np.concatenate([left, left[::-1][1:] * [-1, 1]])
        t = np.concatenate([t, t[::-1][1:]])
        g = np.gradient(line, axis=0)
        g /= np.maximum(np.linalg.norm(g, axis=1), 1e-9)[:, None]
        nrm = np.stack([-g[:, 1], g[:, 0]], 1)
        nrm[len(left) - 1] = (0, 1)
        out = np.concatenate([line + nrm * t[:, None] / 2, (line - nrm * t[:, None] / 2)[::-1]])
        super().__init__(Geom.line(out, True), color=color, fill_opacity=1.0, stroke_width=0, **kw)
        self.rotate(math.atan2(d[1], d[0]) + PI / 2)
        if a:
            self.next_to(mob, d, buff)

    def get_tip(self): return self.get_corner(self.direction)
    def get_tex(self, *tex, buff=0.15, **kw): return Tex(*tex, **kw).next_to(self, self.direction, buff)
    def get_text(self, text, buff=0.15, font_size=36, **kw): return Text(text, font_size=font_size, **kw).next_to(self, self.direction, buff)


# ---------- axes
def _nice(v):
    s = f"{v:.6g}"
    return s


def _ticks(a, b, step):
    k0, k1 = math.ceil(a / step - 1e-9), math.floor(b / step + 1e-9)
    return [k * step for k in range(k0, k1 + 1)]


def _rng(r):
    r = tuple(r)
    if len(r) == 3 and r[2]:
        return r
    span = r[1] - r[0]
    return r[0], r[1], 1.0 if span <= 16 else 10 ** math.floor(math.log10(span / 2))


class _Frame2D(Mob):
    """Shared by lines, axes and planes: coordinates that follow the mob wherever it's moved, scaled or animated."""

    def _anchor(self, m):
        self.anchor, self._m0 = m, m.s["m"]

    def _world(self):
        m = self.anchor.get("m")
        return mul(m, inv(self._m0))


class NumberLine(_Frame2D):
    def __init__(self, x_range=(-8, 8, 1), width=None, unit_size=1.0, color=GREY_B, stroke_width=2.0, tick_size=0.1,
                 include_ticks=True, include_numbers=False, include_tip=False, numbers_to_exclude=(), font_size=24, rotation=0.0,
                 num_decimal_places=None, big_tick_numbers=(), line_to_number_direction=DOWN):
        super().__init__()
        a, b, step = self.x_range = _rng(x_range)
        self.unit = width / (b - a) if width else unit_size
        self.rot = rotation
        o = (a + b) / 2
        self._map = lambda x: (x - o) * self.unit
        L0, L1 = self._map(a), self._map(b)
        parts = [[(L0, 0), (L1, 0)]]
        if include_ticks:
            for x in _ticks(a, b, step):
                h = tick_size * (1.6 if x in big_tick_numbers else 1)
                parts.append([(self._map(x), -h), (self._map(x), h)])
        self.line = Shape(Geom.multiline(parts), color=color, stroke_width=stroke_width)
        self.add(self.line)
        self.step, self.ldir, self.fs, self.nd, self.tick = step, line_to_number_direction, font_size, num_decimal_places, tick_size
        if include_tip:
            self.add(Arrow((L1 - 0.1, 0), (L1 + 0.2, 0), buff=0, color=color, thickness=stroke_width * 1.5))
        self._anchor(self.line)
        if rotation:
            self.rotate(rotation, about_point=ORIGIN)
        self.numbers = Group()
        if include_numbers:
            self.add_numbers(excluding=numbers_to_exclude)

    def number_to_point(self, x):
        x = np.asarray(x, float)
        p = apply(self._world(), np.stack([self._map(x), np.zeros_like(x)], -1))
        return np.concatenate([p, np.zeros(p.shape[:-1] + (1,))], -1)
    n2p = number_to_point

    def point_to_number(self, p):
        q = apply(inv(self._world()), pt(p)[:2])
        return float(q[0] / self.unit + (self.x_range[0] + self.x_range[1]) / 2)
    p2n = point_to_number

    def get_unit_size(self): return float(np.linalg.norm(self.n2p(1.0) - self.n2p(0.0)))

    def add_numbers(self, values=None, excluding=(), font_size=None, direction=None, labels=None, buff=0.12):
        """add_numbers([0, 1, 2]) or add_numbers({PI: R"\\pi"})."""
        d = self.ldir if direction is None else direction
        if isinstance(values, dict):
            values, labels = list(values), list(values.values())
        vals = [v for v in (_ticks(*self.x_range) if values is None else values) if v not in excluding]
        for i, v in enumerate(vals):
            t = Tex(labels[i] if labels else _nice(v) if self.nd is None else f"{v:.{self.nd}f}", font_size=font_size or self.fs)
            t.next_to(self.n2p(v), d, buff + self.tick)
            if v < 0 and abs(d[1]) > 0 and not labels:  # center on the digits, not the minus sign
                t.shift(-t.subs[0].get_width() / 2 * RIGHT)
            self.numbers.add(t)
        self.add(self.numbers)
        return self.numbers

    add_labels = add_numbers


def _is_graph(m):
    if CLOCK.scene is not None and not CLOCK.live and CLOCK.t is None:
        CLOCK.scene.graphs.append(m)


class Axes(_Frame2D):
    """Axes((0, 5), (-1, 1), width=6, height=3). c2p, get_graph, get_area... all keep working after it's moved,
    scaled or animated, and inside live()."""

    def __init__(self, x_range=(-8, 8, 1), y_range=(-4, 4, 1), width=None, height=None, unit_size=1.0, color=GREY_B, stroke_width=2.0,
                 axis_config=None, x_axis_config=None, y_axis_config=None, tips=False, x_label=None, y_label=None):
        super().__init__()
        cfg = {"color": color, "stroke_width": stroke_width, "include_tip": tips, **(axis_config or {})}
        self.x_range, self.y_range = _rng(x_range), _rng(y_range)
        self.x_axis = NumberLine(self.x_range, width, unit_size, **{**cfg, **(x_axis_config or {})})
        self.y_axis = NumberLine(self.y_range, height, unit_size, rotation=PI / 2,
                                 **{"line_to_number_direction": LEFT, **cfg, **(y_axis_config or {})})
        ox, oy = min(max(0.0, self.x_range[0]), self.x_range[1]), min(max(0.0, self.y_range[0]), self.y_range[1])
        self.y_axis.shift(self.x_axis.n2p(ox) - self.y_axis.n2p(oy))
        self._o, self._ux, self._uy = (ox, oy), self.x_axis.unit, self.y_axis.unit
        self._p = self.x_axis.n2p(ox)[:2]
        self.add(self.x_axis, self.y_axis)
        self._anchor(self.x_axis.line)
        self.labels = Group()
        self.shift(-self.get_center())
        for tex, ax, d in ((x_label, self.x_axis, RIGHT), (y_label, self.y_axis, UP)):
            if tex:
                self.labels.add(Tex(tex, font_size=32).next_to(ax.line.get_corner(d), d, 0.15))
        if len(self.labels):
            self.add(self.labels)
        if type(self) is Axes:
            _is_graph(self.x_axis.line)

    def coords_to_point(self, x, y=0.0):
        """Numbers or arrays. Returns a point, or an (n, 3) array."""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        q = np.stack([(x - self._o[0]) * self._ux + self._p[0], (y - self._o[1]) * self._uy + self._p[1]], -1)
        p = apply(self._world(), q)
        return np.concatenate([p, np.zeros(p.shape[:-1] + (1,))], -1)
    c2p = coords_to_point

    def point_to_coords(self, p):
        q = apply(inv(self._world()), pt(p)[:2])
        return float((q[0] - self._p[0]) / self._ux + self._o[0]), float((q[1] - self._p[1]) / self._uy + self._o[1])
    p2c = point_to_coords

    def get_origin(self): return self.c2p(0, 0)
    def get_axes(self): return Group(self.x_axis, self.y_axis)

    def add_coordinate_labels(self, x_values=None, y_values=None, font_size=20, excluding=(0,)):
        return Group(self.x_axis.add_numbers(x_values, excluding, font_size), self.y_axis.add_numbers(y_values, excluding, font_size))

    def get_axis_labels(self, x="x", y="y", font_size=36):
        return Group(Tex(x, font_size=font_size).next_to(self.x_axis.line.get_corner(RIGHT), UR, 0.1),
                     Tex(y, font_size=font_size).next_to(self.y_axis.line.get_corner(UP), UR, 0.1))

    # ---- graphs
    def _sample(self, f, a, b, n):
        x, full = np.linspace(a, b, n), abs(self.x_range[1] - self.x_range[0])
        if CLOCK.live and 1e-6 * full < b - a < 0.999 * full:  # growing: samples stay put (no shimmer), as many as its share of the axis
            h = full / (n - 1)
            while b - a < 64 * h:
                h /= 2
            x = np.concatenate([[a], h * np.arange(math.floor(a / h) + 1, math.ceil(b / h)), [b]])
        with np.errstate(all="ignore"):  # outside the domain is a gap, not a warning
            try:
                y = np.asarray(f(x), float)
                y = np.broadcast_to(y, x.shape).astype(float)
            except Exception:  # not vectorized
                y = np.array([float(np.real(f(v))) for v in x])
        return x, y

    def get_graph(self, f, x_range=None, color=BLUE, stroke_width=3.0, n=301, clip=True, **kw):
        """y = f(x) (f may take arrays). Cut to the axes' height unless clip=False. For a changing graph: live(lambda: ...)."""
        a, b = (x_range or self.x_range)[:2]
        x, y = self._sample(f, a, b, n)
        runs = _clip(x, y, *self.y_range[:2], lambda v: float(self._sample(f, v, v, 1)[1][0])) if clip else _finite(x, y)
        parts = [self.c2p(*r)[:, :2] for r in runs]
        g = Shape(Geom.line(parts[0]) if len(parts) == 1 else Geom.multiline(parts), color=color, stroke_width=stroke_width, **kw)
        g.f, g.x_range = f, (a, b)
        return g
    plot = get_graph

    def get_parametric_curve(self, f, t_range=(0, 1), n=400, color=YELLOW, stroke_width=3.0, **kw):
        P = np.array([f(t) for t in np.linspace(*t_range[:2], n)], float)
        return Shape(Geom.line(self.c2p(P[:, 0], P[:, 1])), color=color, stroke_width=stroke_width, **kw)

    def get_line_graph(self, xs, ys, **kw):
        return Shape(Geom.line(self.c2p(np.asarray(xs, float), np.asarray(ys, float))), **{"color": BLUE, "stroke_width": 3.0, **kw})

    @staticmethod
    def _fn(g): return g.f if hasattr(g, "f") else g
    def i2gp(self, x, graph): return self.c2p(x, float(np.real(self._fn(graph)(x))))
    input_to_graph_point = i2gp

    def get_area(self, graph, x_range=None, color=BLUE, opacity=0.5, graph2=None, n=301):
        """Region between a graph (or function) and the x-axis, or between two graphs."""
        a, b = (x_range or getattr(graph, "x_range", None) or self.x_range)[:2]
        lo, hi = self.y_range[:2]
        x, y = self._sample(self._fn(graph), a, b, n)
        y0 = self._sample(self._fn(graph2), a, b, n)[1] if graph2 is not None else np.zeros_like(x)
        top, bot = self.c2p(x, np.clip(np.nan_to_num(y), lo, hi)), self.c2p(x, np.clip(y0, lo, hi))
        return Shape(Geom.line(np.concatenate([top, bot[::-1]]), True), color=color, fill_opacity=opacity, stroke_width=0)
    get_area_under_graph = get_area

    def get_riemann_rectangles(self, graph, x_range=None, dx=0.5, colors=(BLUE, "#83C167"), fill_opacity=1.0, stroke_width=1.0,
                               stroke_color=BLACK, input_sample_type="left"):
        a, b = (x_range or getattr(graph, "x_range", None) or self.x_range)[:2]
        k = {"left": 0, "right": 1, "center": 0.5}[input_sample_type]
        out, f = Group(), self._fn(graph)
        n = max(1, round((b - a) / dx))
        for i, c in zip(range(n), color_gradient(colors, n)):
            x = a + i * dx
            y = float(f(x + k * dx))
            p, q = self.c2p(x, 0), self.c2p(x + dx, y)
            r = Polygon(p, (q[0], p[1]), q, (p[0], q[1]), color=c, fill_opacity=fill_opacity, stroke_width=stroke_width)
            out.add(r.set_stroke(stroke_color, stroke_width))
        return out

    def get_v_line(self, p, **kw):
        p = pt(p)
        return DashedLine(self.c2p(self.p2c(p)[0], 0), p, **{"color": WHITE, "stroke_width": 2, **kw})

    def get_h_line(self, p, **kw):
        p = pt(p)
        return DashedLine(self.c2p(0, self.p2c(p)[1]), p, **{"color": WHITE, "stroke_width": 2, **kw})

    def get_v_line_to_graph(self, x, graph, dashed=False, **kw):
        return (DashedLine if dashed else Line)(self.c2p(x, 0), self.i2gp(x, graph), **{"color": WHITE, "stroke_width": 2, **kw})

    def slope(self, x, graph, h=1e-4):
        f = self._fn(graph)
        return float((f(x + h) - f(x - h)) / (2 * h))

    def get_tangent_line(self, x, graph, length=4.0, **kw):
        p, q = self.i2gp(x, graph), self.c2p(x + 1, float(self._fn(graph)(x)) + self.slope(x, graph))
        u = (q - p) / np.linalg.norm(q - p) * length / 2
        return Line(p - u, p + u, **{"color": YELLOW, "stroke_width": 2, **kw})

    def get_graph_label(self, graph, tex, x=None, direction=UR, buff=0.15, **kw):
        a, b = getattr(graph, "x_range", self.x_range)[:2]
        x = b - 0.05 * (b - a) if x is None else x
        t = tex if isinstance(tex, Mob) else Tex(tex, **{"font_size": 36, "color": graph.get_color(), **kw})
        return t.next_to(self.i2gp(x, graph), direction, buff)

    def get_dots(self, xs, ys, radius=0.06, **kw):
        return Group(*[Dot(self.c2p(x, y), radius=radius, **kw) for x, y in zip(xs, ys)])


def _finite(x, y):
    ok = np.isfinite(y)
    cut = np.flatnonzero(np.diff(ok.astype(int))) + 1
    runs = [(a, b) for a, b, k in zip(np.split(x, cut), np.split(y, cut), np.split(ok, cut)) if k[0] and len(a) > 1]
    return runs or [(x[[0, 0]], np.zeros(2))]


def _steep(at, x0, x1, y0, lo, hi):
    """Does f really pass through lo..hi between two samples on either side of it (rather than jump, at a pole)?"""
    for _ in range(40):
        x = (x0 + x1) / 2
        y = at(x)
        if lo <= y <= hi:
            return True
        if not np.isfinite(y):
            return False
        x0, x1 = (x, x1) if (y < lo) == (y0 < lo) else (x0, x)
    return False


def _clip(x, y, lo, hi, at=None):
    pad = 1e-6 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    if np.isfinite(y).all() and y.min() >= lo and y.max() <= hi:
        return [(x, y)]
    runs, cur = [], []
    for i in range(len(x) - 1):
        x0, y0, x1, y1 = x[i], y[i], x[i + 1], y[i + 1]
        if not (np.isfinite(y0) and np.isfinite(y1)) or ((y0 < lo and y1 > hi or y0 > hi and y1 < lo) and not
                                                         (at and _steep(at, x0, x1, y0, lo, hi))):  # a pole
            if cur:
                runs.append(cur)
            cur = []
            continue
        u0, u1, d = 0.0, 1.0, y1 - y0
        if min(y0, y1) > hi or max(y0, y1) < lo:
            if cur:
                runs.append(cur)
            cur = []
            continue
        if d:
            for b in (lo, hi):
                u = (b - y0) / d
                if 0 < u < 1:
                    if (y0 - b) * (1 if b == hi else -1) > 0:
                        u0 = max(u0, u)
                    else:
                        u1 = min(u1, u)
        if not cur:
            cur = [(x0 + u0 * (x1 - x0), y0 + u0 * d)]
        cur.append((x0 + u1 * (x1 - x0), y0 + u1 * d))
        if u1 < 1:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return [(np.array(r)[:, 0], np.array(r)[:, 1]) for r in runs if len(r) > 1] or [(x[[0, 0]], np.clip(np.zeros(2), lo, hi))]  # nothing to see


class NumberPlane(Axes):
    """Blue major lines, faint minor ones, white-ish axes. Warps smoothly under apply_matrix and apply_complex_function."""

    def __init__(self, x_range=(-8, 8, 1), y_range=(-4, 4, 1), width=None, height=None, unit_size=1.0, faded_line_ratio=1,
                 line_color=BLUE_D, line_width=1.0, line_opacity=1.0, faded_opacity=0.25, axis_color=WHITE, axis_width=1.5, color=None):
        line_color, axis_color = color or line_color, color or axis_color
        x_range, y_range = [(*r, 1.0) if len(r) == 2 and r[1] - r[0] <= 40 else r for r in (x_range, y_range)]  # unit squares
        super().__init__(x_range, y_range, width, height, unit_size, color=axis_color, stroke_width=axis_width,
                         axis_config=dict(include_ticks=False))
        (a, b, s), (c, d, t) = self.x_range, self.y_range

        def lines(xs, ys):
            P = [[self.c2p(x, c)[:2], self.c2p(x, d)[:2]] for x in xs] + [[self.c2p(a, y)[:2], self.c2p(b, y)[:2]] for y in ys]
            return Geom.multiline(P)
        r = faded_line_ratio + 1
        self.background_lines = Shape(lines(_ticks(a, b, s), _ticks(c, d, t)), color=line_color, stroke_width=line_width,
                                      stroke_opacity=line_opacity)
        self.faded_lines = Shape(lines(_ticks(a, b, s / r), _ticks(c, d, t / r)), color=line_color, stroke_width=line_width * 0.8,
                                 stroke_opacity=faded_opacity) if faded_line_ratio else Group()
        self.subs = [self.faded_lines, self.background_lines] + self.subs

    def prepare_for_nonlinear_transform(self): return self


class ComplexPlane(NumberPlane):
    def number_to_point(self, z):
        z = np.asarray(z, complex)
        return self.c2p(z.real, z.imag)
    n2p = number_to_point
    def p2n(self, p): return complex(*self.p2c(p))

    def add_coordinate_labels(self, numbers=None, font_size=20, skip_first=True):
        out = Group()
        xs, ys = _ticks(*self.x_range), _ticks(*self.y_range)
        if numbers is None:
            numbers = [x for x in xs if x] + [y * 1j for y in ys if y]
        for z in numbers:
            z = complex(z)
            im = abs(z.imag) > 1e-9
            s = (_nice(z.imag) if abs(z.imag) != 1 else "-" if z.imag < 0 else "") + "i" if im else _nice(z.real)
            out.add(Tex(s, font_size=font_size).next_to(self.n2p(z), DL if not im else LEFT, 0.08 if im else 0.05).set_backstroke(BLACK, 4))
        self.add(out)
        return out


# ---------- composite helpers
class Matrix(Mob):
    """Matrix([[1, 2], [3, 4]]): .get_entries(), .rows, .cols, .brackets."""

    def __init__(self, rows, font_size=48, h_buff=0.5, v_buff=0.35, color=WHITE, **kw):
        super().__init__()
        rows = [list(r) if isinstance(r, (list, tuple, np.ndarray)) else [r] for r in rows]
        e = [x if isinstance(x, Mob) else Tex(str(x) if not isinstance(x, (float, np.floating)) else _nice(x), font_size=font_size, color=color)
             for r in rows for x in r]
        nr, nc = len(rows), len(rows[0])
        self.elements = Group(*e).arrange_in_grid(nr, nc, h_buff=h_buff, v_buff=v_buff)
        x0, y0, x1, y1 = self.elements.bbox()
        p, k = 0.15, 0.13
        side = lambda s, x: Shape(Geom.line([(x - s * k, y1 + p), (x, y1 + p), (x, y0 - p), (x - s * k, y0 - p)]), color=color, stroke_width=3.0)
        self.brackets = Group(side(-1, x0 - 0.22), side(1, x1 + 0.22))
        self.add(self.elements, self.brackets)
        self.rows = Group(*[Group(*e[i * nc:(i + 1) * nc]) for i in range(nr)])
        self.cols = Group(*[Group(*e[j::nc]) for j in range(nc)])

    def get_entries(self): return self.elements
    def get_rows(self): return self.rows
    def get_columns(self): return self.cols
    def get_row(self, i): return self.rows[i]
    def get_column(self, j): return self.cols[j]
    def get_brackets(self): return self.brackets


class BarChart(Mob):
    """BarChart([3, 1, 4], width=5, height=3, labels=["a", "b", "c"]). chart.animate.set_values([...]) moves the bars."""

    def __init__(self, values, width=6.0, height=3.0, y_max=None, labels=None, colors=(BLUE, "#83C167"), gap=0.25, fill_opacity=0.8,
                 stroke_width=1.0, font_size=28, baseline=True):
        super().__init__()
        n = len(values)
        self.y_max, self.h = y_max or max(max(map(abs, values)), 1e-9), height
        w = width / n
        self.bars = Group(*[Rectangle(w * (1 - gap), 1.0, color=c, fill_opacity=fill_opacity, stroke_width=stroke_width).set_stroke(WHITE, stroke_width)
                            for c in color_gradient(colors, n)])
        for i, b in enumerate(self.bars):
            b.shift(((i + 0.5) * w - width / 2, 0, 0))
        self.base = Line((-width / 2, 0), (width / 2, 0), color=GREY_B, stroke_width=2)
        self.add(self.bars, Rectangle(width, height, stroke_width=0, fill_opacity=0).shift((0, height / 2, 0)))  # its place doesn't depend on the values
        if baseline:
            self.add(self.base)
        self.labels = Group()
        self.set_values(values)
        if labels:
            for b, t in zip(self.bars, labels):
                t = t if isinstance(t, Mob) else Tex(str(t), font_size=font_size)
                self.labels.add(t.move_to((b.get_x(), 0, 0)).set_y(-0.15, UP))
            self.add(self.labels)
        _is_graph(self.bars[0])

    def set_values(self, values):
        y0, k = self.base.get_y(), self.base.get_width() / (self.base.s["geom"].bbox[2] - self.base.s["geom"].bbox[0])
        for b, v in zip(self.bars, values):
            h = max(abs(v), 1e-4) / self.y_max * self.h * k
            m = b.get("m")
            b.put("m", (m[0], 0.0, 0.0, h, m[4], y0 + (h if v >= 0 else -h) / 2))
        return self


def VectorField(f, x_range=(-7, 7, 0.5), y_range=(-4, 4, 0.5), axes=None, max_length=0.4, colors=("#1C758A", "#58C4DD", "#FFFF00", "#FC6255"),
                max_norm=None, opacity=0.8, thickness=2.5):
    """Arrows of f(x, y) -> (u, v), colored by strength."""
    P = [(x, y) for x in np.arange(x_range[0], x_range[1] + 1e-9, x_range[2]) for y in np.arange(y_range[0], y_range[1] + 1e-9, y_range[2])]
    V = [np.asarray(f(x, y), float)[:2] for x, y in P]
    N = np.array([np.hypot(*v) for v in V])
    top = max_norm or np.percentile(N, 95) or 1
    ramp, out = color_gradient(colors, 32), Group()
    for (x, y), v, n in zip(P, V, N):
        if n > 1e-9:
            p = axes.c2p(x, y) if axes else pt((x, y))
            d = pt(v / n * max_length * math.tanh(1.5 * n / top))
            out.add(Arrow(p - d / 2, p + d / 2, buff=0, thickness=thickness, color=ramp[min(31, int(31 * n / top))], opacity=opacity))
    return out


# ---------- pictures
class Image(Mob):
    """An (h, w, 3|4) uint8 array, an (h, w) array in 0..1, or a file path. Crisp pixels with smooth=False."""

    def __init__(self, src, height=4.0, width=None, smooth=True, opacity=None):
        import skia
        super().__init__()
        if isinstance(src, str):
            self.image = skia.Image.open(src)
            h, w = self.image.height(), self.image.width()
        else:
            a = np.asarray(src)
            if a.dtype != np.uint8:
                a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
            if a.ndim == 2:
                a = np.repeat(a[:, :, None], 3, 2)
            if a.shape[2] == 3:
                a = np.concatenate([a, np.full(a.shape[:2] + (1,), 255, np.uint8)], 2)
            a = np.ascontiguousarray(a)
            h, w = a.shape[:2]
            self.image = skia.Image.fromarray(a, colorType=skia.kRGBA_8888_ColorType)
        self.smooth = smooth
        W = width or height * w / h
        self._shape(Geom.rect(W, W * h / w), WHITE, 1.0, 0)
        if opacity is not None:
            self.set_opacity(opacity)


ImageMobject = Image

RAMPS = dict(heat=("#000000", "#3b2a7a", "#c5447a", "#ff862f", "#fff1b8"), blue=("#000000", "#1C758A", "#58C4DD", "#ffffff"),
             signed=("#58C4DD", "#1C758A", "#000000", "#94424F", "#FC6255"), viridis=("#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"))


def ramp(name_or_colors, v):
    """Colormap: values in 0..1 -> (..., 3) uint8."""
    cs = np.array([rgb(c) for c in (RAMPS[name_or_colors] if isinstance(name_or_colors, str) else name_or_colors)]) * 255
    v = np.clip(np.nan_to_num(np.asarray(v, float)), 0, 1)
    u = np.linspace(0, 1, len(cs))
    return np.stack([np.interp(v, u, cs[:, j]) for j in range(3)], -1).astype(np.uint8)


def Heatmap(f, axes=None, x_range=None, y_range=None, cmap="heat", vmin=0.0, vmax=1.0, n=240, width=4.0, height=4.0, opacity=1.0):
    """f(X, Y) on arrays, or a 2D array (row 0 at the top), as one image; over axes it lines up with their coordinates."""
    if callable(f):
        xr, yr = x_range or axes.x_range, y_range or axes.y_range
        ny = max(2, round(n * (yr[1] - yr[0]) / (xr[1] - xr[0]))) if axes is None else n
        X, Y = np.meshgrid(np.linspace(xr[0], xr[1], n), np.linspace(yr[1], yr[0], ny))
        F = f(X, Y)
    else:
        F, xr, yr = np.asarray(f, float), x_range, y_range
    im = Image(ramp(cmap, (F - vmin) / (vmax - vmin)), height=height, smooth=callable(f))
    if axes is not None:
        xr, yr = xr or axes.x_range, yr or axes.y_range
        p, q = axes.c2p(xr[0], yr[0]), axes.c2p(xr[1], yr[1])
        width, height, c = q[0] - p[0], q[1] - p[1], (p + q) / 2
    else:
        c = ORIGIN
    return im.set_width(width, True).set_height(height, True).move_to(c).set_opacity(opacity)


class Shader(Mob):
    """Per-pixel color on the GPU (SkSL): body returns half4 from `p` (x, y in x_range by y_range) and your uniforms.
    Shader("float r = length(p); return half4(r, 0, 0, 1);", x_range=(-2, 2), y_range=(-2, 2), uniforms=dict(t=tracker))"""

    def __init__(self, body, x_range=(-1, 1), y_range=(-1, 1), width=None, height=6.0, uniforms=None, helpers="", axes=None):
        super().__init__()
        self.body, self.helpers, self.uniforms = body, helpers, uniforms or {}
        self.xr, self.yr = tuple(x_range[:2]), tuple(y_range[:2])
        W = width or height * (self.xr[1] - self.xr[0]) / (self.yr[1] - self.yr[0])
        self._shape(Geom.rect(W, height), WHITE, 1.0, 0)
        if axes is not None:
            p, q = axes.c2p(self.xr[0], self.yr[0]), axes.c2p(self.xr[1], self.yr[1])
            self.set_width(q[0] - p[0], True).set_height(q[1] - p[1], True).move_to((p + q) / 2)
        self.effect = self._compile()

    def values(self):
        return {k: (v() if callable(v) else v) for k, v in self.uniforms.items()}

    def _compile(self):
        """Compiled when made, so a mistake in the SkSL is reported at the line that wrote it."""
        import skia
        decl = ""
        for k, v in self.values().items():
            n = 2 if isinstance(v, complex) else len(v) if hasattr(v, "__len__") else 1
            decl += f"uniform {'float' if n == 1 else 'float%d' % n} {k};\n"
        code = f"{decl}uniform float4 _box; uniform float4 _rng; uniform float _alpha;\n{self.helpers}\nhalf4 _main(float2 p) {{ {self.body} }}\n" \
               "half4 main(float2 q) { float2 u = (q - _box.xy) / (_box.zw - _box.xy);" \
               " half4 c = _main(_rng.xy + u * (_rng.zw - _rng.xy)); c.a *= half(_alpha); c.rgb *= c.a; return c; }"
        try:
            eff = skia.RuntimeEffect.MakeForShader(code)
        except RuntimeError as e:
            raise ValueError(f"Shader: {e}") from None
        return getattr(eff, "effect", eff)


# ---------- motion trails
def TracedPath(point, color=YELLOW, stroke_width=3.0, tail=None, fps=60, start=None):
    """The path a point has taken: TracedPath(dot) or TracedPath(lambda: plane.n2p(z())). tail=2 keeps the last 2 s,
    tapering away. Starts recording when it's created."""
    f = point.get_center if isinstance(point, Mob) else point
    t0 = start if start is not None else (CLOCK.scene.t if CLOCK.scene else 0.0)
    cache = {}
    from .mob import freeze, now
    f = freeze(f)

    def at(i):
        if i not in cache:
            keep, CLOCK.dep = (CLOCK.t, CLOCK.dep, CLOCK.ov, CLOCK.live), None
            CLOCK.t, CLOCK.ov = i / fps, {}
            try:
                CLOCK.live = 0
                for m in CLOCK.scene.upd if CLOCK.scene else ():  # a follower's position back then
                    for a, b, fn in m.upd:
                        if a <= CLOCK.t < b:
                            fn(m)
                CLOCK.live = keep[3]
                cache[i] = pt(f())[:2]
            finally:
                CLOCK.t, CLOCK.dep, CLOCK.ov, CLOCK.live = keep
        return cache[i]

    def build():
        t = now()
        i0, i1 = math.ceil(max(t0, t - tail if tail else t0) * fps), math.floor(t * fps + 1e-6)
        if CLOCK.t is None:
            cache.clear()
        P = [at(i) for i in range(i0, i1 + 1)] if i1 > i0 else []
        if P and t - i1 / fps > 1e-6:  # between samples: reach the point itself
            P.append(pt(f())[:2])
        if CLOCK.t is None:
            cache.clear()  # the timeline isn't finished: don't keep what was read from it
        if len(P) < 2:
            P = [pt(f())[:2]] * 2
        return Shape(Geom.line(np.array(P)), color=color, stroke_width=(0.0, stroke_width) if tail else stroke_width)
    return live(build)


def TracingTail(point, time_traced=1.5, **kw): return TracedPath(point, tail=time_traced, **kw)
