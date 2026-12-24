"""Ready-made pieces for algorithm and data videos: Cells (a row of values) and Code (a listing)."""
import keyword
import re

from .geom import C as CUBIC, L as LINE, M as MOVE, Q as QUAD, Z as CLOSE, Geom
from .mob import BLUE, DOWN, GREY_B, UP, WHITE, YELLOW, Group, Mob, rgb
from .shapes import Glyph, Integer, RoundedRectangle, Square, Tag, Tex, _nice

import numpy as np

__all__ = ["Cells", "Code"]


class Cells(Mob):
    """A row of values: Cells([5, 2, 8]). c[i] is a cell (box and value), .boxes, .values, .index (with index=True).
    Values are numbers, TeX strings, mobs or None (empty). colors: one color, a list, or a function of the value.
    Two rows line up with .arrange; c.swap(i, j) is the pair of animations that trades two cells."""

    def __init__(self, values, size=0.8, font_size=None, color=BLUE, fill_opacity=0.25, index=False, vertical=False, gap=0.0, **kw):
        super().__init__()
        fs = font_size or 48 * size / 0.8 * 0.85
        of = color if callable(color) else (lambda v, c=color: c) if isinstance(color, str) or color is None else None
        step = np.array([0.0, -(size + gap), 0.0] if vertical else [size + gap, 0.0, 0.0])
        self.cells, boxes, vals = [], [], []
        for i, v in enumerate(values):
            c = of(v) if of else color[i]
            box = Square(size, color=c or WHITE, stroke_width=2, fill_opacity=fill_opacity if c else 0.0).move_to(i * step)
            val = Group() if v is None else v if isinstance(v, Mob) else Tex(v if isinstance(v, str) else _nice(v), font_size=fs)
            if len(val.leaves()) and val.get_width() > 0.86 * size:
                val.set_width(0.86 * size)
            if len(val.leaves()):
                val.move_to(box)
            boxes.append(box)
            vals.append(val)
            self.cells.append(Group(box, val))
        self.boxes, self.values = Group(*boxes), Group(*vals)
        self.index = Group(*[Integer(i, font_size=max(24, fs * 0.55), color=GREY_B).next_to(b, UP if not vertical else np.array([-1.0, 0, 0]), 0.12)
                             for i, b in enumerate(boxes)]) if index else Group()
        self.add(*self.cells, self.index)
        self.center()
        for k, v in kw.items():
            getattr(self, "set_" + k)(v)

    def __getitem__(self, i): return Group(*self.cells[i]) if isinstance(i, slice) else self.cells[i]
    def __len__(self): return len(self.cells)
    def __iter__(self): return iter(self.cells)

    def swap(self, i, j, arc=np.pi / 2):
        """Animations that trade cells i and j (c[i] is the new one afterwards)."""
        a, b = self.cells[i], self.cells[j]
        pa, pb = a.get_center(), b.get_center()
        self.cells[i], self.cells[j] = b, a
        return [a.animate(path_arc=arc).move_to(pb), b.animate(path_arc=arc).move_to(pa)]


WORDS = {"python": set(keyword.kwlist) | {"self"},
         "c": set("auto break case char const continue default do double else enum extern float for goto if int long register return short signed sizeof "
                  "static struct switch typedef union unsigned void volatile while class public private new delete template using namespace bool true "
                  "false let var function async await import export from fn mut pub impl use match".split())}
THEME = {"word": "#7FB4E6", "string": "#A8CC8C", "number": "#D9B38C", "comment": "#7A7A7A", "call": "#E6D9A2"}
_font, _outline = {}, {}


def _mono():
    if not _font:
        import skia
        fm = skia.FontMgr()
        for name in ("Menlo", "SF Mono", "Consolas", "DejaVu Sans Mono", "Liberation Mono", "Courier New"):
            face = fm.matchFamilyStyle(name, skia.FontStyle())
            if face and face.getFamilyName() == name:
                break
        _font["f"] = skia.Font(face or skia.Typeface(), 1000)
        _font["adv"] = _font["f"].measureText("0") / 1000
    return _font["f"], _font["adv"]


def _char(ch):
    """Outline of a monospaced character, y up, in em, centered; and its center."""
    if ch not in _outline:
        import skia
        f, _ = _mono()
        path = f.getPath(f.textToGlyphs(ch)[0])
        pts, verbs = [], []
        for v, p in path or []:
            p = [(q.x() / 1000, -q.y() / 1000) for q in p]
            if v == skia.Path.kMove_Verb:
                verbs.append(MOVE); pts += p[:1]
            elif v == skia.Path.kLine_Verb:
                verbs.append(LINE); pts += p[1:2]
            elif v == skia.Path.kQuad_Verb:
                verbs.append(QUAD); pts += p[1:3]
            elif v == skia.Path.kCubic_Verb:
                verbs.append(CUBIC); pts += p[1:4]
            elif v == skia.Path.kClose_Verb:
                verbs.append(CLOSE)
        if not pts:
            _outline[ch] = None
        else:
            P = np.array(pts, float)
            c = (P.min(0) + P.max(0)) / 2
            _outline[ch] = Geom(P - c, bytes(verbs)), c
    return _outline[ch]


class Code(Mob):
    """A listing: Code('''def f(n): ...''', font_size=28). .line(3) or .line(3, 5) are lines (from 1), code["lo + hi"] every
    occurrence, t2c={"lo": BLUE} ties names to the picture. bar = code.bar(3) is a highlight behind a line; move it with
    bar.animate.move_to(code.bar(4)) (or Transform when the width should follow)."""

    def __init__(self, text, font_size=28, lang="python", color="#E8E8E8", t2c=None, numbers=False, spacing=1.45, **kw):
        super().__init__()
        lines = text.expandtabs(4).strip("\n").split("\n")
        cut = min((len(l) - len(l.lstrip()) for l in lines if l.strip()), default=0)
        lines = [l[cut:].rstrip() for l in lines]
        self.text, em, (_, adv) = "\n".join(lines), font_size / 96, _mono()
        tag, self._at_char, self.lines = Tag(f"Code({lines[0][:30]!r})"), {}, []
        self.em, self.adv, self.lead = em, adv * em, spacing * em
        cols, k = self._paint(self.text, lang, t2c or {}, color), 0
        for r, l in enumerate(lines):
            row = Group()
            for i, ch in enumerate(l):
                got = _char(ch) if not ch.isspace() else None
                if got:
                    g = Glyph()
                    g.s.update(geom=got[0], fill=rgb(cols[k + i]) + (1.0,), m=(em, 0.0, 0.0, em, i * self.adv + em * got[1][0], -r * self.lead + em * got[1][1]))
                    g.char, g.tag = ch, tag
                    self._at_char[k + i] = g
                    row.add(g)
            k += len(l) + 1
            self.lines.append(row)
        self.add(*self.lines)
        self._box = Mob()._shape(Geom.rect(max(map(len, lines)) * self.adv, len(lines) * self.lead), stroke_width=0)
        self._box.shift((max(map(len, lines)) * self.adv / 2, -(len(lines) - 1) * self.lead / 2 + 0.3 * em, 0))
        self.add(self._box)
        if numbers:
            self.numbers = Group(*[Tex(str(i + 1), font_size=max(24, font_size * 0.8), color=THEME["comment"]).move_to((-1.2 * self.adv, -i * self.lead + 0.3 * em, 0))
                                   for i in range(len(lines))])
            self.add(self.numbers)
        self.center()
        for k, v in kw.items():
            getattr(self, "set_" + k)(v)

    @staticmethod
    def _paint(text, lang, t2c, base):
        cols = [base] * len(text)
        words = WORDS.get(lang, WORDS["c"] if lang else set())
        note = r"#[^\n]*" if lang == "python" else r"//[^\n]*"
        pat = re.compile(rf"(?P<comment>{note})|(?P<string>\"[^\"\n]*\"|'[^'\n]*')|(?P<number>\b\d[\w.]*\b)|(?P<name>[A-Za-z_]\w*)(?P<open>\s*\()?")
        for m in pat.finditer(text):
            kind = m.lastgroup if m.lastgroup in ("comment", "string", "number") else "word" if m["name"] in words else "call" if m["open"] else None
            if kind:
                a, b = (m.start("name"), m.end("name")) if m["name"] else m.span()
                cols[a:b] = [THEME[kind]] * (b - a)
        for part, c in t2c.items():
            for a, b in Code._find(text, part):
                cols[a:b] = [c] * (b - a)
        return cols

    @staticmethod
    def _find(text, part):
        edge = lambda c, s: s if c.isalnum() or c == "_" else ""
        return [m.span() for m in re.finditer(edge(part[0], r"(?<!\w)") + re.escape(part) + edge(part[-1], r"(?!\w)"), text)]

    def __getitem__(self, i):
        if not isinstance(i, str):
            return super().__getitem__(i)
        occ = self._find(self.text, i)
        if not occ:
            raise KeyError(f"{i!r} is not in the code:\n{self.text}")
        return Group(*[Group(*[self._at_char[k] for k in range(a, b) if k in self._at_char]) for a, b in occ])

    def line(self, a, b=None): return Group(*self.lines[a - 1:b or a])

    def bar(self, a, b=None, color=YELLOW, opacity=0.16, full=True):
        """A highlight behind lines a..b."""
        n, k = len(self.lines), (self._box.get_height() / (len(self.lines) * self.lead))
        y0 = self._box.get_top()[1] - (a - 1) * self.lead * k
        h = ((b or a) - a + 1) * self.lead * k
        w = self._box.get_width() + 0.3 * k
        return RoundedRectangle(w, h, 0.06, color=color, stroke_width=0, fill_opacity=opacity).move_to((self._box.get_center()[0], y0 - h / 2, 0)).set_z_index(-1)
