"""Math and prose typesetting in Computer Modern, with no LaTeX install.

    typeset(R"\\frac{d}{dt} e^{i\\pi}")        -> Layout: one filled outline per glyph, in em, y up
    typeset_text("The area is $\\pi r^2$")     -> the same, for prose with inline math
    find(layout, R"e^{i\\pi}")                 -> glyph indices of every occurrence

MathJax's TeX parser and Computer Modern outlines run in an embedded V8 that starts on the first cache
miss. Results are cached in memory and in ~/.cache/ltk/tex, so most processes never start it.
Paths use only M L Q C Z, are closed, and are filled with the nonzero rule. Treat layouts as read-only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import unicodedata
from dataclasses import dataclass, field

VERSION = 4                      # bump when output changes; old cache entries are then ignored
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "tex")
CACHE_DIR = os.path.join(os.environ.get("LTK_CACHE") or os.path.expanduser("~/.cache/ltk"), "tex")

__all__ = ["Glyph", "Layout", "TexError", "typeset", "typeset_text", "typeset_many", "find", "describe", "shutdown"]


class TexError(ValueError):
    """Bad TeX. `message` is MathJax's, `source` the TeX, `pos` the offset in it (or None)."""

    def __init__(self, message, source="", pos=None):
        self.message, self.source, self.pos = message, source, pos
        super().__init__(_caret(message, source, pos))


@dataclass
class Glyph:
    char: str                    # "x", "∫", "="; "" for rules
    path: str                    # absolute M L Q C Z, em, y up, final position
    bbox: tuple                  # (x0, y0, x1, y1) of the ink, em
    kind: str                    # "glyph" | "rule"
    src: int = 0                 # 1-based index into list(layout.parts) of the outermost part, 0 if in none
    style: str = "normal"        # "italic", "normal", "bold", "double-struck", "calligraphic", ...
    color: str | None = None     # from \color / \textcolor, as written


@dataclass
class Layout:
    tex: str
    glyphs: list
    width: float
    height: float
    depth: float
    parts: dict = field(default_factory=dict)     # name -> glyph indices, from \part{name}{...} and {{...}}
    text: bool = False                            # True when it came from typeset_text
    # Per glyph (slots, token, position in token): where it sits (numerator, superscript...). Used by find.
    where: list = field(default_factory=list, repr=False)
    plain: str = field(default="", repr=False)    # prose: the text as set, and each glyph's span in it
    spans: list = field(default_factory=list, repr=False)

    def __repr__(self):
        return (f"Layout({self.tex!r}, {len(self.glyphs)} glyphs, {self.width:.2f} x {self.height:.2f}+{self.depth:.2f} em"
                + (f", parts={list(self.parts)}" if self.parts else "") + ")")


# ---------------------------------------------------------------- engine
_lock = threading.RLock()
_engine = None
_memory: dict = {}


def _js(name, *args):
    global _engine
    with _lock:
        if _engine is None:
            from py_mini_racer import MiniRacer
            engine = MiniRacer()
            with open(os.path.join(ASSETS, "mathjax-ltk.min.js"), encoding="utf-8") as f:
                engine.eval(f.read())
            _engine = engine
        try:
            return _engine.call(name, *args, timeout_sec=30)
        except Exception as e:                     # timeout or out of memory: start afresh next time
            shutdown()
            raise TexError(f"The TeX engine failed ({type(e).__name__}: {str(e)[:200]})", str(args[0]) if args else "") from e


def shutdown():
    """Free the JS engine (it restarts by itself on the next cache miss)."""
    global _engine
    with _lock:
        engine, _engine = _engine, None
        if engine is not None:
            engine.close()
            del engine
            try:                                   # macOS keeps the freed pages unless asked
                import ctypes
                ctypes.CDLL(None).malloc_zone_pressure_relief(None, 0)
            except (AttributeError, OSError):
                pass


# ---------------------------------------------------------------- cache
def _cached(key_parts, make):
    key = json.dumps([VERSION, *key_parts], ensure_ascii=False)
    hit = _memory.get(key)
    if hit is not None:
        return hit
    path = os.path.join(CACHE_DIR, hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()[:32] + ".json")
    layout = None
    try:
        with open(path, encoding="utf-8") as f:
            layout = _load(json.load(f))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if layout is None:
        layout = make()
        try:
            os.makedirs(CACHE_DIR, exist_ok=True)
            tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(_dump(layout), f, ensure_ascii=False, separators=(",", ":"))
            os.replace(tmp, path)
        except OSError:
            pass                                  # a read-only home only costs speed
    _memory[key] = layout
    return layout


def _dump(o):
    return {"tex": o.tex, "size": [o.width, o.height, o.depth], "parts": o.parts, "text": o.text, "plain": o.plain,
            "spans": o.spans, "where": o.where,
            "glyphs": [[g.char, g.path, g.bbox, g.kind, g.src, g.style, g.color] for g in o.glyphs]}


def _load(d):
    return Layout(d["tex"], [Glyph(c, p, tuple(b), *rest) for c, p, b, *rest in d["glyphs"]], *d["size"], d["parts"],
                  d["text"], [_where(w) for w in d["where"]], d["plain"], [tuple(s) for s in d["spans"]])


def _where(w):
    return tuple((n, s) for n, s in w[0]), w[1], w[2]


# ---------------------------------------------------------------- math
def typeset(tex, *, display=True) -> Layout:
    """Typeset math. Parts can be named with \\part{name}{...} or {{...}}; neither changes the spacing."""
    m = re.fullmatch(r"\s*(?:\$\$(.+)\$\$|\$([^$]+)\$|\\\[(.+)\\\]|\\\((.+)\\\))\s*", tex, re.S)
    if m:                                          # "$x$" -> "x"
        tex = next(g for g in m.groups() if g is not None)
    return _cached(["math", tex, bool(display)], lambda: _math(tex, bool(display)))


def typeset_many(items, *, display=True, free=False) -> list:
    """typeset() for a list. free=True shuts the engine down afterwards."""
    try:
        return [typeset(t, display=display) for t in items]
    finally:
        if free:
            shutdown()


def _math(tex, display):
    raw = json.loads(_js("ltkTex", tex, display))
    if "unknown" in raw:
        _teach(raw["unknown"], tex)
        raw = json.loads(_js("ltkTex", tex, display))
        if "unknown" in raw:
            raise TexError(f"No glyph for {raw['unknown'][0][0]!r}", tex, _index(tex, raw["unknown"][0][0]))
    if "error" in raw:
        message = raw["error"]
        if raw.get("id") == "UndefinedControlSequence":
            import difflib
            near = difflib.get_close_matches(message.split("\\")[-1].strip(), json.loads(_js("ltkMacros")), 3, .7)
            message += f" (did you mean {', '.join(chr(92) + n for n in near)}?)" if near else ""
        raise TexError(message, tex, _position(tex, raw))
    glyphs, where, parts = [], [], {}
    for i, r in enumerate(raw["g"]):
        char, style = _plain(r["c"], r["s"])
        path, bbox = r["p"], r["b"]
        if r.get("n") or r.get("st"):
            path, bbox = _solid(r.get("n") or [path], r.get("st"))
        rule = not char or (char == "―" and r["k"] == "mo")      # "―": \\overline, \\underline
        names = [n for n, _ in r["q"]]
        for n in names:
            parts.setdefault(n, []).append(i)
        glyphs.append(Glyph("" if rule else char, path, tuple(bbox), "rule" if rule else "glyph",
                            list(parts).index(names[0]) + 1 if names else 0, style, r.get("col")))
        where.append((tuple((n, s) for n, s in r["x"]), r["t"], r["i"]))
    return Layout(tex, glyphs, raw["w"], raw["h"], raw["d"], parts, False, where)


_LETTERLIKE = {"ℂ": "double-struck", "ℍ": "double-struck", "ℕ": "double-struck", "ℙ": "double-struck",
               "ℚ": "double-struck", "ℝ": "double-struck", "ℤ": "double-struck", "ℎ": "italic"}
_STYLES = [("DOUBLE-STRUCK", "double-struck"), ("SANS-SERIF", "sans-serif"), ("MONOSPACE", "monospace"),
           ("FRAKTUR", "fraktur"), ("SCRIPT", "script"), ("BOLD ITALIC", "bold-italic"), ("BOLD", "bold"), ("ITALIC", "italic")]


def _plain(char, style):
    """MathJax's code point and variant -> (plain character, style): 𝑥 -> ("x", "italic")."""
    if not char:
        return "", "normal"
    if 0x1D400 <= ord(char) <= 0x1D7FF:
        name = unicodedata.name(char, "")
        style = next((s for k, s in _STYLES if k in name), "normal")
        return unicodedata.normalize("NFKC", char), style
    if char in _LETTERLIKE:
        return unicodedata.normalize("NFKC", char), _LETTERLIKE[char]
    if style == "italic" and not char.isalpha():
        style = "normal"
    return char, style


def _solid(pieces, stroke):
    """One clean outline from overlapping pieces (a tall parenthesis is three), or from a stroked line."""
    import skia
    whole = skia.Path()
    for path in pieces:
        p = skia.Path()
        for op, args in re.findall(r"([MLQCZ])([^MLQCZ]*)", path):
            v = [float(x) * 1000 for x in args.split()]
            {"M": p.moveTo, "L": p.lineTo, "Q": p.quadTo, "C": p.cubicTo, "Z": p.close}[op](*v)
        if stroke:
            line, p = p, skia.Path()
            skia.Paint(Style=skia.Paint.kStroke_Style, StrokeWidth=stroke * 1000).getFillPath(line, p)
        whole = skia.Op(whole, p, skia.kUnion_PathOp)       # pieces may wind either way
    p = skia.AsWinding(whole)
    out, verb = [], skia.Path.Verb
    for v, pts in p:
        if v == verb.kConic_Verb:
            raise ValueError("unexpected conic")
        op = {verb.kMove_Verb: "M", verb.kLine_Verb: "L", verb.kQuad_Verb: "Q", verb.kCubic_Verb: "C", verb.kClose_Verb: "Z"}.get(v)
        if op:
            pts = pts if op == "M" else [] if op == "Z" else pts[1:]
            out.append(op + " ".join(f"{round(q.x() / 1000, 5):g} {round(q.y() / 1000, 5):g}" for q in pts))
    r = p.computeTightBounds()
    return "".join(out), [round(v / 1000, 5) for v in (r.left(), r.top(), r.right(), r.bottom())]


# ---------------------------------------------------------------- errors
def _index(s, sub):
    i = s.find(sub)
    return i if i >= 0 else None


def _position(tex, raw):
    """Map MathJax's (inner string, offset) back to the source, when it is unambiguous."""
    pos = None
    if raw.get("at"):
        inner, i = raw["at"]
        if inner == tex or (inner and tex.count(inner) == 1):
            pos = tex.index(inner) + min(i, len(inner))
    m = re.search(r"\\(?:[A-Za-z]+|.)", raw["error"])
    if m:                                          # point at the command, not after it
        k = tex.rfind(m.group(), 0, pos)
        return k if k >= 0 else pos
    if pos and raw["error"].startswith(("Misplaced &", "Extra close brace")):
        return pos - 1
    return pos


def _caret(message, source, pos):
    if not source:
        return message
    if pos is None:
        return f"{message}\n  in: {source}"
    start = source.rfind("\n", 0, pos) + 1
    end = source.find("\n", pos)
    line = source[start:end if end >= 0 else len(source)]
    col = pos - start
    if col > 60:
        line, col = "…" + line[col - 50:], 51
    if len(line) > 100:
        line = line[:100] + "…"
    return f"{message}\n  {line}\n  {' ' * col}^"


# ---------------------------------------------------------------- roman text
_faces: dict = {}
_LIGATURES = {"ffi": "ﬃ", "ffl": "ﬄ", "ff": "ﬀ", "fi": "ﬁ", "fl": "ﬂ"}
_UNLIGATE = {v: k for k, v in _LIGATURES.items()}


def _face(name):
    """{"glyphs": {char: [advance, path]}, "kern": {left: {right: value}}}, 1000 units per em."""
    face = _faces.get(name)
    if face is None:
        with open(os.path.join(ASSETS, "symbols.json" if name == "symbols" else f"roman-{name}.json"), encoding="utf-8") as f:
            face = json.load(f)
        if name != "symbols":
            face["kern"] = {a: {b: int(v) for v, bs in d.items() for b in bs} for a, d in face["kern"].items()}
        _faces[name] = face
    return face


def _teach(unknown, tex):
    """Give MathJax the characters its font lacks: é, ş from the roman faces, 𝟙, ⨝ from Latin Modern Math."""
    for text, variant in unknown:
        face = _face({"bold": "bold", "italic": "italic", "-tex-mathit": "italic", "bold-italic": "bolditalic"}.get(variant, "regular"))
        for ch in text:
            g = face["glyphs"].get(ch) or _face("symbols").get(ch)
            if g is None:
                raise TexError(f"No glyph for {ch!r} (U+{ord(ch):04X}) in the math or roman font", tex, _index(tex, ch))
            _, y0, _, y1 = _bounds(g[1]) if g[1] else (0, 0, 0, 0)
            _js("ltkAddGlyph", variant, ord(ch), max(y1, 0) / 1000, max(-y0, 0) / 1000, g[0] / 1000,
                g[1][1:-1] if g[1] else "")


def _bounds(path):
    """Ink box of an M/L/C/Q/Z path."""
    xs, ys, x, y = [], [], 0.0, 0.0
    for op, args in re.findall(r"([MLQCZ])([^MLQCZ]*)", path):
        v = [float(t) for t in args.split()]
        if op == "Z":
            continue
        for out, p0, p in ((xs, x, v[0::2]), (ys, y, v[1::2])):
            out.append(p[-1])
            ts = []
            if op == "Q":
                d = p0 - 2 * p[0] + p[1]
                ts = [(p0 - p[0]) / d] if d else []
            elif op == "C":
                a, b, c = -p0 + 3 * p[0] - 3 * p[1] + p[2], 2 * (p0 - 2 * p[0] + p[1]), p[0] - p0
                if abs(a) < 1e-9:
                    ts = [-c / b] if b else []
                elif b * b - 4 * a * c >= 0:
                    q = (b * b - 4 * a * c) ** .5
                    ts = [(-b + q) / (2 * a), (-b - q) / (2 * a)]
            for t in ts:
                if 0 < t < 1:
                    u = 1 - t
                    out.append(u * u * p0 + 2 * u * t * p[0] + t * t * p[1] if op == "Q" else
                               u ** 3 * p0 + 3 * u * u * t * p[0] + 3 * u * t * t * p[1] + t ** 3 * p[2])
        x, y = v[-2:]
    return min(xs), min(ys), max(xs), max(ys)


def _moved(path, dx, dy, k=1.0):
    def pairs(m):
        v = m.group(2).split()
        return m.group(1) + " ".join(f"{round(float(t) * k + (dy if i % 2 else dx), 5):g}" for i, t in enumerate(v))
    return re.sub(r"([MLQC])([^MLQCZ]*)", pairs, path)


def typeset_text(text, *, bold=False, italic=False, align="center", width=None) -> Layout:
    r"""Typeset prose in Computer Modern Roman, with $...$ inline math ($$...$$ for display style).

    "\n" or "\\" breaks lines; width (em) also wraps them. align is "center", "left" or "right".
    \textbf{} \textit{} \emph{} \part{name}{...} and {{...}} work; so do TeX's -- --- ``quotes'' and \$ \% \&.
    The first baseline is y=0."""
    if align not in ("center", "left", "right"):
        raise ValueError(f"align must be 'center', 'left' or 'right', not {align!r}")
    return _cached(["text", text, bool(bold), bool(italic), align, width],
                   lambda: _prose(text, bool(bold), bool(italic), align, width))


_ESCAPES = {"$": "$", "%": "%", "&": "&", "#": "#", "_": "_", "{": "{", "}": "}", " ": " ", ",": "\u2009",
            "ldots": "…", "dots": "…", "textbackslash": "\\", "quad": "\u2003", "qquad": "\u2003\u2003"}


def _group(s, i, what):
    """s[i] is "{": the offsets of the group's content."""
    depth, j = 0, i
    while j < len(s):
        if s[j] == "\\":
            j += 1
        elif s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if not depth:
                return i + 1, j
        j += 1
    raise TexError(f"Missing close brace after {what}", s, i)


def _scan(s, i, end, bold, italic, parts, out):
    """Append ("char", c, bold, italic, parts) / ("math", tex, display, parts) / ("break",) items to out."""
    def put(c):
        out.append(("char", c, bold, italic, parts))
    while i < end:
        c = s[i]
        if c == "$" or s.startswith("\\(", i):
            mark = "$$" if s.startswith("$$", i) else c
            close = "\\)" if c == "\\" else mark
            a = i + (2 if c == "\\" else len(mark))
            j = a
            while j < end and not s.startswith(close, j):
                j += 2 if s[j] == "\\" else 1
            if j >= end:
                raise TexError(f"Unclosed {mark if c == '$' else chr(92) + '('} (write \\$ for a dollar sign)", s, i)
            out.append(("math", s[a:j], mark == "$$", parts))
            i = j + len(close)
        elif c == "\\":
            m = re.compile(r"\\([A-Za-z]+|.)", re.S).match(s, i)
            name = m.group(1) if m else ""
            if name == "\\":
                out.append(("break",))
                i += 2
                while i < end and s[i] in " \n":
                    i += 1
                    if s[i - 1] == "\n":
                        break
            elif name in ("textbf", "textit", "emph", "text", "textrm", "part"):
                i = m.end()
                inner = parts
                if name == "part":
                    a, b = _group(s, i, "\\part") if i < end and s[i] == "{" else (i, i)
                    if a == b:
                        raise TexError("Use \\part{name}{text}", s, i)
                    inner, i = parts + (s[a:b].strip(),), b + 1
                if i >= end or s[i] != "{":
                    raise TexError(f"Missing argument for \\{name}", s, min(i, len(s) - 1))
                a, b = _group(s, i, f"\\{name}")
                _scan(s, a, b, bold or name == "textbf", (not italic) if name == "emph" else italic or name == "textit", inner, out)
                i = b + 1
            elif name in _ESCAPES:
                for ch in _ESCAPES[name]:
                    put(ch)
                i = m.end()
                if name.isalpha() and i < end and s[i] == " ":
                    i += 1
            else:
                raise TexError(f"\\{name} is not available in text; put math between $...$", s, i)
        elif s.startswith("{{", i):
            a, b = _group(s, i, "{{")
            if s[a] == "{" and _group(s, a, "{{")[1] == b - 1:
                _scan(s, a + 1, b - 1, bold, italic, parts + (s[a + 1:b - 1].strip(),), out)
            else:
                _scan(s, a, b, bold, italic, parts, out)
            i = b + 1
        elif c in "{}":
            i += 1
        elif c == "\n":
            out.append(("break",))
            i += 1
        elif s.startswith("---", i):
            put("—")
            i += 3
        elif s.startswith("--", i):
            put("–")
            i += 2
        elif s.startswith("``", i) or s.startswith("\'\'", i):
            put("“" if c == "`" else "”")
            i += 2
        else:
            before = s[i - 1] if i else " "
            opening = before.isspace() or before in "([{—–-`“‘"
            put({"\'": "‘" if opening and not s[i + 1:i + 2].isdigit() else "’", '"': "“" if opening else "”", "`": "‘",
                 "~": "\u00a0", "\t": " "}.get(c, c))
            i += 1


_SPACE = {" ": 1.0, "\u00a0": 1.0, "\u2003": 3.0, "\u2009": .5}


def _prose(text, bold, italic, align, width):
    items: list = []
    _scan(text, 0, len(text), bold, italic, (), items)
    lines: list = [[]]
    for it in items:                               # collapse runs of spaces, as TeX does
        if it[0] == "break":
            lines.append([])
        elif it[:2] == ("char", " ") and (not lines[-1] or lines[-1][-1][:2] == ("char", " ")):
            pass
        else:
            lines[-1].append(it)
    rows, plain = [], []
    for line in lines:
        while line and line[-1][:2] == ("char", " "):
            line.pop()
        rows += _wrap(_boxes(line, text, plain), width)
        plain.append("\n")
    full = max((r[1] for r in rows), default=0.0)
    glyphs, spans, where, parts = [], [], [], {}
    y, prev = 0.0, None
    for boxes, w in rows:
        up = max([.7] + [b["h"] for b in boxes])
        if prev is not None:
            y -= max(1.2, prev + up + .1)
        prev = max([.2] + [b["d"] for b in boxes])
        x = {"center": (full - w) / 2, "left": 0.0, "right": full - w}[align] - (boxes[0]["x"] if boxes else 0)
        for b in boxes:
            for g, wh in b["glyphs"]:
                dx = x + b["x"]
                box = g.bbox
                for name in b["parts"]:
                    parts.setdefault(name, []).append(len(glyphs))
                names = list(b["parts"])
                for name, idx in (b["inner"] or {}).items():
                    if wh[3] in idx:
                        parts.setdefault(name, []).append(len(glyphs))
                        names.append(name)
                glyphs.append(Glyph(g.char, _moved(g.path, dx, y), (round(box[0] + dx, 5), round(box[1] + y, 5), round(box[2] + dx, 5),
                              round(box[3] + y, 5)), g.kind, list(parts).index(names[0]) + 1 if names else 0, g.style, g.color))
                where.append((wh[0], wh[1], wh[2]))
                spans.append(b["span"])
    height = max([.7 if rows else 0.0] + [b["h"] for b in (rows[0][0] if rows else [])])
    return Layout(text, glyphs, round(full, 5), round(height, 5), round((prev or 0) - y, 5), parts, True, where, "".join(plain), spans)


def _boxes(line, source, plain):
    """Lay one line out from x=0: ligatures, kerning, spaces, math. Appends its characters to plain."""
    out, x, i, prev = [], 0.0, 0, None
    size = sum(map(len, plain))
    while i < len(line):
        it = line[i]
        i += 1
        if it[0] == "math":
            inner = typeset(it[1], display=it[2])
            text = f"${it[1].strip()}$"
            wh = [(*w, k) for k, w in enumerate(inner.where)]
            out.append({"x": x, "w": inner.width, "h": inner.height, "d": inner.depth, "glyphs": list(zip(inner.glyphs, wh)),
                        "parts": it[3], "inner": inner.parts, "span": (size, size + len(text)), "space": False})
            plain.append(text)
            size += len(text)
            x += inner.width
            prev = None
            continue
        _, c, b, em, parts = it
        name = ("bold" if b else "") + ("italic" if em else "") or "regular"
        face = _face(name)
        n = 1
        for lig in ("ffi", "ffl", "ff", "fi", "fl"):
            if c == "f" and [q[1:] for q in line[i - 1:i - 1 + len(lig)]] == [(ch, b, em, parts) for ch in lig]:
                c, n = _LIGATURES[lig], len(lig)
                break
        i += n - 1
        shown = _UNLIGATE.get(c, c)
        style = {"regular": "normal", "bolditalic": "bold-italic"}.get(name, name)
        if c in _SPACE:
            w = face["glyphs"][" "][0] / 1000 * _SPACE[c]
            out.append({"x": x, "w": w, "h": 0, "d": 0, "glyphs": [], "parts": parts, "inner": None, "span": (size, size + 1),
                        "space": c == " "})
            prev = None
        elif c in face["glyphs"]:
            cut = _faces.setdefault("cut", {})
            if (name, c) not in cut:
                adv, path = face["glyphs"][c]
                cut[name, c] = adv, _moved(path, 0, 0, .001), tuple(v / 1000 for v in _bounds(path)) if path else (0, 0, 0, 0)
            adv, path, box = cut[name, c]
            if prev and prev[0] == name:
                x += face["kern"].get(prev[1], {}).get(c, 0) / 1000
            g = Glyph(c, path, box, "glyph", 0, style)
            w = adv / 1000
            out.append({"x": x, "w": w, "h": max(0, box[3]), "d": max(0, -box[1]), "glyphs": [(g, ((), -1, 0, 0))] if path else [],
                        "parts": parts, "inner": None, "span": (size, size + len(shown)), "space": False})
            prev = (name, c)
        else:                                      # π, √, ∈ … written straight in prose
            try:
                inner = typeset(c, display=False)
            except TexError:
                raise TexError(f"No glyph for {c!r} (U+{ord(c):04X}) in the roman or math font", source, _index(source, c)) from None
            w = inner.width
            out.append({"x": x, "w": w, "h": inner.height, "d": inner.depth, "glyphs": [(g, (*wh, 0)) for g, wh in zip(inner.glyphs, inner.where)],
                        "parts": parts, "inner": None, "span": (size, size + 1), "space": False})
            prev = None
        plain.append(shown)
        size += len(shown)
        x += w
    return out


def _wrap(boxes, width):
    """Split a line at spaces so it fits in width (greedy). -> [(boxes, width)]"""
    def done(row):
        while row and row[-1]["space"]:
            row.pop()
        return row, (row[-1]["x"] + row[-1]["w"] - row[0]["x"]) if row else 0.0
    if not width:
        return [done(boxes)]
    rows, row, cut = [], [], None
    for b in boxes:
        row.append(b)
        if b["space"]:
            cut = len(row)
        elif cut and b["x"] + b["w"] - row[0]["x"] > width:
            rows.append(done(row[:cut]))
            row, cut = row[cut:], None
    return rows + [done(row)]


# ---------------------------------------------------------------- find
def find(layout, sub_tex) -> list:
    """Every occurrence of a sub-expression, each as a list of glyph indices.

    In prose, sub_tex is text ("the area") or math ("$r^2$"). A part name works too. ValueError if absent."""
    if layout.text:
        hits = _find_text(layout, sub_tex)
    else:
        hits = _find_math(layout, _sub(sub_tex, layout.tex))
    if not hits and sub_tex.strip() in layout.parts:
        hits = [list(layout.parts[sub_tex.strip()])]
    if not hits:
        raise ValueError(_missing(layout, sub_tex))
    return hits


def _sub(sub_tex, source):
    try:
        return typeset(sub_tex)
    except TexError:
        # A fragment that is not a formula on its own: "\left(", "&= x", "a \\ b"
        loose = re.sub(r"\\(left|right|middle|[bB]igg?[lrm]?)(?![A-Za-z])\s*\.?", " ", sub_tex)
        loose = re.sub(r"\\\\(\[[^]]*\])?|(?<!\\)&", " ", loose)
        if loose == sub_tex:
            raise
        return typeset(loose)


def _find_math(layout, sub):
    if not sub.glyphs:
        return []
    want = [(g.char, g.kind, g.style) for g in sub.glyphs]
    have = [(g.char, g.kind, g.style) for g in layout.glyphs]
    s, f = (sub.where, _edges(sub)), (layout.where, _edges(layout))
    hits, i = [], 0
    while i < len(have):
        hit = _match(i, want, *s, have, *f) if have[i] == want[0] else None
        if hit:
            hits.append(hit)
        i = hit[-1] + 1 if hit and hit[-1] - hit[0] == len(hit) - 1 else i + 1
    return hits


def _edges(layout):
    r"""Per glyph: does a word or number begin / end there? The i of \sin and the 2 of 12 do neither."""
    ends = [[True, True] for _ in layout.glyphs]
    for i in range(1, len(ends)):
        (_, tok0, pos0), (_, tok1, pos1) = layout.where[i - 1], layout.where[i]
        a, b = layout.glyphs[i - 1].char, layout.glyphs[i].char
        if tok0 == tok1 and pos1 == pos0 + 1 and ((a.isalnum() and b.isalnum()) or (a in "0123456789.," and b in "0123456789.,")):
            ends[i - 1][1] = ends[i][0] = False
    return ends


def _match(i, want, swhere, sedge, have, fwhere, fedge):
    base = len(fwhere[i][0]) - len(swhere[0][0])   # how deep in the formula the sub-expression sits
    if base < 0:
        return None
    prefix = fwhere[i][0][:base]
    nodes, back, toks, taken = {}, {}, {}, {}      # sub node <-> formula node, sub token <-> (formula token, offset)
    out, j = [], i
    for k, (slots, tok, pos) in enumerate(swhere):
        skipped = set()
        while True:
            if j >= len(have):
                return None
            full, ftok, fpos = fwhere[j]
            here = (ftok, fpos - pos)
            if (have[j] == want[k] and full[:base] == prefix and len(full) == base + len(slots)
                    and all(fs == ss and nodes.get(sn, fn) == fn and back.get(fn, sn) == sn
                            for (fn, fs), (sn, ss) in zip(full[base:], slots))
                    and toks.get(tok, here) == here and taken.get(here, tok) == tok
                    and (fedge[j][0] or not sedge[k][0]) and (fedge[j][1] or not sedge[k][1])):
                break
            # x^2 is also found in x_1^2: step over the other script of the same base
            step = next((n for n, slot in full[base:] if slot in ("sub", "sup")), None)
            if not out or full[:base] != prefix or step is None or step in back:
                return None
            skipped.add(step)
            j += 1
        if skipped - {n for n, _ in full}:
            return None
        for (fn, _), (sn, _) in zip(full[base:], slots):
            nodes[sn], back[fn] = fn, sn
        toks[tok], taken[here] = here, tok
        out.append(j)
        j += 1
    return out


def _find_text(layout, sub):
    math = re.fullmatch(r"\s*\$+([^$]+)\$+\s*", sub)
    if not math:
        try:
            want = typeset_text(sub).plain
        except TexError:
            want = ""                              # "r^2", "\\pi": math without its dollars
        hits = _find_plain(layout, " ".join(want.split()))
        if hits:
            return hits
    tex = math.group(1) if math else sub
    try:
        small = _sub(tex, layout.tex)
    except TexError:
        return []
    hits = []
    for span in sorted(set(layout.spans)):
        if layout.plain[span[0]] == "$":
            idx = [i for i, sp in enumerate(layout.spans) if sp == span]
            piece = Layout("", [layout.glyphs[i] for i in idx], 0, 0, 0, where=[layout.where[i] for i in idx])
            hits += [[idx[i] for i in hit] for hit in _find_math(piece, small)]
    return hits


def _find_plain(layout, want):
    if not want:
        return []
    text = layout.plain.replace("\n", " ").replace("\u00a0", " ")
    maths = {sp for sp in layout.spans if layout.plain[sp[0]] == "$"}
    hits, at = [], text.find(want)
    while at >= 0:
        end = at + len(want)
        whole = not (want[0].isalnum() and at and text[at - 1].isalnum()) and \
            not (want[-1].isalnum() and end < len(text) and text[end].isalnum()) and \
            not any(a < end and b > at and not (at <= a and b <= end) for a, b in maths)
        if whole:
            hit = [i for i, (a, b) in enumerate(layout.spans) if a < end and b > at]
            if hit:
                hits.append(hit)
        at = text.find(want, end if whole else at + 1)
    return hits


# ---------------------------------------------------------------- help for whoever wrote the TeX
_NAMES = dict(zip("αβγδϵεζηθϑικλμνξπϖρϱσςτυϕφχψωΓΔΘΛΞΠΣΥΦΨΩ",
                  r"alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi pi varpi rho "
                  r"varrho sigma varsigma tau upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi "
                  r"Psi Omega".split()))
_NAMES.update({"∑": "sum", "∏": "prod", "∫": "int", "∬": "iint", "∭": "iiint", "∮": "oint", "∞": "infty", "∂": "partial", "∇": "nabla",
               "√": "sqrt{}", "≤": "le", "≥": "ge", "≠": "ne", "≈": "approx", "≡": "equiv", "∼": "sim", "≅": "cong", "∝": "propto",
               "→": "to", "←": "leftarrow", "⇒": "Rightarrow", "⟹": "implies", "⟺": "iff", "↦": "mapsto", "∈": "in", "∉": "notin",
               "⊂": "subset", "⊆": "subseteq", "∪": "cup", "∩": "cap", "∀": "forall", "∃": "exists", "×": "times", "⋅": "cdot",
               "÷": "div", "±": "pm", "∓": "mp", "∘": "circ", "⋯": "cdots", "…": "ldots", "⋮": "vdots", "⋱": "ddots", "ℏ": "hbar",
               "ℓ": "ell", "{": "{", "}": "}", "⟨": "langle", "⟩": "rangle", "‖": "|", "∣": "mid", "%": "%", "$": "$", "#": "#", "&": "&", "∥": "parallel", "⊥": "perp", "†": "dagger",
               "^": "hat{}", "ˆ": "hat{}", "~": "tilde{}", "˜": "tilde{}", "¯": "bar{}", "ˉ": "bar{}", "˙": "dot{}", "¨": "ddot{}",
               "⃗": "vec{}", "⏞": "overbrace{}", "⏟": "underbrace{}"})
_FUNCTIONS = set("arccos arcsin arctan arg cos cosh cot coth csc deg det dim exp gcd hom inf ker lg lim ln log max min Pr sec sin sinh "
                 "sup tan tanh".split())
_WRAP = {"bold": "mathbf", "bold-italic": "boldsymbol", "double-struck": "mathbb", "calligraphic": "mathcal", "script": "mathscr",
         "fraktur": "mathfrak", "sans-serif": "mathsf", "monospace": "mathtt", "calligraphic-bold": "boldsymbol\\mathcal"}


def _tokens(layout):
    """[(TeX that finds it, [glyph indices])] in reading order."""
    out: list = []
    last = None
    for i, (g, (_, tok, pos)) in enumerate(zip(layout.glyphs, layout.where)):
        if last is not None and tok == last[0] and g.kind == "glyph" and tok >= 0:
            out[-1][1].append(i)
            out[-1][2].append((pos, g.char))
        else:
            out.append((g, [i], [(pos, g.char)]))
        last = (tok,) if g.kind == "glyph" else None
    named = []
    for g, idx, chars in out:
        word, at = "", chars[0][0]
        for pos, ch in chars:
            word += " " * (pos > at) + _UNLIGATE.get(ch, ch)
            at = pos + 1
        named.append((_tex_name(word, g), idx))
    return named


def _tex_name(word, g):
    if g.kind == "rule":
        return "(line)"
    if g.style in _WRAP:
        return f"\\{_WRAP[g.style]}{{{word}}}"
    if word in _FUNCTIONS:
        return "\\" + word
    if word in _NAMES:
        return "\\" + _NAMES[word]
    if g.style == "normal" and any(c.isalpha() for c in word):
        return f"\\text{{{word}}}" if len(word) > 1 else f"\\mathrm{{{word}}}"
    return {"−": "-", "′": "'", "″": "''", "‴": "'''", "∗": "*"}.get(word, word)


def describe(layout) -> str:
    """One line for an agent: every symbol, as TeX, with its glyph indices."""
    if layout.text:
        text, out = layout.plain.rstrip("\n"), []
        for m in re.finditer(r"\$[^$]*\$|\S+", text):
            idx = [i for i, (a, b) in enumerate(layout.spans) if a < m.end() and b > m.start()]
            if idx:
                out.append(f"{_range(idx)}:{m.group()}")
        return "  ".join(out)
    out = "  ".join(f"{_range(idx)}:{name}" for name, idx in _tokens(layout))
    return out + "".join(f"\npart {k!r}: {_range(v)}" for k, v in layout.parts.items())


def _range(idx):
    runs: list = []
    for i in idx:
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return ",".join(f"{a}-{b}" if b > a else str(a) for a, b in runs)


def _missing(layout, sub_tex):
    kind = "text" if layout.text else "formula"
    lines = [f"No match for  {sub_tex}  in the {kind}:  {layout.tex}"]
    if layout.text:
        words = dict.fromkeys(re.findall(r"\$[^$]*\$|[^\s$]+", layout.plain))
        low = {w.lower().strip(".,;:!?"): w for w in words}
        near = low.get(sub_tex.lower().strip(".,;:!?"))
        if near:
            lines.append(f"Did you mean {near!r}? Matching is case-sensitive, on whole words.")
        lines.append("The text has: " + " ".join(words))
        return "\n".join(lines + _part_names(layout))
    tokens = _tokens(layout)
    have = [name for name, _ in tokens if name != "(line)"]
    want = [name for name, _ in _tokens(_sub(sub_tex, layout.tex)) if name != "(line)"]
    word = sub_tex.strip()
    bare = {re.sub(r"\\(math\w+|text|boldsymbol)\{(.*)\}$", r"\2", n): n for n in have}
    bare.update({n[1:]: n for n in have if n[1:] in _FUNCTIONS})
    if word.isalpha() and word not in bare:
        bare.update({word: f"\\text{{{word}}}" for b in list(bare) if word in b.split()})
    absent = [n for n in dict.fromkeys(want) if n not in have]
    if bare.get(word, word) != word:
        lines.append(f"There it is written {bare[word]}")
        absent = want = []
    for n in absent[:3]:
        b = re.sub(r"\\(math\w+|text|boldsymbol)\{(.*)\}$", r"\2", n).lstrip("\\")
        other = bare.get(b) or bare.get("\\" + b)
        inside = next((h for h in have if b and b != h and b in h and (b.isdigit() or b.isalpha()) and not h.startswith("\\" + b)), None)
        if other:
            lines.append(f"There it is written {other}, not {n}.")
        elif inside and (b.isdigit() or "text" in inside or inside[1:] in _FUNCTIONS):
            lines.append(f"{n} only appears inside {inside}, and words and numbers match whole.")
        else:
            lines.append(f"There is no {n} in it.")
    if not absent and want:
        lines.append("Its symbols are all there, but not together in this order and position (numerator, exponent, ...). Find a smaller "
                     "piece, or name the piece in the source with \\part{name}{...} and find(layout, 'name').")
    count = {n: have.count(n) for n in have}
    lines.append("find() accepts any of these, or a run of them: " + "  ".join(n + (f" (x{c})" if c > 1 else "") for n, c in count.items()))
    return "\n".join(lines + _part_names(layout))


def _part_names(layout):
    return ["Named parts: " + ", ".join(map(repr, layout.parts))] if layout.parts else []
