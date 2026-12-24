"""Makes roman.woff2, italic.woff2 and bold.woff2 for the site from the outlines LTK draws text with (Latin Modern; GUST-FONT-LICENSE.txt in ../tex),
so a page is set in the same type as the videos. Only needed again if the outlines change:  uv run --with fonttools --with brotli build_fonts.py"""
import json
import re
from pathlib import Path

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen

HERE = Path(__file__).parent
KEEP = set(map(chr, [*range(0x20, 0x7F), *range(0xA0, 0x180)])) | set("‘’“”–—…•′″×÷−±≤≥≠→←↑↓√∞π°·€№")


def draw(pen, d):
    at = (0, 0)
    for op, nums in re.findall(r"([A-Za-z])([^A-Za-z]*)", d):
        n = [float(x) for x in re.findall(r"-?\d*\.?\d+", nums)]
        pts = list(zip(n[::2], n[1::2]))
        if op == "M":
            pen.moveTo(pts[0]); at = pts[0]
            for p in pts[1:]: pen.lineTo(p)
        elif op == "L":
            for p in pts: pen.lineTo(p); at = p
        elif op == "H":
            for x in n: at = (x, at[1]); pen.lineTo(at)
        elif op == "V":
            for y in n: at = (at[0], y); pen.lineTo(at)
        elif op == "C":
            for k in range(0, len(pts), 3): pen.curveTo(*pts[k:k + 3]); at = pts[k + 2]
        elif op == "Q":
            for k in range(0, len(pts), 2): pen.qCurveTo(*pts[k:k + 2]); at = pts[k + 1]
        elif op == "Z":
            pen.closePath()
        else:
            raise SystemExit(f"path command {op}")
        if op in "ML" and pts: at = pts[-1]


for out, src, style in (("roman", "roman-regular", "Regular"), ("italic", "roman-italic", "Italic"), ("bold", "roman-bold", "Bold")):
    d = json.loads((HERE.parent / "tex" / f"{src}.json").read_text())
    chars = {c: g for c, g in d["glyphs"].items() if len(c) == 1 and c in KEEP}
    names = {c: f"u{ord(c):04X}" for c in chars}
    glyphs, metrics = {".notdef": TTGlyphPen(None).glyph()}, {".notdef": (500, 0)}
    for c, (width, path) in chars.items():
        pen = TTGlyphPen(None)
        if path: draw(Cu2QuPen(pen, 0.8, reverse_direction=True), path)
        g = pen.glyph()
        glyphs[names[c]], metrics[names[c]] = g, (round(width), 0)
    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(list(glyphs))
    fb.setupCharacterMap({ord(c): n for c, n in names.items()})
    fb.setupGlyf(glyphs)
    table = fb.font["glyf"]
    fb.setupHorizontalMetrics({n: (w, getattr(table[n], "xMin", 0) or 0) for n, (w, _) in metrics.items()})
    fb.setupHorizontalHeader(ascent=806, descent=-194)
    fb.setupNameTable({"familyName": "LTK Roman", "styleName": style, "copyright": "Derived from Latin Modern (GUST Font License)"})
    fb.setupOS2(sTypoAscender=806, sTypoDescender=-194, usWinAscent=1000, usWinDescent=300)
    fb.setupPost()
    kern = [f"pos {names[a]} {names[b]} {k};" for a, ks in d["kern"].items() if a in names for k, bs in ks.items() for b in bs if b in names]
    if kern:
        from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
        addOpenTypeFeaturesFromString(fb.font, "lookup K useExtension {\n" + "\n".join(kern) + "\n} K;\nfeature kern { lookup K; } kern;")
    fb.font.flavor = "woff2"
    fb.save(HERE / f"{out}.woff2")
    print(out, len(chars), "characters", (HERE / f"{out}.woff2").stat().st_size, "bytes")
