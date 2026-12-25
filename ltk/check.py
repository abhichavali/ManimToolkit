"""What's wrong with a video, as text, in a second or two, plus one storyboard image per scene."""
import math
import os
import re

import numpy as np

from .geom import ID, M as MOVE, Z as CLOSE, apply, mul, scale_of
from .mob import CLOCK, FRAME_HEIGHT, FRAME_WIDTH, INF, Group, Live
from .voice import shown
from .shapes import DotCloud, GlowDot, Image, Shader

CLICHES = ("in this video", "let's dive", "dive into", "without further ado", "have you ever wondered", "buckle up", "it turns out that",
           "simply put", "in conclusion", "to summarize", "to recap", "key takeaway", "fascinating", "game changer", "game-changer",
           "mind-blowing", "mind blowing", "the magic of", "magic happens", "unlock", "delve", "it's important to note", "as you can see",
           "clearly", "obviously", "trivially", "it's easy to see", "stay tuned", "pay close attention", "powerful tool", "elegant and")


DIGIT = 0.67         # height of a digit at font size 96
SOLID = ("Rectangle", "Square", "RoundedRectangle", "Circle", "Polygon", "Triangle", "Brace", "Arrow")


def _units(scene, t):
    """What's visible at t, grouped: [(name, bbox, kind, alpha)] with glyphs of one Tex merged."""
    groups, order = {}, []
    CLOCK.t, CLOCK.scene, CLOCK.ov = t, scene, {}
    try:
        for m in scene.upd:
            for a, b, fn in m.upd:
                if a <= t < b:
                    fn(m)
        CLOCK.ov = CLOCK.ov or None
        fm = scene.frame.get("m")
        zoom, cx, cy = scale_of(fm), fm[4], fm[5]
        for m in sorted(scene.on_screen(t), key=lambda m: m.get("z")):  # as painted
            if hasattr(m, "paint"):
                if hasattr(m, "labels"):  # a 3D space: its labels are text on the screen like any other
                    a0, q = m.get("op") * m.get("fade"), m.get("m")
                    for ls, dx, dy, a in m.labels():
                        for l in ls:
                            al, f = a * a0 * l.get("op") * l.get("fade") * (l.get("wr") >= 0.5), l.get("fill")
                            b = l._bbox1()
                            if not hasattr(l, "char") or not b or al * (f[3] if f else 0) < 0.12:
                                continue
                            b = (*apply(q, np.array([[b[0] + dx, b[1] + dy]]))[0], *apply(q, np.array([[b[2] + dx, b[3] + dy]]))[0])
                            b = ((b[0] - cx) / zoom, (b[1] - cy) / zoom, (b[2] - cx) / zoom, (b[3] - cy) / zoom)
                            key = id(l.tag)
                            if key not in groups:
                                groups[key] = dict(name=l.tag.name, boxes=[], text=True, alpha=al, leaf=l, m=m, filled=False, order=len(order), h=[], back=True)
                                order.append(key)
                            groups[key]["boxes"].append(b)
                            if l.char and l.char.isalnum():
                                groups[key]["h"].append(scale_of(l.get("m")) * scale_of(q) / zoom)
                continue
            leaves = m.now().leaves() if isinstance(m, Live) else [m]
            a0 = m.get("op") * m.get("fade") if isinstance(m, Live) else 1.0
            for l in leaves:
                al = a0 * l.get("op") * l.get("fade") * (l.get("trim")[1] - l.get("trim")[0]) * (0.0 if l.get("wr") < 0.5 else 1.0)
                f, s = l.get("fill"), l.get("stroke")
                al *= max(f[3] if f else 0.0, s[3] if s and l.get("sw") else 0.0)
                if al < 0.12:
                    continue
                b = m._bbox1() if isinstance(m, Live) and len(leaves) == 1 else l._bbox1()
                if isinstance(m, Live) and len(leaves) > 1:
                    q = m.get("m")
                    b = (q[0] * b[0] + q[4], q[3] * b[1] + q[5], q[0] * b[2] + q[4], q[3] * b[3] + q[5])
                if not m.fixed:
                    b = ((b[0] - cx) / zoom, (b[1] - cy) / zoom, (b[2] - cx) / zoom, (b[3] - cy) / zoom)
                text = hasattr(l, "char")
                g = l.tag if text else None
                key = (id(g) if g is not None else id(m)) if text else id(l)
                if key not in groups:
                    groups[key] = dict(name=g.name if g is not None else type(l).__name__, boxes=[], text=text, alpha=al, leaf=l, m=m,
                                       filled=bool(f and f[3] * al > 0.75), order=len(order), h=[], back=bool(l.get("back")), paint=[])
                    order.append(key)
                groups[key]["boxes"].append(b)
                if f and isinstance(f[0], (int, float)):
                    groups[key]["paint"].append((*f[:3], min(1.0, f[3] * a0 * l.get("op") * l.get("fade"))))
                if not text and s and not (f and f[3] > 0.05) and isinstance(l.get("sw"), (int, float)) and l.get("sw") >= 1.5:
                    G = l.get("geom")
                    if G is not None and G.verbs.count(MOVE) == 1 and CLOSE not in G.verbs:  # one open curve
                        q = mul(m.get("m"), l.get("m")) if isinstance(m, Live) else l.get("m")
                        P = apply(q, G.pts)
                        groups[key]["line"] = P if m.fixed else (P - [cx, cy]) / zoom
                if text and l.char and l.char.isalnum():
                    size = scale_of(l.get("m")) * (scale_of(m.get("m")) if isinstance(m, Live) else 1) / (1 if m.fixed else zoom)
                    if l.char.isdigit() and abs(l.get("m")[1]) < 1e-6:      # in a small fraction the glyph itself is smaller than its font size
                        size = min(size, (b[3] - b[1]) / DIGIT)
                    groups[key]["h"].append(size)
    finally:
        CLOCK.t = CLOCK.scene = CLOCK.ov = None
    return [groups[k] for k in order]


def _spaces(sc): return [m for m in sc.all if hasattr(m, "unseen")]


def _solids(sc, t):
    """[(name, box)] of the solid 3D things on screen at t."""
    CLOCK.t, CLOCK.scene = t, sc
    try:
        return [x for m in sc.on_screen(t) if hasattr(m, "shapes") and not m.clip and m.get("op") * m.get("fade") > 0.3 for x in m.shapes()]
    finally:
        CLOCK.t = CLOCK.scene = None


def _camera_home(sc, t):
    CLOCK.t, CLOCK.scene = t, sc
    try:
        return np.allclose(sc.frame.get("m"), ID)
    finally:
        CLOCK.t = CLOCK.scene = None


def _hull(bs):
    return (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))


def _hits(A, B, pad=0.02):
    """Glyph boxes of two texts that really overlap."""
    a, b = np.array(A), np.array(B)
    x = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    y = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    return int(((x > pad) & (y > pad)).sum())


def _strikes(P, boxes, hull):
    """Does the polyline P pass through the middle of a glyph?"""
    lo, hi = P.min(0), P.max(0)
    if lo[0] > hull[2] or hi[0] < hull[0] or lo[1] > hull[3] or hi[1] < hull[1]:
        return False
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    u = np.linspace(0, s[-1], min(4000, int(s[-1] / 0.04) + 2))
    x, y = np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])
    for x0, y0, x1, y1 in boxes:
        dx, dy = 0.2 * (x1 - x0), 0.2 * (y1 - y0)
        if ((x > x0 + dx) & (x < x1 - dx) & (y > y0 + dy) & (y < y1 - dy)).any():
            return True
    return False


def _covers(v, boxes, b):
    """Is the filled shape v (its box on screen is b) really there at half of the glyphs, or only its bounding box?"""
    from .geom import skpath
    g = v["leaf"].get("geom")
    if g is None or not len(g.pts):
        return True
    x0, y0, x1, y1 = v["leaf"]._bbox1()
    q = apply(v["leaf"].get("m"), g.pts)
    path = skpath(q, g.verbs, g.evenodd)
    kx, ky = (x1 - x0) / max(b[2] - b[0], 1e-9), (y1 - y0) / max(b[3] - b[1], 1e-9)
    hit = [path.contains(float(x0 + ((c[0] + c[2]) / 2 - b[0]) * kx), float(y0 + ((c[1] + c[3]) / 2 - b[1]) * ky)) for c in boxes]
    return sum(hit) >= 0.5 * len(hit)


def _faint(u, below):
    """How well a text stands out from the filled shapes under it (1 is not at all), judged by the harder half of its glyphs."""
    glow = lambda c: sum(k * (x / 12.92 if x <= 0.04 else ((x + 0.055) / 1.055) ** 2.4) for k, x in zip((0.2126, 0.7152, 0.0722), c))
    over = lambda c, bg: [x * c[3] + y * (1 - c[3]) for x, y in zip(c, bg)]
    bg = [0.0, 0.0, 0.0]
    for v in below:
        bg = over(v["paint"][0], bg)
    r = sorted((max(a, b) + 0.05) / (min(a, b) + 0.05) for a, b in ((glow(over(c, bg)), glow(bg)) for c in u["paint"]))
    return r[len(r) // 2]


def lint_words(text):
    """How the whole narration sounds, or None if it's fine or too short to say. Clipped lines read like a film trailer."""
    said = [n for n in (len(s.split()) for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\[pause[^\]]*\]|\]\([^)]*\)|\[", " ", text))) if n]
    words = sum(said)
    if words < 250:
        return None
    mean, short = words / len(said), sum(n <= 4 for n in said) / len(said)
    low = re.findall(r"[a-z']+", text.lower())
    grim = sum(w in ("nobody", "nothing", "none", "never", "no-one") for w in low) / words * 1000
    out = []
    if mean < 13:
        out.append(f"sentences average {mean:.0f} words (talk runs 15-25): join clipped ones and give each its reason, with because, which means, even though")
    if short > 0.08:
        out.append(f"{short * 100:.0f}% of sentences have four words or fewer (keep it under 5%)")
    if grim > 5:
        out.append(f"nobody/nothing/never {grim:.0f} times per 1000 words: a tic")
    per = lambda *ws: sum(w in ws for w in low) / words * 1000
    # measured on five of Sanderson's scripts: so and because 6 per 1000 words, this/these/those 25, you 21
    chain, point = per("so", "because"), per("this", "these", "those", "here's", "here")
    if chain > 20:
        out.append(f"so/because {chain:.0f} times per 1000 words (he uses 6): say what a step is for (\"to see why\", \"what we want is\"), or just and, where, which, if")
    if point < 8:
        out.append(f"the voice hardly points: this/these/here {point:.0f} times per 1000 words (he uses 25). Name what's on screen: \"these two arrows\", \"this yellow strip\"")
    said = lambda p: len(re.findall(p, text, re.I)) / words * 1000
    tails, asks = said(r", which\b"), said(r"\b(imagine|think (about|of)|suppose|picture (this|a|the)|pretend|let's say|consider|try|guess|see if you can)\b")
    again = said(r"\b(for example|for instance|in other words|that is,|which is to say|another way|put differently|basically|say,)")
    if tails > 7:
        out.append(f"\", which\" {tails:.0f} times per 1000 words (he uses 3): make it a sentence of its own")
    if asks < 1.5:
        out.append("the viewer gets nothing to do: \"imagine...\", \"suppose...\", a guess before a reveal (he does this 4 times per 1000 words)")
    if not again:
        out.append("nothing is said twice: after the hardest sentences, give an example or put it in other words")
    if said(r"(bother\w*|\bI('ve| have)? ?(been )?(picked|chose|skipp\w+|left out|leaving out|assum\w+|cheat\w*|leaned on|glossed|swept))\b") > 1.8:
        out.append("the narrator keeps confessing (I picked, I'm skipping, this bothers me): once per video is enough")
    if not any(w in ("i", "i'm", "i've", "i'll", "i'd", "we", "we're", "we've", "we'll", "let's") for w in low):
        out.append("nobody is speaking: no I and no we anywhere")
    return "; ".join(out) or None


def graph_run(scenes, least=0.5):
    """The longest run of scenes that are graphs for most of their length: [names]. A video of graphs is a lecture; draw what they're about."""
    best, run = [], []
    for sc in scenes:
        on = sorted((max(a, 0), min(b, sc.duration)) for m in sc.graphs for a, b, _ in m.ons)
        total, end = 0.0, 0.0
        for a, b in on:
            total += max(0.0, b - max(a, end))
            end = max(end, b)
        run = run + [sc.name] if total > least * sc.duration else []
        best = max(best, run, key=len)
    return best


def lint_scene(sc):
    """[(time, message)] for one built scene, deduplicated."""
    seen, out = set(), []

    def add(t, key, msg):
        if key not in seen:
            seen.add(key)
            out.append((t, msg))
    W, H = FRAME_WIDTH / 2, FRAME_HEIGHT / 2
    ts = sorted({round(x, 3) for b in sc.beats for x in (b.t0 + 0.6 * (b.t1 - b.t0), b.t1 - 0.05, getattr(b, "after", b.t1) - 0.05)}
                | {round(t1 - 0.02, 3) for _, t1, _ in sc.plays} | {round(sc.duration - 0.05, 3)})
    ts = [t for t in ts if 0 <= t < sc.duration]
    busy = lambda t: any(a + 0.02 < t < b - 0.03 for a, b, _ in sc.plays)
    for t in ts:
        us = _units(sc, t)
        texts = [u for u in us if u["text"]]
        moving, tiny = busy(t), []
        for u in texts:
            x0, y0, x1, y1 = h = _hull(u["boxes"])
            if (x0 < -W - 0.02 or x1 > W + 0.02 or y0 < -H - 0.02 or y1 > H + 0.02) and not (x1 < -W or x0 > W or y1 < -H or y0 > H) and not moving:
                side = "left" * int(x0 < -W) + "right" * int(x1 > W) + " bottom" * int(y0 < -H) + " top" * int(y1 > H)
                add(t, ("off", u["name"]), f"{u['name']} is cut off at the {side.strip()} (spans x {x0:.1f}..{x1:.1f}, y {y0:.1f}..{y1:.1f}; frame is ±{W:.1f}, ±{H:.0f})")
            if u["h"] and np.median(u["h"]) * 96 < 22 and u["alpha"] > 0.3:
                if ("small", u["name"]) not in seen:
                    seen.add(("small", u["name"]))
                    tiny.append((np.median(u["h"]) * 96, u["name"]))
        if tiny:
            tiny.sort()
            what = f"{tiny[0][1]} is" if len(tiny) == 1 else f"{len(tiny)} texts are" if len(tiny) > 3 else " and ".join(n for _, n in tiny) + " are"
            size = f"{tiny[0][0]:.0f}" + (f" to {tiny[-1][0]:.0f}, from {tiny[0][1]} to {tiny[-1][1]}" if len(tiny) > 3 else "")
            out.append((t, f"{what} tiny on screen (font size {size}; use 30+, or 40+ if the viewer has to read it)"))
        if not moving and _camera_home(sc, t):
            for name, (x0, y0, x1, y1) in _solids(sc, t):
                out_x, out_y = max(-W - x0, x1 - W), max(-H - y0, y1 - H)
                if (0.3 < out_x < 0.6 * (x1 - x0) or 0.3 < out_y < 0.6 * (y1 - y0)) and x1 - x0 < 1.6 * W and y1 - y0 < 1.6 * H:
                    add(t, ("off3", name), f"a 3D {name} runs off the frame (spans x {x0:.1f}..{x1:.1f}, y {y0:.1f}..{y1:.1f}): zoom out or move the center")
            for u in us:  # a closed shape that fits the frame but hangs over its edge
                if u["text"] or "line" in u or u["alpha"] < 0.3 or type(u["leaf"]).__name__ not in SOLID:
                    continue
                x0, y0, x1, y1 = _hull(u["boxes"])
                out_x, out_y = max(-W - x0, x1 - W), max(-H - y0, y1 - H)
                if (0.15 < out_x < x1 - x0 or 0.15 < out_y < y1 - y0) and x1 - x0 < 1.6 * W and y1 - y0 < 1.6 * H and x1 > -W and x0 < W and y1 > -H and y0 < H:
                    add(t, ("offs", type(u["leaf"]).__name__), f"a {type(u['leaf']).__name__} runs off the frame (spans x {x0:.1f}..{x1:.1f}, y {y0:.1f}..{y1:.1f})")
        if not moving:
            for i, u in enumerate(texts):
                for v in texts[i + 1:]:
                    if min(u["alpha"], v["alpha"]) < 0.3:
                        continue
                    n = _hits(u["boxes"], v["boxes"])
                    if n and u["name"] == v["name"] and np.allclose(_hull(u["boxes"]), _hull(v["boxes"]), atol=0.05):
                        add(t, ("over", u["name"], v["name"]), f"{u['name']} is on screen twice, in the same place: FadeOut the old one, or, if it's part "
                            "of a live() thing, change it inside the live function, and don't copy or transform from it")
                    elif n and n >= 0.15 * min(len(u["boxes"]), len(v["boxes"])):
                        add(t, ("over", u["name"], v["name"]), f"{u['name']} and {v['name']} overlap ({n} glyphs)")
            for u in texts:  # opaque shapes drawn over text
                hu = _hull(u["boxes"])
                for v in us:
                    if "line" in v and not u["back"] and min(u["alpha"], v["alpha"]) > 0.4 and _strikes(v["line"], u["boxes"], hu):
                        add(t, ("line", u["name"]), f"a {v['name']} runs through {u['name']}: move the label, or .set_backstroke(BLACK, 6)")
                under = [v for v in us[:u["order"]] if not v["text"] and v.get("paint") and type(v["leaf"]).__name__ in SOLID[:6] and _covers(v, u["boxes"], v["boxes"][0])]
                if under and u.get("paint") and u["alpha"] > 0.6 and not u["back"] and _faint(u, under) < 1.9:
                    add(t, ("faint", u["name"]), f"{u['name']} is hard to read on the {type(under[-1]['leaf']).__name__} behind it: too little contrast (BLACK on yellow or light fills)")
                for v in us[u["order"] + 1:]:
                    if v["text"] or not v["filled"] or isinstance(v["leaf"], (GlowDot, DotCloud, Shader)):  # a shader may be clear there
                        continue
                    b = v["boxes"][0]
                    cov = max(0, min(b[2], hu[2]) - max(b[0], hu[0])) * max(0, min(b[3], hu[3]) - max(b[1], hu[1]))
                    if cov > 0.5 * (hu[2] - hu[0]) * (hu[3] - hu[1]) and _covers(v, u["boxes"], b):
                        add(t, ("hid", u["name"]), f"{u['name']} is covered by a {v['name']} drawn on top")
    for sp in _spaces(sc):
        gone = sp.unseen()
        if gone:
            names = ", ".join(sorted({f"a {type(o).__name__.rstrip('3').lower()}" for o in gone}))
            add(0.0, ("unseen", id(sp)), f"{len(gone)} 3D thing(s) were made but never shown ({names}): FadeIn or s.add them (fine if they are only guides for something else)")
    shown = {id(x) for m in sc.all for x in m.family()}
    shown |= {id(o) for m in sc.all for x in m.family() if isinstance(x, Live) and x._memo for o, _, _ in x._memo[0]}  # and what those read
    lost = [n for m, n, fn in sc.lives if fn == sc.name and id(m) not in shown and not m.read]  # a helper may make more than a scene needs
    if lost:
        add(0.0, ("lost",), f"{len(lost)} live() thing(s) never shown (line {', '.join(map(str, sorted(set(lost))[:6]))}): FadeIn or s.add them")
    # narration against picture
    ev = sorted([(a, b) for a, b, n in sc.plays if n not in ("Sound", "Clicks")])
    for b in sc.beats:
        for p in CLICHES:
            if p in b.text.lower():
                add(b.t0, ("cliche", p), f"narration cliché {p!r}: say the specific thing instead")
        n = len(b.text.split())
        if getattr(b, "over", 0) > 2:
            add(b.t1, ("over", b.t0), f"this line's animations run {b.over:.1f} s past its last word: shorten them, or put the silent part in its own s.play")
        if n > 60:
            add(b.t0, ("long", b.t0), f"line of {n} words: split it so the picture can answer it")
    edge = 0.0
    for a, b in ev + [(sc.duration, sc.duration)]:
        if a - edge > 12 and any(x.t0 < a and x.t1 > edge for x in sc.beats) and not _alive(sc, edge, a):
            add(edge, ("still", round(edge)), f"nothing moves for {a - edge:.0f} s while the narrator talks")
        edge = max(edge, b)
    talk = sorted((b.t0, b.t1) for b in sc.beats)
    edge = 0.0
    for a, b in talk + [(sc.duration, sc.duration)]:
        if a - edge > 5 and talk:
            add(edge, ("quiet", round(edge)), f"{a - edge:.1f} s without narration (fine for a reveal; otherwise tighten)")
        edge = max(edge, b)
    for side, a, b in _lopsided(sc):
        if side == "black":
            if any(x.t0 < b - 1 and x.t1 > a + 1 for x in sc.beats):
                add(a, ("black", a), f"the frame is black from {a:.0f} to {b:.0f} s while the narrator talks")
            continue
        if side == "thin":
            add(a, ("thin", a), f"hardly anything on screen from {a:.0f} to {b:.0f} s: start from the picture the last scene ended on, or bring the main thing in with the first words")
            continue
        add(a, ("half", a), f"the {side} half of the frame is nearly empty from {a:.0f} to {b:.0f} s: make the picture larger, center it, or use the room")
    flat = []
    for b in sc.beats:
        during = [(e, n) for a, e, n in sc.plays if a < b.t1 and e > b.t0]
        quiet = max([b.t0] + [e for e, _ in during]) + 0.05  # from here on, only a clock or a live mob can move
        if all(n in ENTRANCES for _, n in during) and not (b.t1 - quiet > 0.5 and _alive(sc, quiet, b.t1)):
            flat.append(b)
    if len(sc.beats) >= 5 and len(flat) >= 0.6 * len(sc.beats):
        add(flat[0].t0, ("slides",), f"reads like slides: in {len(flat)} of {len(sc.beats)} lines things only appear, blink or leave. Move, stretch, "
            "transform or drive what's already there (first such line: " + repr(" ".join(flat[0].text.split()[:6])) + ")")
    return sorted(out)


# what puts a thing on screen, points at it or takes it away, but doesn't change it
ENTRANCES = {"FadeIn", "FadeOut", "Write", "Unwrite", "ShowCreation", "Uncreate", "DrawBorderThenFill", "GrowFromCenter", "GrowFromPoint", "GrowFromEdge",
             "GrowArrow", "ShrinkToCenter", "Dim", "Undim", "Indicate", "Flash", "FlashAround", "ShowPassingFlash", "CircleIndicate", "Wait", "Sound", "Clicks"}


def _lopsided(sc, step=2.0, least=15.0):
    """[(side, from, to)]: stretches where one half of the frame holds next to nothing; or "black" or "thin", where all of it does.
    What counts is how many small patches have something in them, not how bright it is: a line of text weighs as much as a filled bar."""
    from .render import frame
    ts, sides, lit = np.arange(step / 2, sc.duration, step), [], []
    for t in ts:
        a = frame(sc, float(t), 320).max(-1)
        lit.append(a[:176].reshape(11, 16, 20, 16).max((1, 3)) > 40)
        n = lit[-1].sum(0)  # lit patches in each of 20 columns
        left, right = n[:9].sum(), n[11:].sum()  # of 99 each
        sides.append("black" if a.max() <= 24 else "thin" if n.sum() < 14 else "left" if left < 4 and right >= 8 else "right" if right < 4 and left >= 8 else "")
    out, i = [], 0
    while i < len(sides):
        j = i
        while j < len(sides) and sides[j] == sides[i]:
            j += 1
        if sides[i] == "thin" and np.any(lit[i:j], 0).sum() > 22:  # something small that travels, like a pendulum, fills the frame
            sides[i] = ""
        if sides[i] and (j - i) * step >= {"black": 4, "thin": 6}.get(sides[i], least):
            out.append((sides[i], float(ts[i] - step / 2), float(ts[j - 1] + step / 2)))
        i = j
    return out


def _alive(sc, a, b):
    """Is something driven (a live mob, a clock) moving on its own between a and b?"""
    from .render import _painter
    p = _painter(320, 180)
    try:
        p.last = None
        import skia
        c = skia.Surface.MakeRaster(skia.ImageInfo.MakeN32Premul(320, 180)).getCanvas()
        p.draw(c, sc, a + 0.1)
        return p.draw(c, sc, (a + b) / 2)
    except Exception:
        return False


def moments(sc, most=12):
    """Times worth looking at: just before each narration line ends or the picture is cleared."""
    ts = [min(getattr(b, "after", b.t1), sc.duration) - 0.06 for b in sc.beats] or list(np.linspace(0.5, max(0.6, sc.duration - 0.1), 6))
    out = []
    for b, t in zip(sc.beats, ts):
        fades = [a for a, e, n in sc.plays if n == "FadeOut" and b.t0 < a < t]
        out.append((min([t] + [a - 0.03 for a in fades if a > b.t0 + 0.5 * (b.t1 - b.t0)]), b))
    out = out or [(t, None) for t in ts]
    while len(out) > most:  # drop the closest pair's first
        i = int(np.argmin([b[0] - a[0] for a, b in zip(out, out[1:])]))
        out.pop(i)
    return out


def _font(px):
    from PIL import ImageFont
    for p in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/HelveticaNeue.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, px)
    return ImageFont.load_default(px)


class Slowest:
    """Where the user's own code spends its time while a video is built: the line that is running, looked at 20 times a second."""

    def __init__(self, path):
        self.dir, self.hits, self.on = os.path.dirname(os.path.abspath(path)) + os.sep, {}, True

    def __enter__(self):
        import threading
        self.main = threading.get_ident()
        self.eye = threading.Thread(target=self._look, daemon=True)
        self.eye.start()
        return self

    def __exit__(self, *_):
        self.on = False
        self.eye.join()

    def _look(self):
        import sys
        import time
        while self.on:
            f = sys._current_frames().get(self.main)
            while f and (not f.f_code.co_filename.startswith(self.dir) or "site-packages" in f.f_code.co_filename):
                f = f.f_back
            if f:
                k = os.path.basename(f.f_code.co_filename), f.f_code.co_name
                n, lines = self.hits.setdefault(k, [0, {}])
                self.hits[k][0] = n + 1
                lines[f.f_lineno] = lines.get(f.f_lineno, 0) + 1
            time.sleep(0.05)

    def report(self, secs):
        """What to do about a build that took this long, or None."""
        if secs < 5 or not self.hits:
            return None
        (file, fn), (n, lines) = max(self.hits.items(), key=lambda x: x[1][0])
        part = n / sum(x[0] for x in self.hits.values())
        return (f"building the scenes took {secs:.0f} s, {part:.0%} of it in {fn} ({file}:{max(lines, key=lines.get)}). It runs again at every check and render: "
                "keep its result with kept((everything it depends on), lambda: array)") if part > 0.3 else None


def sheet(tiles, path, cols=3, width=512):
    """tiles: [(rgb array, caption)] -> one captioned image, and its pictures as they came out of the JPEG (read from memory: opening the file would count as seeing it)."""
    import io
    from PIL import Image as I, ImageDraw
    import textwrap
    h, cap = round(width * 9 / 16), 46
    rows = math.ceil(len(tiles) / cols)
    im = I.new("RGB", (cols * width + (cols - 1) * 6, rows * (h + cap)), (38, 38, 42))
    d, f = ImageDraw.Draw(im), _font(14)
    for i, (a, c) in enumerate(tiles):
        x, y = (i % cols) * (width + 6), (i // cols) * (h + cap)
        im.paste(I.fromarray(a).resize((width, h), I.LANCZOS), (x, y))
        lines = textwrap.wrap(c, 72)
        d.multiline_text((x + 6, y + h + 5), "\n".join(lines[:1] + ([lines[1][:69] + ("..." if len(lines) > 2 else "")] if len(lines) > 1 else [])), font=f, fill=(225, 225, 225), spacing=3)
    f = io.BytesIO()
    im.save(f, "JPEG", quality=88)
    with open(path, "wb") as o:
        o.write(f.getvalue())
    return _cells(I.open(f), width)


class Seen:
    """What whoever reads the boards has seen: a board counts as seen once its file has been opened after it was written (macOS keeps
    the time of the first reading), or once the sheet of new pictures has. Until then the pictures seen before it are what a new one is compared with."""

    def __init__(self, folder):
        self.dir, self.keep = folder, os.path.join(folder, ".seen")
        os.makedirs(self.keep, exist_ok=True)
        self.all_new = self._opened("new.jpg")

    def _opened(self, name):
        try:
            st = os.stat(os.path.join(self.dir, name))
            return st.st_atime_ns > st.st_mtime_ns
        except FileNotFoundError:
            return False

    def last(self, scene):
        """The pictures of this scene that were last seen, or None."""
        from PIL import Image as I
        now, before = os.path.join(self.dir, scene + ".jpg"), os.path.join(self.keep, scene + ".jpg")
        if os.path.exists(now) and (self._opened(scene + ".jpg") or self.all_new and os.path.exists(before)):
            os.replace(now, before)
        if not os.path.exists(before):
            return None
        with I.open(before) as im:
            return _cells(im)


def _cells(im, width=512):
    h, cap = round(width * 9 / 16), 46
    a = np.asarray(im.convert("RGB"), np.int16)
    return [a[y:y + h, x:x + width] for y in range(0, a.shape[0], h + cap) for x in range(0, a.shape[1], width + 6)]


def new_pictures(old, shot):
    """Of the tiles of a storyboard, those that look like none of these pictures. Captions don't count."""
    return [(a, c) for a, c, x in shot if all((np.abs(x - o).max(-1) > 60).mean() > 0.0015 for o in old)] if old else []


def storyboard(sc, path, most=12):
    from .render import frame
    ms = moments(sc, most)
    tiles = [(t, shown(b.text) if b else "") for t, b in ms]
    room = min(most, max(3 * math.ceil(len(tiles) / 3), 6 if len(tiles) > 2 else 4)) - len(tiles)
    mids = sorted(((e - a, a + 0.45 * (e - a)) for a, e, n in sc.plays if e - a > 0.7 and n != "FadeOut"), reverse=True)
    for _ in range(room):  # fill the sheet with moments mid-motion, far from the ones already there
        mids = [m for m in mids if min(abs(m[1] - t) for t, _ in tiles) > 0.6]
        if not mids:
            break
        t = max(mids, key=lambda m: min(m[0], 3) + min(3, min(abs(m[1] - x) for x, _ in tiles)))[1]
        tiles.append((t, "(mid-motion)"))
    n = len(tiles)
    tiles = [(frame(sc, t, 960), f"{sc.name}@{t:.1f}  {c}") for t, c in sorted(tiles)]
    return [(a, c, x) for (a, c), x in zip(tiles, sheet(tiles, path, cols=2 if n <= 4 else 3))]
