"""Drawing and encoding. One process, one GPU context: Skia draws, a shader converts to NV12, the pixels come back
asynchronously, and the hardware H.264 encoder does the rest. Frames that don't change aren't redrawn."""
import bisect
import gc
import hashlib
import math
import os
import queue
import sys
import threading
import time

import numpy as np

from .geom import ID, _resample, apply, inv, mul, scale_of, skpath, M, L, Z
from .mob import CLOCK, FRAME_HEIGHT, FRAME_WIDTH, INF, Live, Mob

_gl = None


class _GL:
    """The process's GL context (used from one thread)."""

    def __init__(self):
        import moderngl
        import skia
        self.ctx = moderngl.create_standalone_context()
        self.gr = skia.GrDirectContext.MakeGL()
        self.gr.setResourceCacheLimit(96 << 20)
        self.targets = {}

    def target(self, W, H):
        import skia
        if (W, H) not in self.targets:
            if len(self.targets) > 3:
                self.targets.pop(next(iter(self.targets)))
            tex = self.ctx.texture((W, H), 4)
            be = skia.GrBackendTexture(W, H, skia.GrMipmapped.kNo, skia.GrGLTextureInfo(0x0DE1, tex.glo, 0x8058))
            surf = skia.Surface.MakeFromBackendTexture(self.gr, be, skia.kBottomLeft_GrSurfaceOrigin, 4, skia.kRGBA_8888_ColorType, None, None)
            if surf is None:
                raise RuntimeError("could not create a GPU surface")
            self.targets[(W, H)] = (tex, surf)
        return self.targets[(W, H)]


def gl():
    global _gl
    if _gl is None:
        _gl = _GL()
    return _gl


class View:
    """The camera for one frame."""
    __slots__ = ("mat", "px", "zoom", "painter")

    def __init__(self, mat, px, zoom, painter):
        self.mat, self.px, self.zoom, self.painter = mat, px, zoom, painter

    def stroke(self, w): return w * 0.01 * self.zoom
    def leaf(self, canvas, m, alpha=1.0): self.painter.leaf(canvas, m, self, alpha)


def _color4(c, a):
    import skia
    return skia.Color4f(c[0], c[1], c[2], max(0.0, min(1.0, a)))


class Painter:
    def __init__(self, W, H):
        import skia
        self.sk, self.W, self.H = skia, W, H
        self.base = (W / FRAME_WIDTH, 0.0, 0.0, -H / FRAME_HEIGHT, W / 2, H / 2)
        self.scene = None

    # ---- which leaves are on stage, in drawing order
    def _enter(self, sc):
        self.scene, self.cache, self.idx, self.last = sc, {}, None, None
        self.made, self.quiet = {}, None
        cuts = {0.0}
        for m in sc.all:
            for a, b, _ in m.ons:
                cuts.add(a)
                cuts.add(b)
            if m.tr and "z" in m.tr:
                cuts.update(m.tr["z"].t0s)
        self.cuts = sorted(cuts)

    def _active(self, t):
        i = bisect.bisect_right(self.cuts, t) - 1
        if i != self.idx:
            self.idx = i
            ls = [(m.get("z"), o, m) for m in self.scene.all for a, b, o in m.ons if a <= t < b]
            ls.sort(key=lambda x: x[:2])
            self.active = [m for _, _, m in ls]
            on = set(self.active)
            self.cache = {m: v for m, v in self.cache.items() if m in on}
            self.made = {m: v for m, v in self.made.items() if m in on}
            self.quiet = None
            return True
        return False

    def view(self, sc):
        f = inv(sc.frame.get("m"))
        zoom = 1 / scale_of(f)
        return View(mul(self.base, f), self.W / FRAME_WIDTH / zoom, zoom, self)

    def draw(self, canvas, sc, t):
        """Draw scene time t. Returns False (and draws nothing) if the picture is the same as last time."""
        CLOCK.scene, CLOCK.t, CLOCK.ov, CLOCK.dep = sc, t, None, None
        try:
            if sc is not self.scene:
                self._enter(sc)
            dirty = self._active(t)
            ov = {}
            for m in sc.upd:
                for a, b, fn in m.upd:
                    if a <= t < b:
                        CLOCK.ov = ov
                        fn(m)
            CLOCK.ov = ov or None
            self.over = {k[0] for k in ov}
            view = self.view(sc)
            sig = (view.mat, sorted(((id(k[0]), k[1], str(v)) for k, v in ov.items())) if ov else None)
            if self.last is None or sig != self.last:
                dirty, self.last = True, sig
            # quiet = (from, until, zoom, updated leaves, busy indices): outside `busy`, nothing changes in that window
            q = self.quiet
            if q and q[0] <= t < q[1] and q[2] == view.zoom and q[3] == self.over:
                done = 0
                for i in q[4]:
                    m = self.active[i]
                    self.ops[i], changed = self._op(m, t, view)
                    dirty = dirty or changed
                    done += not changed and not isinstance(m, Live) and not hasattr(m, "effect")
                if done > 8 and done > len(q[4]) / 4:  # many have come to rest: sort them out again next frame
                    self.quiet = None
                if dirty and self.runs is None:
                    self.runs = self._runs(q[4])
            else:
                self.ops, self.runs, busy, end = [], None, [], INF
                for i, m in enumerate(self.active):
                    op, changed = self._op(m, t, view)
                    dirty = dirty or changed
                    self.ops.append(op)
                    until = self.cache[m][1]
                    if until <= t or isinstance(m, Live) or hasattr(m, "effect"):
                        busy.append(i)
                    elif until < end:
                        end = until
                self.quiet = (t, end, view.zoom, self.over, busy)
            if not dirty:
                return False
            canvas.resetMatrix()
            canvas.clear(0xFF000000)
            sk = self.sk
            canvas.save()
            canvas.concat(sk.Matrix.MakeAll(*_nine(view.mat)))
            for fixed, op in self.runs or [(m.fixed, op) for m, op in zip(self.active, self.ops)]:
                if isinstance(op, int):
                    op = self.ops[op]
                if not op:
                    continue
                if fixed:
                    canvas.restore()
                    canvas.save()
                    canvas.concat(sk.Matrix.MakeAll(*_nine(self.base)))
                    op(canvas)
                    canvas.restore()
                    canvas.save()
                    canvas.concat(sk.Matrix.MakeAll(*_nine(view.mat)))
                else:
                    op(canvas)
            canvas.restore()
            return True
        finally:
            CLOCK.t = CLOCK.ov = CLOCK.scene = None

    def _runs(self, busy):
        """The drawing list with every stretch of 4 or more quiet leaves recorded as one picture."""
        out, run, busy = [], [], set(busy)

        def flush():
            if len(run) < 4:
                out.extend((self.active[i].fixed, i) for i in run)
            else:
                rec = self.sk.PictureRecorder()
                c = rec.beginRecording(self.sk.Rect.MakeLTRB(-1e4, -1e4, 1e4, 1e4))
                for i in run:
                    self.ops[i](c)
                pic = rec.finishRecordingAsPicture()
                out.append((self.active[run[0]].fixed, lambda canvas: canvas.drawPicture(pic)))
            run.clear()
        for i, (m, op) in enumerate(zip(self.active, self.ops)):
            if i in busy or hasattr(type(m), "paint"):
                flush()
                out.append((m.fixed, i))
            elif op:
                if run and self.active[run[0]].fixed != m.fixed:
                    flush()
                run.append(i)
        flush()
        return out

    # ---- one leaf -> a drawing function, cached while nothing about it changes
    def _op(self, m, t, view):
        c = self.cache.get(m)
        zoom = 1.0 if m.fixed else view.zoom
        live = isinstance(m, Live) or hasattr(m, "effect")
        if c and c[0] <= t < c[1] and c[2] == zoom and m not in self.over:
            if not live:
                return c[3], False
            now = m.now() if isinstance(m, Live) else m.values()
            if now is c[4] or (not isinstance(m, Live) and now == c[4]):
                return c[3], False
        old = self.made.get(m)
        if old and old[3] <= t < old[4] and old[0][1] == zoom and m not in self.over:  # only moving or fading
            mat, alpha = m.get("m"), m.get("op") * m.get("fade")
            if _grip(mat, old[0][2]["m"] == 0) == old[0][2]["m"] and (alpha == old[0][0] or not hasattr(m, "falloff")):
                op = _drawing(self.sk, _nine(mat), old[1], _dimmed(self.sk, old[2], alpha / old[0][0])) if alpha > 0.002 else None
                self.cache[m] = (t, m.until(t), zoom, op, None)
                return op, True
        v = View(self.base if m.fixed else view.mat, view.px * view.zoom / zoom, zoom, self)
        content = m.now() if isinstance(m, Live) else m.values() if live else None
        op = self._compile(m, v)
        till = m.until(t) if m not in self.over else t
        if isinstance(m, Live) and till > t:  # it may have returned something with a timeline of its own
            till = min([till] + [t if isinstance(x, Live) or x in self.over else x.until(t) for x in content.leaves() if x.born != "live" or isinstance(x, Live)])
        self.cache[m] = (t, till, zoom, op, content)
        return op, True

    def leaf(self, canvas, m, view, alpha=1.0):
        op = self._compile(m, view, alpha)
        if op:
            op(canvas)

    def _compile(self, m, view, alpha=1.0, outer=None):
        g = m.get
        alpha = alpha * g("op") * g("fade")
        if alpha <= 0.002:
            return None
        if hasattr(type(m), "paint"):
            return self._custom(m, view, alpha)
        if isinstance(m, Live):
            inner = [self._compile(x, view, alpha, (g("trim"), g("wr"), g("back"))) for x in m.now().leaves()]
            inner = [x for x in inner if x]
            M9 = _nine(g("m")) if g("m") != ID else None

            def draw(canvas):
                if M9:
                    canvas.save()
                    canvas.concat(self.sk.Matrix.MakeAll(*M9))
                for x in inner:
                    x(canvas)
                if M9:
                    canvas.restore()
            return draw
        return self._shape(m, view, alpha, outer)

    def _custom(self, m, view, alpha):
        mat, wipe = m.get("m"), None
        if not getattr(m, "draws_on", False):      # Write fades it in, ShowCreation uncovers it from the left
            alpha, (a, b) = alpha * m.get("wr"), m.get("trim")
            if b <= a or alpha <= 0.002:
                return None
            box = m._bbox1() if (a, b) != (0.0, 1.0) else None
            if box:
                x0, y0, x1, y1 = box
                wipe = self.sk.Rect.MakeLTRB(x0 + a * (x1 - x0) - (a <= 0), y0 - 1, x0 + b * (x1 - x0) + (b >= 1), y1 + 1)

        def draw(canvas):
            canvas.save()
            if wipe:
                canvas.clipRect(wipe)
            if mat != ID:
                canvas.concat(self.sk.Matrix.MakeAll(*_nine(mat)))
            if alpha < 0.998:
                canvas.saveLayerAlpha(None, int(255 * alpha))
            keep, CLOCK.t = CLOCK.t, CLOCK.t
            m.paint(canvas, view)
            if alpha < 0.998:
                canvas.restore()
            canvas.restore()
        return draw

    def _shape(self, m, view, alpha, outer):
        sk, v = self.sk, m.props()
        g, geom, mat = v.get, v["geom"], v["m"]
        if geom is None:
            return None
        fill, stroke, sw, trim, wr = g("fill"), g("stroke"), g("sw"), g("trim"), g("wr")
        back = g("back")
        if outer:
            if outer[0] != (0.0, 1.0):
                trim = outer[0]
            wr = min(wr, outer[1])
            back = back or outer[2]
        k = scale_of(mat)
        if k < 1e-9:
            return None
        a, b, c, d, e, f = mat
        uneven = abs(math.hypot(a, c) - math.hypot(b, d)) > 0.01 * k or abs(a * b + c * d) > 0.01 * k * k
        path, M9 = geom.close_up if geom.poly and view.zoom < 0.2 else geom.path, _nine(mat)
        px = view.stroke(1.0) / k     # stroke width 1 in local units
        key = None
        if outer is None and m.born != "live":  # only moved since last time: the same paints under a new matrix
            v["m"] = _grip(mat, not (stroke or back or g("glow")) and wr >= 1.0)
            key, old = (alpha, view.zoom, v), self.made.get(m)
            if old and v["m"] is not None and _alike(old[0], key):
                return _drawing(sk, M9, old[1], old[2])
        if uneven and (stroke or back):  # strokes keep an even width under a stretch: bake the transform in
            path = skpath(apply(mat, geom.pts), geom.verbs, geom.evenodd)
            M9, px = None, view.stroke(1.0)
        paints, dash = [], g("dash")

        def paint(col, al, width=None, tr=None, cap=False, shader=None):
            p = sk.Paint(AntiAlias=True)
            p.setColor4f(sk.Color4f(col[0], col[1], col[2], 0.0 if al < 0.0 else 1.0 if al > 1.0 else al), None)
            if width is not None:
                p.setStyle(sk.Paint.kStroke_Style)
                p.setStrokeWidth(width)
                p.setStrokeJoin(sk.Paint.kRound_Join)
                if cap:
                    p.setStrokeCap(sk.Paint.kRound_Cap)
            fx = None
            if width is not None and tr and tr != (0.0, 1.0):  # None when what's cut off rounds to nothing
                fx = sk.TrimPathEffect.Make(max(0.0, tr[0]), min(1.0, tr[1]), sk.TrimPathEffect.Mode.kNormal)
            if width is not None and dash:
                dashes = sk.DashPathEffect.Make([dash[0] / k if M9 else dash[0], dash[1] / k if M9 else dash[1]], 0)
                fx = sk.PathEffect.MakeCompose(dashes, fx) if fx else dashes
            if fx:
                p.setPathEffect(fx)
            if shader is not None:
                p.setShader(shader)
            paints.append(p)

        shown = max(0.0, trim[1] - trim[0])
        if shown <= 0:
            return None
        fa, sa, outline = 1.0, 1.0, 0.0
        if wr < 1.0:
            if fill:
                fa, outline = max(0.0, 2 * wr - 1), min(1.0, 2 * wr)
                sa = fa
            else:
                trim = (0.0, wr)
                shown = wr
        # an image or shader fills its rectangle
        if hasattr(m, "image"):
            return self._image(m, alpha * fa * shown, mat)
        if hasattr(m, "effect"):
            return self._shader(m, alpha * fa * shown, mat)
        if hasattr(m, "falloff") and fill:
            x0, y0, x1, y1 = geom.bbox
            r, q = (x1 - x0) / 2, m.falloff
            us = [0, .08, .16, .25, .35, .5, .65, .8, 1.0]
            cols = [_color4(fill, fill[3] * alpha * min(1.0, 1.0 * (1 - u) ** q)) for u in us]
            sh = sk.GradientShader.MakeRadial((0, 0), max(r, 1e-6), [c4.toColor() for c4 in cols], us)
            paint((1, 1, 1), 1.0, shader=sh)
        else:
            tr = trim if trim != (0.0, 1.0) else None
            ribbon = isinstance(sw, tuple)
            if back and back[3] > 0:
                paint(back[:3], alpha * (fa if fill else 1.0), (back[3] * 1.0 + (0 if ribbon else sw if stroke else 0)) * px, tr)
            glow = g("glow")
            col = stroke or fill
            if glow and col:
                w0 = 0 if ribbon else (sw if stroke else 0)
                for i in range(5, 0, -1):
                    paint(col, alpha * glow[1] / 5 * fa, (w0 + glow[0] * i / 5) * px, tr, True)
            shader = None
            grad = g("grad")
            if grad:
                x0, y0, x1, y1 = geom.bbox
                shader = sk.GradientShader.MakeLinear([(x0, (y0 + y1) / 2), (x1, (y0 + y1) / 2)], [_color4(c, 1.0).toColor() for c in grad])
            if fill and fill[3] > 0:
                al = fill[3] * alpha * fa * (shown if tr else 1.0)
                if al > 0.002:
                    paint(fill, al, shader=shader)
                else:
                    key = None  # too faint to draw yet: these paints are not the whole picture
            if outline and fa < 1.0 and fill:
                paint(col if max(col[:3]) > 0.15 else fill, alpha * (1 - fa), 1.6 * px, (0.0, outline))  # a black border would rub out what's behind
            if stroke and not ribbon and sw > 0 and stroke[3] > 0:
                paint(stroke, stroke[3] * alpha * (sa if fill and wr < 1 else 1.0), sw * px, tr, g("cap") > 0, shader if not fill else None)
            if ribbon and stroke:
                rp = _ribbon(geom, mat, trim, sw, view.stroke(1.0))
                if rp is not None:
                    p = sk.Paint(AntiAlias=True)
                    p.setColor4f(_color4(stroke, stroke[3] * alpha), None)

                    def draw(canvas):
                        canvas.drawPath(rp, p)
                    return draw
                return None
        if not paints:
            return None
        if key and v["m"] is not None and CLOCK.t is not None:
            t, rest = CLOCK.t, [tr.until(CLOCK.t) for k, tr in (m.tr or {}).items() if k not in ("m", "op", "fade")]
            self.made[m] = key, path, paints, t, min(rest, default=INF) if m not in self.over else t
        return _drawing(sk, M9, path, paints)

    def _image(self, m, alpha, mat):
        sk = self.sk
        x0, y0, x1, y1 = m.get("geom").bbox
        p = sk.Paint(AntiAlias=True, Alphaf=alpha)
        samp = sk.SamplingOptions(sk.FilterMode.kLinear if m.smooth else sk.FilterMode.kNearest)
        w, h = m.image.width(), m.image.height()
        mx = sk.Matrix.MakeAll(*_nine(mul(mat, ((x1 - x0) / w, 0.0, 0.0, -(y1 - y0) / h, x0, y1))))

        def draw(canvas):
            canvas.save()
            canvas.concat(mx)
            canvas.drawImage(m.image, 0, 0, samp, p)
            canvas.restore()
        return draw

    def _shader(self, m, alpha, mat):
        sk = self.sk
        vals = m.values()
        x0, y0, x1, y1 = m.get("geom").bbox
        b = sk.RuntimeEffectBuilder(m.effect)
        for k, v in vals.items():
            b.setUniform(k, [v.real, v.imag] if isinstance(v, complex) else [float(x) for x in v] if hasattr(v, "__len__") else float(v))
        b.setUniform("_box", [x0, y0, x1, y1])
        b.setUniform("_rng", [m.xr[0], m.yr[0], m.xr[1], m.yr[1]])
        b.setUniform("_alpha", float(alpha))
        p = sk.Paint(AntiAlias=True, Shader=b.makeShader())
        mx, path = sk.Matrix.MakeAll(*_nine(mat)), m.get("geom").path

        def draw(canvas):
            canvas.save()
            canvas.concat(mx)
            canvas.drawPath(path, p)
            canvas.restore()
        return draw


def _grip(mat, flat):
    """What a leaf's paints depend on in its placement: 0 nothing (a plain fill), its scale, or None: everything."""
    if flat:
        return 0
    a, b, c, d = mat[:4]
    k = scale_of(mat)
    uneven = abs(math.hypot(a, c) - math.hypot(b, d)) > 0.01 * k or abs(a * b + c * d) > 0.01 * k * k
    return None if uneven or k < 1e-9 else round(k, 9)


def _dimmed(sk, paints, k):
    if k == 1.0:
        return paints
    out = []
    for p in paints:
        q = sk.Paint(p)
        q.setAlphaf(min(1.0, p.getAlphaf() * k))
        out.append(q)
    return out


def _alike(a, b):
    try:
        return a == b
    except ValueError:  # a custom property holding an array
        return False


def _drawing(sk, M9, path, paints):
    mx = sk.Matrix.MakeAll(*M9) if M9 else None
    one = paints[0] if len(paints) == 1 else None

    def draw(canvas):
        if mx is not None:
            canvas.save()
            canvas.concat(mx)
        if one is not None:
            canvas.drawPath(path, one)
        else:
            for p in paints:
                canvas.drawPath(path, p)
        if mx is not None:
            canvas.restore()
    return draw


def _nine(m):
    return (m[0], m[1], m[4], m[2], m[3], m[5], 0.0, 0.0, 1.0)


def _ribbon(geom, mat, trim, widths, unit):
    """A stroke whose width varies along the visible part: a filled outline in world units."""
    p, s = geom._arclen()
    a0, a1 = max(0.0, trim[0]) * s[-1], min(1.0, trim[1]) * s[-1]
    if a1 - a0 < 1e-6:
        return None
    n = int(min(400, max(24, 60 * len(widths), len(p))))
    a = np.linspace(a0, a1, n)
    q = apply(mat, np.stack([np.interp(a, s, p[:, 0]), np.interp(a, s, p[:, 1])], 1))
    w = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(widths)), widths) * unit / 2
    d = np.gradient(q, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
    nrm = np.stack([-d[:, 1], d[:, 0]], 1) * w[:, None]
    # quads, so sharp corners and self-crossings still fill
    A, B = q + nrm, q - nrm
    quads = np.stack([A[:-1], A[1:], B[1:], B[:-1]], 1).reshape(-1, 2)
    return skpath(np.concatenate([A, B[::-1]]), bytes([M]) + bytes([L]) * (2 * n - 1) + bytes([Z])) if n > 400 else \
        skpath(quads, bytes([M, L, L, L, Z]) * (n - 1))


# ---------- stills
_painters = {}


def _painter(W, H):
    if (W, H) not in _painters:
        if len(_painters) > 3:
            _painters.pop(next(iter(_painters)))
        _painters[(W, H)] = Painter(W, H)
    return _painters[(W, H)]


def frame(scene, t, width=960):
    """One frame as an (h, w, 3) uint8 array."""
    import skia
    W, H = width, round(width * 9 / 16)
    G, p = gl(), _painter(W, H)
    _, surf = G.target(W, H)
    G.gr.resetContext()
    p.last = None  # always draw: the surface may hold something else
    p.draw(surf.getCanvas(), scene, min(max(t, 0.0), scene.duration - 1e-4))
    surf.flushAndSubmit()
    out = np.zeros((H, W, 4), np.uint8)
    surf.readPixels(skia.ImageInfo.Make(W, H, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType), out, W * 4, 0, 0)
    return out[:, :, :3]


def still(video, t, width=960):
    return frame(*video.locate(t), width=width)


# ---------- video
_VS = "#version 330\nin vec2 p; void main() { gl_Position = vec4(p, 0, 1); }"
_FS = """#version 330
uniform sampler2D t; out vec4 o; const ivec2 S = ivec2(%d, %d);
vec3 at(int x, int y) { return texelFetch(t, ivec2(x, S.y - 1 - y), 0).rgb; }
void main() {
  ivec2 q = ivec2(gl_FragCoord.xy);
  if (q.y < S.y) o = vec4(dot(at(q.x, q.y), vec3(.1826, .6142, .0620)) + 16. / 255.);
  else {
    int y = (q.y - S.y) * 2, x = (q.x / 2) * 2;
    vec3 c = (at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1)) * .25;
    o = vec4((q.x %% 2 == 0 ? dot(c, vec3(-.1006, -.3386, .4392)) : dot(c, vec3(.4392, -.3989, -.0403))) + 128. / 255.);
  }
}"""


REST = 0.1  # after a heavy frame, leave the GPU alone for this much of the time it took (macOS stretches short sleeps: it's ~40% in effect)


class _Nv12:
    """RGB texture -> NV12 bytes, read back a few frames late so the CPU never waits for the GPU."""
    LAG = 3

    def __init__(self, W, H):
        G = gl()
        self.W, self.H, ctx = W, H, G.ctx
        self.prog = ctx.program(vertex_shader=_VS, fragment_shader=_FS % (W, H))
        self.vbo, self.plane = ctx.buffer(np.array([-1, -1, 3, -1, -1, 3], "f4").tobytes()), ctx.texture((W, H * 3 // 2), 1)
        self.vao = ctx.simple_vertex_array(self.prog, self.vbo, "p")
        self.fbo = ctx.framebuffer([self.plane])
        self.pbos = [ctx.buffer(reserve=W * H * 3 // 2, dynamic=True) for _ in range(self.LAG)]

    def release(self):
        for x in (self.vao, self.fbo, self.plane, self.vbo, self.prog, *self.pbos):  # moderngl frees nothing by itself
            x.release()

    def push(self, tex, i):
        ctx = gl().ctx
        ctx.disable_direct(0x0BE2)
        ctx.disable_direct(0x0C11)
        self.fbo.use()
        ctx.viewport = (0, 0, self.W, self.H * 3 // 2)
        tex.use(0)
        self.vao.render()
        self.fbo.read_into(self.pbos[i % self.LAG], components=1, alignment=1)

    def pull(self, i, fr):
        """Picture i straight into an encoder frame's planes."""
        n = 0
        for pl, rows in zip(fr.planes, (self.H, self.H // 2)):
            if pl.line_size == self.W and pl.buffer_size >= rows * self.W:
                self.pbos[i % self.LAG].read_into(pl, rows * self.W, offset=n)
            else:  # padded rows
                a = np.frombuffer(self.pbos[i % self.LAG].read(rows * self.W, offset=n), np.uint8).reshape(rows, self.W)
                np.frombuffer(pl, np.uint8).reshape(-1, pl.line_size)[:rows, :self.W] = a
            n += rows * self.W
        return fr


class _Encoder(threading.Thread):
    """H.264 on the media engine, fed from its own thread. put(None) repeats the last picture, which costs next to nothing (h264.py)."""
    SETTLE = 3  # repeats that are encoded all the same: the picture gets its last bit of sharpness right after it stops

    def __init__(self, path, W, H, fps, quality):
        super().__init__(daemon=True)
        import av
        self.q, self.err = queue.Queue(8), None
        self.free = queue.SimpleQueue()  # frames are filled, encoded and used again: no copies, no page faults
        for _ in range(5):
            self.free.put(av.VideoFrame(W, H, "nv12"))
        self.out = av.open(path, "w", format="mp4")
        name = "h264_videotoolbox" if "h264_videotoolbox" in av.codecs_available and not os.environ.get("LTK_X264") else "libx264"
        self.st = self.out.add_stream(name, rate=fps)
        c = self.st.codec_context
        c.width, c.height, c.pix_fmt = W, H, "nv12"
        c.bit_rate = int(quality * W * H * fps ** 0.5 * 0.62)
        c.gop_size = self.gop = fps * 2
        c.colorspace = c.color_primaries = c.color_trc = 1  # bt709
        c.color_range = 1
        self.repeats = None
        if name == "h264_videotoolbox":
            c.max_b_frames = 0
            c.options = {"profile": "high", "allow_sw": "1", "realtime": "0", "coder": "cavlc", "max_ref_frames": "1"}
            if os.environ.get("LTK_REPEATS") != "0":
                from .h264 import Repeats
                c.open()
                try:
                    self.repeats = Repeats(bytes(c.extradata or b""))
                except (ValueError, IndexError):
                    pass
        self.n = self.at = self.key = 0  # pictures asked for, pictures in the file, the last keyframe
        self.start()

    def run(self):
        last, same = None, 0
        _background()
        while True:
            a = self.q.get()
            if a is StopIteration:
                break
            same = 0 if a is not None else same + 1
            if a is not None:
                if last is not None:
                    self.free.put(last)
                last = a
            if self.err:
                continue
            try:
                key = self.n - self.key >= self.gop
                if self.repeats is None or key or same <= self.SETTLE:
                    if self.repeats:
                        last.pict_type = 1 if key else 0
                        self.key = self.n if key else self.key
                    last.pts = self.n
                    self._write(self.st.encode(last))
                self.n += 1
            except Exception as e:
                self.err = e

    def _write(self, packets):
        for pk in packets:
            if self.repeats is None:
                self.out.mux(pk)
                continue
            self._fill(pk.pts)
            self._mux(self.repeats.renumber(bytes(pk)), pk.is_keyframe)

    def _fill(self, n):
        while self.at < n:
            self._mux(self.repeats.again(), False)

    def _mux(self, data, key):
        import av
        pk = av.Packet(data)
        pk.pts = pk.dts = self.at
        pk.duration, pk.time_base, pk.stream, pk.is_keyframe = 1, self.st.codec_context.time_base, self.st, key
        self.out.mux(pk)
        self.at += 1

    def close(self):
        self.q.put(StopIteration)
        self.join()
        if not self.err:
            self._write(self.st.encode())
            if self.repeats:
                self._fill(self.n)
        self.out.close()
        if self.err:
            raise self.err


def _background(qos=0x11):
    """Run this thread as utility work (macOS): the user's own apps come first. Returns the class it had."""
    if sys.platform != "darwin" or os.environ.get("LTK_QOS") == "0":
        return None
    try:
        import ctypes
        lib = ctypes.CDLL(None)
        was = lib.qos_class_self()
        lib.pthread_set_qos_class_self_np(qos, 0)
        return was
    except (AttributeError, OSError):
        return None


def _engine():
    d = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha1()
    for n in sorted(os.listdir(d)):  # everything that can change a picture
        if n.endswith(".py") and n[:-3] not in ("site", "preview", "cli", "check", "voice", "align", "recipes", "__main__"):
            h.update(open(os.path.join(d, n), "rb").read())
    return h.hexdigest()[:8]


def render_scene(sc, path, fps=60, height=1080, quality=1.0, progress=None):
    """Encode one scene (video only). Returns (frames, frames actually drawn)."""
    W, H = round(height * 16 / 9) // 2 * 2, height
    G = gl()
    tex, surf = G.target(W, H)
    p, conv, enc = Painter(W, H), _Nv12(W, H), _Encoder(path, W, H, fps, quality)
    canvas = surf.getCanvas()
    N, pending, drawn = max(1, round((sc.start + sc.duration) * fps) - round(sc.start * fps)), [], 0

    def emit(x):
        enc.q.put(conv.pull(x, enc.free.get()) if x is not None else None)
    was = _background()
    gc.collect()
    gc.freeze()  # the scene is thousands of long-lived objects: don't walk them again and again
    try:
        G.gr.resetContext()
        polite = was is not None
        for n in range(N):
            t0, c0 = time.perf_counter(), time.thread_time()
            if p.draw(canvas, sc, n / fps):
                surf.flushAndSubmit()
                conv.push(tex, drawn)
                G.gr.resetContext()  # the conversion changed GL state behind Skia's back
                pending.append(drawn)
                drawn += 1
            else:
                pending.append(None)
            while sum(x is not None for x in pending) >= conv.LAG:
                emit(pending.pop(0))
            waited = time.perf_counter() - t0 - (time.thread_time() - c0)
            if polite and waited > 0.01:  # the GPU is the bottleneck (fractals, fields): leave it room for the user's screen
                time.sleep(min(0.05, REST * waited))
            if progress and n % 30 == 0:
                progress(n / N)
            if enc.err:
                break
        for x in pending:
            emit(x)
    finally:
        enc.close()
        conv.release()
        G.gr.resetContext()
        gc.unfreeze()
        if was:
            _background(was)
    return N, drawn


def audio_mix(video, rate=24000):
    """The whole narration as float32 mono."""
    import wave
    out = np.zeros(int(video.duration * rate) + rate, np.float32)
    for s in video.scenes:
        for b in s.beats:
            if b.clip.path:
                with wave.open(b.clip.path) as w:
                    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
                i = int((s.start + b.t0) * rate)
                out[i:i + len(x)] += x[:len(out) - i]
    out = _louder(out[:int(video.duration * rate)], rate)
    from .sound import clips
    for s in video.scenes:
        for t, _, path in clips(s) if s.sounds else ():
            with wave.open(path) as w:
                x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
            i = int((s.start + t) * rate)
            out[i:i + len(x)] += x[:max(0, len(out) - i)]
    return np.clip(out, -0.95, 0.95) if any(s.sounds for s in video.scenes) else out


def _louder(x, rate, gain=1.95, top=0.89):
    """From the clips' -22 LUFS to about -16, the level people expect online, with a look-ahead limiter for the peaks."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    if not len(x) or not x.any():
        return x
    n, size, before = int(0.005 * rate), 20 * rate, x[:0]
    for i in range(0, len(x), size):      # in place and in pieces: nine minutes at once would take 300 MB for a moment
        a = np.concatenate([before, x[i:i + size + 2 * n]])
        k, m = len(before), min(size, len(x) - i)
        g = np.minimum(1.0, top / np.maximum(np.abs(a) * gain, 1e-6)).astype(np.float32)
        g = uniform_filter1d(minimum_filter1d(g, 2 * n + 1), n)  # already down when the peak arrives, no clicks
        before = x[max(0, i + m - 2 * n):i + m].copy()
        x[i:i + m] = np.clip(a * gain * g, -top, top)[k:k + m]
    return x


def join(parts, audio, path, fps, rate=24000):
    """Concatenate encoded scenes without re-encoding, and add the narration as AAC."""
    import av
    out = av.open(path, "w", format="mp4", options={"movflags": "+faststart"})
    first = av.open(parts[0])
    v = out.add_stream_from_template(first.streams.video[0])
    first.close()
    a = out.add_stream("aac", rate=48000)
    a.codec_context.bit_rate = 160000
    a.codec_context.layout = "stereo"
    from fractions import Fraction
    from heapq import merge

    def pictures():
        base = 0
        for p in parts:
            c = av.open(p)
            st = c.streams.video[0]
            tb, n = st.time_base, st.frames
            for pk in c.demux(st):
                if pk.dts is None:
                    continue
                pk.pts, pk.dts = pk.pts + base, pk.dts + base
                pk.stream = v
                yield float(pk.dts * tb), 0, pk
            base += n * int(round(1 / fps / tb))
            c.close()

    def sound():
        rs = av.AudioResampler(format="fltp", layout="stereo", rate=48000)
        for i in [*range(0, len(audio), rate // 4), None]:
            fr = None  # the last round flushes the resampler
            if i is not None:
                fr = av.AudioFrame.from_ndarray(audio[None, i:i + rate // 4], format="flt", layout="mono")
                fr.sample_rate, fr.pts, fr.time_base = rate, i, Fraction(1, rate)
            for q in rs.resample(fr):
                for pk in a.encode(q):
                    yield float(pk.dts * pk.time_base), 1, pk
        for pk in a.encode():
            yield float(pk.dts * pk.time_base), 1, pk

    for *_, pk in merge(pictures(), sound(), key=lambda x: x[:2]):  # one packet of each at a time, not the whole film
        out.mux(pk)
    out.close()


def scene_file(video, sc, d, fps, height, quality):
    """Where a rendered scene is kept (d is out/.ltk), and the start and end that all its versions share."""
    n = max(1, round((sc.start + sc.duration) * fps) - round(sc.start * fps))
    head, tail = f"{video.name}.{sc.name}-", f"-{height}p{fps}-{quality}.mp4"
    return os.path.join(d, f"{head}{sc.key}-{_engine()}-{n}{tail}"), head, tail


def render_into(video, sc, d, fps, height, quality, progress=None):
    """Render one scene to its place in the cache, instead of its older versions."""
    f, head, tail = scene_file(video, sc, d, fps, height, quality)
    for old in os.listdir(d):
        if old.startswith(head) and old.endswith(tail):
            os.remove(os.path.join(d, old))
    tmp = f"{f}.{os.getpid()}.tmp"      # the background worker and a render may be at the same scene for a moment
    try:
        n, k = render_scene(sc, tmp, fps, height, quality, progress)
        os.replace(tmp, f)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return f, n, k


def render(video, path, fps=60, height=1080, quality=1.0, progress=None, cache=True):
    """Render a loaded video. Scenes whose code and timing haven't changed are reused from the cache."""
    d = os.path.join(os.path.dirname(os.path.abspath(path)) or ".", ".ltk")
    os.makedirs(d, exist_ok=True)
    parts, stats, t0 = [], [], time.time()
    for i, sc in enumerate(video.scenes):
        f, t1 = scene_file(video, sc, d, fps, height, quality)[0], time.time()
        if not (cache and os.path.exists(f)):
            f, n, k = render_into(video, sc, d, fps, height, quality, (lambda u, i=i: progress((i + u) / len(video.scenes), sc.name)) if progress else None)
            stats.append((sc.name, n, k, time.time() - t1))
        else:
            stats.append((sc.name, 0, 0, 0.0))
        parts.append(f)
    join(parts, audio_mix(video), path, fps)
    return dict(scenes=stats, seconds=time.time() - t0, duration=video.duration)
