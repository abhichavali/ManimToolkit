"""Geometry: immutable outlines (skia paths built straight from numpy), bounding boxes, arc length, morphing."""
import math
import re
import struct

import numpy as np
import skia

M, L, Q, K, C, Z = 0, 1, 2, 3, 4, 5  # skia path verbs (K = conic)
_NPTS = {M: 1, L: 1, Q: 2, K: 2, C: 3, Z: 0}


def skpath(pts, verbs, evenodd=False):
    """A skia.Path from an (n, 2) array and verb bytes, ~40x faster than addPoly."""
    d = struct.pack("<4I", 5, len(pts), 0, len(verbs)) + np.asarray(pts, "<f4").tobytes() + bytes(verbs)
    p = skia.Path()
    p.readFromMemory(d + b"\0" * (-len(d) % 4))
    if evenodd:
        p.setFillType(skia.PathFillType.kEvenOdd)
    return p


class Geom:
    """One outline. `pts`/`verbs` are the source of truth; everything else is derived lazily and cached."""
    __slots__ = ("pts", "verbs", "evenodd", "_path", "_bb", "_poly", "_len", "poly", "_fine")

    def __init__(self, pts, verbs, evenodd=False, poly=False):
        self.pts = np.asarray(pts, float).reshape(-1, 2)
        self.verbs = bytes(verbs)
        self.evenodd = evenodd
        self.poly = poly  # a plain polyline: morphs point to point (graphs keep their x)
        self._path = self._bb = self._poly = self._len = self._fine = None

    # ---- constructors
    @staticmethod
    def line(pts, closed=False):
        pts = np.asarray(pts, float)[:, :2]
        return Geom(pts, bytes([M]) + bytes([L]) * (len(pts) - 1) + (bytes([Z]) if closed else b""), poly=True)

    @staticmethod
    def multiline(parts):
        """Several separate polylines (NaN gaps in a graph, grid lines) as one outline."""
        parts = [np.asarray(p, float)[:, :2] for p in parts if len(p) > 1]
        if not parts:
            return Geom(np.zeros((2, 2)), bytes([M, L]))
        return Geom(np.concatenate(parts), b"".join(bytes([M]) + bytes([L]) * (len(p) - 1) for p in parts))

    @staticmethod
    def smooth(pts, closed=False):
        """Catmull-Rom through the points, as cubics."""
        p = np.asarray(pts, float)[:, :2]
        if len(p) < 3:
            return Geom.line(p, closed)
        ext = np.concatenate([p[-1:], p, p[:2]] if closed else [2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
        a, b, c, d = ext[:-3], ext[1:-2], ext[2:-1], ext[3:]
        cub = np.stack([b + (c - a) / 6, c - (d - b) / 6, c], 1).reshape(-1, 2)
        return Geom(np.concatenate([p[:1], cub]), bytes([M]) + bytes([C]) * len(b) + (bytes([Z]) if closed else b""))

    @staticmethod
    def arc(start, angle, r=1.0, rx=None, ry=None, close=False, center=None):
        n = max(1, math.ceil(abs(angle) / (math.pi / 4) - 1e-9))
        th = start + angle * np.arange(n + 1) / n
        k = 4 / 3 * math.tan(angle / n / 4)
        P = np.stack([np.cos(th), np.sin(th)], 1)
        T = np.stack([-np.sin(th), np.cos(th)], 1)
        cub = np.stack([P[:-1] + k * T[:-1], P[1:] - k * T[1:], P[1:]], 1).reshape(-1, 2)
        pts = np.concatenate([P[:1], cub]) * [rx or r, ry or r]
        verbs = bytes([M]) + bytes([C]) * n
        if center is not None:  # a sector
            pts, verbs = np.concatenate([[center], pts]), bytes([M, L]) + bytes([C]) * n
        return Geom(pts, verbs + (bytes([Z]) if close else b""))

    @staticmethod
    def rect(w, h, r=0.0):
        w, h = w / 2, h / 2
        r = min(r, w, h)
        if r <= 1e-9:
            return Geom([(w, h), (-w, h), (-w, -h), (w, -h)], bytes([M, L, L, L, Z]))
        k, pts, verbs = r * 0.44771525, [(w, h - r)], [M]
        for sx, sy, vert in ((1, 1, True), (-1, 1, False), (-1, -1, True), (1, -1, False)):
            if vert:
                pts += [(sx * w, sy * (h - k)), (sx * (w - k), sy * h), (sx * (w - r), sy * h)]
                nxt = (-sx * (w - r), sy * h)
            else:
                pts += [(sx * (w - k), sy * h), (sx * w, sy * (h - k)), (sx * w, sy * (h - r))]
                nxt = (sx * w, -sy * (h - r))
            verbs += [C, L]
            pts.append(nxt)
        return Geom(pts, bytes(verbs + [Z]))

    @staticmethod
    def svg(d):
        """SVG path data (y up, as given)."""
        pts, verbs, cur, start, last = [], [], (0.0, 0.0), (0.0, 0.0), None
        for cmd, args in re.findall(r"([MmLlHhVvCcSsQqTtZz])([^MmLlHhVvCcSsQqTtZz]*)", d):
            v = [float(x) for x in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", args)]
            rel, u = cmd.islower(), cmd.upper()
            if u == "Z":
                verbs.append(Z)
                cur, last = start, None
                continue
            n = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2}[u]
            for i in range(0, len(v), n):
                a, (cx, cy) = v[i:i + n], cur
                if u == "H":
                    q = [(a[0] + (cx if rel else 0), cy)]
                elif u == "V":
                    q = [(cx, a[0] + (cy if rel else 0))]
                else:
                    q = [(a[j] + (cx if rel else 0), a[j + 1] + (cy if rel else 0)) for j in range(0, n, 2)]
                if u == "M" and i == 0:
                    verbs.append(M)
                    start = q[0]
                elif u in "MLHV":
                    verbs.append(L)
                elif u in "CS":
                    if u == "S":
                        q.insert(0, (2 * cx - last[0], 2 * cy - last[1]) if last else cur)
                    verbs.append(C)
                    last = q[1]
                else:
                    if u == "T":
                        q.insert(0, (2 * cx - last[0], 2 * cy - last[1]) if last else cur)
                    verbs.append(Q)
                    last = q[0]
                if u in "MLHV":
                    last = None
                pts += q
                cur = q[-1]
        return Geom(pts or [(0, 0)], bytes(verbs) or bytes([M]))

    # ---- derived
    @property
    def path(self):
        if self._path is None:
            self._path = skpath(self.pts, self.verbs, self.evenodd)
        return self._path

    @property
    def close_up(self):
        """The path under a deep camera zoom: a sampled graph goes through its samples as cubics, so it stays on the function."""
        if self._fine is None:
            self._fine = self.path
            if self.poly and Z not in self.verbs:
                runs = [Geom.smooth(p) if len(p) > 9 and np.abs(np.diff(p, 2, 0)).max() < 0.3 * np.abs(np.diff(p, 1, 0)).max() else Geom.line(p)
                        for p, _ in self.contours()]
                if runs:
                    self._fine = skpath(np.concatenate([r.pts for r in runs]), b"".join(r.verbs for r in runs), False)
        return self._fine

    @property
    def bbox(self):
        if self._bb is None:
            if self.poly or not (C in self.verbs or Q in self.verbs):
                lo, hi = self.pts.min(0), self.pts.max(0)
                self._bb = (lo[0], lo[1], hi[0], hi[1])
            else:
                r = self.path.computeTightBounds()
                self._bb = (r.left(), r.top(), r.right(), r.bottom())
        return self._bb

    def contours(self):
        """[(points, closed)] flattened to polylines (curves sampled at 10 points each)."""
        if self._poly is None:
            out, cur, i = [], [], 0
            u = np.linspace(0, 1, 11)[1:, None]
            for v in self.verbs:
                n = _NPTS[v]
                p = self.pts[i:i + n]
                i += n
                if v == M:
                    if len(cur) and sum(map(len, cur)) > 1:
                        out.append((np.concatenate(cur), False))
                    cur = [p]
                elif v == L:
                    cur.append(p)
                elif v == Q:
                    a = cur[-1][-1]
                    cur.append((1 - u) ** 2 * a + 2 * u * (1 - u) * p[0] + u * u * p[1])
                elif v == C:
                    a = cur[-1][-1]
                    cur.append((1 - u) ** 3 * a + 3 * u * (1 - u) ** 2 * p[0] + 3 * u * u * (1 - u) * p[1] + u ** 3 * p[2])
                elif v == Z and cur:
                    c = np.concatenate(cur)
                    if np.abs(c[0] - c[-1]).max() > 1e-9:
                        c = np.concatenate([c, c[:1]])
                    out.append((c, True))
                    cur = [c[-1:]]
            if len(cur) and sum(map(len, cur)) > 1:
                out.append((np.concatenate(cur), False))
            self._poly = out
        return self._poly

    def _arclen(self):
        if self._len is None:
            pts, s, tot = [], [], 0.0
            for c, _ in self.contours():
                d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
                pts.append(c)
                s.append(d + tot)
                tot += d[-1]
            self._len = (np.concatenate(pts), np.concatenate(s)) if pts else (self.pts[:1], np.zeros(1))
        return self._len

    def at(self, a):
        """Point(s) at arc-length fraction a."""
        p, s = self._arclen()
        a = np.asarray(a, float) * s[-1]
        return np.stack([np.interp(a, s, p[:, 0]), np.interp(a, s, p[:, 1])], -1)

    @property
    def length(self):
        return float(self._arclen()[1][-1])

    def __eq__(self, o):
        return self is o or (isinstance(o, Geom) and self.verbs == o.verbs and np.array_equal(self.pts, o.pts))

    __hash__ = object.__hash__


def _area(c):
    x, y = c[:, 0], c[:, 1]
    return 0.5 * float(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]))


def _resample(c, n):
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
    if s[-1] <= 0:
        return np.repeat(c[:1], n, 0)
    a = np.linspace(0, s[-1], n)
    return np.stack([np.interp(a, s, c[:, 0]), np.interp(a, s, c[:, 1])], 1)


class Morph:
    """Precomputed correspondence between two outlines; at(e) is the in-between."""

    def __init__(self, a, b):
        self.a, self.b = a, b
        self.direct = a.verbs == b.verbs
        if self.direct:
            return
        if a.poly and b.poly and Z not in a.verbs + b.verbs:  # graphs: resample by index, so x stays aligned
            n = max(len(a.pts), len(b.pts))
            r = lambda p: np.stack([np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(p)), p[:, j]) for j in (0, 1)], 1)
            self.p, self.q, self.v = r(a.pts), r(b.pts), bytes([M]) + bytes([L]) * (n - 1)
            return
        ca = sorted(a.contours(), key=lambda c: -abs(_area(c[0]))) or [(a.pts[:1].repeat(2, 0), False)]
        cb = sorted(b.contours(), key=lambda c: -abs(_area(c[0]))) or [(b.pts[:1].repeat(2, 0), False)]
        P, Qs, V = [], [], b""
        for i in range(max(len(ca), len(cb))):
            pa, ka = ca[i] if i < len(ca) else (np.repeat(ca[0][0].mean(0)[None], 2, 0), True)
            pb, kb = cb[i] if i < len(cb) else (np.repeat(cb[0][0].mean(0)[None], 2, 0), True)
            n = 90 if max(len(pa), len(pb)) < 200 else 240
            pa, pb = _resample(pa, n), _resample(pb, n)
            closed = ka and kb
            if closed:
                if _area(pa) * _area(pb) < 0:
                    pb = pb[::-1]
                qa, qb = pa[:-1] - pa.mean(0), pb[:-1] - pb.mean(0)
                za, zb = qa[:, 0] + 1j * qa[:, 1], qb[:, 0] + 1j * qb[:, 1]
                k = int(np.argmax(np.fft.ifft(np.conj(np.fft.fft(za)) * np.fft.fft(zb)).real))  # best start point
                pb = np.roll(pb[:-1], -k, 0)
                pb = np.concatenate([pb, pb[:1]])
            elif not ka and not kb and np.linalg.norm(pa[0] - pb[0]) + np.linalg.norm(pa[-1] - pb[-1]) > \
                    1.5 * (np.linalg.norm(pa[0] - pb[-1]) + np.linalg.norm(pa[-1] - pb[0])):
                pb = pb[::-1]
            P.append(pa)
            Qs.append(pb)
            V += bytes([M]) + bytes([L]) * (n - 1) + (bytes([Z]) if closed else b"")
        self.p, self.q, self.v = np.concatenate(P), np.concatenate(Qs), V

    def at(self, e):
        if e <= 0:
            return self.a
        if e >= 1:
            return self.b
        if self.direct:
            return Geom((1 - e) * self.a.pts + e * self.b.pts, self.a.verbs, self.a.evenodd, self.a.poly)
        return Geom((1 - e) * self.p + e * self.q, self.v, True)


# ---- 2x3 affines as tuples (a, b, c, d, e, f): x' = a x + b y + e, y' = c x + d y + f
ID = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def mul(p, q):
    """p after q."""
    a, b, c, d, e, f = p
    g, h, i, j, k, l = q
    return (a * g + b * i, a * h + b * j, c * g + d * i, c * h + d * j, a * k + b * l + e, c * k + d * l + f)


def inv(m):
    a, b, c, d, e, f = m
    D = a * d - b * c
    if abs(D) < 1e-18:
        return ID
    return (d / D, -b / D, -c / D, a / D, (b * f - d * e) / D, (c * e - a * f) / D)


def about(lin, p):
    """The linear map (a, b, c, d) with p fixed."""
    a, b, c, d = lin
    return (a, b, c, d, p[0] - a * p[0] - b * p[1], p[1] - c * p[0] - d * p[1])


def apply(m, pts):
    a, b, c, d, e, f = m
    x, y = pts[..., 0], pts[..., 1]
    return np.stack([a * x + b * y + e, c * x + d * y + f], -1)


def scale_of(m):
    return math.sqrt(abs(m[0] * m[3] - m[1] * m[2])) or max(abs(v) for v in m[:4])
