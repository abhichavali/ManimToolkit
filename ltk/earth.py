"""The Earth: real coastlines, flat in several projections or on a globe, with places and shortest routes in latitude and longitude.
The coastlines are Natural Earth's 1:110m land (public domain), about 100 km in detail."""
import math
import os

import numpy as np

from .geom import Geom, L, M, Z, apply, inv, mul
from .mob import BLUE_E, DEG, GREEN_E, GREY_D, PI, TAU, WHITE, YELLOW, Group, Mob, live
from .space import Group3, Space, _val

__all__ = ["WorldMap", "km"]

_LAND = None


def _land():
    """The rings of the coastline: [(n, 2) longitude and latitude in radians], with no step longer than 3 degrees."""
    global _LAND
    if _LAND is None:
        import zlib
        raw = np.frombuffer(zlib.decompress(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "land.bin"), "rb").read()), np.int16)
        n = raw[1:1 + raw[0]]
        P, out, i = raw[1 + raw[0]:].reshape(-1, 2) / 100.0, [], 0
        for k in n:
            r = P[i:i + k]
            i += k
            step = np.maximum(1, np.ceil(np.abs(np.roll(r, -1, 0) - r).max(1) / 3).astype(int))
            nxt = np.roll(r, -1, 0)
            out.append(np.concatenate([a + (b - a) * np.arange(m)[:, None] / m for a, b, m in zip(r, nxt, step)]) * DEG)
        _LAND = out
    return _LAND


def _mollweide(x, y):
    a = np.array(y, float)
    for _ in range(12):
        c = np.cos(a)
        a = a - np.where(c < 1e-6, 0.0, (2 * a + np.sin(2 * a) - PI * np.sin(y)) / np.maximum(4 * c * c, 1e-9))
    return 2 * math.sqrt(2) / PI * x * np.cos(a), math.sqrt(2) * np.sin(a)


_CAP = 82 * DEG     # Mercator goes on forever: it stops here
PROJECTIONS = {
    "equirectangular": lambda x, y: (x, y),
    "mercator": lambda x, y: (x, np.arctanh(np.sin(np.clip(y, -_CAP, _CAP)))),
    "equal_area": lambda x, y: (x * math.sqrt(0.5), np.sin(y) * math.sqrt(2)),
    "mollweide": _mollweide,
    "polar": lambda x, y: ((PI / 2 - y) * np.sin(x), -(PI / 2 - y) * np.cos(x)),
}


def _projection(p):
    if callable(p):
        return p
    if p not in PROJECTIONS:
        raise ValueError(f"no projection {p!r}; there are {', '.join(PROJECTIONS)}, or your own f(longitude, latitude) in radians")
    return PROJECTIONS[p]


def great_circle(a, b, n=120):
    """Points on the shortest way from a to b, both (latitude, longitude) in degrees: longitudes and latitudes in radians, and unit vectors."""
    v = [np.array([math.cos(p * DEG) * math.cos(q * DEG), math.cos(p * DEG) * math.sin(q * DEG), math.sin(p * DEG)]) for p, q in (a, b)]
    w = math.acos(max(-1.0, min(1.0, float(v[0] @ v[1]))))
    t = np.linspace(0, 1, n)[:, None]
    P = v[0] * (1 - t) + v[1] * t if w < 1e-6 else (np.sin((1 - t) * w) * v[0] + np.sin(t * w) * v[1]) / math.sin(w)
    return np.arctan2(P[:, 1], P[:, 0]), np.arcsin(np.clip(P[:, 2], -1, 1)), P


def km(a, b):
    """The shortest distance over the ground between two (latitude, longitude) points, in kilometres."""
    p, q = (np.array([math.cos(x * DEG) * math.cos(y * DEG), math.cos(x * DEG) * math.sin(y * DEG), math.sin(x * DEG)]) for x, y in (a, b))
    return 6371.0 * math.atan2(float(np.linalg.norm(np.cross(p, q))), float(p @ q))


def _lines(step):
    """Meridians and parallels every `step` degrees."""
    s = np.linspace(-1, 1, 91)
    return [np.stack([0 * s + x * DEG, s * PI / 2], 1) for x in np.arange(-180, 181, step)] + [np.stack([s * PI, 0 * s + y * DEG], 1) for y in np.arange(-90 + step, 90, step)]


def _geom(rings, close):
    return Geom(np.concatenate(rings), b"".join(bytes([M] + [L] * (len(r) - 1) + ([Z] if close else [])) for r in rings))


class WorldMap(Group):
    """The Earth, flat: "equirectangular", "mercator", "equal_area", "mollweide", "polar" (the north pole in the middle), or your own
    f(longitude, latitude) in radians. With to= and t= it slides from one to the other as the tracker t goes from 0 to 1.
    m.place(40.7, -74) is the point of a latitude and longitude, m.route(a, b) the shortest way between two of them. .land and .grid can be colored.
    It fits into width x height."""

    def __init__(self, projection="equirectangular", to=None, t=None, width=12.0, height=7.0, color=GREEN_E, grid=30, grid_color=GREY_D, opacity=0.65):
        super().__init__()
        f, g = _projection(projection), _projection(to) if to is not None else None
        edge = np.concatenate(_lines(30))
        size = lambda h: min(room / float(np.ptp(x)) for room, x in zip((width, height), h(edge[:, 0], edge[:, 1])))
        kf, kg = size(f), size(g) if g else 0
        if to is not None and t is None:
            raise ValueError("to= needs t=, a tracker that goes from 0 to 1")

        def xy(P):
            a = np.stack(f(P[:, 0], P[:, 1]), 1) * kf
            if g is None:
                return a
            u = float(t() if callable(t) else t)
            return a * (1 - u) + np.stack(g(P[:, 0], P[:, 1]), 1) * kg * u
        self.xy, self.moves = xy, g is not None
        draw = (lambda fn: live(fn)) if self.moves else (lambda fn: fn())
        lines, rings = _lines(grid) if grid else [], _land()
        stack = lambda parts, close: _geom(np.split(xy(np.concatenate(parts)).astype(np.float32), np.cumsum([len(r) for r in parts])[:-1]), close)
        self.grid = draw(lambda: Mob()._shape(stack(lines, False), WHITE, 0, 1).set_stroke(grid_color, 1)) if grid else Group()
        self.land = draw(lambda: Mob()._shape(stack(rings, True), color, opacity, 0))
        self.add(*([self.grid] if grid else []), self.land)
        self.m0 = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0) if self.moves else inv(self.land.get("m"))

    def _now(self, p):
        """Points of the bare map, moved to where the map is."""
        return apply(mul(self.land.get("m"), self.m0), p)

    def place(self, lat, lon):
        p = self._now(self.xy(np.array([[lon * DEG, lat * DEG]], float)))[0]
        return np.array([p[0], p[1], 0.0])

    def route(self, a, b, color=YELLOW, stroke_width=3, straight=False, **kw):
        """The shortest way over the ground from a to b, (latitude, longitude) each; straight=True is the line a ruler would draw on this map."""
        if straight:
            s = np.linspace(0, 1, 60)[:, None]
            Q = (np.array(a[::-1], float) * (1 - s) + np.array(b[::-1], float) * s) * DEG
        else:
            Q = np.stack(great_circle(a, b)[:2], 1)
        cut = np.flatnonzero(np.abs(np.diff(Q[:, 0])) > PI) + 1      # over the edge of the map, and back in on the other side

        def path():
            if straight:      # a ruler on the paper, whatever the projection
                e = self.xy(Q[[0, -1]])
                parts = [e[0] + (e[1] - e[0]) * np.linspace(0, 1, 60)[:, None]]
            else:
                parts = [p for p in np.split(self.xy(Q), cut) if len(p) > 1]
            m = Mob()._shape(_geom([np.asarray(self._now(p), np.float32) for p in parts], False), color, 0, stroke_width)
            return m.set_stroke(color, stroke_width, **kw)
        return live(path) if self.moves else path()


class Earth(Group3):
    """What sp.earth() makes: .globe (the ball) and .land (what's painted on it)."""

    def __init__(self, space, r, center, land, sea, grid, opacity, paint, tilt, turn):
        self.r, self.tilt, self.turn = r, tilt, turn
        self.c = c = np.array(center, float)

        def ball(u, v):
            x, y, z = self._way(u, v)
            return c[0] + r * x, c[1] + r * y, c[2] + r * z
        self.globe = space.surface(ball, (-PI, PI), (-PI / 2, PI / 2),
                                   n=(96, 48), color=sea, opacity=opacity, mesh=(24, 12) if grid else False, mesh_opacity=0.25, pivot=c)
        self.land = space.wrap(self.globe, Mob()._shape(_geom([p.astype(np.float32) for p in _land()], True), land, 1.0, 0), *paint, res=400)
        super().__init__(space, self.globe, self.land)

    def objs(self): return [self.globe]

    def _way(self, u, v):
        """The direction of a longitude and latitude, from the middle, on the turned and tilted ball."""
        u, k = u + _val(self.turn), _val(self.tilt)
        x, z = np.cos(u) * np.cos(v), np.sin(v)
        return x * math.cos(k) + z * math.sin(k), np.sin(u) * np.cos(v), z * math.cos(k) - x * math.sin(k)

    @property
    def axis(self): return np.array(self._way(0.0, PI / 2), float)

    def place(self, lat, lon, up=0.0):
        """The 3D point of a latitude and longitude, `up` above the ground; it stays with the ground while the globe unrolls."""
        return self._up(np.array(lon * DEG), np.array(lat * DEG), up)

    def _up(self, u, v, h):
        at, e = lambda a, b: np.asarray(self.globe.at(np.clip(a, -PI, PI), np.clip(b, -PI / 2, PI / 2)), float), 1e-3
        n = np.cross(at(u + e, v) - at(u - e, v), at(u, v + e) - at(u, v - e))
        return at(u, v) + np.asarray(h)[..., None] * n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)

    def route(self, a, b, up=0.0, color=YELLOW, **kw):
        """The shortest way from a to b, (latitude, longitude) each, rising to `up` halfway."""
        x, y, _ = great_circle(a, b, 200)

        def f(t):
            i = np.asarray(t) * (len(x) - 1)
            u, v = np.interp(i, np.arange(len(x)), np.unwrap(x)), np.interp(i, np.arange(len(x)), y)
            u = (u + PI) % TAU - PI
            return tuple(self._up(u, v, 0.006 * self.r + up * np.sin(PI * np.asarray(t))).T)
        return self.space.curve(f, (0, 1), n=200, color=color, **kw)

    def night(self, sun=(1, 0, 0), opacity=0.7):
        """The dark half: sun is the direction the light comes from, or a function of trackers. It stays put while the Earth turns."""
        r = 1.006 * self.r
        return self.space.sphere(r, self.c, color="#000000", opacity=opacity, mesh=False, shade=0, cut=(sun, 0) if callable(sun) else (np.array(sun, float), 0))

    def facing(self, lat, lon):
        """The camera angles that look straight down on a place: sp.animate.orient(**earth.facing(48.9, 2.4))."""
        if not (_val(self.tilt) or _val(self.turn)):
            return dict(theta=(lon + 90) * DEG, phi=(90 - lat) * DEG)
        x, y, z = self._way(lon * DEG, lat * DEG)
        return dict(theta=math.atan2(y, x) + PI / 2, phi=math.acos(np.clip(z, -1, 1)))

    def parallel(self, lat, color=YELLOW, up=0.01, **kw):
        """The circle of one latitude: the way a place on it goes round in a day."""
        return self.space.curve(lambda t: tuple(np.asarray(self._up(np.asarray(t, float), np.full(np.shape(t), lat * DEG), up * self.r)).T), (-PI, PI), n=200, color=color, **kw)

    def unroll(self, projection="equirectangular", width=None):
        """An animation: the ball opens into a flat map standing where its longitude 0 was. Then sp.animate.face(RIGHT) looks straight at it."""
        f = _projection(projection)
        k = (width or 2 * PI * self.r) / float(np.ptp(f(*np.concatenate(_lines(30)).T)[0]))

        def flat(u, v):
            x, y = f(u, v)
            return 0 * u + self.r, k * x, k * y
        return self.globe.animate.become_surface(flat)


def _earth(self, r=2.0, center=(0, 0, 0), land=GREEN_E, sea=BLUE_E, grid=True, opacity=1.0, paint=(), tilt=0.0, turn=0.0):
    """The Earth with its coastlines: .place(lat, lon), .route(a, b, up=.3), .facing(lat, lon), .unroll("mercator").
    tilt leans its axis toward +x; turn, a tracker or function, spins it about that axis (both in radians). .night(sun) is the dark half, .parallel(lat) a circle.
    paint: more 2D mobs to draw on it, with longitude and latitude in radians as x and y."""
    return Earth(self, r, center, land, sea, grid, opacity, paint, tilt, turn)


Space.earth = _earth
