"""Simulated pictures: fields that evolve and crowds of particles, for PDEs, fluids, biology, chemistry, networks.

Everything is solved once, when it is made, and stored as frames over its own time; drawing looks frames up, so any
moment can be jumped to. A ValueTracker is the clock, and one clock can drive a field, its particles and a graph:

    t = ValueTracker(0)
    u = heat(lambda x, y: np.exp(-x**2 - y**2), D=0.5, T=10)     # a Sim: u(x, y, t) reads it anywhere
    s.play(FadeIn(Field(u, t)))
    s.play(t.to(10, run_time=6, rate_func=linear))

Solvers -> Sim (scene units, the full frame by default; x_range, y_range to change it; `python -m ltk.sim` checks them)
    heat(u0, D, T, bc="neumann"|"dirichlet"|"periodic")          exact in time (cosine / sine / Fourier modes)
    wave(u0, c, T, damping=0, bc=...)                            exact in time, released from rest
    wave(c=, T=, source=(x, y) or [..], freq=2, wall=mob)        driven, open edges, any mobs as walls (slits, lenses)
    react(f, u0, D=(1, .5), T=, dt=)                             u_t = D lap u + f(u, v, ..); gray_scott(feed, kill, T)
    flow(obstacle, speed, Re, T)                                 2D incompressible flow past any mob: a Flow, with
                                                                 .vorticity .speed .u .v (Sims) and .tracers(n, rake=)
heat, wave and react also take y_range=None: then u0(x), u(x, t), and Field(u, t) is the x-t diagram, filling in up to t.

Crowds -> Traj, for Particles(traj, t)
    walk(n, D, T, start=(0, 0))      Brownian: spreads exactly like heat(D)
    gas(n, T, radius, speed)         hard disks, elastic collisions
    flow.tracers(n)                  carried by the flow; rake=[y, ..] releases them in smoke lines
    any f(t) -> (n, 2) array         closed forms"""
import hashlib
import math
import os

import numpy as np

from .geom import Geom, apply
from .mob import CLOCK, FRAME_HEIGHT, FRAME_WIDTH, WHITE, Mob, ValueTracker, rgb
from .shapes import ramp

__all__ = ["Sim", "Traj", "Flow", "heat", "wave", "react", "gray_scott", "flow", "walk", "gas", "Field", "Particles", "kept"]

XR, YR = (-FRAME_WIDTH / 2, FRAME_WIDTH / 2), (-FRAME_HEIGHT / 2, FRAME_HEIGHT / 2)


# ---------- solutions
class Sim:
    """Values on cell centers at times ts: u has shape (nt, ny, nx), row 0 at the bottom, or (nt, nx) in one dimension."""

    def __init__(self, ts, u, x_range=XR, y_range=YR):
        self.ts, self.u = np.asarray(ts, float), np.asarray(u, np.float32)
        self.xr, self.yr = tuple(x_range[:2]), tuple(y_range[:2]) if y_range else None
        if not np.isfinite(self.u).all():
            raise FloatingPointError("the simulation blew up")
        self.T = float(self.ts[-1])

    def at(self, t):
        """The whole grid at time t: cubic in time between stored frames."""
        n = len(self.ts)
        s = (min(max(t, self.ts[0]), self.T) - self.ts[0]) / max(self.T - self.ts[0], 1e-12) * (n - 1)
        i = min(int(s), max(n - 2, 0))
        e, u = s - i, self.u
        if e < 1e-6 or n == 1:
            return u[i]
        a, b, c, d = u[max(i - 1, 0)], u[i], u[i + 1], u[min(i + 2, n - 1)]
        w = (-.5 * e + e * e - .5 * e ** 3, 1 - 2.5 * e * e + 1.5 * e ** 3, .5 * e + 2 * e * e - 1.5 * e ** 3, .5 * (e ** 3 - e * e))
        return np.float32(w[0]) * a + np.float32(w[1]) * b + np.float32(w[2]) * c + np.float32(w[3]) * d

    def __call__(self, x, *yt):
        """u(x, y, t), or u(x, t) in one dimension; arrays welcome."""
        g = self.at(yt[-1])
        i = (np.asarray(x, float) - self.xr[0]) / (self.xr[1] - self.xr[0]) * g.shape[-1] - 0.5
        if g.ndim == 1:
            return np.interp(i, np.arange(len(g)), g)
        j = (np.asarray(yt[0], float) - self.yr[0]) / (self.yr[1] - self.yr[0]) * g.shape[0] - 0.5
        return _bilinear(g, *np.broadcast_arrays(i, j))


def _bilinear(g, i, j):
    ny, nx = g.shape[:2]
    i, j = np.clip(i, 0, nx - 1.001), np.clip(j, 0, ny - 1.001)
    i0, j0 = i.astype(int), j.astype(int)
    a, b = i - i0, j - j0
    if g.ndim == 3:
        a, b = a[..., None], b[..., None]
    G, k = g.reshape(ny * nx, *g.shape[2:]), j0 * nx + i0     # take from a flat array: three times as fast as g[j0, i0]
    return (1 - b) * ((1 - a) * G.take(k, 0) + a * G.take(k + 1, 0)) + b * ((1 - a) * G.take(k + nx, 0) + a * G.take(k + nx + 1, 0))


def kept(key, make):
    """The array make() returns, worked out once for each key and then kept on disk. The key has to name everything it depends on."""
    folder = os.path.join(os.path.expanduser(os.environ.get("LTK_CACHE", "~/.cache/ltk")), "sim")
    path = os.path.join(folder, hashlib.sha1(repr(key).encode()).hexdigest()[:20] + ".npy")
    try:
        return np.load(path)
    except (OSError, ValueError, EOFError):
        pass
    a = make()
    os.makedirs(folder, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.npy"
    np.save(tmp, a)
    os.replace(tmp, path)
    return a


def _grid(xr, yr, n):
    """Cell centers with (nearly) square cells; n cells across."""
    x = xr[0] + (np.arange(n) + 0.5) * (xr[1] - xr[0]) / n
    if yr is None:
        return (x,), (n,)
    m = max(8, round(n * (yr[1] - yr[0]) / (xr[1] - xr[0])))
    y = yr[0] + (np.arange(m) + 0.5) * (yr[1] - yr[0]) / m
    return np.meshgrid(x, y), (m, n)


def _start(u0, G, shape):
    return np.broadcast_to(np.asarray(u0(*G) if callable(u0) else u0, float), shape).copy()


def _modes(bc, shape, size):
    """Forward and inverse transforms that diagonalize the Laplacian for these edges, and its eigenvalues k^2."""
    from scipy import fft
    L = (size[1], size[0]) if len(shape) == 2 else (size[0],)
    if bc == "periodic":
        k = [2 * np.pi * np.fft.fftfreq(n, l / n) for n, l in zip(shape, L)]
        f, g = fft.fftn, lambda a: fft.ifftn(a).real
    elif bc == "neumann":
        k = [np.pi * np.arange(n) / l for n, l in zip(shape, L)]
        f, g = (lambda a: fft.dctn(a, 2)), (lambda a: fft.idctn(a, 2))
    elif bc == "dirichlet":
        k = [np.pi * (np.arange(n) + 1) / l for n, l in zip(shape, L)]
        f, g = (lambda a: fft.dstn(a, 2)), (lambda a: fft.idstn(a, 2))
    else:
        raise ValueError(f"bc={bc!r}: use 'neumann' (nothing crosses the edge), 'dirichlet' (zero there) or 'periodic'")
    k2 = k[0] ** 2 if len(k) == 1 else k[0][:, None] ** 2 + k[1][None, :] ** 2
    return f, g, k2


def _size(xr, yr):
    return (xr[1] - xr[0], yr[1] - yr[0]) if yr else (xr[1] - xr[0],)


def heat(u0, D=1.0, T=10.0, x_range=XR, y_range=YR, bc="neumann", n=256, frames=300):
    """u_t = D lap u. Every mode decays by its exact factor, so there is no time step to be unstable."""
    G, shape = _grid(x_range, y_range, n)
    f, g, k2 = _modes(bc, shape, _size(x_range, y_range))
    a, ts = f(_start(u0, G, shape)), np.linspace(0, T, frames)
    return Sim(ts, np.stack([g(a * np.exp(-D * k2 * t)).astype(np.float32) for t in ts]), x_range, y_range)


def wave(u0=None, c=2.0, T=10.0, x_range=XR, y_range=YR, bc="neumann", damping=0.0, source=None, freq=2.0, wall=None, n=256, frames=None):
    """u_tt + 2 damping u_t = c^2 lap u. Without a source or wall: exact modes, released from rest at u0.
    With them: second-order leapfrog at 0.6 of its stability limit, edges that absorb. freq is in cycles per unit time."""
    frames = frames or int(min(900, max(300, T * freq * 14 if source is not None else T * c / (x_range[1] - x_range[0]) * 60)))
    ts = np.linspace(0, T, frames)
    if source is None and wall is None:
        G, shape = _grid(x_range, y_range, n)
        f, g, k2 = _modes(bc, shape, _size(x_range, y_range))
        a, w2 = f(_start(u0, G, shape)), c * c * k2 - damping ** 2
        w = np.sqrt(np.abs(w2))

        def amp(t):
            osc = np.where(w2 >= 0, np.cos(w * t) + damping * t * np.sinc(w * t / np.pi),
                           np.cosh(np.minimum(w * t, 50)) + damping * np.sinh(np.minimum(w * t, 50)) / np.maximum(w, 1e-12))
            return osc * math.exp(-damping * t)
        return Sim(ts, np.stack([g(a * amp(t)).astype(np.float32) for t in ts]), x_range, y_range)
    if y_range is None:
        raise ValueError("wave with a source or wall is two-dimensional")
    pad = 24                                                     # hidden absorbing border
    h = (x_range[1] - x_range[0]) / n
    m = round((y_range[1] - y_range[0]) / h)
    X, Y = np.meshgrid(x_range[0] + (np.arange(-pad, n + pad) + 0.5) * h, y_range[0] + (np.arange(-pad, m + pad) + 0.5) * h)
    if source is not None and c / freq < 6 * h:
        raise ValueError(f"wavelength c/freq = {c / freq:.2f} needs at least 6 cells of {h:.3f}: raise n or c, or lower freq")
    sub = math.ceil((ts[1] - ts[0]) / (0.6 * h / (c * math.sqrt(2))))
    dt = (ts[1] - ts[0]) / sub
    r2 = np.float32((c * dt / h) ** 2)
    assert r2 <= 0.5, "wave: time step over the CFL limit"
    d = np.maximum(0, pad - np.minimum(np.minimum(np.arange(n + 2 * pad), np.arange(n + 2 * pad)[::-1])[None, :],
                                       np.minimum(np.arange(m + 2 * pad), np.arange(m + 2 * pad)[::-1])[:, None])) / pad
    s = damping * dt + 3.5 * c * dt / (pad * h) * d ** 2         # sponge
    A, B = (1 / (1 + s)).astype(np.float32), (1 - s).astype(np.float32)
    free = np.float32(1) if wall is None else (_mask(wall, X, Y) < 0.5).astype(np.float32)
    u = np.zeros(X.shape, np.float32) if u0 is None else (_start(u0, (X, Y), X.shape) * free).astype(np.float32)
    old, out, S = u.copy(), [u[pad:-pad, pad:-pad].copy()], []
    for p in ([] if source is None else [source] if np.ndim(source[0]) == 0 else source):
        S.append(np.exp(-((X - p[0]) ** 2 + (Y - p[1]) ** 2) / (2 * (1.2 * h) ** 2)))
    S = (np.sum(S, 0) * (2 * np.pi * freq * dt) ** 2 * 4).astype(np.float32) if S else None
    lap = np.zeros_like(u)
    for k in range(1, (frames - 1) * sub + 1):
        lap[1:-1, 1:-1] = u[1:-1, 2:] + u[1:-1, :-2] + u[2:, 1:-1] + u[:-2, 1:-1] - 4 * u[1:-1, 1:-1]
        new = A * (2 * u - B * old + r2 * lap)
        if S is not None:
            t = (k - 1) * dt
            new += S * np.float32(min(1, t * freq) * math.sin(2 * np.pi * freq * t))
        new *= free
        old, u = u, new
        if k % sub == 0:
            out.append(u[pad:-pad, pad:-pad].copy())
    return Sim(ts, np.stack(out), x_range, y_range)


def react(f, u0, D=1.0, T=10.0, dt=0.01, x_range=XR, y_range=YR, bc="neumann", n=256, frames=300, show=0):
    """u_t = D lap u + f(u). For several species f(u, v, ..) returns one array each, u0 and D are tuples, show picks the one
    returned (show=None: all). Diffusion is exact (Strang splitting), so only the reaction limits dt; that is checked."""
    many = isinstance(D, (tuple, list))
    Ds, G, shape = (list(D) if many else [D]), *_grid(x_range, y_range, n)
    F, B, k2 = _modes(bc, shape, _size(x_range, y_range))
    ts = np.linspace(0, T, frames)
    sub = max(1, math.ceil((ts[1] - ts[0]) / dt))
    dt = (ts[1] - ts[0]) / sub
    U = [_start(q, G, shape) for q in (u0 if many else [u0])]
    fn = (lambda V: [np.asarray(x) for x in f(*V)]) if many else (lambda V: [f(V[0])])
    a, b = fn(U), fn([q + 1e-4 for q in U])
    rate = max(np.max(np.abs(y - x)) for x, y in zip(a, b)) / 1e-4
    if rate * dt > 1:
        raise ValueError(f"react: the reaction changes at rate {rate:.3g}, so dt must be under {1 / rate:.3g} (it is {dt:.3g})")
    half = [np.exp(-d * k2 * dt / 2) for d in Ds]
    full = [h * h for h in half]
    out = [[q.astype(np.float32)] for q in U]
    for _ in range(frames - 1):
        U = [B(F(q) * h) for q, h in zip(U, half)]
        for i in range(sub):
            a = fn(U)
            b = fn([q + dt / 2 * x for q, x in zip(U, a)])       # midpoint rule
            U = [B(F(q + dt * x) * (h if i == sub - 1 else g)) for q, x, h, g in zip(U, b, half, full)]
        if not all(np.isfinite(q).all() for q in U):
            raise FloatingPointError("react blew up: lower dt")
        for o, q in zip(out, U):
            o.append(q.astype(np.float32))
    S = [Sim(ts, np.stack(o), x_range, y_range) for o in out]
    return S if show is None and many else S[show or 0]


def gray_scott(feed=0.037, kill=0.06, T=5000, seeds=12, scale=1.0, seed=0, n=240, frames=300, **kw):
    """Turing-like spots and stripes: U + 2V -> 3V. (.037, .06) labyrinth, (.03, .062) dividing spots, (.025, .06) worms."""
    xr, yr = kw.get("x_range", XR), kw.get("y_range", YR)
    h, r = (xr[1] - xr[0]) / n, np.random.default_rng(seed)
    P = np.column_stack([r.uniform(*xr, seeds), r.uniform(*yr, seeds)]) * 0.8

    def v0(X, Y):
        return 0.5 * np.max([np.exp(-(((X - x) ** 2 + (Y - y) ** 2) / (5 * h) ** 2) ** 2) for x, y in P], 0)

    def f(u, v):
        w = u * v * v
        return feed * (1 - u) - w, w - (feed + kill) * v
    D = (0.16 * (h * scale) ** 2, 0.08 * (h * scale) ** 2)
    return react(f, (lambda X, Y: 1 - v0(X, Y), v0), D, T, 1.0, bc="periodic", n=n, frames=frames, show=1, **kw)


def _mask(m, X, Y):
    """How much of each cell a mob (or f(x, y) -> bool) covers, 0..1."""
    if not isinstance(m, Mob):
        return np.asarray(m(X, Y), np.float32)
    import skia
    from .geom import skpath
    ny, nx = X.shape
    a = np.zeros((ny, nx, 4), np.uint8)
    c = skia.Canvas(a)
    hx, hy = X[0, 1] - X[0, 0], Y[1, 0] - Y[0, 0]
    c.scale(1 / hx, 1 / hy)
    c.translate(-(X[0, 0] - hx / 2), -(Y[0, 0] - hy / 2))
    for x in m.leaves():
        g = x.get("geom")
        c.drawPath(skpath(apply(x.get("m"), g.pts), g.verbs, g.evenodd), skia.Paint(AntiAlias=True, Color=0xFFFFFFFF))
    del c
    return a[:, :, 3].astype(np.float32) / 255


# ---------- incompressible flow
class _Frames:
    """f(velocity frame), worked out when asked for: a flow stays one array in memory (mapped from disk)."""

    def __init__(self, vel, f): self.vel, self.f, self.memo = vel, f, {}
    def __len__(self): return len(self.vel)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return np.stack([self[k] for k in range(len(self))[i]])
        if i not in self.memo:
            if len(self.memo) > 7:
                self.memo.pop(next(iter(self.memo)))
            self.memo[i] = self.f(self.vel[i].astype(np.float32)).astype(np.float32)
        return self.memo[i]


class Flow:
    """Velocity frames of flow(). .speed .vorticity .u .v are Sims; .tracers(...) are particles it carries."""

    def __init__(self, ts, vel, xr, yr, period, key=None):
        self.key = key
        self.ts, self.vel, self.xr, self.yr, self.T, self.period = ts, vel, xr, yr, float(ts[-1]), period
        self.h = (xr[1] - xr[0]) / vel.shape[2]

    def _sim(self, f):
        s = Sim.__new__(Sim)
        s.ts, s.u, s.xr, s.yr, s.T = np.asarray(self.ts), _Frames(self.vel, f), self.xr, self.yr, self.T
        return s
    u = property(lambda self: self._sim(lambda w: w[..., 0]))
    v = property(lambda self: self._sim(lambda w: w[..., 1]))
    speed = property(lambda self: self._sim(lambda w: np.hypot(w[..., 0], w[..., 1])))
    vorticity = property(lambda self: self._sim(lambda w: np.gradient(w[..., 1], self.h, axis=1) - np.gradient(w[..., 0], self.h, axis=0)))

    def __call__(self, x, y, t):
        """Velocity (..., 2) at points: VectorField(lambda x, y: flow(x, y, t()))."""
        s = min(max(t / self.T, 0), 1) * (len(self.ts) - 1)
        k = min(int(s), len(self.ts) - 2)
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        i, j = (x - self.xr[0]) / self.h - 0.5, (y - self.yr[0]) / self.h - 0.5
        return _bilinear(self._f(k) if s == k else np.float32(1 - s + k) * self._f(k) + np.float32(s - k) * self._f(k + 1), i, j)

    def _f(self, k):
        if not hasattr(self, "_frames"):
            self._frames = _Frames(self.vel, lambda w: w)
        return self._frames[k]

    def tracers(self, n=3000, rake=None, seed=0):
        """n particles; those that leave come back in at the inflow. rake=[y, ..]: steady streams from those heights."""
        U = float(np.median(self.vel[0, :, 0, 0].astype(np.float32)))
        make = lambda: self._trace(n, rake, seed, U)
        P = make() if self.key is None else kept(("tracers", 1, self.key, n, None if rake is None else [float(y) for y in rake], seed), make)
        return Traj(self.ts, P, jump=3 * U * (self.ts[1] - self.ts[0]) + 0.3, xr=self.xr, yr=self.yr)

    def _trace(self, n, rake, seed, U):
        r, dt = np.random.default_rng(seed), self.ts[1] - self.ts[0]
        (x0, x1), (y0, y1) = self.xr, self.yr
        lead = 0.4
        if rake is None:
            p = np.column_stack([r.uniform(x0 - lead, x1 + lead, n), r.uniform(y0, y1, n)])
        else:
            life = 2.0 * (x1 - x0) / U
            ry, age = np.asarray(rake, float)[np.arange(n) % len(rake)], life * (np.arange(n) // len(rake)) / math.ceil(n / len(rake))
            p = np.column_stack([np.full(n, x0 - lead), ry])
            for _ in range(int(life / dt)):                      # the streams are already running at time 0
                new, age = age + dt >= life, (age + dt) % life
                p = self._step(p, 0.0, dt, U)
                p[new] = np.column_stack([np.full(new.sum(), x0 - lead), ry[new]])
        P = np.empty((len(self.ts), n, 2), np.float32)
        P[0] = p
        for k in range(1, len(self.ts)):
            p = self._step(p, self.ts[k - 1], dt, U)
            if rake is None:
                out = p[:, 0] > x1 + lead
                p[out] = np.column_stack([np.full(out.sum(), x0 - lead), r.uniform(y0, y1, out.sum())])
            else:
                new, age = age + dt >= life, (age + dt) % life
                p[new] = np.column_stack([np.full(new.sum(), x0 - lead), ry[new]])
            p[:, 1] = y0 + (p[:, 1] - y0) % (y1 - y0)
            P[k] = p
        return P

    def _step(self, p, t, dt, U):
        """Midpoint rule in substeps of at most a cell."""
        m = max(1, math.ceil(1.6 * U * dt / self.h))
        for i in range(m):
            q = p + dt / m / 2 * self(p[:, 0], p[:, 1], t + i * dt / m)
            p = p + dt / m * self(q[:, 0], q[:, 1], t + (i + .5) * dt / m)
        return p


def flow(obstacle=None, speed=2.0, Re=150, T=10.0, x_range=XR, y_range=YR, n=256, frames=None, spinup=None, seed=0):
    """Incompressible Navier-Stokes from left to right past any mob, solved once and kept on disk. Re uses the obstacle's
    height. Starts in the developed state (spinup = seconds run beforehand; 0 shows it starting).
    Fourier in space, viscosity exact, obstacle by penalization; the wrap-around is hidden in a strip off the right edge."""
    from scipy import fft
    from scipy.ndimage import gaussian_filter
    h = (x_range[1] - x_range[0]) / n
    m = round((y_range[1] - y_range[0]) / h)
    N = fft.next_fast_len(int(n * 1.25), real=True)
    X, Y = np.meshgrid(x_range[0] + (np.arange(N) + 0.5) * h, y_range[0] + (np.arange(m) + 0.5) * h)
    chi = np.zeros_like(X) if obstacle is None else _mask(obstacle, X, Y)
    rows = np.flatnonzero(chi.max(1) > 0.5)
    size = (rows[-1] - rows[0] + 1) * h if len(rows) else 1.0
    if len(rows) and size / h < 12:
        raise ValueError(f"flow: the obstacle is {size / h:.0f} cells tall and needs 12: raise n")
    chi = gaussian_filter(chi, 0.6).astype(np.float32)           # a soft edge rings less
    nu = speed * size / Re
    if speed * h / nu > 25:
        raise ValueError(f"flow: Re={Re} needs a finer grid: use n >= {int(n * speed * h / nu / 25) + 1}, or Re <= {int(Re * 25 * nu / speed / h)}")
    frames = frames or int(min(900, max(120, 24 * T)))
    ts = np.linspace(0, T, frames)
    spinup = 25 * size / speed + 2 * (x_range[1] - x_range[0]) / speed if spinup is None else spinup
    sub = math.ceil((ts[1] - ts[0]) / (0.22 * h / speed))
    dt = (ts[1] - ts[0]) / sub
    key = hashlib.sha1(repr((3, speed, Re, T, tuple(x_range), tuple(y_range), n, frames, spinup, seed)).encode() + (chi * 255).astype(np.uint8).tobytes())
    path = os.path.join(os.path.expanduser(os.environ.get("LTK_CACHE", "~/.cache/ltk")), "sim", key.hexdigest()[:20] + ".npy")
    period = size / (0.2 * speed)
    if os.path.exists(path):
        return Flow(ts, np.load(path, mmap_mode="r"), tuple(x_range), tuple(y_range), period, key.hexdigest())
    kx, ky = 2 * np.pi * fft.rfftfreq(N, h)[None, :], 2 * np.pi * fft.fftfreq(m, h)[:, None]
    k2 = kx ** 2 + ky ** 2
    ik2 = 1 / np.where(k2 == 0, 1, k2)
    keep = (np.abs(kx) < 2 / 3 * np.pi / h) & (np.abs(ky) < 2 / 3 * np.pi / h)
    E = (np.exp(-nu * k2 * dt) * keep).astype(np.float32)
    kx, ky, ik2 = (a.astype(np.float32) for a in (kx, ky, ik2))
    F, B = (lambda a: fft.rfft2(a, workers=4)), (lambda a: fft.irfft2(a, s=(m, N), workers=4))
    s = np.clip((np.arange(N) - n - 2) / (N - n - 4), 0, 1)
    fringe = np.sin(np.pi * s) ** 2 * 12 * speed / ((N - n) * h)  # pulls the wake back to a uniform stream
    a = (1 / (1 + dt * fringe[None, :] + chi * 40)).astype(np.float32)
    b = (dt * fringe[None, :] * speed).astype(np.float32) * a
    r = np.random.default_rng(seed)
    u = (speed * (1 - chi)).astype(np.float32)
    v = (0.1 * speed * np.exp(-((X - x_range[0] - 0.4 * (x_range[1] - x_range[0])) ** 2 + (Y - r.uniform(.1, .4)) ** 2))).astype(np.float32)
    uh, vh, old, out = F(u), F(v), None, []
    pre = math.ceil(spinup / dt)
    for i in range(pre + (frames - 1) * sub + 1):
        if i >= pre and (i - pre) % sub == 0:
            top = float(np.sqrt((u * u + v * v).max()))
            if not top * dt / h < 0.9:
                raise FloatingPointError(f"flow: unstable (speed {top:.3g}); lower Re or raise n")
            out.append(np.stack([u[:, :n], v[:, :n]], -1).astype(np.float16))
        w = B(1j * (kx * vh - ky * uh))
        nu_, nv_ = F(v * w), F(-u * w)
        gu, gv = (nu_, nv_) if old is None else (1.5 * nu_ - 0.5 * E * old[0], 1.5 * nv_ - 0.5 * E * old[1])
        old = nu_, nv_
        uh, vh = E * (uh + dt * gu), E * (vh + dt * gv)
        q = (kx * uh + ky * vh) * ik2
        u, v = B(uh - kx * q) * a + b, B(vh - ky * q) * a
        uh, vh = F(u), F(v)
        q = (kx * uh + ky * vh) * ik2
        uh, vh = uh - kx * q, vh - ky * q
        u, v = B(uh), B(vh)
    vel = np.stack(out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path + ".tmp.npy", vel)
    os.replace(path + ".tmp.npy", path)
    return Flow(ts, vel, tuple(x_range), tuple(y_range), period, key.hexdigest())


# ---------- crowds
class Traj:
    """Positions p (nt, n, 2) at times ts, linear in between; a step longer than `jump` is a respawn, not a motion.
    .speed (nt, n) if the maker knows it. traj(t) -> (n, 2)."""

    def __init__(self, ts, p, jump=None, speed=None, xr=XR, yr=YR):
        self.ts, self.p, self.jump, self.speed, self.xr, self.yr = np.asarray(ts, float), np.asarray(p, np.float32), jump, speed, tuple(xr), tuple(yr)
        self.T, self._since = float(self.ts[-1]), None

    def _i(self, t):
        s = min(max(t / self.T, 0), 1) * (len(self.ts) - 1)
        i = min(int(s), len(self.ts) - 2)
        return i, s - i

    def __call__(self, t):
        i, e = self._i(t)
        a, b = self.p[i], self.p[i + 1]
        d = b - a
        if self.jump:
            d[(np.abs(d) > self.jump).any(1)] = 0
        return a + np.float32(e) * d

    def past(self, t, span, k=5):
        """Where each particle was at k + 1 times over the last `span`, (k + 1, n, 2), oldest first; never from before it last started again."""
        if self._since is None:
            jumped = np.zeros(self.p.shape[:2], np.int32)
            if self.jump:
                a, b = np.nonzero((np.abs(np.diff(self.p, axis=0)) > self.jump).any(2))
                jumped[a + 1, b] = a + 1
            self._since = np.maximum.accumulate(jumped, 0)
        i, e = self._i(t)
        first, n, last = self._since[i + (e >= 1)], np.arange(self.p.shape[1]), len(self.ts) - 1
        s = np.maximum(np.clip((t - span * np.linspace(1, 0, k + 1)) / self.T, 0, 1)[:, None] * last, first).astype(np.float32)
        j = np.minimum(s.astype(int), last - 1)
        a, w = self.p[j, n], (s - j)[..., None]
        d = self.p[j + 1, n] - a
        if self.jump:
            d[(np.abs(d) > self.jump).any(2)] = 0
        return a + w * d


def walk(n=1000, D=0.5, T=10.0, start=(0, 0), box=None, seed=0, frames=None):
    """Brownian particles from a point (or (n, 2) points), variance 2 D t along each axis, so their density solves heat(D).
    box=(x0, x1, y0, y1) reflects them."""
    frames = frames or int(min(1200, max(200, 60 * T)))
    r, ts = np.random.default_rng(seed), np.linspace(0, T, frames)
    p = np.cumsum(np.concatenate([np.broadcast_to(np.asarray(start, np.float32), (n, 2))[None],
                                  r.standard_normal((frames - 1, n, 2), np.float32) * np.float32(math.sqrt(2 * D * ts[1]))]), 0)
    if box:
        for k in (0, 1):
            lo, w = box[2 * k], box[2 * k + 1] - box[2 * k]
            p[..., k] = lo + w - np.abs((p[..., k] - lo) % (2 * w) - w)
    return Traj(ts, p)


def gas(n=400, T=10.0, box=(-3, 3, -2, 2), radius=0.05, speed=1.5, start=None, seed=0):
    """Equal hard disks in a box. Collisions are elastic, so energy is exact and speeds settle to Maxwell-Boltzmann.
    Everyone starts at `speed` in a random direction, or start=(positions, velocities)."""
    from scipy.spatial import cKDTree
    r, (x0, x1, y0, y1) = np.random.default_rng(seed), box
    if n * math.pi * radius ** 2 > 0.45 * (x1 - x0) * (y1 - y0):
        raise ValueError("gas: too crowded, use fewer or smaller particles")
    lo, hi = np.array([x0, y0]) + radius, np.array([x1, y1]) - radius
    if start is None:
        k = math.ceil(math.sqrt(n * (hi[0] - lo[0]) / (hi[1] - lo[1])))
        g = np.stack(np.meshgrid(np.linspace(lo[0], hi[0], k), np.linspace(lo[1], hi[1], math.ceil(n / k))), -1).reshape(-1, 2)
        p, a = r.permutation(g)[:n], r.uniform(0, 2 * np.pi, n)
        v = speed * np.column_stack([np.cos(a), np.sin(a)])
    else:
        p, v = (np.array(q, float) for q in start)
    top = float(np.sqrt((v ** 2).sum(1).max()))
    frames = int(60 * T) + 1
    ts = np.linspace(0, T, frames)
    sub = max(1, math.ceil(ts[1] * 3 * top / (0.5 * radius)))
    dt = ts[1] / sub
    P, S, e0 = np.empty((frames, n, 2), np.float32), np.empty((frames, n), np.float32), (v ** 2).sum()
    for f in range(frames):
        P[f], S[f] = p, np.sqrt((v ** 2).sum(1))
        for _ in range(sub):
            p = p + v * dt
            v = np.where((p < lo) & (v < 0) | (p > hi) & (v > 0), -v, v)
            ij = cKDTree(p).query_pairs(2 * radius, output_type="ndarray")
            if len(ij):
                i, j = ij.T
                d = p[i] - p[j]
                hit = ((v[i] - v[j]) * d).sum(1) < 0
                i, j, d = i[hit], j[hit], d[hit]
                _, first = np.unique(np.concatenate([i, j]), return_index=True)   # one collision each per step
                ok = np.zeros(2 * len(i), bool)
                ok[first] = True
                ok = ok[:len(i)] & ok[len(i):]
                i, j, d = i[ok], j[ok], d[ok]
                imp = (((v[i] - v[j]) * d).sum(1) / np.maximum((d ** 2).sum(1), 1e-12))[:, None] * d
                v[i] -= imp
                v[j] += imp
    assert abs((v ** 2).sum() / e0 - 1) < 1e-6, "gas: energy drifted"
    return Traj(ts, P, speed=S, xr=box[:2], yr=box[2:])


# ---------- drawing
class _Clocked(Mob):
    """A leaf that draws itself from a clock: a ValueTracker, any function of trackers, or None for scene time since it was made."""
    effect = None  # tells the painter to compare values() from frame to frame

    def _clock(self, clock):
        self.born_at = CLOCK.scene.t if CLOCK.scene else 0.0
        self.clock = clock

    def values(self):
        c = self.clock
        if c is None:
            return (CLOCK.t if CLOCK.t is not None else CLOCK.scene.t if CLOCK.scene else 0.0) - self.born_at
        return float(c() if callable(c) else c)

    def _place(self, xr, yr, axes, width, height):
        """The rectangle xr by yr covers on screen: its own coordinates, or the axes', or a given size at the origin."""
        if axes is not None:
            p, q = axes.c2p(xr[0], yr[0]), axes.c2p(xr[1], yr[1])
            r = p[0], p[1], q[0], q[1]
        else:
            r = xr[0], yr[0], xr[1], yr[1]
            if width or height:
                a = (yr[1] - yr[0]) / (xr[1] - xr[0])
                w, h = width or height / a, height or width * a
                r = -w / 2, -h / 2, w / 2, h / 2
        self._shape(Geom.rect(r[2] - r[0], r[3] - r[1]), WHITE, 1.0, 0)
        self.s["m"] = (1.0, 0.0, 0.0, 1.0, float(r[0] + r[2]) / 2, float(r[1] + r[3]) / 2)
        self.size = r[2] - r[0], r[3] - r[1]


_SKSL = """uniform shader img; uniform shader lut; uniform float2 cell; uniform float4 fx; uniform float top; uniform float px;
half4 main(float2 p) {
  if (p.y > top) return half4(0);
  float v = img.eval(p).a;
  half3 c = lut.eval(float2(clamp(v, 0, 1) * 255 + .5, .5)).rgb;
  if (fx.x > 0 || fx.y > 0) {
    float2 g = float2(img.eval(p + float2(cell.x, 0)).a - img.eval(p - float2(cell.x, 0)).a,
                      img.eval(p + float2(0, cell.y)).a - img.eval(p - float2(0, cell.y)).a) / (2 * cell);
    if (fx.x > 0) {
      float3 n = normalize(float3(-g * fx.x, 1));
      c *= half(clamp(.25 + .85 * dot(n, float3(-.45, .55, .704)), 0, 1.6));
      c += half3(pow(max(0, dot(n, float3(-.24, .3, .923))), 60) * .25 * min(1, length(g) * fx.x * 3));
    }
    if (fx.y > 0) {
      float s = v * fx.y, d = abs(fract(s - .5) - .5) / max(length(g) * fx.y, 1e-4);
      c = mix(c, half3(1), half(fx.z * (1 - smoothstep(.6 * px, 1.6 * px, d)) * smoothstep(.02, .1, length(g))));
    }
  }
  return half4(min(c, half3(1)), 1);
}"""
_effect = None


def _fx():
    global _effect
    if _effect is None:
        import skia
        e = skia.RuntimeEffect.MakeForShader(_SKSL)
        _effect = getattr(e, "effect", e)
    return _effect


class Field(_Clocked):
    """A Sim, or f(X, Y, t) on arrays, as color. relief=1 lights it like a surface; contours=10 draws level lines.
    cmap: heat blue signed viridis or a list of colors (signed is the default when values go negative).
    inside=mob shows it only within that outline, where the mob is now; afterwards the two move together."""
    outline = None

    def __init__(self, sim, t=None, axes=None, cmap=None, vmin=None, vmax=None, relief=0.0, contours=0, width=None, height=None,
                 x_range=None, y_range=None, n=256, opacity=None, inside=None):
        super().__init__()
        self._clock(t)
        if isinstance(sim, Flow):
            sim = sim.speed
        if not isinstance(sim, Sim):
            xr, yr = tuple((x_range or (axes.x_range if axes is not None else XR))[:2]), tuple((y_range or (axes.y_range if axes is not None else YR))[:2])
            (X, Y), _ = _grid(xr, yr, n)
            f, now = sim, self.values()
            probe = np.asarray(f(X, Y, now), float)
            self.grid, lo, hi = (lambda t: np.asarray(f(X, Y, t), np.float32)), np.nanmin(probe), np.nanmax(probe)
        else:
            xr, yr = sim.xr, sim.yr or (float(sim.ts[0]), sim.T)
            self.grid = sim.at if sim.yr else lambda t: sim.u
            lo, hi = np.percentile(sim.u[:: max(1, len(sim.u) // 40)], [0.3, 99.7])
        self.history = isinstance(sim, Sim) and sim.yr is None   # an x-t diagram: revealed up to now
        signed = lo < -0.05 * max(hi, 1e-12)
        if signed:
            hi = max(-lo, hi)
            lo = -hi
        elif lo < 0.2 * hi:
            lo = 0.0
        self.lo, self.hi = float(lo if vmin is None else vmin), float(hi if vmax is None else vmax)
        if self.hi <= self.lo:
            self.hi = self.lo + 1.0
        self.yr, self.relief, self.contours = yr, relief, contours
        if self.history and axes is None and not (width or height):
            width, height = 8.0, 4.0
        self._place(xr, yr, axes, width, height)
        if inside is not None:
            to = (1.0, 0.0, 0.0, 1.0, -self.s["m"][4], -self.s["m"][5])
            self.outline = [(apply(to, apply(x.get("m"), x.get("geom").pts)), x.get("geom").verbs, x.get("geom").evenodd) for x in inside.leaves()]
        self._lut, self._img = ramp(cmap or ("signed" if signed else "heat"), np.linspace(0, 1, 256)), None
        if opacity is not None:
            self.set_opacity(opacity)

    def paint(self, canvas, view):
        import skia
        t, (W, H) = self.values(), self.size
        if self._img is None or (self._img[0] != t and not self.history):
            g = np.nan_to_num(self.grid(t))
            a = (np.clip((g - self.lo) / (self.hi - self.lo), 0, 1) * 65535).astype(np.uint16)
            self._img = t, skia.Image.fromarray(np.ascontiguousarray(a), colorType=skia.kA16_unorm_ColorType)
        im, cl = self._img[1], skia.TileMode.kClamp
        nx, ny = im.width(), im.height()
        lut = np.tile(np.concatenate([self._lut, np.full((256, 1), 255, np.uint8)], 1), (2, 1, 1))  # two rows: skia rejects one
        b = skia.RuntimeEffectBuilder(_fx())
        b.setChild("img", im.makeShader(cl, cl, skia.SamplingOptions(skia.CubicResampler.Mitchell()),
                                        skia.Matrix.MakeAll(W / nx, 0, -W / 2, 0, H / ny, -H / 2, 0, 0, 1)))
        b.setChild("lut", skia.Image.fromarray(np.ascontiguousarray(lut), colorType=skia.kRGBA_8888_ColorType)
                   .makeShader(cl, cl, skia.SamplingOptions(skia.FilterMode.kLinear)))
        b.setUniform("cell", [W / nx, H / ny])
        b.setUniform("fx", [float(self.relief) * 2.5, float(self.contours), 0.55, 0.0])
        b.setUniform("top", H / 2 + 1 if not self.history else -H / 2 + H * (t - self.yr[0]) / (self.yr[1] - self.yr[0]))
        b.setUniform("px", 1.0 / view.px)
        box = skia.Rect.MakeLTRB(-W / 2, -H / 2, W / 2, H / 2)
        if self.outline is None:
            return canvas.drawRect(box, skia.Paint(Shader=b.makeShader()))
        from .geom import skpath
        canvas.save()
        canvas.clipRect(box)
        for pts, verbs, evenodd in self.outline:
            canvas.drawPath(skpath(pts, verbs, evenodd), skia.Paint(AntiAlias=True, Shader=b.makeShader()))
        canvas.restore()


class Particles(_Clocked):
    """Thousands of dots following a Traj, or f(t) -> (n, 2). color: one color, one per particle, "speed", or numbers
    through cmap: (n,), or (nt, n) to change over time (infected, reacted..). radius in units. tail=0.3 draws where each was over the last 0.3 of its time."""

    def __init__(self, traj, t=None, axes=None, color="#58C4DD", radius=0.035, tail=0.0, cmap=("#1C758A", "#58C4DD", "#FFFF00", "#FC6255"),
                 vmin=0.0, vmax=None, width=None, height=None, x_range=None, y_range=None, opacity=None):
        super().__init__()
        self._clock(t)
        self.traj, self.radius, self.tail = traj, radius, tail
        xr = tuple((x_range or (axes.x_range if axes is not None else getattr(traj, "xr", XR)))[:2])
        yr = tuple((y_range or (axes.y_range if axes is not None else getattr(traj, "yr", YR)))[:2])
        self._place(xr, yr, axes, width, height)
        self.xr, self.yr, self.bins, self.by = xr, yr, None, None
        n = len(traj(0.0))
        if isinstance(color, np.ndarray) and color.shape == (len(getattr(traj, "ts", ())), n) or isinstance(color, str) and color == "speed":
            sp = color if isinstance(color, np.ndarray) else traj.speed
            if sp is None:
                raise ValueError("this trajectory has no speeds: color it by a value per particle")
            self.by, self.vm = sp, (vmin, float(np.percentile(sp, 99)) if vmax is None else vmax)
            self.cols = [tuple(c / 255) for c in ramp(cmap, np.linspace(0, 1, 16))]
        elif not isinstance(color, str) and len(color) == n and np.ndim(color[0]) == 0 and not isinstance(color[0], str):
            v = np.asarray(color, float)
            hi = v.max() if vmax is None else vmax
            self.bins = np.clip((v - vmin) / max(hi - vmin, 1e-12) * 15.999, 0, 15).astype(int)
            self.cols = [tuple(c / 255) for c in ramp(cmap, np.linspace(0, 1, 16))]
        elif not isinstance(color, str) and len(color) == n:
            keys = [rgb(c) for c in color]
            self.cols = list(dict.fromkeys(keys))
            self.bins = np.array([self.cols.index(k) for k in keys])
        else:
            self.cols = [rgb(color)]
        if opacity is not None:
            self.set_opacity(opacity)

    def points(self, t=None):
        """(n, 2) positions on screen now, before any move of the crowd itself."""
        return self._to(np.asarray(self.traj(self.values() if t is None else t), np.float32)[:, :2])

    def _to(self, p):
        (W, H), (x0, x1), (y0, y1) = self.size, self.xr, self.yr
        return (p - np.float32([(x0 + x1) / 2, (y0 + y1) / 2])) * np.float32([W / (x1 - x0), H / (y1 - y0)])

    def _groups(self, t):
        if self.by is not None:
            i, _ = self.traj._i(t)
            return np.clip((self.by[i] - self.vm[0]) / max(self.vm[1] - self.vm[0], 1e-12) * 15.999, 0, 15).astype(int)
        return self.bins

    def paint(self, canvas, view):
        import skia
        from .geom import L, M, skpath
        t, (W, H) = self.values(), self.size
        p, g = self.points(t), self._groups(t)
        r = self.radius
        ok = (np.abs(p[:, 0]) < W / 2 + r) & (np.abs(p[:, 1]) < H / 2 + r)
        old = None
        if self.tail and hasattr(self.traj, "past"):
            old = self._to(self.traj.past(t, self.tail))
        elif self.tail:
            old = np.stack([self.points(max(t - self.tail, 0)), p])
            far = np.abs(p - old[0]).max(1) > 0.2 * W
            old[0][far] = p[far]
        for k, c in enumerate(self.cols):
            i = np.flatnonzero(ok if g is None else ok & (g == k))
            if not len(i):
                continue
            paint = skia.Paint(AntiAlias=True, StrokeWidth=2 * r, StrokeCap=skia.Paint.kRound_Cap, Style=skia.Paint.kStroke_Style)
            if old is not None:
                paint.setStrokeWidth(1.2 * r)
                paint.setStrokeCap(skia.Paint.kButt_Cap)
                for j in range(len(old) - 1):           # fainter with age
                    q = np.stack([old[j][i], old[j + 1][i]], 1).reshape(-1, 2)
                    paint.setColor4f(skia.Color4f(*c, 0.55 * (j + 1) / (len(old) - 1)), None)
                    canvas.drawPath(skpath(q, bytes([M, L]) * len(i)), paint)
                paint.setStrokeCap(skia.Paint.kRound_Cap)
                paint.setStrokeWidth(2 * r)
            paint.setColor4f(skia.Color4f(*c, 1.0), None)
            q = np.repeat(p[i], 2, 0)
            q[1::2, 0] += 1e-4
            canvas.drawPath(skpath(q, bytes([M, L]) * len(i)), paint)


# ---------- self-check: python -m ltk.sim
def _check():
    import time
    t0 = time.time()
    xr, yr = (-4, 4), (-3, 3)
    ex = lambda x, y, t: np.exp(-(x * x + y * y) / (.4 + 2 * t)) * .4 / (.4 + 2 * t)              # D = 1/2
    x, y = np.random.default_rng(0).uniform(-1.5, 1.5, (2, 200))
    u = heat(lambda X, Y: ex(X, Y, 0), .5, .5, xr, yr)
    assert np.abs(u(x, y, .37) - ex(x, y, .37)).max() < 2e-3
    k = np.pi / 8 * 4
    w = wave(lambda X: np.cos(k * (X + 4)), c=1.5, T=4, x_range=xr, y_range=None)
    assert np.abs(w(x, 1.234) - np.cos(k * (x + 4)) * math.cos(1.5 * k * 1.234)).max() < 3e-3
    d = wave(c=2, T=3, source=(0, 0), freq=1.5, x_range=xr, y_range=yr, n=160)
    g = d.at(2.6)
    assert 0.3 < abs(d.u).max() < 30 and np.abs(g - g[:, ::-1]).max() < 1e-3 * np.abs(g).max()
    f = react(lambda q: q * (1 - q), lambda X: (X < -8) * 1., D=1, T=12, dt=.05, x_range=(-10, 40), y_range=None, n=500)
    pos = [np.interp(-.5, -f.u[i], np.linspace(-10, 40, 500)) for i in (200, 299)]
    c = (pos[1] - pos[0]) / (f.ts[299] - f.ts[200])
    assert 1.6 < c < 2.05, c                                                                     # Fisher: 2 sqrt(D r), from below
    W = walk(20000, .5, 4, frames=100)
    assert abs(W(4.0).var() / 4 - 1) < .03                                                       # 2 D t = 4
    G = gas(300, 6)
    v = G.speed[-120:]
    assert abs((v ** 4).mean() / (v ** 2).mean() ** 2 - 2) < .15                                 # 2D Maxwell-Boltzmann: 2
    from .shapes import Circle
    q = flow(Circle(radius=.5).shift(np.array([-3., 0, 0])), 2, 100, T=8, n=192, y_range=(-3, 3))
    div = (np.gradient(q._f(len(q.ts) - 1)[..., 0], q.h, axis=1) + np.gradient(q._f(len(q.ts) - 1)[..., 1], q.h, axis=0))[5:-5, 100:]
    s = np.array([q(-.5, 0., t)[1] for t in q.ts])
    F = np.abs(np.fft.rfft((s - s.mean()) * np.hanning(len(s)), 4096))
    st = np.fft.rfftfreq(4096, q.ts[1])[F.argmax()] * 1.0 / 2
    print(f"flow: wake |div| {np.abs(div).max():.3f}, Strouhal {st:.3f} (experiments: 0.165 for a lone cylinder at Re 100; this grid is coarse and the neighbors above and below are 6 diameters away)")
    assert .14 < st < .24 and np.ptp(s) > .3
    print(f"sim ok ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    _check()
