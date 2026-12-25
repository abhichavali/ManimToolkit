"""The zebra outline and the skin simulations, computed once and kept in coat_*.npz. One rule everywhere:
   a' = 5a - 6b - a^3 + 0.5 a_xx,   b' = 6a - 7b + 4.5 b_xx   (a: activator, b: brake, both measured from balance)."""
import os
import numpy as np
from scipy.fft import dct, idct
from scipy.linalg import expm
from scipy.ndimage import gaussian_filter, zoom
from ltk.sim import kept

HERE = os.path.dirname(os.path.abspath(__file__))
J = np.array([[5., -6.], [6., -7.]])
DA, DB = 0.5, 4.5
BEST = 2 * np.pi / np.sqrt(2)                      # the fastest-growing width, 4.44

NEAR = [(5.02, 1.38), (4.95, 1.68), (4.5, 2.1), (4.05, 2.58), (3.78, 2.9), (3.72, 3.38), (3.5, 3.1), (3.3, 3.02), (2.85, 2.8), (2.3, 2.3), (1.8, 1.72),
        (1.25, 1.32), (0.3, 1.1), (-0.9, 1.1), (-2.0, 1.22), (-2.7, 1.0), (-3.05, 0.6), (-3.35, 0.1), (-3.55, -0.6), (-3.62, -1.35), (-3.5, -1.75), (-3.36, -1.3),
        (-3.3, -0.6), (-3.12, -0.2), (-3.0, -0.6), (-2.88, -1.05), (-2.98, -1.5), (-2.84, -2.1), (-2.8, -2.7), (-2.86, -3.0), (-2.4, -3.0), (-2.5, -2.65),
        (-2.52, -2.1), (-2.5, -1.55), (-2.15, -1.05), (-1.75, -0.62), (-1.0, -0.62), (0.0, -0.72), (0.85, -0.6), (1.08, -1.0), (1.14, -1.6), (1.1, -2.1),
        (1.12, -2.7), (1.06, -3.0), (1.52, -3.0), (1.42, -2.65), (1.44, -2.1), (1.52, -1.6), (1.72, -0.85), (2.1, -0.15), (2.35, 0.5), (2.7, 1.1), (3.1, 1.55),
        (3.55, 1.6), (4.05, 1.4), (4.55, 1.12), (4.9, 1.15)]
FAR_HIND = [(-2.0, -0.5), (-2.2, -1.0), (-2.3, -1.5), (-2.12, -2.1), (-2.06, -2.62), (-2.1, -2.9), (-1.68, -2.9), (-1.78, -2.58), (-1.8, -2.1), (-1.84, -1.5), (-1.5, -0.95), (-1.2, -0.5)]
FAR_FORE = [(1.5, -0.4), (1.72, -1.0), (1.86, -1.55), (1.86, -2.1), (1.9, -2.6), (1.86, -2.9), (2.28, -2.9), (2.18, -2.56), (2.16, -2.1), (2.18, -1.55), (2.16, -0.9), (2.12, -0.2)]
X0, X1, Y0, Y1 = -4.0, 5.4, -3.2, 3.6

def smooth(pts, n=8):
    p = np.array(pts, float); q = [np.roll(p, k, 0) for k in (1, 0, -1, -2)]
    u = np.linspace(0, 1, n, endpoint=False)[None, :, None]
    a, b, c, d = [m[:, None] for m in q]
    return (0.5 * (2*b + (c - a)*u + (2*a - 5*b + 4*c - d)*u**2 + (3*b - a - 3*c + d)*u**3)).reshape(-1, 2)

def inside(poly, X, Y):
    r = np.zeros(X.shape, bool)
    for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, 0)):
        if y1 != y2:
            hit = (y1 > Y) != (y2 > Y)
            r ^= hit & (X < (x2 - x1) * (Y - y1) / (y2 - y1) + x1)
    return r

def masks(w, h):
    return tuple(kept(("zebra masks", w, h, NEAR, FAR_HIND, FAR_FORE, X0, X1, Y0, Y1), lambda: np.stack(_masks(w, h))))

def _masks(w, h):
    x, y = np.linspace(X0, X1, 2 * w), np.linspace(Y1, Y0, 2 * h)
    X, Y = np.meshgrid(x, y)
    f = lambda m: m.astype(float).reshape(h, 2, w, 2).mean((1, 3))
    return f(inside(smooth(NEAR), X, Y)), f(inside(smooth(FAR_HIND), X, Y) | inside(smooth(FAR_FORE), X, Y))

def lean(X, Y):
    """Angle along which a stripe runs at each place: upright on the trunk, level on the legs, across the neck."""
    s = lambda v: 1 / (1 + np.exp(-v))
    ang = np.full(X.shape, np.pi / 2)
    neck = s((X - 1.7) / .25) * s((Y - .3) / .25)
    ang += neck * 0.75
    rump = s((-1.5 - X) / .3) * s((0.9 - Y) / .35)
    ang += rump * 1.25
    legs = s((-0.75 - Y) / .12)
    return ang * (1 - legs) + np.pi * legs

def coat(width, T=14, frames=70, guided=True, seed=3, name=""):
    """The skin in the box around the outline, stripes `width` apart. Returns times and a as uint8 frames (128 is balance)."""
    path = f"{HERE}/coat_{name}.npz"
    if os.path.exists(path):
        z = np.load(path); return z["ts"], z["f"]
    dx = 0.42; k = BEST / width
    nx, ny = int((X1 - X0) * k / dx), int((Y1 - Y0) * k / dx)
    X, Y = np.meshgrid(np.linspace(X0, X1, nx), np.linspace(Y1, Y0, ny))
    rng = np.random.default_rng(seed)
    a, b = (gaussian_filter(rng.normal(size=(ny, nx)), 1.2) * .06 for _ in "ab")
    th = lean(X, Y); d = 0.28 if guided else 0.0
    c2, s2 = d * np.cos(2 * th), d * np.sin(2 * th)
    dt = 0.2 * dx * dx / DB; n = int(T / dt); ts, out = [], []
    up = max(1.0, 900 / nx)
    for i in range(n + 1):
        if i % max(1, n // frames) == 0:
            ts.append(i * dt); out.append(np.clip(128 + 60 * zoom(a, up, order=3), 0, 255).astype(np.uint8))
        p, q = np.pad(a, 1, "edge"), np.pad(b, 1, "edge")
        xx = p[1:-1, 2:] + p[1:-1, :-2] - 2 * a; yy = p[2:, 1:-1] + p[:-2, 1:-1] - 2 * a
        xy = -(p[2:, 2:] + p[:-2, :-2] - p[2:, :-2] - p[:-2, 2:]) / 4
        lb = q[1:-1, 2:] + q[1:-1, :-2] + q[2:, 1:-1] + q[:-2, 1:-1] - 4 * b
        da = 5*a - 6*b - a**3 + (DA * (xx + yy) + c2 * (xx - yy) + 2 * s2 * xy) / dx**2
        db = 6*a - 7*b + DB * lb / dx**2
        a = a + dt * da; b = b + dt * db
    np.savez(path, ts=np.array(ts), f=np.array(out)); return np.array(ts), np.array(out)

class Strip:
    """A strip of skin of length L: `strip(t)` is a along it. react=False: spreading only. cubic=False: small ripples, exact."""
    def __init__(self, a0, b0, L, T, react=True, cubic=True, nt=240):
        n, dt = len(a0), 0.01
        q = (np.pi * np.arange(n) / L) ** 2
        E = np.array([expm(((J if react else 0 * J) - v * np.diag([DA, DB])) * dt) for v in q])
        a, b = np.array(a0, float), np.array(b0, float); keep = max(1, int(T / dt) // nt); self.ts, self.f = [], []
        for i in range(int(T / dt) + 1):
            if i % keep == 0: self.ts.append(i * dt); self.f.append(a.copy())
            if cubic: a = a / np.sqrt(1 + 2 * a * a * dt)
            A, B = dct(a, norm="ortho"), dct(b, norm="ortho")
            a, b = idct(E[:, 0, 0]*A + E[:, 0, 1]*B, norm="ortho"), idct(E[:, 1, 0]*A + E[:, 1, 1]*B, norm="ortho")
        self.ts, self.f, self.L = np.array(self.ts), np.array(self.f), L
    def __call__(self, t):
        u = np.interp(t, self.ts, np.arange(len(self.ts))); i = min(int(u), len(self.ts) - 2)
        return self.f[i] + (u - i) * (self.f[i + 1] - self.f[i])

def bands(row):
    """How many dark bands a strip has."""
    d = row > 0.3
    return int(d[0]) + int((d[1:] & ~d[:-1]).sum())
