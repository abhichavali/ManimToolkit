"""Geometry for space.py, on plain arrays: level sets of a mesh, flat regions with holes, frames along a curve, hulls,
nets, streamlines. Nothing here knows about mobs or time."""
import math

import numpy as np


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n < 1e-12, 1, n)


def plane_axes(n):
    """Right and up, for someone looking at a plane from the side its normal points to. For the floor: x and y."""
    n = unit(n)
    r = np.cross((0.0, 0.0, 1.0), n)
    r = np.array([1.0, 0.0, 0.0]) if np.linalg.norm(r) < 1e-6 else unit(r)
    return r, np.cross(n, r)


# ---------- level sets
def level_lines(P, tris, g, value):
    """Where g (one number per vertex) equals value on a triangle mesh -> [(k, 3) polylines], closed ones end where they start."""
    s = g - value
    s = np.where(np.abs(s) < 1e-9, 1e-9, s)
    up = s[tris] > 0
    n = up.sum(1)
    hit = np.flatnonzero((n == 1) | (n == 2))
    if not len(hit):
        return []
    T, up = tris[hit], up[hit]
    lone = np.where(up.sum(1) == 1, up.argmax(1), (~up).argmax(1))          # the corner on its own side
    k = np.arange(len(T))
    a, b, c = T[k, lone], T[k, (lone + 1) % 3], T[k, (lone + 2) % 3]

    def cross(i, j):
        i, j = np.minimum(i, j), np.maximum(i, j)      # the same point from both sides of the edge
        w = (s[i] / (s[i] - s[j]))[:, None]
        return P[i] + (P[j] - P[i]) * w
    A, B = cross(a, b), cross(a, c)
    ok = np.isfinite(A).all(1) & np.isfinite(B).all(1)
    return chain(A[ok], B[ok], max(1e-7, 1e-6 * float(np.nanmax(np.abs(P)))))


def chain(A, B, tol=1e-6):
    """Loose segments A[i]-B[i] -> polylines."""
    Q = np.round(np.concatenate([A, B]) / tol).astype(np.int64)
    _, ids = np.unique(Q, axis=0, return_inverse=True)
    ids = ids.reshape(-1)
    m = len(A)
    ia, ib = ids[:m].tolist(), ids[m:].tolist()
    at = {}
    for i in range(m):
        if ia[i] != ib[i]:
            at.setdefault(ia[i], []).append(i)
            at.setdefault(ib[i], []).append(i)
    used, out = [False] * m, []

    def walk(i, node):
        pts = []
        while True:
            used[i] = True
            fwd = ia[i] == node
            pts.append(B[i] if fwd else A[i])
            node = ib[i] if fwd else ia[i]
            i = next((j for j in at[node] if not used[j]), None)
            if i is None:
                return pts
    ends = [i for v in at.values() if len(v) == 1 for i in v]
    for i in ends + list(range(m)):
        if used[i] or ia[i] == ib[i]:
            continue
        node = ia[i] if len(at[ia[i]]) == 1 else ib[i] if len(at[ib[i]]) == 1 else ia[i]
        start = A[i] if node == ia[i] else B[i]
        out.append(np.array([start] + walk(i, node)))
    return out


# ---------- a flat region bounded by loops (holes are loops inside loops)
def trapezoids(loops):
    """[(k, 2) loops] -> (n, 4, 2) corners of thin pieces that tile the inside."""
    E = [np.concatenate([p, np.roll(p, -1, 0)], 1) for p in loops if len(p) > 2]
    if not E:
        return np.zeros((0, 4, 2))
    E = np.concatenate(E)
    E = E[np.abs(E[:, 1] - E[:, 3]) > 1e-9]
    if not len(E):
        return np.zeros((0, 4, 2))
    E = np.where((E[:, 1] > E[:, 3])[:, None], E[:, [2, 3, 0, 1]], E)
    y = np.unique(np.round(E[:, [1, 3]].ravel(), 9))
    y = y[np.concatenate([[True], np.diff(y) > 1e-7])]
    lo, hi = y[:-1], y[1:]
    mid = (lo + hi) / 2
    band, e = np.nonzero((E[None, :, 1] < mid[:, None]) & (E[None, :, 3] > mid[:, None]))
    x0, y0, x1, y1 = E[e].T
    slope = (x1 - x0) / (y1 - y0)
    xl, xh, xm = (x0 + (v[band] - y0) * slope for v in (lo, hi, mid))
    o = np.lexsort((xm, band))
    band, xl, xh = band[o], xl[o], xh[o]
    first = np.concatenate([[True], band[1:] != band[:-1]])
    start = np.maximum.accumulate(np.where(first, np.arange(len(band)), 0))
    i = np.flatnonzero((np.arange(len(band)) - start) % 2 == 0)
    i = i[(i + 1 < len(band))]
    i = i[band[i] == band[i + 1]]
    j, b = i + 1, band[i]
    return np.stack([np.stack([xl[i], lo[b]], 1), np.stack([xl[j], lo[b]], 1), np.stack([xh[j], hi[b]], 1), np.stack([xh[i], hi[b]], 1)], 1)


def area(loops):
    """Area inside a set of loops, holes taken out."""
    q = trapezoids(loops)
    return float(((q[:, 1, 0] - q[:, 0, 0] + q[:, 2, 0] - q[:, 3, 0]) / 2 * (q[:, 2, 1] - q[:, 1, 1])).sum()) if len(q) else 0.0


# ---------- along a curve
def frames(P, closed=False):
    """Tangent and two normals at every point of a polyline that turn as little as possible (no sudden flips)."""
    d = np.gradient(P, axis=0)
    if closed:
        d[0] = d[-1] = P[1] - P[-2]
    T = unit(d)
    a = np.eye(3)[np.argmin(np.abs(T[0]))]
    N = np.empty_like(P)
    N[0] = unit(np.cross(T[0], a))
    for i in range(1, len(P)):       # double reflection
        v1 = P[i] - P[i - 1]
        c1 = max(v1 @ v1, 1e-18)
        rl = N[i - 1] - (2 / c1) * (v1 @ N[i - 1]) * v1
        tl = T[i - 1] - (2 / c1) * (v1 @ T[i - 1]) * v1
        v2 = T[i] - tl
        c2 = v2 @ v2
        N[i] = rl if c2 < 1e-18 else rl - (2 / c2) * (v2 @ rl) * v2
    B = np.cross(T, N)
    if closed:       # spread the leftover turn along the loop so the ends meet
        w = math.atan2(N[-1] @ B[0], N[-1] @ N[0])
        a = -w * np.linspace(0, 1, len(P))[:, None]
        N, B = N * np.cos(a) + B * np.sin(a), B * np.cos(a) - N * np.sin(a)
    return T, N, B


def frenet(f, t, h=1e-3):
    """Point, tangent, normal, binormal and curvature of a curve f(t) at one t."""
    a, p, b = (np.asarray(f(x), float).reshape(3) for x in (t - h, t, t + h))
    v, w = (b - a) / (2 * h), (a - 2 * p + b) / (h * h)
    T = unit(v)
    n = w - (w @ T) * T
    k = np.linalg.norm(n) / max(v @ v, 1e-12)
    N = unit(n) if k > 1e-6 else unit(np.cross(np.eye(3)[np.argmin(np.abs(T))], T))
    return p, T, N, np.cross(T, N), float(k)


def stream(F, seeds, time=4.0, n=120, box=None, both=False):
    """Follow the arrows of F(x, y, z) from every seed at once -> (points (m, n, 3), speeds (m, n))."""
    def v(p):
        with np.errstate(all="ignore"):
            r = F(p[:, 0], p[:, 1], p[:, 2])
        return np.nan_to_num(np.stack([np.broadcast_to(np.asarray(c, float), len(p)) for c in r], -1), posinf=0, neginf=0)

    def run(sign):
        p, h, out = np.array(seeds, float), sign * time / (n - 1), []
        for _ in range(n):
            k1 = v(p)
            out.append((p, np.linalg.norm(k1, axis=1)))
            k2 = v(p + h / 2 * k1)
            k3 = v(p + h / 2 * k2)
            p = p + h / 6 * (k1 + 2 * k2 + 2 * k3 + v(p + h * k3))
        return np.stack([a for a, _ in out], 1), np.stack([b for _, b in out], 1)
    P, S = run(1.0)
    if both:
        Q, R = run(-1.0)
        P, S = np.concatenate([Q[:, :0:-1], P], 1), np.concatenate([R[:, :0:-1], S], 1)
    if box is not None:
        lo, hi = np.asarray(box, float).T
        P = np.where(((P >= lo - 1e-9) & (P <= hi + 1e-9)).all(-1)[..., None], P, np.nan)
    return P, S


# ---------- polyhedra
def hull(V, tol=1e-6):
    """Faces (lists of corner indices, in order round the edge) of the convex hull of up to a few dozen points."""
    V = np.asarray(V, float)
    n = len(V)
    i, j, k = (x.ravel() for x in np.meshgrid(*[np.arange(n)] * 3, indexing="ij"))
    ok = (i < j) & (j < k)
    i, j, k = i[ok], j[ok], k[ok]
    N = np.cross(V[j] - V[i], V[k] - V[i])
    L = np.linalg.norm(N, axis=1)
    i, N = i[L > tol], N[L > tol] / L[L > tol][:, None]
    d = (N * V[i]).sum(1)
    side = N @ V.T - d[:, None]
    scale = max(np.ptp(V, axis=0).max(), 1e-9) * tol * 10
    out = {}
    for m, s in ((N, side), (-N, -side)):
        for q in np.flatnonzero((s <= scale).all(1)):
            f = np.flatnonzero(np.abs(s[q]) <= scale)
            if tuple(f) not in out:
                r, u = plane_axes(m[q])
                c = V[f] - V[f].mean(0)
                out[tuple(f)] = [int(x) for x in f[np.argsort(np.arctan2(c @ u, c @ r))]]
    return list(out.values())


def platonic(name, r=1.0):
    """Corners of a regular solid whose corners are r from the center."""
    g = (1 + 5 ** 0.5) / 2
    s = [(a, b) for a in (-1, 1) for b in (-1, 1)]
    cyc = lambda P: [p[i:] + p[:i] for p in P for i in range(3)]
    V = {"tetrahedron": [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)],
         "cube": [(a, b, c) for a, b in s for c in (-1, 1)],
         "octahedron": cyc([(a, 0, 0) for a in (-1, 1)]),
         "icosahedron": cyc([(0, a, b * g) for a, b in s]),
         "dodecahedron": [(a, b, c) for a, b in s for c in (-1, 1)] + cyc([(0, a / g, b * g) for a, b in s])}
    if name not in V:
        raise ValueError(f"no regular solid called {name!r}: " + ", ".join(V))
    return unit(np.array(V[name], float)) * r


def turn(axis, a):
    x, y, z = unit(axis)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def net(V, faces, root=0):
    """A solid's faces joined in a tree -> (fold -> corners, faces): fold 1 is the solid, 0 its net flat on z = 0."""
    V = np.asarray(V, float)
    mid = V.mean(0)

    def normal(f):
        p = V[f]
        N = unit(np.cross(p, np.roll(p, -1, 0)).sum(0))
        return N if N @ (p.mean(0) - mid) > 0 else -N
    N = [normal(f) for f in faces]
    # stand it on its root face
    ax, c = np.cross(N[root], (0, 0, -1.0)), -N[root][2]
    R = turn(ax, math.acos(max(-1, min(1, c)))) if np.linalg.norm(ax) > 1e-9 else np.diag([1.0, -1, -1]) if c < 0 else np.eye(3)
    V = (V - V[faces[root]].mean(0)) @ R.T
    N = [R @ n for n in N]
    tree, seen, todo = [], {root}, [root]
    while todo:
        i = todo.pop(0)
        for j, f in enumerate(faces):
            e = [v for v in f if v in faces[i]]
            if j in seen or len(e) != 2:
                continue
            a, b = V[e[0]], V[e[1]]
            x = unit(b - a)
            w = math.atan2(np.cross(N[j], N[i]) @ x, N[j] @ N[i])       # the turn about the shared edge that makes them level
            seen.add(j)
            todo.append(j)
            tree.append((i, j, a, x, w))
    at, own = 0, []
    for f in faces:
        own.append(list(range(at, at + len(f))))
        at += len(f)

    def corners(fold):
        M = {root: (np.eye(3), np.zeros(3))}
        for i, j, a, x, w in tree:
            Q = turn(x, w * (1 - fold))
            A, b = M[i]
            M[j] = A @ Q, A @ (a - Q @ a) + b
        return np.concatenate([V[f] @ M[k][0].T + M[k][1] for k, f in enumerate(faces)])
    return corners, own


_CUBE = np.array([[(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)], [(-1, 1, -1), (-1, -1, -1), (-1, -1, 1), (-1, 1, 1)],
                  [(1, 1, -1), (-1, 1, -1), (-1, 1, 1), (1, 1, 1)], [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)],
                  [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], [(-1, 1, -1), (1, 1, -1), (1, -1, -1), (-1, -1, -1)]], float) / 2
_CUBE_N = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], float)


def boxes(centers, sizes, colors):
    """Many boxes as one mesh: rows (position, normal, color, uv) and quads."""
    n = len(centers)
    P = (centers[:, None, None] + _CUBE[None] * sizes[:, None, None]).reshape(-1, 3)
    v = np.empty((len(P), 11), "f4")
    v[:, :3] = P
    v[:, 3:6] = np.tile(np.repeat(_CUBE_N, 4, 0), (n, 1))
    v[:, 6:9] = np.repeat(colors, 24, 0)
    v[:, 9:] = np.tile([(0, 0), (1, 0), (1, 1), (0, 1)], (6 * n, 1))
    a = np.arange(6 * n)[:, None] * 4
    return v, a + np.array([0, 1, 2, 0, 2, 3]), P
