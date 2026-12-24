"""Things with parts, from the sciences: networks and trees, molecules, membranes, strands of DNA and RNA.

Network(edges)        edges: [("A", "B"), ("B", "C", 7)] (7 is a weight, written on the edge) or {"A": ["B", "C"]}
                      layout: "spring" "tree" "layers" "circle" "grid" or {name: (x, y)}
    net["A"] the node, net.edge("A", "B"), net.path("A", "D") the edges of the shortest route, net.hops("A") names by distance
    net.send("A", "D")                 an animation: a packet travels the route
    net.traffic([("A", "D")], t, ...)  steady traffic with queues and losses, solved once, driven by the clock t
    Tree(5, lambda n: [n-1, n-2] if n > 1 else [])      a recursion tree; net[1] is every node called 1, net.levels the rows
Molecule("CC(=O)O")   SMILES; style="ball" shows every atom. mol["O"], mol.atoms[i], mol.bond(i, j)
    TransformMatchingAtoms(a, b)       a reaction: atoms glide, old bonds stretch and break, new ones form. Refuses to lose an atom.
Membrane(pores=[0])   a lipid bilayer with channels; .channels[0].animate.set_open(1); .walkers(...) wander, and cross only there
Strand("ATGCCG")      a DNA ladder; .animate.set_twist(1) winds it, .set_open(.5) unzips it, d["ATG"] finds bases. pair=False: RNA"""
import heapq
import itertools
import math
import re

import numpy as np

from .anim import Anim, FadeIn, _flow, _snap
from .geom import C, Geom, L, M, skpath
from .mob import (BLACK, BLUE, CLOCK, DOWN, FRAME_WIDTH, GREEN, GREY_A, GREY_B, GREY_C, GREY_D, GREY_E, ID, INF, LEFT, ORANGE, ORIGIN,
                  RED, RIGHT, TAU, TEAL, UP, WHITE, YELLOW, Group, interpolate_color, linear, pt, rgb, smooth)
from .shapes import Arrow, Circle, Dot, Line, Polyline, RoundedRectangle, Shape, Tex, Text, _arc_pts
from .sim import Traj, _Clocked, kept

__all__ = ["Network", "Tree", "Molecule", "TransformMatchingAtoms", "Membrane", "Channel", "Strand"]


def _label(x, size, **kw):
    s = str(x)
    return Tex(s, font_size=size, **kw) if re.search(r"[\\^_]", s) else Text(s, font_size=size, **kw)


# ================================================================ networks
class Node(Group):
    """An outline and its label. set_color colors the outline, tints the inside, and leaves the label readable."""

    def __init__(self, name, label, shape, radius, color, font_size):
        self.name, self.shape = name, shape
        self.label = _label(label, font_size) if label not in (None, "") else None
        w = self.label.get_width() if self.label else 0
        if shape == "dot":
            self.body = Dot(radius=0.09, color=color)
            if self.label:
                self.label.next_to(self.body, DOWN, 0.12)
        elif shape == "box":
            h = max(0.56, (self.label.get_height() if self.label else 0) + 0.3)
            self.body = RoundedRectangle(max(w + 0.4, h), h, 0.12, stroke_width=2.5)
        elif shape == "circle":
            self.body = Circle(radius=max(radius, w / 2 + 0.12), stroke_width=2.5)
        elif shape is None:
            self.body = RoundedRectangle(w + 0.2, 0.5, 0.1, stroke_width=0, fill_opacity=0.001)
        else:
            raise ValueError(f"shape={shape!r}: use 'circle', 'box', 'dot' or None (just the label)")
        super().__init__(self.body, *([self.label] if self.label else []))
        self.half = self.body.get_width() / 2, self.body.get_height() / 2
        if shape in ("circle", "box"):
            self.set_color(color)

    def set_color(self, *c):
        if self.shape in ("circle", "box"):
            k = rgb(c[0])
            self.body.put("stroke", k + (1.0,))
            self.body.put("fill", tuple(interpolate_color(BLACK, k, 0.22)) + (1.0,))
        else:
            super().set_color(*c)
        return self

    def reach(self, u):
        """Distance from the center to the outline along the unit vector u."""
        k = self.body.get_width() / max(2 * self.half[0], 1e-9)
        if self.shape in ("circle", "dot"):
            return self.half[0] * k + (0.05 if self.shape == "dot" else 0)
        return k * min(self.half[0] / max(abs(u[0]), 1e-9), self.half[1] / max(abs(u[1]), 1e-9))

    def at(self): return self.body.get_center()[:2]


class Nodes(Group):
    """Several nodes: colors go to each node's outline, as for one."""

    def set_color(self, *c):
        for m in self.subs:
            m.set_color(*c)
        return self


class Network(Group):
    """See the top of the file. shape: "circle" (short names), "box" (words), "dot" or None; chosen from the names if not given."""

    def __init__(self, edges=(), nodes=(), layout="spring", labels=True, directed=False, shape="auto", radius=0.36, width=None, height=None,
                 color=BLUE, edge_color=GREY_B, stroke_width=2.5, font_size=36, seed=0):
        if isinstance(edges, dict):
            nodes = list(edges) + list(nodes)
            edges = [(a, b) for a, bs in edges.items() for b in bs]
        edges = [tuple(e) for e in edges]
        self.names = list(dict.fromkeys([*nodes, *[x for e in edges for x in e[:2]]]))
        names = labels if isinstance(labels, dict) else {n: n if labels else None for n in self.names}
        if shape == "auto":
            shape = "circle" if not any(names.values()) or max(len(re.sub(r"[\\{}_^$ ]|mathrm", "", str(names.get(n) or ""))) for n in self.names) <= 2 else "box"
        self.nodes = Nodes(*[Node(n, names.get(n), shape, radius, color, font_size) for n in self.names])
        self.by = dict(zip(self.names, self.nodes))
        self.directed, both = directed, {e[:2] for e in edges}
        self.ends, self.weights, self.edges, self.arcs, self.tags = [], {}, Group(), [], Group()
        self._look = dict(color=edge_color, stroke_width=stroke_width)
        for e in edges:
            a, b = e[:2]
            self.ends.append((a, b))
            self.arcs.append(0.5 if directed and (b, a) in both else 0.0)
            self.weights[a, b] = e[2] if len(e) > 2 else None
        super().__init__()
        self._bend = None
        self._put(self._layout(layout, seed, width, height), new=True)
        for (a, b), arc in zip(self.ends, self.arcs):
            w = self.weights[a, b]
            if w is not None:
                t = _label(w, 26, color=GREY_A).set_backstroke(BLACK, 8)
                t.ends = (a, b)
                self.tags.add(t)
        self._put_tags()
        self.add(self.edges, self.nodes, self.tags)

    # ---- placing
    def _layout(self, how, seed, width, height):
        N, n = self.names, len(self.names)
        idx = {a: i for i, a in enumerate(N)}
        if isinstance(how, dict):
            miss = [a for a in N if a not in how]
            if miss:
                raise ValueError(f"layout has no place for {miss}")
            return {a: np.array(how[a], float)[:2] for a in N}
        if how == "tree":
            p, box = self._tree(), (12.4, 5.6)
        elif how == "layers":
            p, box = self._layers(), (11.0, 5.4)
        elif how == "circle":
            th = TAU / 4 - np.arange(n) * TAU / n
            p, box = np.stack([np.cos(th), np.sin(th)], 1) * max(2.2, 0.3 * n), (6.4, 6.4)
        elif how == "grid":
            c = math.ceil(math.sqrt(n * 1.3))
            p, box = np.array([(i % c, -(i // c)) for i in range(n)], float) * 1.7, (11.0, 6.0)
        elif how == "spring":
            p, box = _stress(n, [(idx[a], idx[b]) for a, b in self.ends], seed), (10.0, 5.6)
        else:
            raise ValueError(f"layout={how!r}: use 'spring', 'tree', 'layers', 'circle', 'grid' or {{name: (x, y)}}")
        p = p - (p.max(0) + p.min(0)) / 2
        size = np.maximum(p.max(0) - p.min(0), 1e-9)
        if width or height:
            k = np.array([width / size[0] if width and size[0] > 1e-6 else 1.0, height / size[1] if height and size[1] > 1e-6 else 1.0])
            k = k if how in ("tree", "layers") else np.full(2, min(x for x, on in zip(k, (width, height)) if on))
        else:
            k = np.full(2, min(1.0, *(np.array(box) / size))) if how not in ("tree", "layers") else np.minimum(1.0, np.array(box) / size)
        p = p * k
        return {a: p[i] for a, i in idx.items()}

    def _kids(self):
        kids, seen = {a: [] for a in self.names}, set()
        inn = {b for _, b in self.ends}
        roots = [a for a in self.names if a not in inn] or self.names[:1]
        todo = list(roots)
        seen.update(roots)
        for a in todo:
            for x, y in self.ends:
                b = y if x == a else x if y == a and not self.directed else None
                if b is not None and b not in seen:
                    seen.add(b)
                    kids[a].append(b)
                    todo.append(b)
        return roots, kids

    def _tree(self):
        """Parents centered over children, subtrees as close as they fit."""
        roots, kids = self._kids()
        gap = max(2 * m.half[0] for m in self.nodes) + 0.3
        dy = max(1.25, max(2 * m.half[1] for m in self.nodes) + 0.6)
        x, depth = {}, {}

        def walk(a, d):
            depth[a] = d
            parts, off = [], []
            for b in kids[a]:
                c = walk(b, d + 1)                    # c[k] = (left, right) extent k levels down, with b at 0
                s = max([p[k][1] + o - c[k][0] + gap for p, o in zip(parts, off) for k in range(min(len(p), len(c)))], default=0.0)
                parts.append(c)
                off.append(s)
            mid = (off[0] + off[-1]) / 2 if off else 0.0
            for b, o in zip(kids[a], off):
                x[b] = o - mid
            rows = [(0.0, 0.0)]
            for k in range(max(map(len, parts), default=0)):
                ex = [(p[k][0] + o - mid, p[k][1] + o - mid) for p, o in zip(parts, off) if k < len(p)]
                rows.append((min(e[0] for e in ex), max(e[1] for e in ex)))
            return rows
        right = 0.0
        pos = {}

        def place(a, x0):
            pos[a] = (x0, -dy * depth[a])
            for b in kids[a]:
                place(b, x0 + x[b])
        for r in roots:
            c = walk(r, 0)
            place(r, right - min(e[0] for e in c))
            right += max(e[1] for e in c) - min(e[0] for e in c) + gap
        self.depth = depth
        return np.array([pos.get(a, (0.0, 0.0)) for a in self.names])

    def _layers(self):
        """Left to right by the longest route in."""
        d = {a: 0 for a in self.names}
        for _ in self.names:
            for a, b in self.ends:
                d[b] = max(d[b], min(d[a] + 1, len(self.names)))
        cols = {}
        for a in self.names:
            cols.setdefault(d[a], []).append(a)
        order = {a: i - (len(c) - 1) / 2 for c in cols.values() for i, a in enumerate(c)}
        for _ in range(4):                            # sort each column by where its neighbors are
            for k in sorted(cols):
                near = {a: [order[x] for x, y in self.ends if y == a] + [order[y] for x, y in self.ends if x == a] for a in cols[k]}
                cols[k].sort(key=lambda a: np.mean(near[a]) if near[a] else order[a])
                order.update({a: i - (len(cols[k]) - 1) / 2 for i, a in enumerate(cols[k])})
        gap = max(2 * m.half[1] for m in self.nodes) + 0.8
        dx = max(2.6, max(2 * m.half[0] for m in self.nodes) + 2.0)
        self.depth = d
        return np.array([(d[a] * dx, -order[a] * gap) for a in self.names])

    def _put(self, at, new=False):
        for a, p in at.items():
            self.by[a].shift(pt(p) - self.by[a].body.get_center())
        for i, ((a, b), arc) in enumerate(zip(self.ends, self.arcs)):
            e = self._line(a, b, arc)
            if new:
                e.ends = (a, b)
                self.edges.add(e)
            else:
                self.edges[i].put("geom", e.s["geom"])
                self.edges[i].put("m", e.s["m"])
        if not new:
            self._put_tags()
        return self

    def _line(self, a, b, arc):
        A, B = self.by[a], self.by[b]
        p, q = A.at(), B.at()
        u = (q - p) / max(np.linalg.norm(q - p), 1e-9)
        c, s = math.cos(-arc / 2), math.sin(-arc / 2)
        ua, ub = np.array([c * u[0] - s * u[1], s * u[0] + c * u[1]]), np.array([c * u[0] + s * u[1], -s * u[0] + c * u[1]])
        p, q = p + ua * A.reach(ua), q - ub * (B.reach(ub) + (0.04 if self.directed else 0))
        if self.directed:
            return Arrow(pt(p), pt(q), buff=0, path_arc=arc, color=self._look["color"], thickness=self._look["stroke_width"])
        return Line(pt(p), pt(q), path_arc=arc, **self._look)

    def _put_tags(self):
        """Each weight sits beside its edge, where it is farthest from the other edges, nodes and weights."""
        segs = [(self.by[a].at(), self.by[b].at()) for a, b in self.ends]
        near = lambda p, a, b: np.linalg.norm(p - a - (b - a) * np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1))
        done = []
        for t in self.tags:
            i = self.ends.index(t.ends)
            (p, q), arc = segs[i], self.arcs[i]
            d = q - p
            nrm = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
            nrm = -nrm if not arc and (nrm[1] < 0 or nrm[1] == 0 and nrm[0] < 0) else nrm
            w, h = t.get_width() / 2, t.get_height() / 2
            best = None
            for x in (0.5, 0.42, 0.58, 0.34, 0.66, 0.27, 0.73):
                for side in ((-1,) if arc else (1, -1)):
                    c = p + d * x + side * nrm * (abs(nrm[0]) * w + abs(nrm[1]) * h + 0.1 + abs(math.tan(arc / 4)) * np.linalg.norm(d) / 2 * 4 * x * (1 - x))
                    room = [near(c, a, b) for k, (a, b) in enumerate(segs) if k != i] + [np.linalg.norm(c - e) - 0.1 for e in done] + \
                           [np.linalg.norm(c - m.at()) - m.half[0] + 0.1 for m in self.nodes]
                    s = min(min(room, default=1), 0.32) - 0.12 * abs(x - 0.5) - (0.01 if side < 0 else 0)
                    if best is None or s > best[0] + 1e-9:
                        best = s, c
            done.append(best[1])
            t.move_to(pt(best[1]))

    def set_layout(self, layout, width=None, height=None, seed=0):
        """net.animate.set_layout("circle"): the same network, arranged another way, where it is now."""
        c = self.nodes.get_center()[:2]
        return self._put({a: p + c for a, p in self._layout(layout, seed, width, height).items()})

    def move_node(self, name, point):
        """net.animate.move_node("A", LEFT): its edges follow."""
        at = {a: self.by[a].at() for a in self.names}
        return self._put({**at, name: pt(point)[:2]})

    # ---- parts
    def __getitem__(self, i):
        if isinstance(i, list):
            return Nodes(*[self[a] for a in i])
        try:
            if i in self.by:
                return self.by[i]
        except TypeError:
            pass
        raise KeyError(f"no node {i!r}; there are {', '.join(map(str, self.names[:30]))}")

    def _edge_i(self, a, b):
        for i, e in enumerate(self.ends):
            if e == (a, b) or (not self.directed and e == (b, a)):
                return i
        raise KeyError(f"no edge {a!r} to {b!r}; {a!r} connects to {', '.join(map(str, self._next(a))) or 'nothing'}")

    def edge(self, a, b): return self.edges[self._edge_i(a, b)]
    def weight(self, a, b): return next(t for t in self.tags if t.ends in ((a, b), (b, a)))
    def _next(self, a): return [y for x, y in self.ends if x == a] + ([] if self.directed else [x for x, y in self.ends if y == a])
    def neighbors(self, a): return self[self._next(a)]

    @property
    def levels(self):
        """Nodes row by row (tree) or column by column (layers)."""
        d = getattr(self, "depth", None) or {a: k for k, r in enumerate(self.hops(self.names[0])) for a in r}
        return [self[[a for a in self.names if d.get(a) == k]] for k in range(max(d.values()) + 1)]

    def hops(self, a):
        """Names by distance from a: [[a], [its neighbors], [theirs], ...]: a breadth-first search."""
        rows, seen = [[a]], {a}
        while True:
            new = list(dict.fromkeys(b for x in rows[-1] for b in self._next(x) if b not in seen))
            if not new:
                return rows
            seen.update(new)
            rows.append(new)

    def route(self, *stops):
        """Names along the shortest way (by weight if there are weights) through these stops."""
        out = [stops[0]]
        num = lambda w: float(w) if isinstance(w, (int, float)) else 1.0
        for a, b in zip(stops, stops[1:]):
            best, back, heap, n = {a: 0.0}, {}, [(0.0, 0, a)], itertools.count(1)
            while heap:
                d, _, x = heapq.heappop(heap)
                if x == b:
                    break
                if d > best[x]:
                    continue
                for y in self._next(x):
                    e = d + num(self.weights[self.ends[self._edge_i(x, y)]])
                    if e < best.get(y, INF):
                        best[y], back[y] = e, x
                        heapq.heappush(heap, (e, next(n), y))
            if b not in best:
                raise ValueError(f"no route from {a!r} to {b!r}")
            leg = [b]
            while leg[-1] != a:
                leg.append(back[leg[-1]])
            out += leg[::-1][1:]
        return out

    def path(self, *stops):
        r = self.route(*stops)
        return Group(*[self.edge(a, b) for a, b in zip(r, r[1:])])

    # ---- things that travel
    def _track(self, a, b):
        """Center-to-center polyline of the edge a -> b, and the reach of each end."""
        i = self._edge_i(a, b)
        arc = self.arcs[i]
        p, q = self.by[a].at(), self.by[b].at()
        c = _arc_pts(p, q, arc)
        u = (q - p) / max(np.linalg.norm(q - p), 1e-9)
        return c, self.by[a].reach(u), self.by[b].reach(u)

    def send(self, *stops, n=1, label=None, color=YELLOW, size=0.2, drop=None, packet=None, **kw):
        """A packet goes along the shortest route through these stops. n of them, staggered; drop=0.6 loses it 60% of the way."""
        return Send(self, self.route(*stops), n, label, color, size, drop, packet, **kw)

    def queue(self, name, capacity=6, direction=DOWN, size=0.34):
        """Waiting places beside a node, the head of the line on the right."""
        g = Group(*[RoundedRectangle(size, size, 0.05, color=GREY_C, stroke_width=1.5) for _ in range(capacity)]).arrange(LEFT, 0.05)
        g.name, g.size = name, size
        return g.next_to(self[name].body, direction, 0.18)

    def traffic(self, flows, t, rate=3.0, service=None, capacity=6, T=20.0, speed=2.5, color=YELLOW, direction=DOWN, regular=False, seed=0):
        """Packets for every (from, to) in flows, `rate` per second each (a number, one per flow, or a function of time).
        service={"R": 4}: R forwards 4 per second; the others wait in its queue, and those that find it full are lost.
        t is the clock. Read .waiting("R") .lost() .arrived() .sent() in live(); give them a time (or an array) for a graph."""
        return Traffic(self, flows, t, rate, service or {}, capacity, T, speed, color, direction, regular, seed)


def _stress(n, E, seed):
    """Positions whose distances match graph distances (stress majorization), best of several starts."""
    if n == 1:
        return np.zeros((1, 2))
    D = np.full((n, n), np.inf)
    np.fill_diagonal(D, 0)
    for a, b in E:
        D[a, b] = D[b, a] = 1
    for k in range(n):
        D = np.minimum(D, D[:, k:k + 1] + D[k:k + 1])
    D[np.isinf(D)] = D[np.isfinite(D)].max() + 1.5
    W = 1 / np.maximum(D, 1) ** 2
    np.fill_diagonal(W, 0)
    r, best = np.random.default_rng(seed), None
    for k in range(6):
        th = np.arange(n) * TAU / n
        X = np.stack([np.cos(th), np.sin(th)], 1) * n / 6 if k == 0 else r.normal(size=(n, 2)) * D.max() / 3
        V = np.linalg.pinv(np.diag(W.sum(1)) - W)
        for _ in range(150):
            d = np.linalg.norm(X[:, None] - X[None], axis=2)
            B = -W * D / np.maximum(d, 1e-6)
            np.fill_diagonal(B, 0)
            np.fill_diagonal(B, -B.sum(1))
            X = V @ (B @ X)
        d = np.linalg.norm(X[:, None] - X[None], axis=2)
        s = (W * (d - D) ** 2).sum() / 2 + 0.25 * _crossings(X, E)
        if best is None or s < best[0] - 1e-6:
            best = s, X
    X = best[1] - best[1].mean(0)
    X = X @ np.linalg.svd(X, full_matrices=False)[2].T     # longest direction across
    if X[0, 0] > 1e-6:
        X[:, 0] *= -1
    return X * 2.6


def _crossings(X, E):
    side = lambda p, q, r: (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return sum(side(X[a], X[b], X[c]) * side(X[a], X[b], X[d]) < 0 and side(X[c], X[d], X[a]) * side(X[c], X[d], X[b]) < 0
               for (a, b), (c, d) in itertools.combinations(E, 2) if len({a, b, c, d}) == 4)


class Tree(Network):
    """Tree(5, lambda n: [n - 1, n - 2] if n > 1 else [], label=lambda n: f"F_{n}"): the calls a recursion makes.
    tree[x] is every node with value x; tree.levels, tree.root; tree.up(i) and tree.nodes[i] go by drawing order, root first."""

    def __init__(self, root, children, label=str, layout="tree", **kw):
        vals, edges, i = [root], [], 0
        while i < len(vals):
            for c in children(vals[i]):
                edges.append((i, len(vals)))
                vals.append(c)
            i += 1
            if len(vals) > 400:
                raise ValueError("this tree passes 400 nodes: does children() stop?")
        self.vals = vals
        super().__init__(edges, nodes=range(len(vals)), layout=layout, labels={k: label(v) for k, v in enumerate(vals)}, **kw)

    root = property(lambda self: self.nodes[0])

    def __getitem__(self, v):
        if isinstance(v, list):
            return Nodes(*[self.by[i] for i in v])
        hit = [self.by[i] for i, x in enumerate(self.vals) if x == v]
        if not hit:
            raise KeyError(f"no node with value {v!r}")
        return hit[0] if len(hit) == 1 else Nodes(*hit)


class Send(Anim):
    run_time, rate_func, lag_ratio = 1.5, staticmethod(linear), 0.25

    def __init__(self, net, route, n, label, color, size, drop, packet, **kw):
        self.net, self.route, self.drop = net, route, drop
        one = packet or RoundedRectangle(size, size * 0.8, 0.04, color=color, fill_opacity=1, stroke_width=0)
        if label:
            one = Group(one, _label(label, 26, color=color).set_backstroke(BLACK, 6).next_to(one, UP, 0.08))
        self.lost = drop is not None
        super().__init__(*([one] + [one.copy() for _ in range(n - 1)]), **kw)

    def run(self, sc, t0, T):
        legs = [self.net._track(a, b) for a, b in zip(self.route, self.route[1:])]
        C = [c for c, _, _ in legs]
        P = np.concatenate([C[0]] + [c[1:] for c in C[1:]])
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
        stops = np.concatenate([[0], np.cumsum([np.hypot(*np.diff(c, axis=0).T).sum() for c in C])])
        r = np.array([legs[0][1]] + [l[2] for l in legs])
        x0, x1 = r[0] * 0.6, s[-1] - r[-1] * 0.6
        if self.lost:
            x1 = x0 + (x1 - x0) * self.drop
        at = lambda e: x0 + (x1 - x0) * e
        n = len(self.mobs)
        d = T / (1 + self.lag_ratio * (n - 1))
        for i, m in enumerate(self.mobs):
            a = t0 + i * self.lag_ratio * d
            body = m if m.drawable() else m.subs[0]
            c = body.get_center()
            sc.stage(m, a)
            for l in m.leaves():
                m0 = l.get("m")

                def pos(e, m0=m0):
                    x = at(e)
                    return m0[:4] + (m0[4] + float(np.interp(x, s, P[:, 0])) - c[0], m0[5] + float(np.interp(x, s, P[:, 1])) - c[1])

                def fade(e):     # it disappears into each node and comes out the other side
                    v = float(np.min((np.abs(stops - at(e)) - r) / 0.12)) + 0.5
                    return min(1.0, max(0.0, v))
                fall = 0.25 if self.lost else 0.0
                b = a + d * (1 - fall)
                l.key("m", a, b, pos(1.0), self.rate_func, pos)
                l.key("fade", a, b, fade(1.0), linear, lambda e, f=self.rate_func: fade(f(e)))
                if self.lost:
                    l.key("fill", b, b, rgb(RED) + (1.0,))
                    l.key("m", b, a + d, pos(1.0)[:5] + (pos(1.0)[5] - 0.6,), lambda u: u * u)
                    l.key("fade", b, a + d, 0.0, smooth)
            sc.unstage(m, a + d)


class Traffic(Group):
    """Made by net.traffic(...): the queue outlines and every packet, at the clock's time."""

    def __init__(self, net, flows, t, rate, service, capacity, T, speed, color, direction, regular, seed):
        self.net, self.clock, self.service, r = net, t, service, np.random.default_rng(seed)
        self.queues = {k: net.queue(k, capacity, direction) for k in service}
        flows = [flows] if flows and not isinstance(flows[0], (tuple, list)) else list(flows)
        rates = rate if isinstance(rate, (list, tuple)) else [rate] * len(flows)
        cols = color if isinstance(color, (list, tuple)) and not np.isscalar(color[0]) else [color] * len(flows)
        heap, n = [], itertools.count()
        self.packets = []
        for num, ((a, b), k, c) in enumerate(zip(flows, rates, cols)):
            f = k if callable(k) else (lambda x, k=k: k)
            top = max(f(x) for x in np.linspace(0, T, 200)) or 1e-9
            x = -(num + 1) / len(flows) / max(f(0.0), 1e-3) if regular else 0.0      # even flows interleave
            while True:
                x += 1 / max(f(x), 1e-3) if regular else r.exponential(1 / top)
                if x > T:
                    break
                if regular or r.random() < f(x) / top:
                    p = dict(route=net.route(a, b), color=rgb(c), t0=x, moves=[], waits=[], lost=None, end=None)
                    self.packets.append(p)
                    heapq.heappush(heap, (x, next(n), p, 0))
        length = lambda a, b: np.hypot(*np.diff(net._track(a, b)[0], axis=0).T).sum()
        free, inq = {k: -INF for k in service}, {k: [] for k in service}
        self._arr, self._dep = {k: [] for k in service}, {k: [] for k in service}
        while heap:
            x, _, p, i = heapq.heappop(heap)
            here = p["route"][i]
            if i == len(p["route"]) - 1:
                p["end"] = x
                continue
            go = x
            if here in service:
                q = inq[here] = [d for d in inq[here] if d > x]
                if len(q) >= capacity:
                    p["lost"], p["end"] = here, x
                    continue
                go = max(x, free[here] + 1 / service[here])
                free[here] = go
                self._arr[here].append(x)
                self._dep[here].append(go)
                if go > x:
                    p["waits"].append((x, go, here, list(q)))
                    q.append(go)
            t1 = go + length(here, p["route"][i + 1]) / speed
            p["moves"].append((go, t1, here, p["route"][i + 1]))
            heapq.heappush(heap, (t1, next(n), p, i + 1))
        self.packets.sort(key=lambda p: p["t0"])
        self._t0 = np.array([p["t0"] for p in self.packets])
        self._t1 = np.array([p["end"] + (0.6 if p["lost"] else 0) for p in self.packets])
        self._sent = np.sort(self._t0)
        self._lost = np.sort([p["end"] for p in self.packets if p["lost"]])
        self._got = np.sort([p["end"] for p in self.packets if not p["lost"]])
        super().__init__(*self.queues.values(), _Packets(self))

    def _count(self, a, t):
        x = np.searchsorted(a, self.clock() if t is None else t, "right")
        return x if np.ndim(t) else int(x)

    def waiting(self, name, t=None): return self._count(self._arr[name], t) - self._count(self._dep[name], t)
    def idle(self, name, t=None):
        """Is this node sending nothing?"""
        t = self.clock() if t is None else t
        d = np.r_[-INF, self._dep[name]]
        return np.asarray(t) - d[np.searchsorted(d, t, "right") - 1] > 1 / self.service[name]

    def lost(self, t=None): return self._count(self._lost, t)
    def arrived(self, t=None): return self._count(self._got, t)
    def sent(self, t=None): return self._count(self._sent, t)


class _Packets(_Clocked):
    def __init__(self, traffic, size=0.22):
        super().__init__()
        self._clock(traffic.clock)
        self.traffic, self.sz = traffic, size
        x0, y0, x1, y1 = Group(traffic.net, *traffic.queues.values()).bbox()
        self._shape(Geom.rect(x1 - x0, y1 - y0), WHITE, 1.0, 0)
        self.home_at = self.s["m"] = (1.0, 0.0, 0.0, 1.0, (x0 + x1) / 2, (y0 + y1) / 2)

    def paint(self, canvas, view):
        import skia
        tr, t = self.traffic, self.values()
        net = tr.net
        ox, oy = self.home_at[4:]
        legs = {}

        def leg(a, b):
            if (a, b) not in legs:
                legs[a, b] = net._track(a, b)
            return legs[a, b]

        def box(p, color, alpha, k=1.0):
            w, h = self.sz * k / 2, self.sz * k / 2
            canvas.drawRoundRect(skia.Rect.MakeLTRB(p[0] - w - ox, p[1] - h - oy, p[0] + w - ox, p[1] + h - oy), 0.04, 0.04,
                                 skia.Paint(AntiAlias=True, Color4f=skia.Color4f(*color, max(0.0, min(1.0, alpha)))))
        for i in np.flatnonzero((tr._t0 <= t) & (t < tr._t1)):
            p = tr.packets[i]
            if p["lost"] and t >= p["end"]:
                u = (t - p["end"]) / 0.6
                q = tr.queues[p["lost"]]
                c = q.leaves()[-1].get_center()[:2] + np.array([-q.size - 0.1, -0.7 * u * u])
                box(c, rgb(RED), 1 - u ** 3)
                continue
            for a, b, name, ahead in p["waits"]:
                if a <= t < b:
                    k = sum(1 - smooth(min(1.0, max(0.0, (t - d) / 0.15))) for d in ahead)
                    s = tr.queues[name].leaves()
                    j = min(int(k), len(s) - 1)
                    e = min(k, len(s) - 1) - j
                    c = s[j].get_center()[:2] * (1 - e) + s[min(j + 1, len(s) - 1)].get_center()[:2] * e
                    box(c, p["color"], (t - a) / 0.08)
            for a, b, x, y in p["moves"]:
                if a <= t < b:
                    P, r0, r1 = leg(x, y)
                    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
                    d = (t - a) / (b - a) * s[-1]
                    fade = min((d - r0) / 0.12, (s[-1] - d - r1) / 0.12) + 0.5
                    if fade > 0:
                        box((np.interp(d, s, P[:, 0]), np.interp(d, s, P[:, 1])), p["color"], fade)


# ================================================================ molecules
_VAL = dict(H=(1,), B=(3,), C=(4,), N=(3, 5), O=(2,), P=(3, 5), S=(2, 4, 6), F=(1,), Cl=(1,), Br=(1,), I=(1,))
ELEMENT = dict(H=GREY_A, C="#6E7580", N="#5B8DEF", O=RED, S="#E8C11C", P=ORANGE, F=GREEN, Cl=GREEN, Br="#A0522D", I="#9A72AC", B="#F7A1A3",
               Na="#B189C6", K="#B189C6", Li="#B189C6", Mg=TEAL, Ca=TEAL, Fe=ORANGE, Zn=GREY_B)
_SIZE = dict(H=0.21, C=0.33, N=0.32, O=0.31, F=0.29, S=0.38, P=0.38, Cl=0.38, Br=0.41, I=0.44)
_TOKEN = re.compile(r"(\[[^\]]+\]|Br|Cl|[BCNOPSFI]|[bcnops]|%\d\d|\d|[-=#$:/\\]|[().])")
_ATOM = re.compile(r"\[(\d*)([A-Z][a-z]?|[bcnops])(@{0,2})(H\d*)?([+-]+\d*)?(?::(\d+))?\]")


def _smiles(s):
    """-> atoms [dict(el, arom, h, q, map)], bonds {(i, j): order} with aromatic rings turned into alternating bonds."""
    atoms, bonds, stack, prev, order, rings = [], {}, [], None, None, {}
    toks = _TOKEN.findall(s)
    if "".join(toks) != s:
        raise ValueError(f"cannot read SMILES {s!r} near {s[len(''.join(toks)):][:8]!r}")
    for k in toks:
        if k == "(":
            stack.append(prev)
        elif k == ")":
            prev = stack.pop()
        elif k == ".":
            prev = None
        elif k in "-=#$:/\\":
            order = {"=": 2, "#": 3, ":": 1.5}.get(k, 1)
        elif k[0] == "%" or k.isdigit():
            k = k.strip("%")
            if k in rings:
                j, o = rings.pop(k)
                bonds[j, prev] = order or o or (1.5 if atoms[j]["arom"] and atoms[prev]["arom"] else 1)
            else:
                rings[k] = prev, order
            order = None
        else:
            a = dict(el=k.capitalize(), arom=k.islower(), h=None, q=0, map=None)
            if k[0] == "[":
                m = _ATOM.fullmatch(k)
                if not m:
                    raise ValueError(f"cannot read atom {k!r}")
                _, el, _, h, q, num = m.groups()
                n = 0 if not q else int(q[1:]) * (1 if q[0] == "+" else -1) if q[1:].isdigit() else q.count("+") - q.count("-")
                a.update(el=el.capitalize(), arom=el.islower(), h=int(h[1:] or 1) if h else 0, q=n, map=int(num) if num else None)
            atoms.append(a)
            i = len(atoms) - 1
            if prev is not None:
                bonds[prev, i] = order or (1.5 if atoms[prev]["arom"] and a["arom"] else 1)
            prev, order = i, None
    if rings:
        raise ValueError(f"SMILES {s!r}: ring {next(iter(rings))} is never closed")
    near = {i: [] for i in range(len(atoms))}
    for i, j in bonds:
        near[i].append(j)
        near[j].append(i)
    key = lambda i, j: (i, j) if (i, j) in bonds else (j, i)
    # which aromatic atoms still need a double bond, then a perfect matching among them
    need = set()
    for i, a in enumerate(atoms):
        if a["arom"]:
            sig = sum(1 if bonds[key(i, j)] == 1.5 else bonds[key(i, j)] for j in near[i]) + (a["h"] or 0)
            v = _VAL.get(a["el"], (4,))[0] + (a["q"] if a["el"] in "NOPS" else 0)
            if v - sig >= 1:
                need.add(i)
    mate = {}

    def pair(i, seen):
        for j in near[i]:
            if j in need and bonds[key(i, j)] == 1.5 and j not in seen:
                seen.add(j)
                if j not in mate or pair(mate[j], seen):
                    mate[j], mate[i] = i, j
                    return True
        return False

    def solve(rest):
        if not rest:
            return True
        i = min(rest, key=lambda i: sum(j in rest and bonds[key(i, j)] == 1.5 for j in near[i]))
        for j in near[i]:
            if j in rest and bonds[key(i, j)] == 1.5:
                mate[i], mate[j] = j, i
                if solve(rest - {i, j}):
                    return True
                del mate[i], mate[j]
        return False
    if not solve(frozenset(need)):
        raise ValueError(f"SMILES {s!r}: no way to alternate the bonds of its aromatic ring; write [nH] for a nitrogen that carries a hydrogen")
    arom = {e for e, o in bonds.items() if o == 1.5}
    for i, j in arom:
        bonds[i, j] = 2 if mate.get(i) == j else 1
    for i, a in enumerate(atoms):
        if a["h"] is None:
            used = sum(bonds[key(i, j)] for j in near[i])
            v = next((v for v in _VAL[a["el"]] if v >= used), None)
            if v is None:
                raise ValueError(f"SMILES {s!r}: {a['el']} (atom {i}) has {used} bonds")
            a["h"] = int(v - used)
    return atoms, bonds


def _rings(n, bonds):
    """A smallest set of rings, each as atoms in order."""
    near = {i: set() for i in range(n)}
    for i, j in bonds:
        near[i].add(j)
        near[j].add(i)
    found = {}
    for i, j in bonds:                      # shortest cycle through each edge
        back, todo = {i: None}, [i]
        for x in todo:
            for y in near[x]:
                if y not in back and {x, y} != {i, j}:
                    back[y] = x
                    todo.append(y)
        if j in back:
            c = [j]
            while c[-1] != i:
                c.append(back[c[-1]])
            found.setdefault(frozenset(c), c)
    return sorted(found.values(), key=len)


def _place(n, bonds, bent):
    """2D coordinates with unit bonds: regular rings, zigzag chains; then side groups are flipped apart if they collide."""
    near = {i: [] for i in range(n)}
    order = {}
    for (i, j), o in bonds.items():
        near[i].append(j)
        near[j].append(i)
        order[i, j] = order[j, i] = o
    rings, P = _rings(n, bonds), {}
    ring_of = {}
    for r in rings:
        for i in r:
            ring_of.setdefault(i, []).append(r)
    ang = lambda v: math.atan2(v[1], v[0])
    vec = lambda a: np.array([math.cos(a), math.sin(a)])

    def lay_ring(r, i, toward):
        """Ring r with atom i placed and its center in direction `toward`."""
        m = len(r)
        R = 0.5 / math.sin(math.pi / m)
        c, k = P[i] + R * vec(toward), r.index(i)
        for s in range(1, m):
            P.setdefault(r[(k + s) % m], c + R * vec(toward + math.pi + s * TAU / m))
        grow_rings(r)

    def grow_rings(r0):
        todo = [r0]
        for r in todo:
            for q in rings:
                got = [i for i in q if i in P]
                if len(got) == len(q) or len(got) < 2:
                    continue
                e = next(((a, b) for a, b in zip(q, q[1:] + q[:1]) if a in P and b in P), None)
                if e is None:
                    continue
                m, (a, b) = len(q), e
                mid = (P[a] + P[b]) / 2
                away = mid - np.mean([P[i] for i in r], 0)
                nrm = np.array([-(P[b] - P[a])[1], (P[b] - P[a])[0]])
                nrm = nrm if nrm @ away > 0 else -nrm
                R = 0.5 / math.sin(math.pi / m)
                c = mid + nrm / max(np.linalg.norm(nrm), 1e-9) * math.sqrt(max(R * R - 0.25, 0))
                k, th = q.index(b), ang(P[b] - c)
                turn = math.remainder(th - ang(P[a] - c), TAU)
                for s in range(1, m - 1):
                    P.setdefault(q[(k + s) % m], c + R * vec(th + math.copysign(s * TAU / m, turn)))
                todo.append(q)

    def walk(i, into, side):
        """Place what hangs off atom i, which was reached going in direction `into`."""
        for r in ring_of.get(i, []):
            if any(j not in P for j in r):
                done = [P[j] - P[i] for j in near[i] if j in P]
                lay_ring(r, i, ang(-sum(done)) if done else into)
        rest = [j for j in near[i] if j not in P]
        if not rest:
            return
        done = [j for j in near[i] if j in P]
        if len(done) > 1:                   # on a ring: point away from it
            out = ang(-sum((P[j] - P[i]) / np.linalg.norm(P[j] - P[i]) for j in done))
            dirs = [out] if len(rest) == 1 else [out + (k - (len(rest) - 1) / 2) * 1.2 for k in range(len(rest))]
        else:
            k = len(near[i])
            line = any(order[i, j] == 3 for j in near[i]) or sum(order[i, j] == 2 for j in near[i]) > 1
            if not done:                    # the first atom
                dirs = [into + s * TAU / k for s in range(k)] if k != 2 else [into, into + (math.pi if line else math.pi - bent.get(i, math.pi / 3))]
            elif k == 2:
                dirs = [into if line else into + side * bent.get(i, math.pi / 3)]
            elif k == 3:
                dirs = [into + side * math.pi / 3, into - side * math.pi / 3]
            else:
                dirs = [into + a for a in (np.linspace(-math.pi / 2, math.pi / 2, k - 1) * (1 if k == 4 else 1.2))]
                dirs.sort(key=lambda a: abs(math.remainder(a - into, TAU)))
        rest.sort(key=lambda j: -depth(j, i))
        for j, a in zip(rest, dirs):
            P[j] = P[i] + vec(a)
        for j, a in zip(rest, dirs):
            walk(j, a, -math.copysign(1, math.remainder(a - into, TAU)) if abs(math.remainder(a - into, TAU)) > 0.01 else side)

    def depth(j, frm, seen=None):
        seen = {frm} if seen is None else seen
        seen.add(j)
        return 1 + max((depth(k, j, seen) for k in near[j] if k not in seen), default=0)
    ends = [i for i in range(n) if len(near[i]) == 1] or [0]
    start = rings[0][0] if rings else max(ends, key=lambda i: depth(i, -1)) if n > 1 else 0
    if n > 2 and not rings and max(len(v) for v in near.values()) == n - 1:
        start = max(near, key=lambda i: len(near[i]))      # one center: spread evenly around it
    P[start] = np.zeros(2)
    star = n > 1 and not rings and len(near[start]) == n - 1
    if star:
        k = n - 1
        half = (math.pi - bent.get(start, math.pi / 3)) / 2
        line = k == 2 and (any(order[start, j] == 3 for j in near[start]) or all(order[start, j] == 2 for j in near[start]))
        dirs = [0.0] if k == 1 else [math.pi, 0.0] if line else [-math.pi / 2 - half, -math.pi / 2 + half] if k == 2 else \
            [(math.pi / 2 if k == 3 else 0.0) + s * TAU / k for s in range(k)]
        P.update({j: vec(a) for j, a in zip(near[start], dirs)})
    walk(start, math.pi / 6 if not rings else math.pi / 2, -1)
    if rings:
        for i in list(P):
            walk(i, 0.0, 1)
        for _ in range(n):                                 # whatever hangs off atoms placed with the rings
            for i in list(P):
                if any(j not in P for j in near[i]):
                    walk(i, 0.0, 1)
    X = np.array([P[i] for i in range(n)])

    def clash(X):
        d = np.linalg.norm(X[:, None] - X[None], axis=2) + 9 * np.eye(n)
        return np.maximum(0, 0.75 - d).sum()
    for _ in range(3):
        if clash(X) < 1e-6:
            break
        for (i, j) in bonds:
            if ring_of.get(i) and ring_of.get(j) and any(j in r for r in ring_of[i]):
                continue
            part, todo = {j}, [j]
            for x in todo:
                new = [y for y in near[x] if y not in part and not (x == j and y == i)]
                part.update(new)
                todo += new
            u, idx = X[j] - X[i], list(part)
            Y = X.copy()
            v = X[idx] - X[i]
            Y[idx] = X[i] + 2 * (v @ u)[:, None] * u / (u @ u) - v
            if clash(Y) < clash(X) - 1e-6:
                X = Y
    X = X - (X.max(0) + X.min(0)) / 2
    if not star and n > 2:                                 # lay it on its side, keeping bonds on multiples of 30 degrees
        best = None
        for k in range(12):
            a = k * math.pi / 6
            Y = X @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
            size = Y.max(0) - Y.min(0)
            flat = sum(abs((Y[j] - Y[i])[1]) < 0.02 for i, j in bonds) if not rings else 0
            s = size[1] + 0.02 * flat + 0.001 * k
            if best is None or s < best[0] - 1e-6:
                best = s, Y
        X = best[1]
    return X - (X.max(0) + X.min(0)) / 2


class Molecule(Group):
    """Molecule("c1ccccc1O"), a line drawing with colored heteroatoms; style="ball" draws every atom, hydrogens too.
    A dot separates molecules: Molecule("C.O=O.O=O", style="ball").parts. bond= is the bond length.
    like=reactants turns the products to lie as the same atoms do there, so a reaction moves only what it must."""

    def __init__(self, smiles, style="skeletal", hydrogens=None, bond=None, font_size=36, color=GREY_A, gap=0.8, like=None):
        if style not in ("skeletal", "ball"):
            raise ValueError("style is 'skeletal' or 'ball'")
        self.smiles, self.style = smiles, style
        atoms, bonds = _smiles(smiles)
        if hydrogens is None:
            hydrogens = style == "ball"
        if hydrogens:
            for i in range(len(atoms)):
                for _ in range(atoms[i]["h"]):
                    bonds[i, len(atoms)] = 1
                    atoms.append(dict(el="H", arom=False, h=0, q=0, map=None))
                atoms[i]["h"] = 0
        n, self.info, self.orders = len(atoms), atoms, bonds
        self.bl = bond or (1.05 if style == "ball" else 0.95)
        near = {i: [] for i in range(n)}
        for i, j in bonds:
            near[i].append(j)
            near[j].append(i)
        self._near = near
        bent = {i: math.radians(180 - 104.5) for i in range(n) if atoms[i]["el"] in "OS" and len(near[i]) == 2
                and any(atoms[j]["el"] == "H" for j in near[i])}
        comps, seen = [], set()
        for i in range(n):
            if i not in seen:
                c = [i]
                seen.add(i)
                for x in c:
                    for y in near[x]:
                        if y not in seen:
                            seen.add(y)
                            c.append(y)
                comps.append(sorted(c))
        X, flat = np.zeros((n, 2)), []
        pad = 0.35 if style == "ball" else 0.15
        for c in comps:
            at = {a: k for k, a in enumerate(c)}
            flat.append(_place(len(c), {(at[i], at[j]): o for (i, j), o in bonds.items() if i in at}, {at[i]: b for i, b in bent.items() if i in at}) * self.bl)

        def row():
            x = 0.0
            for c, Y in zip(comps, flat):
                w = np.ptp(Y[:, 0])
                X[c] = Y + (x + w / 2 + pad - (Y[:, 0].max() + Y[:, 0].min()) / 2, 0)
                x += w + 2 * pad + gap
            X[:, 0] -= (x - gap) / 2
        row()
        if like is not None:                        # turn each molecule the way its atoms already lie in `like`
            P0 = like.xy()
            back = {j: i for i, j in _match(like, self, P0 / like.bl, X / self.bl).items()}
            for k, c in enumerate(comps):
                got = [q for q, j in enumerate(c) if j in back]
                if len(got) > 1:
                    A = P0[[back[c[q]] for q in got]]
                    A = A - A.mean(0)
                    turns = [flat[k] * (f, 1) @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) for f in (1, -1) for a in np.arange(12) * math.pi / 6]
                    flat[k] = min(turns, key=lambda Y: ((Y[got] - Y[got].mean(0) - A) ** 2).sum().round(6))
                    flat[k] = flat[k] - (flat[k].max(0) + flat[k].min(0)) / 2
            row()
        self._ringc = {}
        for r in _rings(n, bonds):
            for a, b in zip(r, r[1:] + r[:1]):
                self._ringc.setdefault(frozenset((a, b)), np.mean([X[i] for i in r], 0))
        self.atoms = Group(*[self._atom(i, X, font_size, color) for i in range(n)])
        self.bonds, self._bi = Group(), {}
        for i, j in bonds:
            g = Group(*[Line(pt(a), pt(b), color=color if style == "skeletal" else GREY_B, stroke_width=3 if style == "skeletal" else 5)
                        for a, b in self._lines(i, j, X)])
            g.ends = (i, j)
            self._bi[i, j] = self._bi[j, i] = len(self.bonds.subs)
            self.bonds.add(g)
        self.parts = Group(*[Group(*[b for b in self.bonds if b.ends[0] in c], *[self.atoms[i] for i in c]) for c in comps])
        super().__init__(self.bonds, self.atoms)

    def _shown(self, i):
        """Is this atom written out? Carbons in line drawings are just corners."""
        a = self.info[i]
        return self.style == "ball" or a["el"] != "C" or a["q"] or not self._near[i]

    def _atom(self, i, X, fs, color):
        a, p = self.info[i], pt(X[i])
        el, c = a["el"], ELEMENT.get(a["el"], GREY_B)
        q = "" if not a["q"] else (str(abs(a["q"])) if abs(a["q"]) > 1 else "") + ("+" if a["q"] > 0 else "-")
        if self.style == "ball":
            r = _SIZE.get(el, 0.38)
            ball = Circle(radius=r, color=interpolate_color(c, WHITE, 0.35), fill_color=c, fill_opacity=1, stroke_width=1.5).move_to(p)
            lab = Tex(R"\mathrm{%s}" % el + (f"^{{{q}}}" if q else ""), font_size=26 if el == "H" else 32,
                      color=BLACK if el in ("H", "S", "F", "Cl", "P") else WHITE)
            m = Group(ball, lab.move_to(p))
            m.core = [ball, *lab.subs[:len(el)]]
        else:
            dot = Dot(p, radius=0.015, color=color)
            m = Group(dot)
            m.core = [dot]
            if self._shown(i):
                h = f"H_{{{a['h']}}}" if a["h"] > 1 else "H" * a["h"]
                left = bool(h) and (np.mean([X[j][0] - X[i][0] for j in self._near[i]]) > 0.15 if self._near[i] else el in ("O", "S", "F", "Cl", "Br", "I"))
                t = Tex(R"\mathrm{%s}" % (h + el if left else el + h) + (f"^{{{q}}}" if q else ""), font_size=fs, color=c if el != "C" else color)
                k = len(h.replace("_{", "").replace("}", "")) if left else 0
                m.core += t.subs[k:k + len(el)]
                m.add(t.shift(p - Group(*m.core[1:]).get_center()))
                dot.set_opacity(0)
        m.el, m.i, m.charge = el, i, a["q"]
        return m

    def _reach(self, i):
        return _SIZE.get(self.info[i]["el"], 0.38) - 0.04 if self.style == "ball" else 0.27 if self._shown(i) else 0.0

    def _lines(self, i, j, X, order=None, k=1.0):
        """The strokes of the bond i-j when its atoms are at X[i], X[j]."""
        p, q, o = np.asarray(X[i], float)[:2], np.asarray(X[j], float)[:2], order or self.orders.get((i, j), self.orders.get((j, i)))
        d = q - p
        ln = max(np.linalg.norm(d), 1e-9)
        u = d / ln
        v = np.array([-u[1], u[0]])
        p, q = p + u * min(self._reach(i), 0.4 * ln) * k, q - u * min(self._reach(j), 0.4 * ln) * k
        s = 0.07 * self.bl / 0.95 * (1.25 if self.style == "ball" else 1.0)
        if o == 1:
            return [(p, q)]
        if o == 3:
            return [(p, q), (p + 1.5 * s * v, q + 1.5 * s * v), (p - 1.5 * s * v, q - 1.5 * s * v)]
        ring = self._ringc.get(frozenset((i, j)))
        single = [x for x in (i, j) if len(self._near[x]) == 1 or self._shown(x)]
        if self.style == "ball" or (ring is None and single):
            return [(p + s * v, q + s * v), (p - s * v, q - s * v)]
        if ring is not None:
            side = np.sign(v @ (ring - (p + q) / 2)) or 1.0
        else:
            side = np.sign(sum(v @ (np.asarray(X[x])[:2] - p) for e in (i, j) for x in self._near[e] if x not in (i, j))) or 1.0
        w, cut = 2 * s * v * side, 0.12 * ln * u
        a, b = (0 if self._reach(i) else 1), (0 if self._reach(j) else 1)
        return [(p, q), (p + w + cut * a, q + w - cut * b)]

    def xy(self, t=None):
        """Where the atoms are (n, 2)."""
        return np.array([m.subs[0].get_center()[:2] for m in self.atoms])

    def bond(self, i, j):
        if (i, j) not in self._bi:
            raise KeyError(f"atoms {i} and {j} are not bonded; {i} is bonded to {self._near.get(i)}")
        return self.bonds[self._bi[i, j]]

    def __getitem__(self, i):
        if isinstance(i, str):
            hit = [m for m in self.atoms if m.el == i]
            if not hit:
                raise KeyError(f"no {i} in {self.smiles}; it has {', '.join(dict.fromkeys(m.el for m in self.atoms))}")
            return Group(*hit)
        return super().__getitem__(i)

    @property
    def formula(self):
        """{"C": 2, "H": 6, "O": 1}, hydrogens counted whether drawn or not."""
        c = {}
        for a in self.info:
            c[a["el"]] = c.get(a["el"], 0) + 1
            if a["h"]:
                c["H"] = c.get("H", 0) + a["h"]
        return c


def _match(a, b, X, Y, fix=None):
    """{atom of a: atom of b}: grow the largest pieces the two sides share, then pair what is left by distance."""
    from scipy.optimize import linear_sum_assignment
    to = dict(fix or {})
    maps = {x["map"]: j for j, x in enumerate(b.info) if x["map"]}
    to.update({i: maps[x["map"]] for i, x in enumerate(a.info) if x["map"] in maps and i not in to})

    def views(m):                       # what each atom sees within 0, 1, 2, 3 bonds
        v = [[x["el"] for x in m.info]]
        for _ in range(3):
            v.append([hash((v[-1][i], tuple(sorted(map(str, (v[-1][j] for j in m._near[i])))))) for i in range(len(m.info))])
        return list(zip(*v))
    va, vb = views(a), views(b)
    like = lambda i, j: sum(x == y for x, y in zip(va[i], vb[j]))
    dist = lambda i, j: float(np.linalg.norm(X[i] - Y[j]))

    def grow(seeds, used_a, used_b):
        got, todo, bonds = dict(seeds), list(seeds.items()), 0
        for i, j in todo:
            I = [k for k in a._near[i] if k not in got and k not in used_a]
            J = [k for k in b._near[j] if k not in got.values() and k not in used_b]
            if I and J:
                C = np.array([[100 if a.info[p]["el"] != b.info[q]["el"] else -4 * like(p, q) + 0.05 * dist(p, q) for q in J] for p in I])
                for r, c in zip(*linear_sum_assignment(C)):
                    if C[r, c] < 50:
                        got[I[r]] = J[c]
                        todo.append((I[r], J[c]))
                        bonds += 1
        return bonds, got
    to = grow(to, set(), set())[1] if to else to
    while True:
        best = None
        for i in range(len(a.info)):
            for j in range(len(b.info)):
                if i in to or j in to.values() or a.info[i]["el"] != b.info[j]["el"] or a.info[i]["el"] == "H" or not a._near[i]:
                    continue
                n, got = grow({i: j}, set(to), set(to.values()))
                s = n + 0.1 * sum(like(p, q) for p, q in got.items()) / len(got) - 0.02 * np.mean([dist(p, q) for p, q in got.items()])
                if n and (best is None or s > best[0]):
                    best = s, got
        if best is None:
            break
        to.update(best[1])
    for el in dict.fromkeys(x["el"] for x in a.info):
        I = [i for i, x in enumerate(a.info) if x["el"] == el and i not in to]
        J = [j for j, x in enumerate(b.info) if x["el"] == el and j not in to.values()]
        if I and J:
            D = np.linalg.norm(X[I][:, None] - Y[J][None], axis=2)
            to.update({I[r]: J[c] for r, c in zip(*linear_sum_assignment(D))})
    return to


class TransformMatchingAtoms(Anim):
    """Reactants become products. Atoms pair up so that the most bonds survive; when the real mechanism differs, say which atom
    goes where with pairs={i: j} or SMILES numbers on both sides ([OH:1]). Bonds that break stretch and fade early, new ones
    appear late. Both sides must have the same atoms and charge."""
    run_time = 3.0

    def __init__(self, a, b, pairs=None, balanced=True, **kw):
        super().__init__(a, b, **kw)
        if balanced:
            qa, qb = (sum(x["q"] for x in m.info) for m in (a, b))
            if a.formula != b.formula or qa != qb:
                show = lambda m, q: " ".join(f"{k}{v}" for k, v in sorted(m.formula.items())) + (f" charge {q:+d}" if q else "")
                raise ValueError(f"not balanced: {show(a, qa)} on the left, {show(b, qb)} on the right (balanced=False to allow it)")
        self.fix = pairs

    def run(self, sc, t0, T):
        a, b = self.mobs
        X, Y = a.xy(), b.xy()
        to = _match(a, b, X, Y, self.fix)
        back = {j: i for i, j in to.items()}
        ease, fresh, gone = self.rate_func, [], []
        snap = {l: _snap(l, t0) for l in a.leaves()}
        sc.unstage(a, t0)
        old = a.copy()                                          # what fades: broken bonds, atoms with no partner
        Y0 = {j: X[i] for j, i in back.items()}                 # where b's atoms start
        X1 = {i: Y[j] for i, j in to.items()}                   # where a's atoms go

        def lines(m, i, j, at, order=None): return [Line(pt(p), pt(q)) for p, q in m._lines(i, j, at, order)]
        for g in b.bonds:
            i, j = g.ends
            if i not in back or j not in back:
                fresh.append(g)
                continue
            was = a._bi.get((back[i], back[j]))
            sc.stage(g, t0)
            if was is not None:
                src = a.bonds[was].subs
                for k, l in enumerate(g.subs):
                    if k < len(src):
                        _flow(snap[src[k]], l, t0, t0 + T, ease, 0.0, t0=t0)
                    else:                                       # single to double: the second line slides out of the first
                        _flow(snap[src[0]], l, t0, t0 + T, ease, 0.0, t0=t0)
                for l in old.bonds[was].subs[len(g.subs):]:     # double to single: the extra line slides in
                    self._leave(sc, l, g.subs[0], t0, T, ease, 1.0)
            else:
                at = {**{k: Y[k] for k in range(len(Y))}, **Y0}
                for l, s in zip(g.subs, lines(b, i, j, at)):
                    self._draw_from(l, s, t0, T, ease)
                    l.key("fade", t0, t0, 0.0)
                    l.key("fade", t0 + 0.55 * T, t0 + 0.95 * T, 1.0, smooth, a=0.0)
        for g in old.bonds:
            i, j = g.ends
            if i in to and j in to and b._bi.get((to[i], to[j])) is not None:
                continue
            at = {**{k: X[k] for k in range(len(X))}, **X1}
            for l, s in zip(g.subs, lines(a, i, j, at)):
                self._leave(sc, l, s, t0, T, ease, 0.4)
        for i, m in enumerate(a.atoms):
            if i in to:
                n = b.atoms[to[i]]
                sc.stage(n, t0)
                A, B, d = m.core, n.core, Y[to[i]] - X[i]
                for k, l in enumerate(B):
                    if k < len(A):
                        _flow(snap[A[k]], l, t0, t0 + T, ease, 0.0, t0=t0)
                extra = [l for l in n.leaves() if l not in B[:len(A)]]          # hydrogens and charges in the label come and go
                for l in extra:
                    m1 = l.get("m")
                    l.key("m", t0, t0 + T, m1, ease, a=m1[:4] + (m1[4] - d[0], m1[5] - d[1]))
                    l.key("fade", t0, t0, 0.0)
                    l.key("fade", t0 + 0.55 * T, t0 + 0.9 * T, 1.0, a=0.0)
                o = old.atoms[i]
                for l in [l for l in o.leaves() if l not in o.core[:len(B)]]:
                    self._leave(sc, l, None, t0, T, ease, 0.4, d)
            else:
                gone += old.atoms[i].leaves()
        for l in gone:
            self._leave(sc, l, None, t0, T, ease, 0.5, ORIGIN)
        fresh += [m for j, m in enumerate(b.atoms) if j not in back]
        if fresh:
            FadeIn(Group(*fresh)).run(sc, t0 + 0.5 * T, 0.5 * T)

    @staticmethod
    def _draw_from(l, s, t0, T, ease):
        l.key("geom", t0, t0 + T, l.get("geom"), ease, a=s.get("geom"))
        l.key("m", t0, t0 + T, l.get("m"), ease, a=s.get("m"))

    @staticmethod
    def _leave(sc, l, s, t0, T, ease, when, d=None):
        """A leaf of the old molecule follows its atoms (to line s, or by d) and is gone after `when` of the time."""
        sc.stage(l, t0)
        if s is not None:
            l.key("geom", t0, t0 + T, s.get("geom"), ease)
            l.key("m", t0, t0 + T, s.get("m"), ease)
        else:
            m0 = l.get("m")
            l.key("m", t0, t0 + T, m0[:4] + (m0[4] + float(d[0]), m0[5] + float(d[1])), ease)
        if when < 1:
            l.key("fade", t0, t0 + when * T, 0.0, smooth)
        sc.unstage(l, t0 + T)


# ================================================================ membranes
class Channel(Group):
    """A protein with a gate through the membrane. set_open(0..1)."""

    def __init__(self, x=0.0, y=0.0, thickness=1.3, open=0.0, color=TEAL, gap=0.3):
        h, self.gap, self.x = thickness / 2 + 0.22, gap, x
        s = np.linspace(-1, 1, 41)
        inner = 0.16 * s ** 2 + 0.05 * np.abs(s) ** 6          # hourglass: narrow in the middle
        outer = 0.62 + 0.1 * np.cos(s * math.pi / 2) - 0.2 * np.abs(s) ** 8
        half = np.concatenate([np.stack([inner, h * s], 1), np.stack([outer, h * s], 1)[::-1]])
        look = dict(color=color, stroke_width=2, fill_color=interpolate_color(BLACK, color, 0.35), fill_opacity=1)
        mk = lambda k: Shape(Geom.smooth(half * (k, 1) + (x, y), closed=True), **look)
        super().__init__(mk(-1), mk(1))
        self._home, self._open = [m.get("m") for m in self.subs], 0.0
        self.set_open(open)

    def set_open(self, u):
        d = 0.02 + self.gap * u - (0.02 + self.gap * self._open if hasattr(self, "_at") else 0.0)
        self._at, self._open = True, u
        self.subs[0].shift((-d, 0))
        self.subs[1].shift((d, 0))
        return self


class Membrane(Group):
    """Two layers of lipids, heads out and tails in, gently moving. pores=[x, ..] puts a Channel at each x."""

    def __init__(self, width=14.6, y=0.0, pores=(), thickness=1.3, open=0.0, spacing=0.27, sway=1.0, color=BLUE, channel_color=TEAL, seed=0):
        self.channels = Group(*[Channel(x, y, thickness, open, channel_color) for x in pores])
        self.y, self.thickness, self.wide, self.pores = y, thickness, width, list(pores)
        self.lipids = _Lipids(width, y, thickness, pores, spacing, sway, color, seed)
        super().__init__(self.lipids, *([self.channels] if pores else []))

    def walkers(self, above=100, below=0, D=2.0, T=20.0, open=None, top=3.8, bottom=-3.8, seed=0, frames=None, drift=0.3, through=None, pull=0.0):
        """Traj of particles that wander at random and get through only at an open pore: those open now, or
        open=(a, b) in the clock's time (one pair, or one per pore). through=[0]: this kind fits only pore 0. pull: how fast the voltage
        moves them inside a pore, up is positive. They keep a direction for about `drift` seconds.
        .above(t) counts those on top, .down(t) and .up(t) the crossings so far, .where (nt, n) is 1 above and -1 below."""
        frames = frames or int(min(3_000_000 // (above + below), max(200, 60 * T)))
        ts, r, n = np.linspace(0, T, frames), np.random.default_rng(seed), above + below
        lo, hi, w = self.y - self.thickness / 2 - 0.16, self.y + self.thickness / 2 + 0.16, self.wide / 2 - 0.3
        when = [(0.0, INF if c._open > 0.5 else 0.0) for c in self.channels] if open is None else \
            [open] * len(self.pores) if np.ndim(open[0]) == 0 else list(open)
        if through is not None:
            when = [x if i in np.atleast_1d(through) else (0.0, 0.0) for i, x in enumerate(when)]
        gap = self.channels[0].gap if self.pores else 0.0
        make = lambda: self._wander(ts, r, n, lo, hi, w, when, gap, above, below, D, top, bottom, drift, pull)
        P = kept(("walkers", 2, self.y, self.thickness, self.wide, self.pores, above, below, D, T, when, gap, top, bottom, seed, frames, drift, *([pull] if pull else [])), make)
        out = Traj(ts, P)
        side = np.where(P[..., 1] > hi, 1, np.where(P[..., 1] < lo, -1, 0))         # in a pore: still counted where it came from
        for k in range(1, frames):
            side[k] = np.where(side[k] == 0, side[k - 1], side[k])
        turn = np.diff(side, axis=0, prepend=side[:1])
        look = lambda a: lambda t: a[np.clip(np.round(np.asarray(t) / T * (frames - 1)).astype(int), 0, frames - 1)]
        out.where, out.above = side, look((side > 0).sum(1))
        out.down, out.up = look((turn < 0).sum(1).cumsum()), look((turn > 0).sum(1).cumsum())
        return out

    def _wander(self, ts, r, n, lo, hi, w, when, gap, above, below, D, top, bottom, drift, pull=0.0):
        frames = len(ts)
        p = np.column_stack([r.uniform(-w, w, n), np.concatenate([r.uniform(hi, top, above), r.uniform(bottom, lo, below)])])
        vel = math.sqrt(D / drift)
        sub = max(1, math.ceil(vel * 3 * ts[1] / 0.09))         # steps smaller than the pore
        dt = ts[1] / sub
        keep, v, P = math.exp(-dt / drift), r.normal(0, vel, p.shape), np.empty((frames, n, 2), np.float32)
        kick, P[0] = vel * math.sqrt(1 - keep * keep), p
        for k in range(1, frames):
            ok = [c for c, (a, b) in zip(self.pores, when) if a <= ts[k] < b]
            for _ in range(sub):
                v = v * keep + r.normal(0, kick, p.shape)
                q = p + v * dt
                if pull:
                    q[:, 1] += pull * dt * ((p[:, 1] > lo) & (p[:, 1] < hi))
                v[:, 0] = np.where(np.abs(q[:, 0]) > w, -np.sign(q[:, 0]) * np.abs(v[:, 0]), v[:, 0])
                v[:, 1] = np.where(q[:, 1] > top, -np.abs(v[:, 1]), np.where(q[:, 1] < bottom, np.abs(v[:, 1]), v[:, 1]))
                near = np.zeros(n, bool)
                s = np.clip(np.abs(q[:, 1] - self.y) / (self.thickness / 2 + 0.22), 0, 1)
                inside = (p[:, 1] > lo) & (p[:, 1] < hi)       # caught as the pore closes: it may still leave
                for c in self.pores:
                    near |= (np.abs(q[:, 0] - c) < gap + 0.16 * s ** 2 - 0.05) & (c in ok or inside)
                stop = (q[:, 1] > lo) & (q[:, 1] < hi) & ~near
                v[stop] *= -1
                p = np.where(stop[:, None], p, q)
            P[k] = p
        return P


class _Lipids(_Clocked):
    def __init__(self, width, y, thickness, pores, spacing, sway, color, seed):
        super().__init__()
        self._clock(None if sway else 0.0)
        r = np.random.default_rng(seed)
        x = np.arange(-width / 2, width / 2 + 1e-9, spacing)
        x = np.array([a for a in x if all(abs(a - c) > 0.72 for c in pores)])
        self.x, self.ph, self.h, self.sway, self.r = x, r.uniform(0, TAU, (2, len(x), 3)), thickness / 2, sway, spacing * 0.43
        self.col = rgb(color)
        self._shape(Geom.rect(width, thickness + 2 * self.r), WHITE, 1.0, 0)
        self.s["m"] = (1.0, 0.0, 0.0, 1.0, 0.0, float(y))

    def paint(self, canvas, view):
        import skia
        t, k = self.values(), self.sway
        x, r, heads, tails = self.x, self.r, [], []
        s = np.linspace(0, 1, 7)
        for side, ph in zip((1, -1), self.ph):
            hx = x + k * 0.035 * np.sin(1.1 * t + ph[:, 0])
            hy = side * self.h + k * (0.03 * np.sin(0.9 * t + ph[:, 1]) + 0.05 * np.sin(0.6 * x - 0.7 * t))
            heads.append(np.stack([hx, hy], 1))
            for leg in (-1, 1):
                wob = 0.03 * np.sin(5 * s[None] + ph[:, 2:3] + leg + k * 1.7 * t) * s[None]
                X = hx[:, None] + leg * 0.055 * np.minimum(1, 3 * s)[None] + wob
                Y = hy[:, None] - side * (r + (self.h - r - 0.06 + 0 * hx[:, None]) * s[None]) - 0 * wob
                tails.append(np.stack([X, Y], 2))
        T = np.concatenate(tails).astype(np.float32)
        p = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=view.stroke(2.0), StrokeCap=skia.Paint.kRound_Cap,
                       StrokeJoin=skia.Paint.kRound_Join)
        p.setColor4f(skia.Color4f(*interpolate_color(BLACK, self.col, 0.5), 1.0), None)
        canvas.drawPath(skpath(T.reshape(-1, 2), (bytes([M]) + bytes([L]) * (len(s) - 1)) * len(T)), p)
        H = np.repeat(np.concatenate(heads), 2, 0).astype(np.float32)
        H[1::2, 0] += 1e-4
        for w, c in ((2 * r, self.col), (2 * r - view.stroke(3.5), interpolate_color(BLACK, self.col, 0.45))):
            p.setStrokeWidth(w)
            p.setColor4f(skia.Color4f(*c, 1.0), None)
            canvas.drawPath(skpath(H, bytes([M, L]) * (len(H) // 2)), p)


# ================================================================ strands
BASE = dict(A=GREEN, T=RED, U=RED, G=YELLOW, C=BLUE)
_PAIR = dict(A="T", T="A", U="A", G="C", C="G")


class Strand(Group):
    """DNA as a ladder of letters. .animate.set_twist(1): the double helix (right-handed, two unequal grooves).
    .animate.set_open(0.6): unzipped from the right over 60% of its length. pair=False is one strand (RNA if it has U)."""

    def __init__(self, sequence, pair=True, twist=0.0, open=0.0, spacing=0.5, ends=True, color=GREY_B, font_size=28):
        seq = sequence.upper()
        bad = set(seq) - set(BASE)
        if bad:
            raise ValueError(f"not bases: {', '.join(sorted(bad))}")
        self.seq, self.pair, self.dx, n = seq, pair, spacing, len(seq)
        self._u, self._o = 0.0, 0.0
        rna = "U" in seq
        other = "".join({"T": "A", "A": "U" if rna else "T"}.get(b, _PAIR[b]) for b in seq)
        P = self._where(0.0, 0.0)
        self.rows, self.backs, self.half = [], [], []
        for k, s in enumerate([seq, other][:2 if pair else 1]):
            bases, back, rungs = [], [], []
            for i, b in enumerate(s):
                c = P[k][i]
                rungs.append(Line(pt(c[0]), pt(c[1]), color=BASE[b], stroke_width=9))
                bases.append(Text(b, font_size=font_size, color=BASE[b]).move_to(pt(c[2])))
            for i in range(n - 1):
                p, q = P[k][i][0], P[k][i + 1][0]
                back.append(Shape(Geom([p, p + (q - p) / 3, q - (q - p) / 3, q], bytes([M, C])), color=color, stroke_width=5))
                back[-1].s["cap"] = 1.0
            self.rows.append(Group(*bases))
            self.half.append(Group(*rungs))
            self.backs.append(Group(*back))
        self.ends = Group()
        super().__init__(*self.backs, *self.half, *self.rows)
        if ends:
            for k, row in enumerate(self.backs):
                a, b = ("5'", "3'") if k == 0 else ("3'", "5'")
                for t, i, d in ((a, 0, LEFT), (b, n - 1, RIGHT)):
                    self.ends.add(Text(t, font_size=24, color=GREY_B).next_to(pt(P[k][i][0]), d, 0.3))
            self.add(self.ends)
        self._c = np.zeros(2)
        if twist or open:
            self.set_state(twist, open)

    def _where(self, u, o):
        """For each strand and base: backbone point, inner end of the rung, letter position; and depth when twisted."""
        n, H, dx = len(self.seq), 0.62, self.dx
        i = np.arange(n)
        x = (i - (n - 1) / 2) * dx
        fork = (1 - o) * n - 0.5
        s = np.maximum(0, i - fork) * dx
        bend = np.where(s > 0, s - (1 - np.exp(-1.2 * s)) / 1.2, 0.0)            # leaves the ladder smoothly
        th = 0.6
        fx, fy = x - bend * (1 - math.cos(th)), bend * math.sin(th)
        rise, R = 0.34 * H * 1.25, H * 1.15                                      # B-DNA: 0.34 nm per base, radius 1 nm
        out = []
        for k, sg in enumerate((1, -1)):
            y0 = sg * H if self.pair else 0.0
            flat = [(np.array([fx[j], y0 + (sg * fy[j])]), np.array([fx[j], (0.41 * sg + sg * fy[j]) if self.pair else 0.21]),
                     np.array([fx[j], (0.21 * sg + sg * fy[j]) if self.pair else 0.42])) for j in range(n)]
            ph = i * TAU / 10.5 + (0.0 if k == 0 else 2.4)
            hx = (i - (n - 1) / 2) * rise
            y, z = R * np.cos(ph), R * np.sin(ph)
            mid = R * (np.cos(i * TAU / 10.5) + np.cos(i * TAU / 10.5 + 2.4)) / 2
            row = []
            for j, (a, b, c) in enumerate(flat):
                A, B = np.array([hx[j], y[j]]), np.array([hx[j], mid[j]])
                row.append((a + (A - a) * u, b + (B - b) * u, c + ((A + B) / 2 - c) * u, z[j]))
            out.append(row)
        return out

    def set_state(self, twist=None, open=None):
        """Twist and open together; both go smoothly under .animate."""
        u, o = self._u if twist is None else float(twist), self._o if open is None else float(open)
        if u and not self.pair:
            raise ValueError("set_twist is for paired strands")
        base = self.half[0].subs[0].get("geom") and self._where(self._u, self._o)
        c = np.mean([self.backs[0].subs[0].get_start()[:2] - base[0][0][0]], 0)   # wherever it has been moved to
        self._u, self._o = u, o
        P, n = self._where(u, o), len(self.seq)
        for k in range(len(self.rows)):
            for i in range(n):
                a, b, t, z = P[k][i]
                front = 0.5 + 0.5 * z / 0.72 if u else 1.0
                self._line(self.half[k].subs[i], a + c, b + c, z if u else 0.0)
                g = self.rows[k].subs[i]
                g.shift(pt(t + c) - g.get_center())
                g.set_opacity(max(0.0, 1 - 2 * u))
                if i < n - 1:
                    zz = (z + P[k][i + 1][3]) / 2
                    q = [P[k][min(max(j, 0), n - 1)][0] + c for j in (i - 1, i, i + 1, i + 2)]
                    self._line(self.backs[k].subs[i], q[1], q[2], zz if u else 0.0, ((q[2] - q[0]) / 6, (q[3] - q[1]) / 6))
                    f = 1 - u * (0.55 * (1 - min(1.0, max(0.0, 0.5 + 0.7 * zz))))
                    self.backs[k].subs[i].put("op", float(f))
                self.half[k].subs[i].put("op", float(1 - u * 0.45 * (1 - min(1.0, max(0.0, front)))))
        for t, (k, i, d) in zip(self.ends.subs, [(k, i, d) for k in range(len(self.rows)) for i, d in ((0, -1), (n - 1, 1))]):
            p = P[k][i][0] + c
            t.shift(pt(p + np.array([d * (0.3 + t.get_width() / 2), 0])) - t.get_center())
        return self

    def set_twist(self, u=1.0): return self.set_state(twist=u)
    def set_open(self, u=0.5): return self.set_state(open=u)

    @staticmethod
    def _line(l, p, q, z, bend=None):
        x = Line(pt(p), pt(q)) if bend is None else Shape(Geom([p, p + bend[0], q - bend[1], q], bytes([M, C])))
        l.put("geom", x.s["geom"])
        l.put("m", x.s["m"])
        l.put("z", float(np.round(z, 2)))

    def base(self, i, strand=0):
        """Letter and rung of base i (strand 1 is the partner)."""
        return Group(self.half[strand].subs[i], self.rows[strand].subs[i])

    def __getitem__(self, i):
        if isinstance(i, str):
            hit = [m.start() for m in re.finditer(f"(?={re.escape(i.upper())})", self.seq)]
            if not hit:
                raise KeyError(f"no {i} in {self.seq}")
            return Group(*[Group(*[self.base(k) for k in range(h, h + len(i))]) for h in hit])
        if isinstance(i, slice):
            return Group(*[self.base(k) for k in range(len(self.seq))[i]])
        return super().__getitem__(i)


# ---------- self-check: python -m ltk.models
def _check():
    for smi, want in {"CC(=O)Oc1ccccc1C(=O)O": "C9H8O4", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C": "C8H10N4O2", "OS(=O)(=O)O": "H2O4S", "c1cc[nH]c1": "C4H5N",
                      "OCC1OC(O)C(O)C(O)C1O": "C6H12O6", "[NH4+].[Cl-]": "ClH4N", "c1ccc2ccccc2c1": "C10H8", "C1CCC2(CC1)CCCC2": "C10H18"}.items():
        a, b = _smiles(smi)
        c = {}
        for x in a:
            c[x["el"]] = c.get(x["el"], 0) + 1
            c["H"] = c.get("H", 0) + x["h"]
        got = "".join(f"{k}{v if v > 1 else ''}" for k, v in sorted(c.items()) if v)
        assert got == want, (smi, got, want)
        m = Molecule(smi)
        X = m.xy()
        d = [np.linalg.norm(X[i] - X[j]) for i, j in b]
        assert not d or np.ptp(d) < 0.03, (smi, d)                                    # every bond the same length
        D = np.linalg.norm(X[:, None] - X[None], axis=2) + 9 * np.eye(len(X))
        assert D.min() > 0.6 * m.bl, (smi, "atoms collide")
    try:
        TransformMatchingAtoms(Molecule("C.O=O"), Molecule("O=C=O.O"))
        raise AssertionError("an unbalanced reaction passed")
    except ValueError as e:
        assert "not balanced" in str(e)
    acid, ester = Molecule("CC(=O)[OH:1].[OH:2]CC"), Molecule("CC(=O)[O:2]CC.[OH2:1]")
    assert _match(acid, ester, acid.xy(), ester.xy()) == {0: 0, 1: 1, 2: 2, 3: 6, 4: 3, 5: 4, 6: 5}
    net = Network([("A", "B", 4), ("A", "C", 2), ("B", "C", 1), ("B", "D", 5), ("C", "D", 8), ("C", "E", 10), ("D", "E", 2), ("D", "F", 6), ("E", "F", 3)])
    assert "".join(net.route("A", "F")) == "ACBDEF" and net.hops("A") == [["A"], ["B", "C"], ["D", "E"], ["F"]]
    q = Network([("A", "R"), ("R", "B")]).traffic(("A", "B"), 0.0, rate=8, service={"R": 10}, capacity=400, T=2000)
    x = np.linspace(100, 1990, 40000)
    assert abs(q.waiting("R", x).mean() / (0.8 ** 2 / (2 * 0.2)) - 1) < 0.15             # M/D/1 queue: rho^2 / 2(1 - rho)
    assert q.sent(1e9) == q.arrived(1e9) + q.lost(1e9)
    w = Membrane(pores=[-5.6, -2.8, 0, 2.8, 5.6], open=1).walkers(150, 0, T=60, D=8, drift=0.2)
    assert Membrane(pores=[0]).walkers(50, 0, T=5).above(np.arange(5)).min() == 50                      # shut means shut
    x = np.linspace(50, 60, 300)
    assert 55 < w.above(x).mean() < 95 and w.down(60) - w.up(60) == 150 - w.above(60)                         # opens: ends about even
    print("models ok")


if __name__ == "__main__":
    _check()
