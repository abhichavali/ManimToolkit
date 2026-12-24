"""Circuits of logic gates, drawn from their formulas, with signals that run through them.
    g = Logic("sum = a ^ b; carry = a & b");  s.play(FadeIn(g));  s.play(g.run(a=1, b=1));  g.value("carry")"""
import ast
import re

import numpy as np

from .anim import own_time
from .geom import Geom, apply
from .mob import BLACK, GREY_B, WHITE, YELLOW, Group, Live, ValueTracker, interpolate_color, linear, pt
from .shapes import Circle, Dot, Shape, Text

__all__ = ["Logic"]

_OPS = {ast.BitAnd: "and", ast.BitOr: "or", ast.BitXor: "xor", ast.And: "and", ast.Or: "or"}
_DO = {"and": lambda v: int(all(v)), "or": lambda v: int(any(v)), "xor": lambda v: sum(v) % 2, "not": lambda v: 1 - v[0], "wire": lambda v: v[0],
       "nand": lambda v: 1 - int(all(v)), "nor": lambda v: 1 - int(any(v)), "xnor": lambda v: 1 - sum(v) % 2}


def _q(a, c, b, n=14):
    t = np.linspace(0, 1, n)[:, None]
    a, b, c = (np.array(x, float) for x in (a, b, c))
    return (1 - t) ** 2 * a + 2 * t * (1 - t) * c + t * t * b


def _outline(kind, w, h):
    """[(points, closed)] of a gate w wide and h high around the origin, and the radius of its bubble."""
    kind, r = kind, 0.09 * h if kind in ("not", "nand", "nor", "xnor") else 0.0
    base = {"nand": "and", "nor": "or", "xnor": "xor"}.get(kind, kind)
    L, R, H = -w / 2, w / 2 - 2 * r, h / 2
    if base == "and":
        q, m = np.linspace(-np.pi / 2, np.pi / 2, 30), R - min(H, 0.55 * w)
        body = np.concatenate([[[L, -H]], np.stack([m + (R - m) * np.cos(q), H * np.sin(q)], 1), [[L, H]]])
    elif base == "not":
        body = np.array([[L, -0.8 * H], [R, 0], [L, 0.8 * H]])
    else:
        body = np.concatenate([_q((L, -H), (L + 0.62 * w, -H), (R, 0)), _q((R, 0), (L + 0.62 * w, H), (L, H)), _q((L, H), (L + 0.3 * w, 0), (L, -H))])
    out = [(body, True)]
    if base == "xor":
        out.append((_q((L - 0.13 * w, H), (L + 0.17 * w, 0), (L - 0.13 * w, -H)), False))
    return out, r


class Logic(Live):
    """Gates drawn from formulas: Logic("sum = a ^ b; carry = a & b"). & | ^ ~ (or and, or, not), and nand(a, b), nor(..), xnor(..); a name on the left can be used
    in later formulas. Every name that is only used, never defined, is an input; every one that is defined and not used again is an output (outputs= to choose).
    s.play(g.run(a=1, b=0)): the inputs change and the signal runs through. g.set(a=1) at once. g.value("sum") is 0 or 1, g.point("sum") where it is on screen."""

    def __init__(self, text, outputs=None, width=11.0, height=5.5, on=YELLOW, off="#3C4650", font_size=40, gates=WHITE, **values):
        self.nodes, self.by, known = [], {}, {}                     # node: (kind, sources)
        lines = [x.strip() for x in re.split(r"[;\n]", text) if x.strip()]
        for x in lines:
            if not re.fullmatch(r"\w+\s*=[^=].*", x):
                raise ValueError(f"Logic: write each formula as name = ..., like sum = a ^ b; got {x!r}")
        used = []
        for x in lines:
            name, right = (y.strip() for y in x.split("=", 1))
            if name in self.by:
                raise ValueError(f"Logic: {name} is defined twice, or used before its formula")
            self.by[name] = self._read(ast.parse(right, mode="eval").body, known, used)
        self.inputs = [n for n, i in self.by.items() if self.nodes[i][0] == "in"]
        defined = [x.split("=", 1)[0].strip() for x in lines]
        self.outputs = list(outputs) if outputs else [n for n in defined if n not in used] or defined[-1:]
        self.w, self.h, self.on, self.off, self.line, self.fs = width, height, on, off, gates, font_size
        self._layout()
        self.states, self.k = [{n: int(values.get(n, 0)) for n in self.inputs}], ValueTracker(0)
        self._known(values)
        self.table = [self._solve(self.states[0])]
        super().__init__(self._draw)

    # ---- formulas
    def _add(self, kind, src, known):
        key = (kind, tuple(sorted(src) if kind != "in" else src))
        if key not in known:
            known[key] = len(self.nodes)
            self.nodes.append((kind, list(src)))
        return known[key]

    def _read(self, e, known, used):
        if isinstance(e, ast.Name):
            used.append(e.id)
            if e.id not in self.by:
                self.by[e.id] = self._add("in", (e.id,), known)
            return self.by[e.id]
        if isinstance(e, ast.BinOp) and type(e.op) in _OPS:
            parts, kind = [], _OPS[type(e.op)]

            def flat(x):                                              # a & b & c is one gate with three legs
                flat(x.left) or parts.append(x.right) if isinstance(x, ast.BinOp) and _OPS.get(type(x.op)) == kind else parts.append(x)
            flat(e)
            return self._add(kind, [self._read(x, known, used) for x in parts], known)
        if isinstance(e, ast.BoolOp):
            return self._add(_OPS[type(e.op)], [self._read(x, known, used) for x in e.values], known)
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, (ast.Invert, ast.Not)):
            return self._add("not", [self._read(e.operand, known, used)], known)
        if isinstance(e, ast.Call) and getattr(e.func, "id", None) in _DO:
            return self._add(e.func.id, [self._read(x, known, used) for x in e.args], known)
        raise ValueError(f"Logic: can't read {ast.unparse(e)!r}; use names with & | ^ ~ and nand(..), nor(..), xnor(..)")

    def _known(self, values):
        for n, v in values.items():
            if n not in self.inputs:
                raise ValueError(f"Logic: no input called {n}; there are {', '.join(self.inputs)}")
            if v not in (0, 1):
                raise ValueError(f"Logic: {n}={v}: an input is 0 or 1")

    def _solve(self, inputs):
        v = []
        for kind, src in self.nodes:
            v.append(inputs[src[0]] if kind == "in" else _DO[kind]([v[i] for i in src]))
        return v

    # ---- where everything goes
    def _layout(self):
        level = []
        for kind, src in self.nodes:
            level.append(0 if kind == "in" else 1 + max(level[i] for i in src))
        top = max(level) + 1
        cols, slot = [[] for _ in range(top + 1)], {}                # slot: (net, level) for a wire passing through, or (node, its level)
        ends = {i: [] for i in range(len(self.nodes))}               # where a net has to get to: (level, node or output name)
        for j, (kind, src) in enumerate(self.nodes):
            if kind != "in":
                for i in src:
                    ends[i].append((level[j], j))
        for n in self.outputs:
            ends[self.by[n]].append((top, n))
        for i in range(len(self.nodes)):
            for lv in range(level[i], max([lv for lv, _ in ends[i]], default=level[i])):
                cols[lv].append((i, "gate" if lv == level[i] else "pass"))
            if not ends[i]:
                cols[level[i]].append((i, "gate"))
        cols[top] = [(self.by[n], n) for n in self.outputs]
        up = lambda lv, item: [self.nodes[item[0]][1], [item[0]]][item[1] != "gate"]     # the nets that come in from the column to the left
        for turn in range(12):                                         # order each column by the middle of its neighbors, from the left and then from the right
            right = turn % 2
            for lv in (range(top - 1, -1, -1) if right else range(1, top + 1)):
                near = {x: k for k, x in enumerate(q[0] for q in cols[lv + (1 if right else -1)])}
                if right:
                    want = {q: [k for k, z in enumerate(cols[lv + 1]) if q[0] in up(lv + 1, z)] for q in cols[lv]}
                else:
                    want = {q: [near[i] for i in up(lv, q) if i in near] for q in cols[lv]}
                old = {q: k for k, q in enumerate(cols[lv])}
                if lv == top or lv == 0 and turn < 11 and right:
                    continue                                              # inputs and outputs keep the order they were written in
                cols[lv].sort(key=lambda q: (np.mean(want[q]) if want[q] else old[q], old[q]))
        size = lambda q: 1.0 if q[1] == "gate" else 0.55 if q[1] == "pass" else 1.0
        room = max(sum(size(q) for q in c) for c in cols)
        u = self.u = min(self.h / room, 1.5)
        y = {}
        for lv, c in enumerate(cols):
            want = []
            for q in c:
                a = [y[(i, lv - 1)] for i in up(lv, q)] if lv else []
                want.append(np.mean(a) if a else None)
            total = sum(size(q) for q in c)
            at = total / 2
            place = []
            for q in c:
                place.append((at - size(q) / 2) * u)
                at -= size(q)
            if lv:                                                          # as near as possible to where its inputs are, in order, without touching
                z = [w if w is not None else p for w, p in zip(want, place)]
                for _ in range(200):
                    for k in range(len(z) - 1):
                        gap = (size(c[k]) + size(c[k + 1])) / 2 * u
                        if z[k] - z[k + 1] < gap:
                            m = (z[k] + z[k + 1]) / 2
                            z[k], z[k + 1] = m + gap / 2, m - gap / 2
                place = z
            for q, p in zip(c, place):
                y[(q[1] if lv == top else q[0], lv)] = p
        shift = (max(y.values()) + min(y.values())) / 2
        y = {k: v - shift for k, v in y.items()}
        dx = self.w / top
        gh = 0.72 * u
        gw = min(1.25 * gh, 0.5 * dx)
        X = [-self.w / 2 + lv * dx for lv in range(top + 1)]
        self.gates = [(j, X[level[j]], y[(j, level[j])]) for j, (kind, _) in enumerate(self.nodes) if kind != "in"]
        self.gw, self.gh, self.wires, self.joints = gw, gh, [], []
        self.ends = {n: np.array([X[0], y[(self.by[n], 0)], 0]) for n in self.inputs} | {n: np.array([X[top], y[(n, top)], 0]) for n in self.outputs}
        pin = {}
        for j, gx, gy in self.gates:
            src = sorted(self.nodes[j][1], key=lambda i: -y[(i, level[j] - 1)])
            for k, i in enumerate(src):
                pin[(j, i)] = gy + (0.0 if len(src) == 1 else gh * 0.27 * (1 - 2 * k / (len(src) - 1)))
        for lv in range(top):
            jobs = []
            for i in {q[0]: 0 for q in cols[lv]}:
                goals = [(X[lv + 1] - gw / 2 + 0.16 * gw, pin[(e, i)]) if isinstance(e, int) else (X[lv + 1], y[(e, top)]) for l2, e in ends[i] if l2 == lv + 1]
                if any(l2 > lv + 1 for l2, _ in ends[i]):
                    goals.append((X[lv + 1] + (gw / 2 if lv + 1 < top else 0), y[(i, lv + 1)]))
                if goals:
                    jobs.append((i, y[(i, lv)], goals))
            bend = [j for j in jobs if any(abs(g[1] - j[1]) > 1e-6 for g in j[2])]
            # a net that goes up turns early if it starts high, one that goes down turns late: fewer crossings
            bend.sort(key=lambda j: (np.mean([g[1] for g in j[2]]) > j[1], j[1] if np.mean([g[1] for g in j[2]]) <= j[1] else -j[1]))
            a, b = X[lv] + (gw / 2 if lv else 0.35 * u), X[lv + 1] - (gw / 2 if lv + 1 < top else 0.35 * u)
            for i, y0, goals in jobs:
                x0 = X[lv] + (gw / 2 if level[i] == lv and lv else 0)
                cx = a + (b - a) * (bend.index((i, y0, goals)) + 1) / (len(bend) + 1) if (i, y0, goals) in bend else x0
                self.wires.append((i, (x0, y0), (cx, y0)))
                ys = [y0] + [g[1] for g in goals]
                if max(ys) - min(ys) > 1e-6:
                    self.wires += [(i, (cx, y0), (cx, t)) for t in (min(ys), max(ys)) if abs(t - y0) > 1e-6]
                self.wires += [(i, (cx, t), (gx, t)) for gx, t in goals]
                ways = {round(t, 6) for t in ys[1:]}
                if len(ways) > 1:
                    lo, hi = min(ys), max(ys)
                    self.joints += [(i, cx, t) for t in {round(v, 6) for v in ys} if lo + 1e-6 < t < hi - 1e-6 or t == round(y0, 6) and len(ways) > 1]

    # ---- signals
    def _next(self, values):
        self._known(values)
        self.states.append({**self.states[-1], **{k: int(v) for k, v in values.items()}})
        self.table.append(self._solve(self.states[-1]))
        return len(self.states) - 1

    @own_time
    def run(self, run_time=2.0, **values):
        """An animation: these inputs change, and the change runs through from left to right."""
        return self.k.to(self._next(values), run_time=run_time, rate_func=linear)

    def set(self, **values):
        self.k.set_value(self._next(values))
        return self

    def value(self, name):
        return self.table[int(round(self.k()))][self.by[name]]

    def point(self, name):
        """Where a name is on screen: an input, an output, or the gate that makes it."""
        p = self.ends.get(name)
        if p is None:
            p = next(np.array([x, y, 0]) for j, x, y in self.gates if j == self.by[name])
        return pt(apply(self.get("m"), np.array(p[:2])[None])[0])

    def _draw(self):
        k = min(max(self.k(), 0.0), len(self.states) - 1)
        j = min(int(k), max(len(self.states) - 2, 0))
        new, old, e = self.table[min(j + 1, len(self.states) - 1)], self.table[j], k - j
        front = -self.w / 2 + e * (self.w + 1e-6) if e < 1 else np.inf
        val = lambda i, x: new[i] if e > 0 and x <= front else old[i]
        segs = {0: [], 1: []}
        for i, a, b in self.wires:
            if a[0] < front < b[0]:
                m = (front, a[1])
                segs[new[i]].append((a, m))
                segs[old[i]].append((m, b))
            else:
                segs[val(i, a[0])].append((a, b))
        out = Group(*[Shape(Geom.multiline([np.array(x, float) for x in q]), color=[self.off, self.on][v], stroke_width=[3, 4.5][v]) for v, q in segs.items() if q])
        out.add(*[Dot((x, y, 0), radius=0.055 + 0.02 * val(i, x), color=[self.off, self.on][val(i, x)]) for i, x, y in self.joints])
        for i, x, y in self.gates:
            shapes, r = _outline(self.nodes[i][0], self.gw, self.gh)
            v = val(i, x)
            fill = interpolate_color(BLACK, self.on, 0.35) if v else "#0C0E10"
            for p, closed in shapes:
                out.add(Shape(Geom.line(p + [x, y], closed), color=self.line, stroke_width=2.5, fill_color=fill, fill_opacity=1 if closed else 0))
            if r:
                out.add(Circle(r, color=self.line, stroke_width=2.5, fill_color=BLACK, fill_opacity=1).move_to((x + self.gw / 2 - r, y, 0)))
        R = min(0.3, 0.3 * self.u)
        for n, p in self.ends.items():
            v = val(self.by[n], p[0])
            side = -1 if n in self.inputs else 1
            out.add(Circle(R, color=self.on if v else GREY_B, stroke_width=2.5, fill_color=interpolate_color(BLACK, self.on, 0.35) if v else BLACK, fill_opacity=1).move_to(p),
                    Text(str(v), font_size=95 * R, color=self.on if v else GREY_B).move_to(p))
            t = Text(n, font_size=self.fs, color=WHITE)
            out.add(t.move_to(p + [side * (R + 0.18 + t.get_width() / 2), 0, 0]))
        return out


def _check():
    from .mob import CLOCK
    from .scene import Scene
    CLOCK.scene = s = Scene("logic")
    adder = "s0 = a0 ^ b0; c = a0 & b0; t = a1 ^ b1; s1 = t ^ c; s2 = (a1 & b1) | (t & c)"
    g = Logic(adder, height=6)
    assert g.inputs == ["a0", "b0", "a1", "b1"] and g.outputs == ["s0", "s1", "s2"]
    for n in range(16):
        g.set(a0=n & 1, a1=n >> 1 & 1, b0=n >> 2 & 1, b1=n >> 3 & 1)
        assert g.value("s0") + 2 * g.value("s1") + 4 * g.value("s2") == n % 4 + n // 4, n
    boxes = [(x, y) for _, x, y in g.gates]
    assert all(abs(a[0] - b[0]) > g.gw or abs(a[1] - b[1]) >= g.gh for i, a in enumerate(boxes) for b in boxes[:i])
    h = Logic("out = nand(nand(a, nand(a, b)), nand(b, nand(a, b)))")          # four of one kind make an xor
    assert len(h.gates) == 4 and [h.set(a=a, b=b).value("out") for a in (0, 1) for b in (0, 1)] == [0, 1, 1, 0]
    assert len(Logic("y = a & b & c").gates) == 1 and Logic("y = not a or b").value("y") == 1
    s.add(g)
    s.play(g.run(a0=1, b0=1, a1=0, b1=0))
    assert s.t == 2.0
    for bad in ("a & b", "y = a + b", "y = a; y = b"):
        try:
            Logic(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    print("logic ok")


if __name__ == "__main__":
    from ltk import logic
    logic._check()
