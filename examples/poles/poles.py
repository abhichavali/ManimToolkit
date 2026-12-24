"""Two dots: why the behavior of a damped spring is a pair of points in the complex plane.

Open with: a strange object. A block draws its own motion, and two dots work it like handles: left, apart, and over a line, where the swings grow.
Aha: a dot is a motion that needs no push. The three arrows close, the hand opens, and the block, large, carries on without it.
The picture: the block, and over it three arrows tip to tail (stretch, drag, acceleration) whose sum is the push. The block is their shadow.
The wish: three costs that change differently are a mess, so I'd want a motion whose velocity and acceleration are scaled copies of itself.
Slow step: the three arrows for a complex s: at i, then the viewer says which way to drag s, then up a line where the push only points out or back.
Their doubt: "a block can't go round in a circle." It's the arrow's shadow, and shadows add when arrows do.
Example: mass 1, stiffness 1, friction 0.6. Not special: friction slides the dots along a circle, and stiffness makes the circle bigger.
Chain: two dots work this block, but why? / so hold it and ask what a motion costs / but on the ordinary line nothing is free / so let s turn /
  so close the arrows / so the handles are friction and stiffness, but what is friction below zero? / one over the push is a tent on two poles /
  so shaking is a walk past a pole, but what if it reached the path? / a bridge: 165 walkers drag its dots right, 37 dampers drag them left.
Sources: Wikipedia (dates, 7 cm, dampers, cost); Belykh et al. 2017 and 2021 (about 165 walkers; they act as negative friction). Damping <1% to 20%.
"""
from ltk import *
from ltk.anim import TrackTo
from ltk.geom import Geom

TITLE = "Two dots"
POS, VEL, KNOB, ACC, PUSH = BLUE, GREEN, YELLOW, PINK, RED
AIR = 0.6
ROOT = complex(-0.3, np.sqrt(0.91))
colors({"s": KNOB, R"\text{velocity}": VEL, R"\text{stretch}": POS, R"\text{acceleration}": ACC, R"\text{push}": PUSH})
cost = lambda s, b=AIR: abs(s * s + b * s + 1)          # the push, for a stretch of one
assert [round(cost(s), 2) for s in (-1, -0.3, 1j, -0.3 + 1j, ROOT)] == [1.4, 0.91, 0.6, 0.09, 0.0]
assert np.allclose([(z * z + AIR * z + 1) for z in (-0.3, -0.3 + 1j)], [0.91, -0.09])       # outward below, backward above, never sideways
LEFT_DOT, APART, OVER = complex(-0.7, np.sqrt(0.51)), complex(-0.3, 1.6), complex(0.1, np.sqrt(0.99))
assert np.allclose(np.abs([LEFT_DOT, OVER]), 1) and APART.real == ROOT.real                  # friction alone, twice, and stiffness alone


# ---------- the spring: x'' + b x' + x = push
def roots(b):
    d = np.sqrt(complex(b * b / 4 - 1))
    return -b / 2 + d, -b / 2 - d


def motion(r, t):
    """What a dot at r does to the block: the shadow of e^{rt}."""
    return np.exp(r * np.asarray(t, float)).real


# ---------- small builders
class Along(TrackTo):
    """Move a tracker along f(u), u from 0 to 1."""
    def run(self, sc, t0, T):
        self.mobs[0].key("v", t0, t0 + T, self.value(1.0), self.rate_func, self.value)


class Pan:
    """A complex plane whose center, scale, range and openness (0 = just the ordinary line) are all trackers."""
    def __init__(self, c, u, x=(-1.4, 1.4), y=1.15, open=1.0, im=False):
        self.c, self.u, self.o = ValueTracker(complex(*c)), ValueTracker(u), ValueTracker(open)
        self.x0, self.x1, self.y, self.im = ValueTracker(x[0]), ValueTracker(x[1]), ValueTracker(y), im
        self.grid, self.axis = live(self._grid), live(self._axis)

    def p(self, z):
        w = self.c() + self.u() * z
        return np.array([w.real, w.imag, 0.0])

    def to(self, c, u, x=None, y=None, **kw):
        more = [] if x is None else [self.x0.to(x[0], **kw), self.x1.to(x[1], **kw)]
        return [self.c.to(complex(*c), **kw), self.u.to(u, **kw)] + more + ([] if y is None else [self.y.to(y, **kw)])

    def _grid(self):
        h, a, b = self.y() * self.o(), self.x0(), self.x1()
        if h < 1e-3:
            return Dot(self.p(0), radius=0.001, opacity=0)
        seg = lambda z, w: [self.p(z), self.p(w)]
        xs = [k / 2 for k in range(int(np.ceil(a * 2)), int(np.floor(b * 2)) + 1) if k]
        ys = [k / 2 for k in range(-8, 9) if k and abs(k / 2) <= h]
        lines = [seg(complex(x, -h), complex(x, h)) for x in xs] + [seg(complex(a, y), complex(b, y)) for y in ys]
        return Group(Shape(Geom.multiline(lines), color=GREY_D, stroke_width=1, opacity=0.75),
                     Shape(Geom.line(seg(complex(0, -h), complex(0, h))), color=GREY_B, stroke_width=1.5))

    def _axis(self):
        t, ks = 0.07 / self.u(), [k for k in (-1, 0, 1) if self.x0() <= k <= self.x1()]
        ticks = [[self.p(complex(k, -t)), self.p(complex(k, t))] for k in ks]
        g = Group(Shape(Geom.multiline([[self.p(self.x0()), self.p(self.x1())]] + ticks), color=GREY_B, stroke_width=1.5),
                  *[Tex(str(k), font_size=40, color=GREY_B).move_to(self.p(k) + 0.38 * DOWN + (0.3 * LEFT if k < 0 else 0.22 * LEFT if k == 0 else 0)).set_backstroke(BLACK, 5)
                    for k in ks])
        if self.im and self.o() * self.y() >= 1:
            g.add(*[Tex(k, font_size=40, color=GREY_B).move_to(self.p(v) + 0.42 * RIGHT + 0.24 * v.imag * UP).set_backstroke(BLACK, 5) for k, v in (("i", 1j), ("-i", -1j))])
        return g


def arrow(pan, a, b, color, thickness=3.6, **kw):
    """A full-length arrow in a plane, a() to b(), both complex. Too short to see: nothing."""
    def f():
        p, q = pan.p(a()), pan.p(b())
        if np.linalg.norm(q - p) < 0.03:
            return Dot(p, radius=0.001, opacity=0)
        return Arrow(p, q, buff=0, thickness=thickness, color=color, **kw)
    return live(f)


def spot(pan, z, color, r=0.09):
    return live(lambda: Dot(pan.p(z()), radius=r, color=color))


def coil(x0, x1, y, n=9, amp=0.15):
    a = np.linspace(0, 1, 200)
    e = np.clip(np.minimum(a, 1 - a) / 0.08, 0, 1)
    return Polyline(np.stack([x0 + (x1 - x0) * a, y + amp * e * np.sin(TAU * n * a)], 1), color=GREY_B, stroke_width=2)


BIG = 1.6                                                # the block, when it's what we're looking at


def rig(o, u, x, wall=2.75, size=BIG):
    """Wall, spring, track and block. o() is where the rest line meets the track (complex); x() is the displacement."""
    def f():
        cx, cy, k = o().real, o().imag, u() if callable(u) else u
        bx, h = cx + k * x(), 0.3 * size
        return Group(Line((cx - wall, cy), (cx - wall, cy + 2.4 * h), color=GREY_B, stroke_width=4),
                     Line((cx - wall, cy), (cx + k + h + 0.1, cy), color=GREY_C, stroke_width=1.5),
                     coil(cx - wall, bx - h, cy + h, amp=0.13 * size),
                     Rectangle(2 * h, 1.88 * h, 0.05 * size, color=POS, stroke_width=0, fill_opacity=1).move_to((bx, cy + h)))
    return live(f)


def held(o, u, x, on=lambda: 1.0, size=BIG):
    """Your hand on the block: a red frame, which opens and fades as on() goes to 0."""
    return live(lambda: RoundedRectangle(0.6 * size + 0.24 + 0.7 * (1 - on()), 0.56 * size + 0.24 + 0.7 * (1 - on()), 0.14, color=PUSH, stroke_width=4.5, opacity=on())
                .move_to((o().real + (u() if callable(u) else u) * x(), o().imag + 0.3 * size)))


def paper(cx, top, w, h):
    return Rectangle(w, h, color=GREY_D, stroke_width=1, fill_color="#131313", fill_opacity=1).move_to((cx, top - h / 2))


def rest(cx, y0, y1):
    return DashedLine((cx, y0), (cx, y1), color=GREY_B, stroke_width=1.2, dash_length=0.08)


HOME = dict(c=(4.0, 0.1), u=1.9, x=(-1.5, 1.0), y=1.75)  # the plane of the opening
FIRST, SPAN = -3.6 + 2.45j, 1.7                          # where the block is in the opening, and one unit of stretch


class Bench:
    """The opening: a block drawing its own motion on paper that slides by, and the two dots that seem to work it."""
    def __init__(self, T=0.0):
        self.T, self.r, self.A = ValueTracker(T), ValueTracker(ROOT), ValueTracker(1.0)
        self.back, self.start, self.ghost = ValueTracker(0.0), ValueTracker(1.0), ValueTracker(0.0)       # back = 1: pulled back to start
        self.o = ValueTracker(FIRST)
        self.R = Pan(**HOME, im=True)
        self.x = lambda: float((1 - self.back()) * self.A() * motion(self.r(), self.T()) + self.back() * self.start())
        self.rig = rig(self.o, SPAN, self.x)
        self.paper, self.rest = paper(-3.6, 2.35, 5.3, 6.0), rest(-3.6, 3.4, -3.6)
        self.ink = live(lambda: self._ink(self.r(), self.A(), POS, 3.5, 1 - self.back()))
        self.old = live(lambda: self._ink(ROOT, 1.0, GREY_B, 2, 0.6 * self.ghost() * (1 - self.back())))
        self.dots = [spot(self.R, self.r, KNOB, 0.14), spot(self.R, lambda: self.r().conjugate(), KNOB, 0.14)]

    def _ink(self, r, A, color, width, opacity):
        T = self.T()
        t = np.linspace(max(0, T - 17.4), max(T, 1e-3), 500)
        return Shape(Geom.line(np.stack([self.o().real + SPAN * A * motion(r, t), self.o().imag - 0.12 - 0.33 * (T - t)], 1)), color=color, stroke_width=width, opacity=opacity)

    def again(self, s, r, A=1.0, ghost=1.0):
        """Move the dots, pull the block back, and let it go once more."""
        self.start.set_value(A)
        s.play(self.r.to(r), self.back.to(1), run_time=0.8)
        self.T.set_value(0), self.A.set_value(A), self.back.set_value(0), self.ghost.set_value(ghost)


HAND = dict(o=-3.0 - 3.55j, u=2.2)                       # where the block is while you hold it
LINE_L, LINE_R = dict(c=(-3.0, -0.75), u=2.2), dict(c=(4.55, -2.3), u=1.5)
WIDE_L, WIDE_R = dict(c=(-2.8, 0.75), u=2.6), dict(c=(4.55, -0.95), u=1.55)
LAW = dict(line=(0, 3.5), wide=(4.25, 3.45))


def sum_law(wide=False):
    """push = (1 + b s + s^2) stretch, in the colors of the three arrows."""
    eq = Tex(R"\text{push} = (1 + b s + s^2) \cdot \text{stretch}", font_size=40 if wide else 48).move_to((*LAW["wide" if wide else "line"], 0))
    eq["1"].set_color(POS); eq["b s"].set_color(VEL); eq["s^2"].set_color(ACC)
    return eq


class Hand:
    """The stage for the sum: arrows on the left, the block that is their shadow underneath, s on the right."""
    def __init__(self, k, open=1.0):
        a, b = [WIDE_L, WIDE_R] if open else [LINE_L, LINE_R]
        self.L, self.R = Pan(**a, open=open), Pan(**b, x=(-1.35, 1.2), y=1.2, open=open, im=True)
        self.K, self.t, self.B = ValueTracker(k), ValueTracker(0.0), ValueTracker(AIR)
        self.o, self.u = ValueTracker(complex(a["c"][0], HAND["o"].imag)), ValueTracker(a["u"])
        self.E = lambda: np.exp(self.K() * self.t())
        self.x = lambda: self.E().real
        self.knob = spot(self.R, self.K, KNOB, 0.14)
        self.rig = rig(self.o, self.u, self.x, wall=3.4)
        self.tag = live(lambda: Tex("s", font_size=56).move_to(self.R.p(complex(self.R.x1(), self.R.y() * self.R.o())) + 0.4 * UP + 0.1 * LEFT))
        E, K, B = self.E, self.K, self.B
        self.tips = [lambda: 0j, E, lambda: E() * (1 + B() * K()), lambda: E() * (1 + B() * K() + K() ** 2)]
        self.blue, self.green, self.pink = [arrow(self.L, a, b, c, 4.5) for a, b, c in zip(self.tips, self.tips[1:], (POS, VEL, ACC))]
        self.red = arrow(self.L, self.tips[0], self.tips[3], PUSH, 6.5)
        self.shove = live(lambda: self._shove())
        self.drop = live(lambda: DashedLine(self.L.p(E()), self.top(E()), color=GREY_A, stroke_width=1.8))
        self.stage = [self.L.grid, self.R.grid, self.L.axis, self.R.axis, self.knob, self.tag]

    def top(self, w, y=0.0):
        """The point just above the block's track that is right under w."""
        return np.array([self.L.p(w)[0], self.o().imag + 0.62 * BIG + y, 0])

    def _shove(self):
        q = self.tips[3]().real * self.u()
        a = np.array([self.o().real + self.u() * self.x(), self.o().imag + 0.3 * BIG, 0])
        return Dot(a, radius=0.001, opacity=0) if abs(q) < 0.12 else Arrow(a, a + q * RIGHT, buff=0, thickness=7, color=PUSH)

    def readout(self):
        return live(lambda: Tex(R"\text{push} = %.2f" % cost(self.K(), self.B()), font_size=64).move_to((3.0, 2.35), LEFT))

    def where(self):
        """s in numbers, under its plane."""
        return live(lambda: Tex(R"s = %.2f %s %.2f\,i" % (self.K().real + 0.0, "+" if self.K().imag >= 0 else "-", abs(self.K().imag)), font_size=48).move_to((4.45, -3.5)))


# ---------- scenes
@scene(title="Two dots")
def handles(s):
    k = Bench()
    T, R, d = k.T, k.R, k.dots
    s.frame.scale(0.86).move_to((-3.6, 0.35, 0))         # the block alone, in the middle; the plane makes room for itself
    s.add(k.paper, k.rest, k.old, k.ink, k.rig)
    with s.say("Here's a block on a spring, drawing its own motion on paper that slides by underneath. And here are two yellow dots that it always seems to obey.") as b:
        s.play(T.to(10.5), run_time=b.to("underneath"), rate_func=linear)
        s.play(T.to(17), s.frame.animate(run_time=1.6).reset(), FadeIn(R.grid, run_time=1.6), FadeIn(R.axis, run_time=1.6),
               LaggedStart(*[GrowFromCenter(m) for m in d], lag_ratio=0.4, time_span=(1.2, 2.4)), run_time=b.to() + 0.3, rate_func=linear)
    with s.say("Slide them to the left, and the swinging dies out sooner. Pull them apart, and the block swings faster. "
               "And if you drag them to the right, over this upright line, every swing comes out wider than the one before.") as b:
        b("Slide"); k.again(s, LEFT_DOT); s.play(T.to(9), run_time=b.to("sooner") + 0.4, rate_func=linear)
        b.then("Pull"); k.again(s, APART); s.play(T.to(9), run_time=b.to("faster") + 0.4, rate_func=linear)
        b.then("drag"); k.again(s, OVER, 0.2, 0.0)
        s.play(T.to(16.9), ShowPassingFlash(Line(R.p(-1.75j), R.p(1.75j), color=WHITE, stroke_width=7), time_span=(0.6, 2.2)), run_time=b.to() + 0.4, rate_func=linear)
    ends = R.p(-1.5), R.p(1.0)
    across, up = Line(*ends, color=WHITE, stroke_width=6), Line(R.p(-1.75j), R.p(1.75j), color=KNOB, stroke_width=6)
    root = Tex(R"i = \sqrt{-1}", font_size=60, t2c={"i": KNOB}).move_to(R.p(-0.72 + 0.46j)).set_backstroke(BLACK, 8)
    with s.say("It's an odd map for a block to care about. Across are the ordinary numbers, but going up we're counting in multiples of i, the square root of minus one.") as b:
        k.again(s, ROOT, 1.0, 0.0)
        s.play(T.to(17), ShowPassingFlash(across, time_span=(b.to("Across") - 0.4, b.to("ordinary") + 0.6)), ShowPassingFlash(up, time_span=(b.to("but going") - 0.2, b.to("counting") + 1.0)),
               Write(root, time_span=(b.to("multiples of") + 0.4, b.to("square"))), run_time=b.to() + 0.2, rate_func=linear)
    s.say("So what is a dot, that a block you could put in your pocket should listen to it?",
          {"^": FadeOut(root),
           "what is a dot": LaggedStart(*[CircleIndicate(m, color=WHITE) for m in d], lag_ratio=0.25),
           "a block": Indicate(k.rig, scale_factor=1.06)}, hold=0.3)
    s.play(*[FadeOut(m) for m in (R.grid, R.axis, *d, k.ink, k.paper, k.rest)], run_time=0.6)


ROWS = [2.35, 1.6, 0.85, 0.1]                            # the lanes of the sum, while everything is on one line


@scene(title="What a motion costs")
def push(s):
    h = Hand(-1 + 0j, open=0.0)
    M, q = ValueTracker(0.0), lambda: max(0.0, 1.45 * (now() - 1.3))
    h.o.set_value(FIRST), h.u.set_value(SPAN)

    def free(w):                                         # an arbitrary motion, for the hand to force
        return 0.85 * min(1, w / 1.5) ** 3 * (0.62 * np.sin(1.1 * w) + 0.2 * np.sin(2.3 * w))

    def parts():
        w, d, m = q(), 1e-3, M()
        a, b, c = free(w), free(w + d), free(w - d)
        E, k = h.E().real, h.K().real
        wild, tame = np.array([a, AIR * (b - c) / 2 / d, (b - 2 * a + c) / d / d]), E * np.array([1, AIR * k, k * k])
        return (1 - m) * wild + m * tame
    x = lambda: float(parts()[0])
    blk, grip = rig(h.o, h.u, x), held(h.o, h.u, x)
    s.add(blk)
    X_ = lambda v, y: np.array([h.L.p(v)[0], y, 0])

    def lane(i):
        def f():
            p = parts()
            a, b = (0, p.sum()) if i == 3 else (p[:i].sum(), p[:i + 1].sum())
            A, Z = X_(a, ROWS[i]), X_(b, ROWS[i])
            return Dot(A, radius=0.001, opacity=0) if abs(b - a) < 0.02 else Arrow(A, Z, buff=0, thickness=7 if i == 3 else 5, color=(POS, VEL, ACC, PUSH)[i])
        return live(f)
    lanes = [lane(i) for i in range(4)]
    guides = live(lambda: Group(*[DashedLine(X_(v, y), X_(v, y - 0.75), color=GREY_B, stroke_width=1.5, dash_length=0.07) for v, y in zip(np.cumsum(parts()), ROWS)]))
    zero = Line((-3.0, 2.75, 0), (-3.0, -0.3, 0), color=GREY_C, stroke_width=1.5)

    def shove_():
        a, w = np.array([h.o().real + h.u() * x(), h.o().imag + 0.3 * BIG, 0]), parts().sum() * h.u()
        return Dot(a, radius=0.001, opacity=0) if abs(w) < 0.12 else Arrow(a, a + w * RIGHT, buff=0, thickness=7, color=PUSH)
    shove = live(shove_)
    law = Tex(R"\text{push} = \text{stretch} + b \cdot \text{velocity} + \text{acceleration}", font_size=48).move_to(3.5 * UP)
    names = [Tex(R"\text{%s}" % n, font_size=44).move_to((1.0, y, 0), LEFT) for n, y in zip(("stretch", "drag", "acceleration", "push"), ROWS)]
    names[1].set_color(VEL)
    s.say("To find out, imagine taking hold of the block. Now you can make it do anything you like, if you push hard enough.",
          {"taking hold": FadeIn(grip, scale=1.4),
           "you can": [h.o.to(HAND["o"], run_time=1.2), h.u.to(HAND["u"], run_time=1.2), s.frame.animate(run_time=1.2).scale(0.62).move_to((-2.6, -2.6, 0))],
           "anything": FadeIn(shove)})
    with s.say("Part of your push stretches the spring, part of it fights the drag, which grows with the velocity, and the rest changes the block's speed, so that's the acceleration.") as b:
        s.play(s.frame.animate.reset(), FadeIn(law[R"\text{push} ="]), FadeIn(zero), run_time=0.9)
        b.then("stretches"); s.play(GrowArrow(lanes[0]), FadeIn(names[0]), FadeIn(law[R"\text{stretch}"], 0.2 * UP), run_time=0.7)
        b("drag"); s.play(FadeIn(lanes[1]), FadeIn(names[1]), run_time=0.7)
        b("velocity"); s.play(FadeIn(law[R"+ b \cdot \text{velocity}"], 0.2 * UP), run_time=0.6)
        b("changes"); s.play(FadeIn(lanes[2]), FadeIn(names[2]), run_time=0.7)
        b("acceleration"); s.play(FadeIn(law[R"+ \text{acceleration}"], 0.2 * UP), run_time=0.6)
    given = Tex(R"\text{mass} = 1 \quad \text{stiffness} = 1 \quad b = 0.6", font_size=40).move_to((3.7, -1.2))
    s.say("With mass and stiffness one, and friction b at point six, you just add the three up.",
          {"mass": FadeIn(given[R"\text{mass} = 1"]), "stiffness": FadeIn(given[R"\text{stiffness} = 1"]), "friction": FadeIn(given["b = 0.6"]),
           "add the": [FadeIn(lanes[3]), FadeIn(names[3]), FadeIn(guides)]})
    law2 = sum_law()
    XS = (1.4, 3.65, 6.1)
    est = [Tex(t, font_size=64).move_to((x_, -1.7, 0)) for t, x_ in zip(("e^{st}", R"s\,e^{st}", "s^2 e^{st}"), XS)]
    hop = [Arrow((a, -1.75, 0), (b_, -1.75, 0), buff=0, color=GREY_B, thickness=2.5) for a, b_ in ((1.95, 2.9), (4.4, 5.25))]
    s.say("Three costs, all changing differently, is a mess, because at every moment you'd be adding them up again. What would really help is a motion whose velocity and acceleration are just scaled copies of itself. "
          "Is there one? [pause 0.9]",
          {"Three costs": FadeOut(given),
           "all changing": LaggedStart(*[Indicate(l, scale_factor=1.12, color=c) for l, c in zip(lanes, (POS, VEL, ACC))], lag_ratio=0.25),
           "scaled copies": LaggedStart(Indicate(law[R"\text{velocity}"], scale_factor=1.15, color=VEL), Indicate(law[R"\text{acceleration}"], scale_factor=1.15, color=ACC), lag_ratio=0.3)})
    s.say("You've met it: e to the s t, where each derivative brings down another s.",
          {"e to the": Write(est[0], run_time=0.8),
           "derivative": [GrowArrow(hop[0]), TransformFromCopy(est[0], est[1])],
           "another s": [GrowArrow(hop[1]), TransformFromCopy(est[1], est[2])],
           "$": TransformMatchingTex(law, law2, run_time=1.2)})
    coef = [live(lambda i=i: Tex(f"{(1, AIR * h.K().real, h.K().real ** 2, 1 + AIR * h.K().real + h.K().real ** 2)[i]:.2f}", font_size=48, color=(POS, VEL, ACC, PUSH)[i]).move_to((5.9, ROWS[i], 0), RIGHT))
            for i in range(4)]
    with s.say("Try s at minus one, where the block slides home. The stretch costs one. The velocity is minus the stretch, so the drag is point six the other way, "
               "and minus one squared puts one more on for the acceleration.") as b:
        s.play(M.to(1), FadeOut(Group(*est[1:], *hop)), est[0].animate.scale(0.7).move_to((3.3, -1.35)),
               FadeIn(h.R.axis), GrowFromCenter(h.knob), FadeIn(h.tag), FadeIn(h.L.axis), run_time=1.0)
        s.play(CircleIndicate(h.knob, color=WHITE), run_time=0.8)
        b("stretch costs"); s.play(FadeIn(coef[0]), Indicate(lanes[0], color=POS, scale_factor=1.06), run_time=0.7)
        b("drag is"); s.play(FadeIn(coef[1]), Indicate(lanes[1], color=VEL, scale_factor=1.1), run_time=0.7)
        b("minus one squared"); s.play(FadeIn(coef[2]), Indicate(lanes[2], color=ACC, scale_factor=1.06), run_time=0.7)
    with s.say("That's one point four times the stretch, all the way home. If this total ever came to zero, you'd be holding a block that didn't need you.") as b:
        s.play(FadeIn(coef[3], scale=1.4), Indicate(lanes[3], color=PUSH, scale_factor=1.06), run_time=0.7)
        b("all the"); s.play(h.t.to(3.2), run_time=b.to("home") + 0.3, rate_func=linear)
        b.then("total"); s.play(Indicate(coef[3], color=PUSH, scale_factor=1.4), run_time=0.9)
    s.say("But as s slides along this line, the lowest it gets is point nine one. A spring left alone swings from side to side, and e to an ordinary number never changes sign.",
          h.t.to(0, run_time=0.6),
          {"slides -> along this line": h.K.to(0.25 + 0j),
           "lowest -> nine one": h.K.to(-0.3 + 0j),
           "A spring": Flash(coef[3], color=PUSH, flash_radius=0.7),
           "e to an": [Indicate(est[0], scale_factor=1.2), h.t.to(9, run_time=2.4, rate_func=linear)]})
    s.play(FadeOut(Group(*lanes, guides, zero, *names, *coef, est[0], shove, grip, blk)), h.t.to(0), run_time=0.6)


@scene(title="A block's shadow")
def shadow(s):
    h = Hand(-0.3 + 0j, open=0.0)
    L, K, t = h.L, h.K, h.t
    z, law = h.E, sum_law()
    s.add(*h.stage, law)
    trail = live(lambda: Polyline([L.p(w) for w in np.exp(1j * np.linspace(0, min(max(t(), 1e-3), TAU), 200))], color=POS, stroke_width=2.5, opacity=0.6))
    step = arrow(L, z, lambda: z() * (1 + 0.6j), VEL, 4.5)

    def corner():
        p, a = z(), 0.12
        return Polyline([L.p(p * (1 - a)), L.p(p * (1 - a + 1j * a)), L.p(p * (1 + 1j * a))], color=WHITE, stroke_width=2)
    mark = live(corner)
    tip = Tex("e^{it}", font_size=60, t2c={"i": KNOB}).move_to((0.4, 1.35, 0)).set_backstroke(BLACK, 6)
    with s.say("An ordinary number can only stretch things or flip them. Multiplying by i turns them, by a quarter turn. "
               "So if s is i, the velocity is i times this arrow, always at right angles to it, and an arrow that only ever steps sideways goes round in a circle.") as b:
        pulled = ValueTracker(1.0 + 0j)
        a0 = arrow(L, lambda: 0j, pulled, POS, 4.5)
        s.play(GrowArrow(a0), *L.to(**WIDE_L), *h.R.to(**WIDE_R), h.o.to(complex(WIDE_L["c"][0], HAND["o"].imag)), h.u.to(WIDE_L["u"]), L.o.to(1), h.R.o.to(1),
               law.animate.scale(40 / 48).move_to((*LAW["wide"], 0)).set_opacity(0.35), run_time=1.6)
        s.play(pulled.to(1.3 + 0j), run_time=0.5)
        s.play(pulled.to(-1 + 0j), run_time=0.7)
        b.then("Multiplying"); s.play(pulled.to(1 + 0j), run_time=0.6)
        s.add(h.blue), s.remove(a0)
        b.then("quarter"); s.play(TransformFromCopy(h.blue, step), FadeIn(mark), run_time=0.8)
        b.then("if s is"); s.play(K.to(1j), FadeIn(tip), run_time=0.8)
        b.then("velocity"); s.play(Indicate(step, color=VEL, scale_factor=1.15), run_time=0.7)
        s.play(FadeOut(tip), run_time=0.3)
        s.add(trail, h.blue, step, mark)
        s.play(t.to(TAU + PI / 3), run_time=b.to() + 1.2, rate_func=linear)
    bar = lambda a, b_, c, y: live(lambda: Line(h.top(a(), y), h.top(b_(), y), color=c, stroke_width=9))
    b1, b2 = bar(lambda: 0, z, POS, 0.32), bar(z, lambda: z() * (1 + 0.6j), VEL, 0.12)
    drop2 = live(lambda: DashedLine(L.p(z() * (1 + 0.6j)), h.top(z() * (1 + 0.6j)), color=GREY_A, stroke_width=1.8))
    with s.say("A block can't do that, of course, but look at the arrow's shadow on the track below. It goes from side to side, like a block on a spring. "
               "And we can add with arrows, because when they line up tip to tail, their shadows do too.") as b:
        s.play(FadeOut(Group(step, mark)), run_time=0.4)
        b("look at"); s.play(ShowCreation(h.drop), FadeIn(h.rig), run_time=0.8)
        s.play(t.to(2 * TAU + PI / 3), run_time=b.to("with arrows"), rate_func=linear)
        b.then("they line up"); s.play(GrowArrow(step), run_time=0.6)
        b.then("their shadows"); s.play(FadeIn(drop2), run_time=0.2)
        s.play(ShowCreation(b1), run_time=0.4); s.play(ShowCreation(b2), run_time=0.4)
    s.play(t.to(2 * TAU + 0.72 * PI), run_time=2.2)
    s.play(FadeOut(Group(step, drop2, b1, b2, trail)), t.to(3 * TAU), law.animate.set_opacity(1), run_time=1.0)


@scene(title="Three arrows")
def arrows(s):
    h = Hand(1j)
    L, R, K, t = h.L, h.R, h.K, h.t
    law, on = sum_law(wide=True), ValueTracker(1.0)
    s.add(*h.stage, law, h.drop, h.blue, h.rig)
    grip, read, where = held(h.o, h.u, h.x, on), h.readout(), h.where()
    tag = lambda tex, w, d, c: Tex(tex, font_size=48, color=c).set_color(c).move_to(L.p(w) + d).set_backstroke(BLACK, 6)
    n1, n2, n3 = tag("1", 0.6, 0.36 * DOWN, POS), tag("0.6\\,i", 1 + 0.3j, 0.62 * RIGHT, VEL), tag(R"i \cdot i = -1", 0.55 + 0.6j, 0.42 * UP, ACC)
    s.say("So put s at i, and add up the push again. The stretch is one, to the right. The drag is point six times i, so it points up, and the acceleration is i times i, or minus one, straight back.",
          FadeIn(grip),
          {"s at i": [CircleIndicate(h.knob, color=WHITE), FadeIn(where)],
           "stretch": [Indicate(h.blue, color=POS, scale_factor=1.06), FadeIn(n1), Indicate(law["1"], scale_factor=1.4)],
           "drag": Indicate(law["b s"], scale_factor=1.3),
           "points up": [GrowArrow(h.green), FadeIn(n2)],
           "i times i": [GrowArrow(h.pink), FadeIn(n3), Indicate(law["s^2"], scale_factor=1.3)]})
    s.add(h.shove)
    with s.say("The stretch and the acceleration have cancelled. In other words, the spring turns the block around by itself, and all that's left for you to pay for is the friction.") as b:
        s.play(GrowArrow(h.red), FadeIn(read), run_time=0.8)
        b.then("cancelled"); s.play(Indicate(h.blue, color=POS, scale_factor=1.12), Indicate(h.pink, color=ACC, scale_factor=1.12), run_time=0.8)
        s.play(FadeOut(Group(n1, n2, n3)), run_time=0.3)
        s.play(t.to(TAU), run_time=b.to() + 0.6, rate_func=linear)
    s.play(t.to(0), run_time=0.01)
    s.say("To make this red arrow shorter, the only thing we can move is s. Which way would you take it?",
          {"red arrow": Indicate(h.red, color=PUSH, scale_factor=1.15), "move is s": CircleIndicate(h.knob, color=WHITE)})
    s.checkpoint("which-way", "The red arrow is the push that's left. The only thing you can move is s. Which way would you drag it to make the push smaller, and why?")
    s.wait(3.2)
    s.say("To the right, it grows. To the left it shrinks, and that makes sense, because if nobody pays for the friction, the swings have to get smaller. "
          "At point three to the left it's down to point oh nine, and it points straight back.",
          {"right -> grows": K.to(0.2 + 1j),
           "To the left -> makes sense": K.to(-0.15 + 1j),
           "the swings -> three to the left": K.to(-0.3 + 1j),
           "point oh nine": CircleIndicate(read, color=PUSH),
           "straight back": Indicate(h.red, color=PUSH, scale_factor=1.6)})
    path = live(lambda: DashedLine(R.p(-0.3), R.p(-0.3 + 1j), color=WHITE, stroke_width=2, dash_length=0.08))
    note = lambda tex, z, d: Tex(tex, font_size=40, color=PUSH).set_color(PUSH).move_to(R.p(z) + d, RIGHT).set_backstroke(BLACK, 6)
    back, out = note(R"\leftarrow 0.09", -0.3 + 1j, 0.25 * LEFT), note(R"0.91 \rightarrow", -0.3, 0.25 * LEFT + 0.36 * UP)
    with s.say("Along this line, the push only ever points out or back. We've met the bottom of it before, where you had to push outward, with point nine one. "
               "Up here you're holding the block back, just a little. So somewhere on the way up, you have to be doing neither.") as b:
        s.play(FadeIn(back), ShowCreation(path), run_time=0.8)
        s.play(K.to(-0.3 + 0j), run_time=b.to("bottom"))
        b.then("outward"); s.play(Indicate(h.shove, color=PUSH, scale_factor=1.12), run_time=0.7)
        b.then("point nine"); s.play(FadeIn(out), run_time=0.5)
        b("Up here"); s.play(Indicate(back, color=PUSH, scale_factor=1.3), run_time=0.9)
        b("somewhere"); s.play(K.to(ROOT), run_time=b.to() + 1.4, rate_func=rush_from)
    s.play(Flash(L.p(0), color=WHITE, flash_radius=0.45), run_time=0.8)
    s.wait(0.5)
    spiral = live(lambda: Polyline([L.p(w) for w in np.exp(K() * np.linspace(0, max(t(), 1e-3), 300))], color=POS, stroke_width=2, opacity=0.55))
    aside = Group(R.grid, R.axis, h.knob, h.tag, path, back, out, law, where)
    s.add(spiral, h.drop, h.blue, h.green, h.pink)
    s.play(FadeOut(aside), read.animate.set_opacity(0), s.frame.animate.scale(0.9).move_to((-2.6, -0.38, 0)), run_time=1.0)
    with s.say("Now let go. [pause 1.2] The block carries on just as it was, because your hand had already stopped doing anything.") as b:
        s.play(t.to(0.9), run_time=max(b.to("let go"), 0.6) + 0.2, rate_func=lambda v: v * v * (1.5 - 0.5 * v))
        end = 0.9 + 0.8 * (b.to() + 0.1)
        s.play(t.to(end), on.to(0, time_span=(0, 0.8)), run_time=b.to() + 0.1, rate_func=linear)
    s.play(t.to(end + 0.8 * 2.6), run_time=2.6, rate_func=linear)
    twin = spot(R, lambda: K().conjugate(), KNOB, 0.14)
    ghost = arrow(L, lambda: 0, lambda: h.E().conjugate(), POS, 4.5)
    ring = lambda z: Circle(0.27, arc_center=R.p(z), color=WHITE, stroke_width=2.5)
    r1, r2 = ring(ROOT), ring(ROOT.conjugate())
    with s.say("And s has landed on one of our yellow dots. That's what a dot is: a motion the block can keep up on its own. "
               "The other dot is an arrow that goes round the other way, with the same shadow.") as b:
        s.play(s.frame.animate.reset(), FadeIn(Group(R.grid, R.axis, h.knob, h.tag, law, where)), FadeOut(spiral), run_time=0.9)
        b.then("yellow"); s.play(GrowFromCenter(r1), run_time=0.6)
        b.then("That's what"); s.play(t.to(0), run_time=0.5)
        s.play(t.to(7), run_time=b.to("its own") + 0.2, rate_func=linear)
        s.play(FadeOut(Group(h.green, h.pink)), t.to(0), run_time=0.5)
        b.then("other dot"); s.play(GrowFromCenter(twin), GrowArrow(ghost), run_time=0.6)
        s.play(t.to(7), run_time=b.to() + 1.2, rate_func=linear)
    s.play(FadeOut(Group(ghost, h.blue, h.drop, h.rig, L.grid, L.axis, law, where, r1, h.tag)),
           *R.to(**HOME), run_time=1.0)


@scene(title="Two, and no more")
def two(s):
    k = Bench(T=17)
    R, r, A = k.R, k.r, k.A
    s.add(R.grid, R.axis, *k.dots)
    s.play(FadeIn(Group(k.paper, k.rest, k.ink, k.rig)), run_time=0.6)
    fr = live(lambda: Tex(R"\text{friction } %.1f" % (-2 * r().real + 0.0), font_size=48, color=VEL).move_to((0.95, -3.62), LEFT))
    st = live(lambda: Tex(R"\text{stiffness } %.1f" % abs(r()) ** 2, font_size=48, color=POS).move_to((4.45, -3.62), LEFT))
    slide = lambda a, b_, **kw: Along(r, lambda q: roots(a + (b_ - a) * q)[0] if a + (b_ - a) * q < 2 else -1 + 0j, **kw)
    s.say("Now the handles make sense. Sliding the dots left adds friction, and pulling them apart fits a stiffer spring. "
          "Dragging them over the line would take friction below zero, and for that we need something stranger than a spring.",
          {"handles": [FadeIn(fr), FadeIn(st)],
           "Sliding -> friction": slide(0.6, 1.4),
           "and pulling": r.to(ROOT, run_time=0.6),
           "apart -> stiffer spring": r.to(APART),
           "Dragging": [r.to(ROOT, run_time=0.6)],
           "over -> below zero": [r.to(OVER), A.to(0.2)]})
    quad = Tex("s^2 + b s + 1 = 0", font_size=60).move_to((4.0, 3.35, 0))
    quad["s^2"].set_color(ACC); quad["b s"].set_color(VEL); quad["1"].set_color(POS)
    s.say("In letters, we've been solving s squared plus b s plus one equals zero, a quadratic, so there are two of these dots and no more. "
          "With enough friction they meet on the ordinary line, and the block stops ringing and just slides home.",
          [r.to(ROOT), A.to(1), *R.to(HOME["c"], HOME["u"], y=1.3), FadeOut(st)],
          {"s squared": FadeIn(quad["s^2"]), "b s": FadeIn(quad["+ b s"]), "plus one": FadeIn(quad["+ 1"][0]), "equals": FadeIn(quad["= 0"]),
           "two of these": LaggedStart(*[CircleIndicate(d, color=WHITE) for d in k.dots], lag_ratio=0.3),
           "enough friction -> ordinary line": slide(0.6, 2.0)})
    s.wait(0.8)
    s.clear()


# ---------- the tent: over every s, one over the push
FLOOR = dict(c=(0, 0), u=1.6, x=(-2.0, 1.2), y=2.2)
OPEN = dict(theta=-32 * DEG, phi=64 * DEG, zoom=1.1, center=(0.0, 0.0, 1.35))


def crowd(a, b, near):
    """[0, 1] -> [a, b] with the samples crowded around some values, so the spires stay sharp."""
    g = np.linspace(a, b, 4000)
    d = np.cumsum(1 + sum(9 / (1 + ((g - m) / 0.07) ** 2) for m in near))
    return lambda q: np.interp(q, (d - d[0]) / (d[-1] - d[0]), g)


RAMP = np.array([[int(k[i:i + 2], 16) / 255 for i in (1, 3, 5)] for k in ("#0E2E2B", "#2C6F68", "#5CD0B3", "#C6F2E6")])


def glaze(x, y, z):
    """Dark where the ground is low, pale where it is high."""
    a = np.tanh(z / 2.4)
    return np.stack([np.interp(a, [0, 0.35, 0.75, 1], RAMP[:, j]) for j in range(3)], -1)


class Tent:
    def __init__(self, h=1.0, right=1.2):
        self.P = Pan(**FLOOR, im=True)
        self.B, self.h, self.right = ValueTracker(AIR), ValueTracker(h), ValueTracker(right)
        self.root = lambda k=1: complex(-self.B() / 2, k * np.sqrt(1 - self.B() ** 2 / 4))
        self.sp = Space(theta=0, phi=0, persp=0.5)
        self.dots = [spot(self.P, lambda k=k: self.root(k), KNOB, 0.12) for k in (1, -1)]
        u, fx, fy = FLOOR["u"], crowd(-2.0, 1.2, [-0.3, -0.05]), crowd(-2.2, 2.2, [ROOT.imag, -ROOT.imag])

        def land(p, q):
            x, y = np.minimum(fx(p), self.right()), fy(q)
            w = x + 1j * y
            z = 1 / (abs(w * w + self.B() * w + 1) + 1.6 * (1 - self.h()) ** 2 + 1e-6)     # the spires grow last
            return u * x, u * y, self.h() * np.minimum(z, 14)
        self.sheet = self.sp.surface(land, (0, 1), (0, 1), n=(150, 200), mesh=(28, 40), mesh_opacity=0.22, opacity=0.8, color_fn=glaze)
        self.posts = [self.sp.line(lambda k=k: self.P.p(self.root(k)), lambda k=k: self.P.p(self.root(k)) + 14 * OUT, color=KNOB, stroke_width=3) for k in (1, -1)]

    def swing(self, w):
        return 1 / np.sqrt((1 - w * w) ** 2 + (self.B() * w) ** 2 + 1e-8)

    def lay(self):
        return self.sp.flat(self.P.grid, self.P.axis, *self.dots)


@scene(title="A push of one")
def tent(s):
    k = Tent(h=0.0)
    sp, P = k.sp, k.P
    s.play(FadeIn(Group(P.grid, P.axis)), *[GrowFromCenter(d) for d in k.dots], run_time=0.8)
    k.lay()
    ratio = Tex(R"\frac{\text{swing}}{\text{push}} = \frac{1}{|s^2 + b s + 1|}", font_size=48, t2c={R"\text{swing}": TEAL}).move_to((-6.7, 2.9), LEFT)
    PLACES = [(1j, "0.6", "1.7"), (-0.3 + 1j, "0.09", "11")]
    lines = [Tex(R"\frac{1}{%s} = %s" % (a, c), font_size=60, t2c={a: PUSH, c: TEAL}).move_to((-6.7, y), LEFT) for (_, a, c), y in zip(PLACES, (0.9, -0.9))]
    g = [ValueTracker(0.0) for _ in PLACES]
    stick = [sp.line(P.p(w), (lambda w=w, q=q: P.p(w) + q() / cost(w) * OUT), color=TEAL, stroke_width=7) for (w, _, _), q in zip(PLACES, g)]
    foot = [sp.dot(P.p(w), color=TEAL, radius=0.08) for w, _, _ in PLACES]
    with s.say("Let's turn the question around: how much swing do you get for a push of one? One over what we had, "
               "so right beside the dot, where it cost point oh nine, you'd get eleven.") as b:
        b("how much"); s.play(sp.animate(run_time=2.4).orient(**OPEN).shift(2.2 * RIGHT))
        b.then("one over"); s.add(stick[0]); s.play(FadeIn(foot[0]), FadeIn(lines[0]), g[0].to(1), run_time=0.9)
        b.then("right beside"); s.play(FadeIn(foot[1]), FadeIn(lines[1][r"\frac{1}{0.09}"]), run_time=0.6)
        b.then("eleven"); s.add(stick[1]); s.play(FadeIn(lines[1]), g[1].to(1), run_time=1.0)
    many, u = ValueTracker(0.0), FLOOR["u"]

    def tall(x, y):
        w = (x + 1j * y) / u
        return 1e-3 + many() * np.minimum(1 / np.maximum(abs(w * w + AIR * w + 1), 1e-3), 14)
    forest = sp.columns(tall, (-2.0 * u, 1.2 * u), (-2.2 * u, 2.2 * u), n=(16, 22), gap=0.72, color=TEAL)
    with s.say("Do that for every s, stand each answer up as a height, and you get a tent, held up at the two places where a swing is free. "
               "That's a good way to remember why engineers call them poles.") as b:
        b.then("every s"); s.add(forest); s.play(many.to(1), FadeOut(Group(*lines)), FadeIn(ratio), run_time=1.4)
        b.then("a tent"); s.add(k.sheet); s.play(k.h.to(1), FadeOut(forest, time_span=(0.8, 1.8)), *[FadeOut(m) for m in stick + foot], run_time=1.8)
        b.then("two places"); s.play(*[ShowCreation(p) for p in k.posts], run_time=1.0)
        name = Text("poles", font_size=72, color=KNOB).move_to((-5.3, 0.4))
        s.play(sp.animate.orient(theta=-8 * DEG), FadeIn(name, time_span=(max(b.to("call them") - 0.4, 0), b.to("call them") + 0.2)), run_time=max(b.to(), 1) + 0.8, rate_func=smooth)
    s.play(FadeOut(name), FadeOut(ratio), run_time=0.5)


def shaken(b=AIR, T=62.0, n=6201):
    """The block from rest, shaken slowly and then faster: rate, hand and block at each time, solved step by step."""
    t = np.linspace(0, T, n)
    rate = np.interp(t, [0, 28, 44, T], [0.3, 0.3, 0.9, 0.91])
    angle = np.concatenate([[0], np.cumsum((rate[1:] + rate[:-1]) / 2 * np.diff(t))])
    f = lambda y, a: np.array([y[1], np.cos(a) - b * y[1] - y[0]])
    y, dt, out = np.zeros(2), t[1], [0.0]
    for a0, a1 in zip(angle, angle[1:]):
        k1 = f(y, a0); k2 = f(y + dt / 2 * k1, (a0 + a1) / 2); k3 = f(y + dt / 2 * k2, (a0 + a1) / 2); k4 = f(y + dt * k3, a1)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(y[0])
    return t, rate, np.cos(angle), np.array(out)


@scene(title="Walking past a pole")
def edge(s):
    k = Tent()
    sp, P, B, u = k.sp, k.P, k.B, FLOOR["u"]
    s.add(sp, P.grid, P.axis, *k.dots)
    k.lay()
    s.add(k.sheet, *k.posts)
    sp.orient(**{**OPEN, "theta": -8 * DEG}).shift(2.2 * RIGHT)
    line = sp.curve(lambda y: (0 * y, u * y, np.minimum(k.swing(y), 14) + 0.02), (-2.2, 2.2), n=900, color=WHITE, stroke_width=5)
    ts, rates, hand, block = shaken()
    near = ts > 50
    assert abs(abs(block[near]).max() - 1.75) < 0.06 and abs(abs(block[(ts > 14) & (ts < 28)]).max() - 1.08) < 0.06     # it does what the edge says
    q = ValueTracker(0.0)
    at = lambda v: np.interp(q(), ts, v)
    o, ur = ValueTracker(-4.3 + 2.1j), 1.05
    blk = rig(o, ur, lambda: float(at(block)), wall=2.55, size=1.4)
    pap, rl = paper(-4.3, 2.0, 4.9, 5.6), rest(-4.3, 3.0, -3.55)

    def ink_():
        a = np.linspace(max(0, q() - 26), max(q(), 1e-4), 700)
        return Shape(Geom.line(np.stack([o().real + ur * np.interp(a, ts, block), o().imag - 0.12 - (q() - a) * 0.205], 1)), color=POS, stroke_width=3)
    ink = live(ink_)
    shove = live(lambda: Arrow((o().real, 3.35, 0), (o().real + ur * at(hand) + 1e-3, 3.35, 0), buff=0, thickness=6, color=PUSH))
    W = lambda: float(at(rates))
    foot = sp.dot(lambda: (0, u * W(), k.swing(W()) + 0.05), color=WHITE, radius=0.12)
    leg = sp.line(lambda: (0, u * W(), 0), lambda: (0, u * W(), k.swing(W())), color=WHITE, stroke_width=3)
    read = live(lambda: Tex(R"\text{rate } %.1f \quad \text{swing } %.1f" % (W(), k.swing(W())), font_size=52).move_to((0.1, -3.45), LEFT))
    with s.say("Now slice the tent along the upright line. Here a motion neither fades nor grows, so this is you, shaking the block at a steady rate. "
               "The block's own swing gets mixed in at first, but once that has died away, the height of this edge is how far it goes.") as b:
        b("slice"); s.play(k.right.to(0), run_time=1.6)
        s.play(sp.animate.orient(theta=68 * DEG, phi=74 * DEG, zoom=1.05, center=(0, 0, 2.3)), run_time=2.6)
        b.then("this is you"); s.play(FadeIn(Group(pap, rl, blk)), FadeIn(shove), run_time=0.6)
        s.add(ink, blk)
        s.play(q.to(30), ShowCreation(line, time_span=(max(b.to("height") - 0.6, 0), b.to("this edge") + 0.4)), run_time=b.to() + 0.1, rate_func=linear)
    with s.say("Shaking faster walks you along the edge, and near point nine you're passing the pole, and the block goes one point seven times as far. "
               "What I love about this is that the bump you feel in your hand is only the side of a hill, and the top is over there, point three to the left.") as b:
        gap3 = sp.line((0, u * ROOT.imag, 0), (-0.3 * u, u * ROOT.imag, 0), color=WHITE, stroke_width=10)
        s.play(FadeIn(foot, run_time=0.5), FadeIn(leg, run_time=0.5), FadeIn(read, run_time=0.5), q.to(44), run_time=b.to("the pole"), rate_func=linear)
        t1 = b.to("side of a hill")
        s.play(q.to(62), run_time=t1, rate_func=linear)
        s.play(sp.animate.orient(theta=38 * DEG), run_time=1.2)
        b.then("over there"); s.play(Indicate(k.posts[0], scale_factor=1.0, color=WHITE), run_time=0.7)
        b.then("point three"); s.play(ShowCreation(gap3), run_time=0.7)
    peak = lambda: k.swing(np.sqrt(1 - B() ** 2 / 2))
    now_ = live(lambda: Tex(R"b = %.1f" % B(), font_size=60).move_to((-6.0, 1.0), LEFT))
    most = live(lambda: Tex(R"\text{swing } %.1f" % peak(), font_size=60).move_to((-6.0, -0.1), LEFT))
    s.say("With less friction the pole moves in, and at point one, the same push swings the block ten times as far. Suppose a pole came all the way to the line, and kept going.",
          [FadeOut(Group(blk, pap, rl, ink, foot, leg, gap3, read, shove)), FadeIn(now_, run_time=0.8), FadeIn(most, run_time=0.8), sp.animate(run_time=2.0).orient(theta=62 * DEG, zoom=0.8, center=(0, 0, 3.3))],
          {"pole -> point one": B.to(0.1), "all the way": [FadeOut(now_), FadeOut(most)], "all the way -> going": B.to(0.012)})
    s.wait(0.6)
    s.clear()


# ---------- the bridge, seen from above
WALKERS, DECK, WIDTH = 165, -3.6, 1.5
BARE = -0.0075                                           # the bare span's dot, on the scale where i is one swing's rate (damping 0.75%)
SEATS = np.random.default_rng(4).uniform([-4.4, -0.42, 0.7], [4.4, 0.42, 1.2], (420, 3)) * np.where(np.arange(420)[:, None] % 2, [1, 1, 1], [1, 1, -1])


class Bridge:
    """A strip of deck over the river, its middle, the people on it, and the window onto its dots."""
    def __init__(self):
        self.n, self.D, self.z = ValueTracker(0.0), ValueTracker(0.0), ValueTracker(complex(BARE, 1))        # walkers, sway, the upper dot
        self.Z = ValueTracker(0.0)                       # 0: the whole plane, 1: a hundred times closer
        self.sway = lambda y: self.D() * np.sin(TAU * 0.95 * now()) * np.cos(np.pi * np.clip(y, -4, 4) / 8)
        ys = np.linspace(-4.1, 4.1, 60)

        def deck():
            x = DECK + self.sway(ys)
            pts = np.concatenate([np.stack([x - WIDTH / 2, ys], 1), np.stack([x + WIDTH / 2, ys], 1)[::-1]])
            return Polygon(*[(a, b_, 0) for a, b_ in pts], color=GREY_B, stroke_width=2, fill_color="#3A3A3A", fill_opacity=1)
        self.deck = live(deck)
        self.river = Rectangle(7.4, 8.4, color="#0E2A3A", stroke_width=0, fill_opacity=1).move_to((DECK + 0.2, 0, 0))
        wave = lambda y, k: Polyline([(x, y + 0.05 * np.sin(3 * x + k), 0) for x in np.linspace(-7.1, 0.3, 80)], color="#2B5F7A", stroke_width=1.5)
        self.ripples = Group(*[wave(y, 2.1 * i) for i, y in enumerate(np.arange(-3.5, 3.6, 1.0))])

        def crowd_():
            y, n = (SEATS[:, 0] + SEATS[:, 2] * 0.45 * now() + 4.4) % 8.8 - 4.4, int(round(self.n()))
            pts = np.stack([DECK + self.sway(y) + SEATS[:, 1] * WIDTH, y, 0 * y], 1)[:n]
            return DotCloud(pts, radius=0.055, color=GREY_A) if n else Dot((DECK, 0, 0), radius=0.001, opacity=0)
        self.crowd = live(crowd_)
        self.window = live(self._window)

    def scale(self):
        return 1.9 * (180 / 1.9) ** self.Z()

    def p(self, w):
        i = np.array([4.0, 2.0]) * (1 - self.Z()) + np.array([4.6, 0.6]) * self.Z()                         # where i is on the screen
        v = self.scale() * (w - 1j)
        return np.array([i[0] + v.real, i[1] + v.imag, 0])

    def _window(self):
        Z, lo, hi = self.Z(), -2.9, 3.4
        o, i = self.p(0), self.p(1j)
        inside = lambda y: lo <= y <= hi
        g = Group(Line((i[0], lo, 0), (i[0], hi, 0), color=WHITE if Z > 0 else GREY_B, stroke_width=1.5 + 2 * Z))
        if inside(o[1]):
            g.add(Line((1.15, o[1], 0), (5.9, o[1], 0), color=GREY_B, stroke_width=1.5))
        g.add(Tex("i", font_size=40 + 14 * Z, color=GREY_B).move_to(i + (0.36 + 0.1 * Z) * RIGHT + (0.3 + 0.15 * Z) * UP), Line(i + 0.09 * LEFT, i + 0.09 * RIGHT, color=GREY_B, stroke_width=2))
        if Z > 0.9:                                      # close enough to have a scale
            c = self.p(-0.01 + 1j)
            g.add(Line(c + 0.1 * DOWN, c + 0.1 * UP, color=GREY_B, stroke_width=2), Line(c, i, color=GREY_D, stroke_width=1.5),
                  Tex("-0.01", font_size=44, color=GREY_B).move_to(c + 0.45 * DOWN))
        for w in (self.z(), self.z().conjugate()):
            if inside(self.p(w)[1]):
                g.add(Dot(self.p(w), radius=0.14, color=KNOB))
        return g


@scene(title="Friction below zero")
def bridge(s):
    k = Bridge()
    s.play(FadeIn(Group(k.river, k.ripples)), FadeIn(k.deck), k.n.to(230, run_time=0.01), FadeIn(k.crowd), run_time=0.8)
    rush = lambda c: lambda v: (np.exp(c * v) - 1) / (np.exp(c) - 1)
    town = Group(Text("London, 2000", font_size=60), Text("sway drawn 20 times too large", font_size=40, color=GREY_A)).arrange(DOWN, buff=0.45, aligned_edge=LEFT).move_to((3.7, 0.4, 0))
    s.say("In June of 2000, London opened a footbridge over the Thames, and under the crowds the deck began to sway from side to side, about once a second. "
          "It moved about seven centimeters, much less than I'm drawing, but two days later the bridge was closed.",
          {"London": FadeIn(town[0]),
           "began -> side to side": k.D.to(0.55, rate_func=rush(2)),
           "than I'm drawing": FadeIn(town[1])})
    top = lambda y: DECK + k.sway(y)
    slab = live(lambda: Rectangle(WIDTH, 1.4, color=POS, stroke_width=0, fill_opacity=0.92).move_to((top(0.0), 0, 0)))
    bank = live(lambda: Group(Line((-6.85, -0.75, 0), (-6.85, 0.75, 0), color=GREY_A, stroke_width=4), coil(-6.85, top(0.0) - WIDTH / 2, 0, amp=0.24)))
    s.say("Seen from above, the middle of the deck is our block, and its dots sat less than point oh one from the line.",
          FadeOut(town),
          {"middle": FadeIn(slab), "our block": FadeIn(bank),
           "its dots": FadeIn(k.window),
           "less than -> the line": [k.Z.to(1), FadeOut(Group(slab, bank), run_time=0.8), k.D.to(0.02, run_time=1.0), k.n.to(0, run_time=1.2)]})
    # one walker: the floor goes, the foot follows
    push_ = live(lambda: (lambda v: Arrow((top(0) - 0.5 * np.sign(v), 0, 0), (top(0) - 0.5 * np.sign(v) + 1.5 * v, 0, 0), buff=0, thickness=6, color=PUSH) if abs(v) > 0.25
                          else Dot((top(0), 0, 0), radius=0.001, opacity=0))(float(np.cos(TAU * 0.95 * now()))))
    s.say("Imagine the floor sliding out from under you. You catch yourself, and your foot shoves it further the way it was already going. That's friction with a minus sign, and every walker moves the dot a little to the right.",
          [k.n.to(12, run_time=1.0), k.D.to(0.45, run_time=0.8)],
          {"your foot": FadeIn(push_),
           "every walker": [FadeOut(push_), k.D.to(0.03, run_time=1.0)],
           "every walker -> right": [k.n.to(60), k.z.to(complex(BARE * (1 - 60 / WALKERS), 1))]})
    count = live(lambda: Tex(R"%d \text{ walkers}" % round(k.n()), font_size=64).move_to((2.2, -3.55), LEFT))
    with s.say("The engineers sent more and more people over one span. It stayed quiet up to about a hundred and sixty-five, enough to bring the dot to the line, and then the swaying took off.") as b:
        s.play(FadeIn(count), run_time=0.6)
        b.then("more and more"); s.play(k.n.to(WALKERS), k.z.to(1j), k.D.to(0.05), run_time=b.to("to the line"), rate_func=linear)
        s.play(k.D.to(0.55, rate_func=rush(4)), k.n.to(175), k.z.to(complex(-BARE * 10 / WALKERS * 6, 1)), run_time=b.to() + 1.6)
    chevrons = Group(*[live(lambda y=y: Polyline([(top(y) - 0.6, y - 0.09, 0), (top(y), y + 0.09, 0), (top(y) + 0.6, y - 0.09, 0)], color=VEL, stroke_width=4)) for y in np.linspace(-3.8, 3.8, 37)])
    far = Tex("-0.2", font_size=52).move_to((3.35, 1.97, 0), RIGHT)
    gap = live(lambda: Line(k.p(1j * k.z().imag), k.p(k.z()), color=WHITE, stroke_width=5))
    with s.say("The repair took thirty-seven dampers and about five million pounds, and what it bought was two dots, moved point two to the left.") as b:
        b("thirty-seven"); s.play(LaggedStart(*[FadeIn(c) for c in chevrons], lag_ratio=0.03), k.D.to(0.0), k.Z.to(0), FadeOut(count), run_time=2.0)
        b.then("two dots"); s.add(gap, k.window); s.play(k.z.to(complex(-0.2, np.sqrt(0.96))), FadeIn(far, time_span=(0.8, 1.5)), run_time=max(b.to(), 1.5))
    s.wait(2.5)
    s.clear()
