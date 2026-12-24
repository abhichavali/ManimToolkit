"""The moth and the rocket: why a random walk on a floor always comes home, and one in the air may not.

Open with: a true story. Polya keeps meeting the same couple in the woods (two walkers on a grid), then his theorem, then what bothers me about it.
Aha: from 2 m to 4 m the climb is the same on the floor and half as big in the air: one lifted piece of curve, stretched and laid on the next stretch.
The picture: chance as height above distance. A sheet, then its slice, then a crowd whose density is the same number, then gravity's energy.
The slow step: in the air there's no sheet, so what crosses every sphere? Moths, counted (two scenes, a third of the time).
  Skipped, and said so: that only one set of numbers obeys the averaging rule. Roughly true, and said so: the rubber sheet.
Their doubt: "a chance doesn't pull on anything, so why would there be a total?" Answered by the crowd and the two counters.
Example: lamp 1 m, start at 2 m, fence at 4, 8, 16. Only doublings matter, so the numbers aren't special.
Chain: it's certain on a floor, but why not in the air? -> so fence it -> equal climbs -> but that needs a sheet -> so count moths
  -> so a quarter as steep, half the climb -> so a rocket pays a finite bill -> but give the moth a ceiling and it's certain again.
Unlike the others: opens on a person, turns on an argument that works and can't be carried over, ends on the assumption taken away.
"""
from functools import cache
from ltk import *

TITLE = "The moth and the rocket"
LIGHT, ANT, MOTH, CHANCE, PULL, EARTH = YELLOW, BLUE, PINK, TEAL, RED, GREEN

# ---------------------------------------------------------------- one picture, seen from three places
# Metres in space. The side view is the same Space looked at along the floor, so 2D things placed with side() land on it.
M, X0, Y0, TOP1 = 1.3, -4.4, -2.4, 4.6          # units per metre; where the lamp and the floor sit; units for chance 1
H = TOP1 / M                                    # chance 1, in metres
TOP = dict(theta=0, phi=0, zoom=1.3, center=(1, 0, 0), persp=0.3)
OBLIQUE = dict(theta=28 * DEG, phi=65 * DEG, zoom=0.8, center=(0, 0, 2.6), persp=0.3)
LEVEL = {**OBLIQUE, "center": (0, 0, 0.3)}      # the same, for scenes with no sheet in them
SIDE = dict(theta=0, phi=90 * DEG, zoom=M, center=(-X0 / M, 0, -Y0 / M), persp=0)
FAR = 9.0                                       # metres at the right edge of the side view
OFF = np.arange(24) * TAU / 24                  # directions of the pull lines


def side(r, h): return np.array([X0 + M * r, Y0 + TOP1 * h, 0.0])
def val(x): return x() if callable(x) else x
def ant(r, k): return np.log2(r) / k
def moth(r, k): return (1 - 1 / np.asarray(r, float)) / (1 - 2.0 ** -min(k, 60))


class Fence:
    """The number of doublings k (fence at 2^k m), moved evenly in log k."""
    def __init__(self, k): self.q = ValueTracker(np.log2(k))
    def __call__(self): return 2 ** self.q()
    def to(self, k, **kw): return self.q.to(np.log2(k), **kw)


# ---------------------------------------------------------------- the walks (steps of 0.15 m)
def path(d, seed, step=0.15, nmax=4000, far=9.0):
    g = np.random.default_rng(seed)
    x = np.zeros(d)
    x[0] = 2.0
    P = [x.copy()]
    for _ in range(nmax):
        v = g.normal(size=d)
        x = x + step * v / np.linalg.norm(v)
        P.append(x.copy())
        r = np.linalg.norm(x)
        if r <= 1 or r >= far:
            break
    P = np.array(P)
    return P if d == 3 else np.c_[P, np.zeros(len(P))]


ANT_WALK, MOTH_WALK = path(2, 133), path(3, 13, far=13.0)


def lattice(d, n, seed):
    """A walk on Polya's grid: a random turn at every crossing."""
    g, E = np.random.default_rng(seed), np.r_[np.eye(3)[:d], -np.eye(3)[:d]]
    return np.r_[np.zeros((1, 3)), np.cumsum(E[g.integers(2 * d, size=n)], 0)]


MEET = (10, 18, 27)                             # Polya and the couple are on the same crossing after these many steps
POLYA, COUPLE = lattice(2, 40, 41086)[:28] + [4, 2, 0], lattice(2, 40, 1041086)[:28]
POLYA, COUPLE = POLYA - COUPLE[-1], COUPLE - COUPLE[-1]
assert all((POLYA[i] == COUPLE[i]).all() for i in MEET)
HOME2, HOME3, LOST3 = lattice(2, 60, 5186)[:35], lattice(3, 70, 571)[:25], [lattice(3, 70, i) for i in (35, 63)]
assert not HOME2[-1].any() and not HOME3[-1].any() and not any((P[1:] == 0).all(1).any() for P in LOST3)
ROOM = 1.2                                      # floor and ceiling at -ROOM and ROOM


def indoors(seed, step=0.15):
    g, x = np.random.default_rng(seed), np.array([2.0, 0, 0])
    P = [x]
    while np.linalg.norm(x) > 1:
        v = g.normal(size=3)
        x = x + step * v / np.linalg.norm(v)
        x[2] = x[2] if abs(x[2]) <= ROOM else np.sign(x[2]) * 2 * ROOM - x[2]
        P.append(x)
    return np.array(P)


# ---------------------------------------------------------------- the crowd: 6,400 moths, solved once
START, STEPS = 500, 3300                        # frame where the counters start (the crowd has settled long before); three steps a frame


@cache
def crowd(rho=3.0, sig=0.16, every=3, fence=8.0, bath=0.6, seed=4):
    """Fence kept full, any moth that touches the light taken away. Returns positions, and the net number in through 2 m and 4 m so far."""
    g = np.random.default_rng(seed)

    def ball(n, a, b):
        v = g.normal(size=(n, 3))
        return v / np.linalg.norm(v, axis=1)[:, None] * np.cbrt(g.uniform(a ** 3, b ** 3, n))[:, None]
    n0 = g.poisson(rho * 4 / 3 * np.pi * (fence ** 3 - 1))
    x = np.full((int(n0 * 1.35), 3), np.nan)
    x[:n0] = ball(n0, 1, fence)
    out, net, tot = [], [], np.zeros(2)
    for i in range(STEPS + 1):
        x[~(np.linalg.norm(x, axis=1) < fence)] = np.nan
        free = np.flatnonzero(np.isnan(x[:, 0]))
        m = min(g.poisson(rho * 4 / 3 * np.pi * ((fence + bath) ** 3 - fence ** 3)), len(free))
        x[free[:m]] = ball(m, fence, fence + bath)
        if i % every == 0:
            out.append(x.astype(np.float16))
            net.append(tot.copy())
        r0 = np.linalg.norm(x, axis=1)
        x = x + sig * g.normal(size=x.shape)
        r = np.linalg.norm(x, axis=1)
        tot += [np.sum((r0 > R) & (r <= R)) - np.sum((r0 <= R) & (r > R)) for R in (2, 4)]
        x[r < 1 + 0.58 * sig] = np.nan          # a walk in finite steps sees a slightly smaller lamp; this puts it back
    P, net = np.array(out), np.array(net)
    r = (np.linalg.norm(p.astype(float), axis=1) for p in P[300:])
    at2 = np.mean([np.sum((q > 1.9) & (q < 2.1)) for q in r]) / (rho * 4 / 3 * np.pi * (2.1 ** 3 - 1.9 ** 3))
    assert abs(at2 - moth(2, 3)) < 0.012        # the crowd at 2 m is the chance at 2 m: four sevenths
    return P, net


def swarm(sp, t, cut):
    """The moths at frame t, but only those within cut of the middle."""
    def at():
        P, i = crowd()[0], int(min(t(), STEPS // 3 - 1))
        a, b = P[i].astype(float), P[i + 1].astype(float)
        near = np.linalg.norm(b - a, axis=1) < 1.5
        p = np.where(near[:, None], a + (t() - i) * (b - a), a)
        return p[np.abs(p[:, 2]) < cut()]       # drops the empty places too: nan is not less than anything
    return sp.points(at, color=MOTH, radius=0.05)


def counted(t, j): return int(np.interp(t(), np.arange(len(crowd()[1])), crowd()[1][:, j]) - crowd()[1][START, j])


class Walker:
    """A dot and the trail behind it, both following the step counter n."""
    def __init__(self, sp, P, color, n=0, radius=0.1, pair=False):
        self.n, idx = ValueTracker(n), np.arange(len(P))
        self.trail = sp.curve(lambda t: tuple(np.interp(t, idx, P[:, j]) for j in range(3)), (0, lambda: max(self.n(), 0.01)), n=1800,
                              color=color, stroke_width=2)
        self.here = lambda: np.array([np.interp(self.n(), idx, P[:, j]) for j in range(3)])
        self.dot = Group(*[sp.dot(lambda: self.here() + [x, 0, 0], color=color, radius=radius) for x in ((-0.16, 0.16) if pair else (0,))])

    def go(self, n, **kw): return self.n.to(n, **{"rate_func": linear, **kw})


# ---------------------------------------------------------------- things in space
def floor(sp, n=26):
    """Grid lines only, one per metre, and none under the light."""
    gap, P = [np.nan] * 3, []
    for v in range(-n, n + 1):
        g = {0: 1.0, 1: 0.35}.get(abs(v), 0)
        for a, b in ([(-n, -g), (g, n)] if g else [(-n, n)]):
            P += [[v, a, 0], [v, b, 0], gap, [a, v, 0], [b, v, 0], gap]
    return sp.curve(np.array(P, float), color="#333333", stroke_width=1)


def disc(sp, color=LIGHT, opacity=1.0):
    return sp.surface(lambda r, a: (r * np.cos(a), r * np.sin(a), 0 * r + 0.03), (0, 1), (0, TAU), n=(6, 90), color=color, opacity=opacity,
                      mesh=False, shade=0)


def ring(sp, r, z=0.0, color=WHITE, stroke_width=3, a=(0, TAU), **kw):
    return sp.curve(lambda t: (val(r) * np.cos(t), val(r) * np.sin(t), 0 * t + val(z)), a, n=200, color=color, stroke_width=stroke_width, **kw)


def swept(sp, r, turn, color=LIGHT, opacity=0.5, mesh=(24, 12), **kw):
    """The sphere a ring sweeps out as it turns about its diameter; turn runs 0 to 1."""
    def f(t, v):
        w = np.pi * v * max(turn(), 1e-3)
        return val(r) * np.cos(t), val(r) * np.sin(t) * np.cos(w), val(r) * np.sin(t) * np.sin(w)
    return sp.surface(f, (0, TAU), (0, 1), n=(96, 48), color=color, opacity=opacity, mesh=mesh, **{"mesh_color": color, "mesh_opacity": 0.35, **kw})


def sheet(sp, k, half=None, rise=lambda: 1.0, mesh=(6, 12)):
    a = {"back": (0, np.pi), "front": (np.pi, TAU), None: (0, TAU)}[half]

    def f(s, a):
        kk = k()
        r = 2 ** (min(kk, 4.0) * s)
        return r * np.cos(a), r * np.sin(a), H * rise() * np.log2(r) / kk + 0.01
    return sp.surface(f, (0, 1), a, n=(40, 90), color=CHANCE, opacity=0.42, mesh=mesh, mesh_opacity=0.35)


def rocket(height=0.9, angle=0.0, color=WHITE, flame=0.0):
    y = np.linspace(-0.45, 1, 40)
    w = 0.2 * np.where(y < 0, 1 - 0.55 * y ** 2, 1 - np.clip(y, 0, 1) ** 2.1)
    body = Polygon(*[(a, b, 0) for a, b in zip(w, y)], *[(-a, b, 0) for a, b in zip(w[::-1], y[::-1])][1:])
    fins = [Polygon((e * 0.185, -0.1, 0), (e * 0.4, -0.42, 0), (e * 0.4, -0.66, 0), (e * 0.18, -0.45, 0)) for e in (1, -1)]
    g = Group(*fins, body, Circle(0.075, arc_center=(0, 0.35, 0)))
    g.set_stroke(color, 2).set_fill(BLACK, 1)
    k, c = height / g.get_height(), g.get_center()
    g.set_height(height).move_to(ORIGIN)
    if flame > 0.01:
        fire = [np.array([x, y, 0]) for x, y in ((-0.11, -0.4), (0.11, -0.4), (0, -0.42 - 0.75 * flame))]
        g = Group(Polygon(*[(q - c) * k for q in fire], color=YELLOW, stroke_width=0, fill_opacity=0.9), g)
    return g.rotate(angle, about_point=ORIGIN)


def pad(r, p, tilt, flame=0.0):
    """A rocket on the curve at p, nose along it; near r = 1 it stands on the ground."""
    up = 0.6 * max(0.0, 1 - (r - 1) / 0.6)
    return rocket(1.0, tilt - PI / 2, flame=flame).shift(p + up * np.array([np.cos(tilt), np.sin(tilt), 0]))


def frac(a, b, **kw): return Tex(R"\frac{%s}{%s}" % (a, b), **{"color": CHANCE, **kw})


# ---------------------------------------------------------------- the side view: distance across, chance up
RX, RW = -6.35, 0.42                            # the ruler


def bar(h0, h1, color=CHANCE, opacity=0.8):
    r = Rectangle(RW, max(TOP1 * (h1 - h0), 1e-3), color=color, stroke_width=0, fill_opacity=opacity)
    return r.move_to([RX, Y0 + TOP1 * (h0 + h1) / 2, 0])


def riser(r, h0, h1): return Line(side(r, h0), side(r, h1), color=CHANCE, stroke_width=7)
def tread(a, b, h): return DashedLine(side(a, h), side(b, h), color=GREY_B, stroke_width=1.5)


class Side:
    """Everything here reads the same law and the same fence k."""
    def __init__(self, law, k, color, globe=False, unit=" m"):
        self.law, self.k = law, k
        self.base = Line(side(1 if globe else 0, 0), [7.2, Y0, 0], color=GREY_B, stroke_width=2)
        self.ticks = Group(*[Group(Line(side(r, -0.018), side(r, 0.018), color=GREY_B, stroke_width=2),
                                   Text(f"{r}{unit}", font_size=40, color=GREY_A).move_to(side(r + 0.27 * (globe and r == 1), 0) + 0.45 * DOWN)) for r in (1, 2, 4, 8)])
        self.lamp = Line(side(-1, 0), side(1, 0), color=LIGHT, stroke_width=7)
        self.ceiling = DashedLine([RX + RW / 2, Y0 + TOP1, 0], [7.2, Y0 + TOP1, 0], color=GREY_C, stroke_width=1.5)
        self.ends = Group(Tex("1", font_size=40).move_to([RX - 0.42, Y0 + TOP1, 0]), Tex("0", font_size=40).move_to([RX - 0.42, Y0, 0]))
        self.name = Text("chance", font_size=40, color=CHANCE).move_to([RX + 0.15, Y0 + TOP1 + 0.4, 0])
        self.ruler = Group(Rectangle(RW, TOP1, color=GREY_B, stroke_width=1.5).move_to([RX, Y0 + TOP1 / 2, 0]), self.ends, self.name)
        self.axes = Group(self.base, self.ticks, self.ceiling, *([] if globe else [self.lamp]))
        self.curve = live(lambda: self.graph(k()))
        self.wall = lambda: 2 ** min(k(), 6)
        self.fence = live(lambda: Line(side(self.wall(), 0), side(self.wall(), 1), color=WHITE, stroke_width=3))
        self.slices = live(lambda: self.stack(k()))
        self.at = lambda: side(2, float(law(2.0, k())))
        self.dot = live(lambda: Dot(self.at(), radius=0.11, color=color))
        self.drop = live(lambda: DashedLine(side(2, 0), self.at(), color=GREY_B, stroke_width=1.5) if self.at()[1] - Y0 > 0.12 else Group())
        self.level = live(lambda: DashedLine([RX + RW / 2, self.at()[1], 0], self.at(), color=GREY_B, stroke_width=1.5))
        self.num = live(lambda: Tex(f"{float(law(2.0, k())):.3f}", font_size=44, color=CHANCE).next_to(self.at(), UL, 0.15))
        self.far = live(lambda: Tex(R"\text{fence at }" + (R"%.0f" % 2 ** k() if k() < 9.9 else "2^{%d}" % (k() + 1e-6)) + R"\text{ m}", font_size=40).move_to([3.7, 3.1, 0], aligned_edge=LEFT))

    def graph(self, k, **kw):
        r = np.geomspace(1, min(2 ** min(k, 9), FAR), 90)
        return Polyline(np.array([side(x, h) for x, h in zip(r, self.law(r, k))]), **{"color": CHANCE, "stroke_width": 3, **kw})

    def ghosts(self):
        """The curve as it was at each doubling so far. On the floor they fan down to nothing; in the air they pile up."""
        ks = [1.5, 2, 3, 4, 5, 6, 8, 11, 16, 24, 40, 80]
        return live(lambda: Group(*[self.graph(j, stroke_width=1.5, opacity=0.35) for j in ks if j < self.k() * 0.995]))

    def stack(self, k):
        e = [float(self.law(2.0 ** j, k)) for j in range(int(k + 1e-6) + 1)] + ([1.0] if k % 1 > 1e-6 else [])
        cuts = [Line([RX - RW / 2, Y0 + TOP1 * h, 0], [RX + RW / 2, Y0 + TOP1 * h, 0], color=BLACK, stroke_width=min(3, 30 * TOP1 * d))
                for h, d in zip(e[1:-1], np.diff(e)[1:]) if TOP1 * d > 0.012]
        return Group(bar(0, e[1], opacity=0.95), bar(e[1], 1, opacity=0.4), *cuts)

    def fall(self, s):
        """The fence runs away to infinity. One shot for the ant and the moth: same frame, same clock. Most of it is spent on the
        first few doublings, then the fence accelerates."""
        s.add(self.ghosts())
        s.play(self.k.to(200, run_time=5.2, rate_func=lambda u: u * u))


class Piece:
    """The climb from 1 to 2 m, lifted off the curve and stretched: x and y where it starts, w and v its stretches."""
    def __init__(self, sd):
        self.t = [ValueTracker(v) for v in (1, 1, 0, 1, 0)]
        r = np.linspace(1, 2, 40)
        h = sd.law(r, sd.k())

        def draw():
            x, w, y, v, up = [q() for q in self.t]
            return Polyline(np.array([side(x + w * (a - 1), y + v * b + up) for a, b in zip(r, h)]), color=WHITE, stroke_width=6)
        self.mob = live(draw)

    def to(self, x=None, w=None, y=None, v=None, up=None, **kw):
        return [q.to(z, **kw) for q, z in zip(self.t, (x, w, y, v, up)) if z is not None]


# ================================================================ 1
@scene(title="A walk in the woods")
def woods(s):
    sp = Space(**{**TOP, "center": (0, 0, 0)})
    grid = sp.curve(np.concatenate([[[v, -14, 0], [v, 14, 0], [np.nan] * 3, [-14, v, 0], [14, v, 0], [np.nan] * 3] for v in range(-14, 15)]), color="#4A4A4A", stroke_width=2)
    g = np.random.default_rng(3)
    trees = sp.points(np.array([(i + 0.5 + g.uniform(-.1, .1), j + 0.5 + g.uniform(-.1, .1), 0) for i in range(-8, 8) for j in range(-5, 5)]), color="#2C5E2E", radius=0.24)
    a, b = Walker(sp, POLYA + [0, 0, 0.06], ANT, radius=0.13), Walker(sp, COUPLE, LIGHT, pair=True)
    both = lambda n, **kw: [a.go(n, **kw), b.go(n, **kw)]
    s.play(FadeIn(grid), FadeIn(trees), run_time=1)
    with s.say("About a hundred years ago the mathematician George [Pólya](Poya) kept going for walks in the woods near Zurich, and kept running into the "
          "same student and his fiancée, until it must have looked as if he was following them.") as t:
        t("George")
        s.play(FadeIn(a.dot), FadeIn(a.trail), run_time=0.5)
        t("the woods")
        s.play(FadeIn(b.dot), FadeIn(b.trail), run_time=0.5)
        for w, n in zip(("kept running", "his fiancée", "it must have"), MEET):
            t.then(w)
            s.play(*both(n), run_time=2.2)
            s.play(Flash(sp.project(a.here()), color=WHITE, flash_radius=0.5), run_time=0.6)
    w = Walker(sp, HOME2, ANT)
    spot = ring(sp, 0.3, 0.02, color=LIGHT)
    turns = Group(*[sp.arrow((0.3 * x, 0.3 * y, 0.04), (0.98 * x, 0.98 * y, 0.04), color=WHITE, thickness=5) for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1))])
    s.say("He wondered how likely that was, if everyone turned at random at every crossing. Only the gap between them matters, which means we can hold "
          "the couple still and ask whether he ever gets back to them.",
          {"^": Group(a.trail, b.trail).animate.set_opacity(0.3), "turned at random": LaggedStart(*[GrowArrow(x) for x in turns], lag_ratio=0.3, run_time=1.6), "Only the gap": FadeOut(Group(a.trail, b.trail, turns)),
           "hold the couple still": ShowCreation(spot), "whether he": [FadeOut(a.dot), FadeIn(w.dot), FadeIn(w.trail)], "ever gets -> $": w.go(len(HOME2) - 1)})
    # the same grid, going up and down as well
    n, c = 3, np.arange(-3, 4)
    seg = [[p, q, [np.nan] * 3] for u in c for v in c for p, q in (((u, v, -n), (u, v, n)), ((u, -n, v), (u, n, v)), ((-n, u, v), (n, u, v)))]
    cage = sp.curve(np.array(seg, float).reshape(-1, 3), color=GREY_B, stroke_width=1, opacity=0.22)
    fly = [Walker(sp, P, c) for P, c in ((HOME3, TEAL), (LOST3[0], MOTH), (LOST3[1], PURPLE))]
    s.say("In nineteen twenty-one he proved that on a flat grid it's certain, if you have forever, and on a grid that also goes up and down, it isn't. "
          "There, only about one walker in three ever makes it back.",
          {"certain": Flash(sp.project((0, 0, 0)), color=LIGHT, flash_radius=0.7, line_length=0.4),
           "on a grid": [FadeOut(Group(w.trail, w.dot, b.dot, trees)), sp.animate(run_time=2.5).orient(**{**LEVEL, "center": (0, 0, 0), "zoom": 1.0}), grid.animate.set_opacity(0.3)],
           "up and down": FadeIn(cage),
           "one walker": [FadeIn(Group(*[x for f in fly for x in (f.trail, f.dot)]), run_time=0.2), fly[0].go(24, run_time=2.6)],
           "one walker -> $": [fly[1].go(40), fly[2].go(40)],
           "makes it back": lambda: Flash(sp.project((0, 0, 0)), color=TEAL, flash_radius=0.7, line_length=0.4)})
    sp.spin(2)
    s.say("That bothers me, because forever is a long time, and I'd have thought it would cover one extra direction.",
          {"^ -> $": [fly[1].go(70), fly[2].go(70)]})
    # the same floor, with a lamp on it
    soft, light = floor(sp), disc(sp)
    a, m = Walker(sp, ANT_WALK, ANT), Walker(sp, MOTH_WALK, MOTH)
    e = np.array([np.cos(2.2), np.sin(2.2), 0])
    one = sp.line((0, 0, 0.04), e + [0, 0, 0.04], color=BLACK, stroke_width=3)
    mid, two = sp.line((0, 0, 0.04), (1, 0, 0.04), color=BLACK, stroke_width=3), sp.line((1, 0, 0.04), (2, 0, 0.04), color=WHITE, stroke_width=3)
    onel, twol = sp.label(Text("1 m", font_size=40), e, UL), sp.label(Text("2 m", font_size=40), (1.5, 0, 0), DOWN, buff=0.2)
    turn = ValueTracker(0)
    globe, halo = swept(sp, 1.0, turn, opacity=0.5), sp.glow((0, 0, 0), color=LIGHT, radius=2.2, opacity=0.35)
    shadow = sp.dashed(m.here, lambda: m.here() * [1, 1, 0], color=MOTH, stroke_width=1.5, opacity=0.5)
    s.say("The grid only gets in the way here. Imagine a lamp that lights a circle one metre in radius, and an ant, two metres from its centre, taking tiny random steps. "
          "In the air, the circle is a globe, and the ant is a moth.",
          {"^": [FadeOut(Group(cage, spot, *[x for f in fly for x in (f.trail, f.dot)])), sp.animate(run_time=2).orient(**TOP)], "gets in the way": [FadeOut(grid), FadeIn(soft)],
           "a lamp": FadeIn(light), "one metre": [ShowCreation(one), FadeIn(onel)], "an ant": FadeIn(a.dot), "two metres": [ShowCreation(mid), ShowCreation(two), FadeIn(twol)],
           "taking": [FadeOut(Group(one, onel, two, mid, twol)), FadeIn(a.trail, run_time=0.1), a.go(250, run_time=4)],
           "In the air": [sp.animate(run_time=2.5).orient(**{**LEVEL, "zoom": 1.2, "center": (0.8, 0, 0.5)}), a.trail.animate.set_opacity(0.35)],
           "the circle is": [FadeIn(globe, run_time=0.2), turn.to(1, run_time=1.5), FadeIn(halo), light.animate.set_opacity(0)],
           "the ant is": [FadeIn(m.dot, run_time=0.3), FadeIn(m.trail, run_time=0.1), FadeIn(shadow), m.go(200, run_time=2.5)]}, hold=1.5)
    s.clear()


# ================================================================ 2
@scene(title="A fence and a sheet")
def the_sheet(s):
    k, lift = Fence(2), ValueTracker(0)
    near = {**OBLIQUE, "zoom": 1.05, "center": (0, 0, 1.75)}
    sp = Space(**near)
    grid, light = floor(sp), disc(sp)
    R = lambda: 2 ** k()
    fence = ring(sp, R, lambda: H * lift())
    posts = Group(*[sp.line(lambda: (R() * np.cos(q), R() * np.sin(q), 0), lambda: (R() * np.cos(q), R() * np.sin(q), H * lift()), color=GREY_B,
                            stroke_width=1.5, opacity=0.6) for q in np.arange(8) * TAU / 8 + 0.2])
    walks = (path(2, seed, step=0.22, far=4.0) for seed in range(600))
    away = next(P for P in walks if np.linalg.norm(P[-1]) > 3.9 and 60 < len(P) < 110 and P[-1, 1] < -1 and P[-1, 0] > 0)
    w = Walker(sp, away, ANT)
    s.play(FadeIn(grid), FadeIn(light))
    s.say("Forever is hard to calculate with, so start with the ant, put a fence four metres out, and ask which it reaches first, the light or the "
          "fence.",
          {"the ant": FadeIn(w.dot), "a fence": ShowCreation(fence, run_time=1.5), "ask": FadeIn(w.trail, run_time=0.1), "ask -> $": w.go(len(away) - 1)})
    spots = np.array([(r * np.cos(q), r * np.sin(q)) for i, r in enumerate((1.5, 2.0, 2.5, 3.0, 3.5))
                      for q in np.arange(10 + 4 * i) * TAU / (10 + 4 * i) + 0.3 * i])
    rise = ValueTracker(0)
    dots = sp.points(lambda: np.c_[spots, H * rise() * ant(np.linalg.norm(spots, axis=1), 2) + 0.03], color=CHANCE, radius=0.055)
    px, py = -4 * np.cos(28 * DEG), -4 * np.sin(28 * DEG)
    pole = sp.line((px, py, 0), (px, py, H), color=WHITE, stroke_width=3)
    marks = [sp.label(Tex(t, font_size=40), (px, py, H * z), LEFT, buff=0.25) for t, z in (("0", 0), ("1", 1))]
    s.say("For every spot on the floor, draw the chance of reaching the fence first as a height, zero at the light and one at the fence.",
          FadeOut(Group(w.dot, w.trail)),
          {"every spot": FadeIn(dots), "height": ShowCreation(pole), "zero": FadeIn(marks[0]),
           "one at the fence": [FadeIn(marks[1]), FadeIn(posts, run_time=0.2), lift.to(1, run_time=1.5)]})
    # one spot, 2 m out, close up: its neighbours 0.3 m away really are at 0.4 and 0.6
    th = 14 * DEG
    c, e = 2 * np.array([np.cos(th), np.sin(th)]), 0.34
    ang = th + np.arange(8) * TAU / 8 + TAU / 16
    hs = np.where(np.cos(ang - th) > 0, 0.6, 0.4)
    nb, mid = ValueTracker(0), ValueTracker(0)
    P = np.c_[c[0] + e * np.cos(ang), c[1] + e * np.sin(ang)]
    around = sp.points(lambda: np.c_[P, H * nb() * hs + 0.01], color=CHANCE, radius=0.032)
    centre = sp.dot(lambda: (*c, H * mid() + 0.01), color=ANT, radius=0.042)
    steps = Group(*[sp.arrow((*c, 0.01), (*(c + 0.85 * (p - c)), 0.01), color=ANT, thickness=3) for p in P])
    stems = Group(*[sp.line((*p, 0), lambda: (*p, H * nb() * h), color=CHANCE, stroke_width=1.5, opacity=0.5) for p, h in zip(P, hs)])
    links = Group(*[sp.line(lambda: (*p, H * nb() * h + 0.01), lambda: (*c, H * mid() + 0.01), color=WHITE, stroke_width=1.5, opacity=0.4) for p, h in zip(P, hs)])
    level = ring(sp, e, H / 2 + 0.01, stroke_width=1.5, dash=True, opacity=0.8).shift((*c, 0))
    hi, lo = int(np.argmax(np.where(hs > 0.5, P @ [1, 0.6], -9))), int(np.argmin(np.where(hs < 0.5, P @ [1, 0.6], 9)))
    l6 = sp.label(Text("60%", font_size=40, color=CHANCE), (*P[hi], H * 0.6), RIGHT, buff=0.25)
    l4 = sp.label(Text("40%", font_size=40, color=CHANCE), (*P[lo], H * 0.4), LEFT, buff=0.25)
    l5 = sp.label(Text("50%", font_size=40, color=ANT), (c[0] - e * np.cos(28 * DEG), c[1] - e * np.sin(28 * DEG), H * 0.5), LEFT, buff=0.3)
    s.say("In between, the next step is equally likely to go any way. If half of those steps lead to a forty percent chance and half to sixty, here it "
          "has to be fifty, and that makes every height the average of the heights around it.",
          {"^": [sp.animate(run_time=2.5).orient(zoom=4.2, center=(*c, 0.0)), FadeOut(Group(dots, posts, pole, *marks)), FadeIn(centre)],
           "equally likely": LaggedStart(*[GrowArrow(x) for x in steps], lag_ratio=0.1, run_time=1.5), "go any way": FadeIn(around),
           "If half": [FadeOut(steps), FadeIn(stems, run_time=0.2)],
           "half of those -> forty": [nb.to(1), mid.to(0.4), sp.animate.orient(center=(*c, H * 0.48))],
           "forty percent": FadeIn(l4), "sixty": FadeIn(l6), "has to be fifty": [mid.to(0.5, run_time=0.9, rate_func=overshoot), FadeIn(l5)],
           "average": [FadeIn(level), ShowCreation(links, lag_ratio=0)]})
    skin = sheet(sp, k, rise=rise)
    s.say("A rubber sheet stretched from the light up to the fence settles by the same rule, with every point pulled to the average height around it. "
          "Real rubber only does that when the slopes are gentle, and I'm drawing this much taller than I should.",
          {"^": FadeOut(Group(l4, l5, l6)), "stretched": mid.to(0.34, run_time=0.7), "settles": mid.to(0.66, run_time=0.8), "pulled -> average": mid.to(0.5),
           "Real rubber": [sp.animate(run_time=1.6).orient(**near), FadeOut(Group(around, centre, level, links, stems)),
                           FadeIn(Group(dots, posts, pole, *marks), time_span=(0.6, 1.4))],
           "slopes are": FadeIn(skin, run_time=0.5), "slopes are -> much taller": rise.to(1)})
    s.play(FadeOut(dots), run_time=0.6)
    s.wait(1)
    at = lambda: np.array([2.0, 0.0, H / k()])
    dot, drop = sp.dot(at, color=ANT, radius=0.13), sp.dashed(at, (2, 0, 0), color=WHITE, stroke_width=2)
    num = sp.label(live(lambda: Tex(f"{1 / k():.2f}", font_size=44, color=CHANCE)), at, RIGHT, buff=0.25)
    rows = Group(*[Group(Text(f"{2 ** j} m", font_size=40), frac(1, j, font_size=60)).arrange(RIGHT, buff=0.5) for j in (2, 3, 4)])
    rows.arrange(DOWN, buff=0.4, aligned_edge=RIGHT).to_corner(UR, buff=0.5).set_backstroke(BLACK, 5)
    s.say("Over the ant, the sheet is at one half. Move the fence to eight metres and that becomes a third, and at sixteen it's a quarter. Each "
          "doubling adds one to the bottom of the fraction, which I wouldn't have guessed.",
          {"the ant": [FadeIn(dot), FadeIn(drop), FadeIn(num)], "one half": FadeIn(rows[0], LEFT),
           "Move -> eight metres": [sp.animate.orient(**{**OBLIQUE, "zoom": 0.62, "center": (1.5, 0.8, 2.2)}), dot.animate.set_radius(0.17), FadeOut(Group(pole, *marks))],
           "Move -> third": k.to(3), "a third": FadeIn(rows[1], LEFT), "at sixteen -> quarter": [k.to(4), sp.animate.orient(zoom=0.34, center=(2.9, 1.55, 2.2)), dot.animate.set_radius(0.3)], "a quarter": FadeIn(rows[2], LEFT),
           "the bottom": LaggedStart(*[r[1][str(j)].animate.set_color(YELLOW) for r, j in zip(rows, (2, 3, 4))], lag_ratio=0.3)})
    s.checkpoint("2.6", "Every time the fence doubles, the bottom of the fraction goes up by one. Why?")
    s.wait(1.5)
    s.clear()


# ================================================================ 3
@scene(title="Equal climbs")
def same_climb(s):
    k = Fence(3)
    sp = Space(**OBLIQUE)
    grid, light = floor(sp), disc(sp)
    fence, back, front = ring(sp, 8, H), sheet(sp, k, "back", mesh=(6, 6)), sheet(sp, k, "front", mesh=(6, 6))
    edge = sp.curve(lambda r: (r, 0 * r, H * ant(r, 3)), (1, 8), n=200, color=CHANCE, stroke_width=3)
    slope = lambda r: H / (r * np.log(8))
    on = lambda r, a=0.0, up=0.0: np.array([r * np.cos(a), r * np.sin(a), H * ant(r, 3) + up])
    along = lambda r, a: np.array([np.cos(a), np.sin(a), slope(r)]) / np.hypot(1, slope(r))
    s.play(FadeIn(Group(grid, light, back, front, fence)))
    q = ValueTracker(1.25)
    # one band, lifted out
    up = ValueTracker(0)
    band = sp.surface(lambda u, a: (2 * 2 ** u * np.cos(a), 2 * 2 ** u * np.sin(a), H * (1 + u) / 3 + 0.03 + up()), (0, 1), (0, TAU), n=(20, 90),
                      color=CHANCE, opacity=0.9, mesh=(2, 24), mesh_opacity=0.25)
    rims = [ring(sp, r, lambda r=r: H * ant(r, 3) + 0.04 + up()) for r in (2, 4)]
    tug = ValueTracker(0)
    pulls = [Group(*[sp.arrow(on(r, a, 0.04 + 1.7), lambda: on(r, a, 0.04 + 1.7) + e * (0.02 + 0.95 * tug()) * along(r, a), color=PULL, thickness=4)
                     for a in OFF[::2]]) for r, e in ((4, 1), (2, -1))]
    s.say("Take the strip of sheet between two rings. It isn't moving, so whatever lifts it at the outer edge has to match whatever drags it down at the "
          "inner edge, and all the rings carry that same total.",
          {"the strip": [FadeIn(band), FadeIn(Group(*rims))],
           "between two rings": [up.to(1.7, run_time=1.4), Group(back, front, fence).animate(run_time=1.4).set_opacity(0.35)],
           "lifts it": [FadeIn(pulls[0], run_time=0.3), tug.to(1, run_time=0.8)], "drags it": FadeIn(pulls[1], run_time=0.5),
           "all the rings": [FadeOut(Group(*pulls)), up.to(0, run_time=1.2), FadeOut(band, time_span=(0.8, 1.5)),
                             Group(back, front, fence).animate(run_time=1.4).set_opacity(1)]})
    grow = ValueTracker(0)
    lines = Group(*[sp.curve(lambda t: (8 ** (1 - t * grow()) * np.cos(a), 8 ** (1 - t * grow()) * np.sin(a), H * (1 - t * grow()) + 0.03), (0, 1), n=60,
                             color=PULL, stroke_width=2.5) for a in OFF])
    w0, w1 = OFF[7], OFF[8]                             # on the far wall, facing the camera
    ar = ValueTracker(2)
    arc = ring(sp, ar, lambda: H * ant(ar(), 3) + 0.06, color=YELLOW, stroke_width=9, a=(w0, w1))
    stay = ring(sp, 2, H / 3 + 0.06, color=YELLOW, stroke_width=9, a=(w0, w1))

    def triangle(r, run=1.25):
        a, b = on(r, 0, 0.05), on(r, 0, 0.05) + run * np.array([1, 0, 0])
        t = b + [0, 0, run * slope(r)]
        return [Group(sp.line(a, b, color=WHITE, stroke_width=3), sp.line(a, t, color=WHITE, stroke_width=3)), sp.line(b, t, color=YELLOW, stroke_width=6)]
    t2, t4 = triangle(2.0), triangle(4.0)
    q.set_value(1.3)
    tip, foot = lambda: on(q(), 0, 0.06) + 1.7 * along(q(), 0), lambda: on(q(), 0, 0.06) + 1.7 * along(q(), 0) * [1, 1, 0]
    haul = Group(sp.arrow(lambda: on(q(), 0, 0.06), tip, color=WHITE, thickness=7), sp.line(lambda: on(q(), 0, 0.06), foot, color=GREY_B, stroke_width=2),
                 sp.line(foot, tip, color=YELLOW, stroke_width=7))
    s.say("The rubber itself pulls equally hard everywhere, and all that changes is how much of the pull points up. A ring twice as wide shares the total "
          "over twice the length, so each bit of it has half as much lifting to do, and the sheet there is half as steep.",
          {"^": [FadeIn(lines, run_time=0.1), grow.to(1, run_time=1.2)], "equally hard": FadeIn(haul, run_time=0.4), "all that changes -> points up": q.to(5.2),
           "twice as wide": [FadeOut(haul), FadeIn(stay), FadeIn(arc, run_time=0.1)], "shares -> twice the length": ar.to(4),
           "the sheet there": [FadeOut(Group(arc, stay)), lines.animate.set_opacity(0.3), sp.animate(run_time=1.6).orient(theta=12 * DEG, phi=74 * DEG, zoom=1.15, center=(2.6, 0, 1.7)),
                        ShowCreation(t2[0]), ShowCreation(t2[1])],
           "half as steep": [ShowCreation(t4[0]), ShowCreation(t4[1])]}, hold=1.2)
    # slice, and look from the side
    sd = Side(ant, k, ANT)
    p = Piece(sd)
    r1, r2, r3 = riser(2, 0, 1 / 3), riser(4, 1 / 3, 2 / 3), riser(8, 2 / 3, 1)
    g1, g2 = tread(2, 4, 1 / 3), tread(4, 8, 2 / 3)
    with s.say("Now cut it open and look from the side. From two metres to four it's half as steep as from one to two, but it goes on for twice the "
          "distance, so it climbs exactly as much.") as b:
        s.play(FadeOut(Group(lines, *rims, *t2, *t4)), FadeIn(edge), run_time=0.5)
        s.play(FadeOut(front, time_span=(0, 0.8)), sp.animate.orient(**SIDE), FadeOut(Group(grid, light)), back.animate.set_opacity(0.4),
               FadeIn(sd.axes, time_span=(1.2, 2.2)), FadeIn(sd.fence, time_span=(1.4, 2.2)), FadeIn(sd.curve, time_span=(1.8, 2.2)), run_time=2.2)
        s.play(FadeOut(Group(back, fence, edge)), FadeIn(p.mob, run_time=0.2), run_time=0.5)
        b.then("half as steep")
        s.play(*p.to(up=0.25), run_time=0.7)
        b.then("goes on")
        s.play(*p.to(x=2, w=2, y=1 / 3, up=0), run_time=1.2)
        b.then("so it climbs")
        s.play(LaggedStart(ShowCreation(r1), ShowCreation(g1), ShowCreation(r2), lag_ratio=0.3), run_time=1)
    s.remove(sp)
    s.wait(1.8)
    bars = [bar(j / 3, (j + 1) / 3, opacity=(0.95, 0.4, 0.4)[j]).set_stroke(BLACK, 1.5) for j in range(3)]
    third = frac(1, 3, font_size=60).next_to(sd.at(), UL, 0.15)
    law = Tex(R"\text{ant} = \frac{1}{\log_2(\text{fence})}", font_size=52, t2c={R"\text{ant}": ANT}).move_to([2.3, -0.85, 0]).set_backstroke(BLACK, 8).set_z_index(3)
    s.say("Four to eight is the same again, which puts the ant one climb up out of three. A curve that gains the same height every time you double is a "
          "logarithm, and that's where those fractions came from.",
          {"^": [*p.to(x=4, w=4, y=2 / 3, run_time=1), ShowCreation(r3, time_span=(0.8, 1.4)), FadeIn(g2)],
           "which puts": [FadeIn(sd.ruler), FadeOut(Group(p.mob, g1, g2)), LaggedStart(*[ReplacementTransform(r, x) for r, x in zip((r1, r2, r3), bars)], lag_ratio=0.15)],
           "one climb": [FadeIn(sd.dot), FadeIn(sd.drop), FadeIn(sd.level), FadeIn(third)],
           "a logarithm": ShowPassingFlash(sd.graph(3, color=YELLOW, stroke_width=7), run_time=1.5), "those fractions": TransformFromCopy(third, law)})
    s.add(sd.slices)
    s.remove(*bars)
    count = live(lambda: Tex(R"\text{doublings: }%d" % int(k() + 1e-6), font_size=44).move_to([3.0, 3.1, 0], aligned_edge=LEFT))
    share = live(lambda: frac(1, int(k() + 0.02), font_size=60).next_to(sd.at(), UL, 0.15).set_backstroke(BLACK, 8)).set_z_index(3)
    s.add(share, sd.ghosts())
    s.remove(third)
    s.say("At eighty-eight doublings the fence is most of the way to the edge of the observable universe, and one ant in eighty-eight still gets there "
          "first. But to stay lost forever it has to beat every fence, and because those chances sink to zero, the ant comes home.",
          FadeIn(count), {"^ -> fence": k.to(88), "one ant": Indicate(share), "every fence -> zero": k.to(1000),
           "comes home": [sd.lamp.animate(rate_func=there_and_back).set_stroke(width=18), Flash(side(0, 0), color=LIGHT, flash_radius=0.6, line_length=0.4)]}, hold=1)
    s.clear()


# ================================================================ 4: the slow step
SLAB = dict(theta=0, phi=0, zoom=0.93, center=(3.33, 0, 0), persp=0)


@scene(title="Something to count")
def to_count(s):
    k = Fence(3)
    sp = Space(**OBLIQUE)
    grid, light, fence = floor(sp), disc(sp), ring(sp, 8, H)
    skin = Group(sheet(sp, k, "back", mesh=(6, 6)), sheet(sp, k, "front", mesh=(6, 6)))
    lines = Group(*[sp.curve(lambda t: (8 ** (1 - t) * np.cos(a), 8 ** (1 - t) * np.sin(a), H * (1 - t) + 0.03), (0, 1), n=60, color=PULL, stroke_width=2.5) for a in OFF])
    turn, grown, rho = ValueTracker(0), ValueTracker(0), ValueTracker(2)
    globe, halo = swept(sp, 1.0, turn, opacity=0.5), sp.glow((0, 0, 0), color=LIGHT, radius=2.2, opacity=0.35)
    one = sp.dot((2, 0, 0), color=MOTH, radius=0.12)
    half = sp.label(Text("chance?", font_size=48, color=CHANCE), (2, 0, 0), RIGHT, buff=0.3)
    ball = swept(sp, rho, grown, color=WHITE, opacity=0.08, mesh=(24, 12), mesh_color=WHITE, mesh_opacity=0.3)
    s.play(FadeIn(Group(grid, light, skin, fence)), run_time=0.8)
    s.say("Now the moth, and here I have a problem, because that whole argument was about pulling on a sheet. You can't hang a sheet over a globe, and "
          "a chance doesn't pull on anything, so why should every sphere have the same total?",
          {"pulling": ShowCreation(lines, lag_ratio=0), "You can't": [FadeOut(Group(skin, lines, fence)), sp.animate(run_time=2).orient(**{**LEVEL, "zoom": 0.95, "center": (0, 0, 0)}), FadeOut(grid)],
           "over a globe": [FadeIn(globe, run_time=0.1), turn.to(1, run_time=1.2), FadeIn(halo), light.animate.set_opacity(0)],
           "a chance": [FadeIn(one), FadeIn(half)], "why should": [FadeIn(ball, run_time=0.1), grown.to(1, run_time=1)], "every sphere -> $": rho.to(4)})
    # a room full of them
    t, slab = ValueTracker(0), ValueTracker(9)
    moths = swarm(sp, t, slab)
    edge = swept(sp, 8, ValueTracker(1), color=WHITE, opacity=0.0, mesh=(24, 12), mesh_color=WHITE, mesh_opacity=0.25)
    s.say("I'd like something in the air that we can count. Let's fill the room with moths, out to a fence eight metres away, keep the fence crowded, "
          "take away every moth that touches the light, and let the crowd settle.",
          {"^": [FadeOut(Group(ball, half)), sp.animate(run_time=3).orient(zoom=0.47)], "fill": [FadeIn(moths), FadeOut(one)], "fill -> fence crowded": t.to(12, rate_func=linear),
           "a fence": FadeIn(edge), "take away -> $": t.to(300, rate_func=linear)})
    wall = ring(sp, 8, 0.8, stroke_width=4)
    c = np.array([2.7, 2.5, 0.8])
    here = sp.dot(c, color=YELLOW, radius=0.13)
    rounds = Group(*[ring(sp, 0.3, color=YELLOW, stroke_width=3).shift(c + 0.75 * np.array([np.cos(a), np.sin(a), 0])) for a in np.arange(8) * TAU / 8])
    full, none = Text("full", font_size=48).move_to([5.6, 0, 0]), Text("empty", font_size=48, color=BLACK).move_to([-3.1, 0, 0])
    s.say("Here's a thin slice, full at the fence and empty at the light. In between, the moths here a moment from now are the ones that were a step "
          "away, which leaves each spot as crowded as the average of the spots around it.",
          {"^": [sp.animate(run_time=2.5).orient(**SLAB), slab.to(0.9, run_time=2.5), FadeOut(edge), FadeOut(halo)], "^ -> $": t.to(400, rate_func=linear),
           "the fence": [FadeIn(wall), FadeIn(full)], "empty": FadeIn(none), "here a moment": FadeIn(here),
           "the ones": LaggedStart(*[ShowCreation(x) for x in rounds], lag_ratio=0.1), "average": Indicate(rounds)})
    hi, lo = Tex("1", font_size=72, color=CHANCE).move_to(full), Tex("0", font_size=72, color=BLACK).move_to(none)
    at2 = Group(Text("at 2 m", font_size=44, color=CHANCE), Text("57%", font_size=80, color=CHANCE)).arrange(DOWN, buff=0.3).move_to([5.75, 2.3, 0])
    r = ring(sp, 2, 0.8, color=CHANCE, stroke_width=5)
    s.say("That's the rule the chances obeyed, with the same values at both ends, and only one set of numbers can do that.",
          {"^ -> $": t.to(START - 70, rate_func=linear), "both ends": [FadeTransform(full, hi), FadeTransform(none, lo)]})
    s.say("If there were two, the gap between them would be zero at both ends and the average of its surroundings everywhere else. An average can't be "
          "higher than everything around it, so nowhere could that gap rise above zero.",
          {"^ -> $": t.to(START - 35, rate_func=linear), "higher than": Indicate(here), "rise above": FadeOut(Group(here, rounds))})
    s.say("In other words, we don't have to follow one moth to see where it ends up. We can count how many are here, at two metres. It's fifty-seven percent of "
          "what it is at the fence, and that's also a moth's chance of reaching the fence from there.",
          {"^ -> $": t.to(START, rate_func=linear), "at two metres": ShowCreation(r), "fifty-seven": FadeIn(at2), "a moth's chance": Indicate(at2)})
    # two counters
    glass = Group(*[sp.surface(lambda q, a: (q * np.cos(a), q * np.sin(a), 0 * q + 0.75), (0, R), (0, TAU), n=(4, 90), color=x, opacity=0.16, mesh=False, shade=0) for R, x in ((4, BLUE), (2, GREEN))])
    rims = Group(ring(sp, 2, 0.8, color=GREEN, stroke_width=5), ring(sp, 4, 0.8, color=BLUE, stroke_width=5))
    tags = Group(*[Text(w, font_size=44, color=x).move_to([5.75, y, 0]) for w, x, y in (("in at 4 m", BLUE, 2.95), ("in at 2 m", GREEN, -1.55))])
    nums = Group(*[live(lambda: Integer(counted(t, j), font_size=90, color=x).move_to([5.75, y, 0])) for j, x, y in ((1, BLUE, 1.95), (0, GREEN, -2.55))])
    s.say("Now put in two clear globes, at two metres and at four, and count the moths coming in through each, all the way round, minus the ones going "
          "back out. Which counter would you expect to run faster?",
          {"^": FadeOut(Group(r, at2, hi, lo)), "at two metres": [FadeIn(glass[1]), ShowCreation(rims[0])], "at four": [FadeIn(glass[0]), ShowCreation(rims[1])],
           "count the moths": [FadeIn(tags), FadeIn(nums)], "count the moths -> $": t.to(START + 90, rate_func=linear)})
    s.checkpoint("4.4", "Moths drift in through both globes. Which counter runs faster, the one at two metres or the one at four?")
    s.play(t.to(START + 120, run_time=3, rate_func=linear))
    band = sp.surface(lambda q, a: (q * np.cos(a), q * np.sin(a), 0 * q + 0.78), (2, 4), (0, TAU), n=(4, 90), color=YELLOW, opacity=0.2, mesh=False, shade=0)
    s.say("They stay together, give or take a few dozen. If more kept coming in through the big globe, moths would pile up between the two, and a "
          "settled crowd doesn't pile up anywhere. That gives us our total back.",
          {"^ -> $": t.to(STEPS // 3 - 1, rate_func=linear), "They stay": Indicate(nums), "between the two": FadeIn(band), "That gives": [FadeOut(band), Indicate(nums)]}, hold=0.5)
    s.clear()


# ================================================================ 5
@scene(title="Sixty and forty")
def drift(s):
    sp = Space(**SLAB)
    t, slab = ValueTracker(700), ValueTracker(0.9)
    moths, light = swarm(sp, t, slab), swept(sp, 1.0, ValueTracker(1), opacity=0.5)
    rim = ring(sp, 2, 0.8, color=GREEN, stroke_width=5)
    s.add(moths, light, rim)
    # a layer one step thick on each side of the wall
    W, g = 3.3, np.random.default_rng(5)

    def layer(n, side):
        cols, rows = (5, n // 5) if n <= 40 else (6, n // 6) if n == 60 else (5, n // 5)
        xy = [((i + 0.5) / cols * (W - 0.3) + 0.15, (j + 0.5) / rows * 5.0 - 2.85) for i in range(cols) for j in range(rows)]
        xy = [(x + g.uniform(-.12, .12), y + g.uniform(-.1, .1)) for x, y in g.permutation(xy)]
        return Group(*[Dot([side * x, y, 0], radius=0.085, color=MOTH) for x, y in xy])
    wall = Line([0, -3.2, 0], [0, 2.4, 0], color=GREEN, stroke_width=5)
    IN, OUT = layer(40, -1), layer(60, 1)
    n40, n60 = Text("40 inside", font_size=52).move_to([-W / 2 - 0.4, 3.2, 0]), Text("60 outside", font_size=52).move_to([W / 2 + 0.4, 3.2, 0])
    big = lambda txt, x, c: Tex(txt, font_size=72, color=c).move_to([x, 3.15, 0])

    def step(inside, outside):
        """Half of each layer steps through the wall, and half steps the other way."""
        i, o = len(inside) // 2, len(outside) // 2
        come = [LaggedStart(*[d.animate.shift(W * LEFT).set_color(YELLOW) for d in outside[:o]], lag_ratio=0.02), LaggedStart(*[d.animate.shift(W * RIGHT).set_opacity(0.35) for d in outside[o:]], lag_ratio=0.02)]
        go = [LaggedStart(*[d.animate.shift(W * RIGHT).set_color(ORANGE) for d in inside[:i]], lag_ratio=0.02), LaggedStart(*[d.animate.shift(W * LEFT).set_opacity(0.35) for d in inside[i:]], lag_ratio=0.02)]
        return come, go
    come, go = step(IN, OUT)
    t30, t20 = big(R"30 \text{ in}", -W / 2 - 0.4, YELLOW), big(R"20 \text{ out}", W / 2 + 0.4, ORANGE)
    net = Group(Arrow([1.5, 0, 0], [-1.5, 0, 0], buff=0, color=PULL, stroke_width=14), Tex("10", font_size=96, color=PULL)).set_backstroke(BLACK, 8)
    net[1].next_to(net[0], UP, 0.2)
    s.say("But I still need it to tell me how steep the crowd is. Nobody is steering these moths, so say there are sixty in a thin layer just outside a "
          "patch of the globe, and forty just inside.",
          {"^ -> say": t.to(780, rate_func=linear), "Nobody": sp.animate(run_time=3).orient(zoom=4.5, center=(2, 0, 0)),
           "say there are": [FadeOut(Group(moths, light)), FadeOut(rim), FadeIn(wall)], "sixty": [FadeIn(OUT), FadeIn(n60)], "forty": [FadeIn(IN), FadeIn(n40)]})
    s.say("Each moth is as likely to step one way as the other, and with thirty coming in and twenty going out, that leaves a drift of ten.",
          {"thirty coming in": [*come, FadeOut(n40, run_time=0.3), FadeIn(t30, time_span=(0.3, 0.9))], "twenty going out": [*go, FadeOut(n60, run_time=0.3), FadeIn(t20, time_span=(0.3, 0.9))],
           "that leaves": [Group(IN, OUT).animate.set_opacity(0.25), FadeIn(net, LEFT)]})
    A, B = layer(50, -1), layer(50, 1)
    c2, g2 = step(A, B)
    law = Tex(R"\text{drift} = \tfrac{1}{2}\,(\text{outside} - \text{inside})", font_size=72, t2c={R"\text{drift}": PULL}).move_to([0, 3.1, 0])
    s.say("It's always half the difference. With fifty on each side there'd be none, and that's how the drift through a patch measures how quickly the "
          "crowd thins out there.",
          {"^": FadeOut(Group(t30, t20)), "always half": Write(law), "With fifty": [FadeOut(Group(IN, OUT, net)), FadeIn(A), FadeIn(B)], "each side": [*c2, *g2],
           "the drift": Group(A, B).animate.set_opacity(0.2), "a patch": FadeIn(net[0], LEFT)})
    s.play(FadeOut(Group(A, B, net[0], law, wall)), run_time=0.6)
    s.remove(sp)
    # the total, seen as 64 streams of drifting moths; 16 of them cross one patch
    sp = Space(**{**LEVEL, "zoom": 0.9, "center": (0.6, 0, 0)})
    n = 64
    i = np.arange(n) + 0.5
    el_, az_ = np.arcsin(1 - 2 * i / n), (2.39996 * i) % TAU
    az, el, half = -20 * DEG, 16 * DEG, 18 * DEG
    q4 = [(az + half * (a - 1.5) / 2, el + half * (b - 1.5) / 2) for a in range(4) for b in range(4)]
    out = ValueTracker(0)

    def ray(a, b, r): return r * np.array([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)])
    far = [sp.line(lambda: ray(a, b, 6.5), lambda: ray(a, b, 6.5 - 5.5 * out()), color=PULL, stroke_width=1.5, opacity=0.6) for a, b in zip(az_, el_)
           if abs((a - az + PI) % TAU - PI) > 24 * DEG or abs(b - el) > 24 * DEG]
    inner = [sp.line(lambda: ray(a, b, 6.5), lambda: ray(a, b, 6.5 - 5.5 * out()), color=PULL, stroke_width=2.5) for a, b in q4]
    rho = ValueTracker(2)
    globe, ball = swept(sp, 1.0, ValueTracker(1), opacity=0.5), swept(sp, rho, ValueTracker(1), color=WHITE, opacity=0.06, mesh=(24, 12), mesh_color=WHITE, mesh_opacity=0.18)

    def patch(a0, a1, b0, b1):
        def f(u, v):
            r = rho() * 1.005
            return r * np.cos(v) * np.cos(u), r * np.cos(v) * np.sin(u), r * np.sin(v)
        return sp.surface(f, (a0, a1), (b0, b1), n=(20, 20), color=WHITE, opacity=0.45, mesh=(1, 1), mesh_opacity=1, mesh_width=2.5, shade=0)
    whole = patch(az - half, az + half, el - half, el + half)
    quads = Group(*[patch(az + half * (u + 0.04), az + half * (u + 0.96), el + half * (v + 0.04), el + half * (v + 0.96)) for u in (-1, 0) for v in (-1, 0)])
    n16 = Text("16 through it", font_size=48).to_corner(UR, buff=0.6)
    n4 = Text("4 through each", font_size=48).to_corner(UR, buff=0.6)
    steep = Group(Text("on the floor: half as steep", font_size=44, color=ANT), Text("in the air: a quarter", font_size=44, color=MOTH)).arrange(DOWN, buff=0.3, aligned_edge=LEFT).to_corner(DL, buff=0.5)
    steep.set_backstroke(BLACK, 6)
    s.play(FadeIn(globe), FadeIn(ball), run_time=0.6)
    s.say("Both globes share out the same drift, but twice as wide now means four times the surface, and each patch gets a quarter of it. Out there the "
          "crowd is a quarter as steep, where the ant's sheet was half.",
          {"^": [FadeIn(Group(*far, *inner), run_time=0.1), out.to(1, run_time=2)], "share out": [FadeIn(whole), FadeIn(n16), Group(*far).animate.set_opacity(0.25)],
           "twice as wide -> four times": rho.to(4), "the surface": [FadeIn(quads), FadeOut(whole)],
           "each patch": [FadeOut(n16, UP), FadeIn(n4, UP)], "a quarter as steep": FadeIn(steep[1], UP), "the ant's sheet": FadeIn(steep[0], UP)}, hold=1)
    s.clear()


# ================================================================ 6
@scene(title="Half the climb")
def halfway(s):
    k = Fence(3)
    sp = Space(**SIDE)
    globe = swept(sp, 1.0, ValueTracker(1), opacity=0.5)
    sd = Side(moth, k, MOTH, globe=True)
    p = Piece(sd)
    f1, f2 = 4 / 7, 6 / 7
    r1, r2, r3 = riser(2, 0, f1), riser(4, f1, f2), riser(8, f2, 1)
    g1, g2 = tread(2, 4, f1), tread(4, 8, f2)
    who = Text("moth", font_size=48, color=MOTH).move_to(side(3.0, 0.87))
    below = Group(Side(ant, Fence(3), ANT).graph(3, color=ANT, opacity=0.6), Text("ant", font_size=48, color=ANT).move_to(side(5.6, 0.68)))
    s.play(FadeIn(globe), FadeIn(sd.axes), FadeIn(sd.fence), run_time=0.8)
    with s.say("Let's plot a moth's chance against its distance. From two metres to four it's a quarter as steep, for twice the distance, and this time it "
          "climbs only half as much, with the next doubling climbing half of that.", hold=1.5) as b:
        b("a moth's")
        s.play(ShowCreation(sd.curve), FadeIn(who), FadeIn(below), run_time=1.6)
        b.then("From two")
        s.play(FadeIn(p.mob, run_time=0.2), *p.to(up=0.25), run_time=0.8)
        b.then("for twice")
        s.play(*p.to(x=2, w=2, y=f1, up=0.1), run_time=1.3)
        b.then("climbs only")
        s.play(*p.to(v=0.5, up=0), run_time=0.8)
        s.play(LaggedStart(ShowCreation(r1), ShowCreation(g1), ShowCreation(r2), lag_ratio=0.3), run_time=1)
        b.then("next doubling")
        s.play(*p.to(x=4, w=4, y=f2, v=0.25), run_time=1)
        s.play(ShowCreation(r3), ShowCreation(g2), run_time=0.6)
    bars = [bar(a, b, opacity=o).set_stroke(BLACK, 1.5) for a, b, o in ((0, f1, 0.95), (f1, f2, 0.4), (f2, 1, 0.4))]
    s.play(FadeIn(sd.ruler), FadeOut(Group(p.mob, g1, g2, who, below)), LaggedStart(*[ReplacementTransform(r, x) for r, x in zip((r1, r2, r3), bars)], lag_ratio=0.2), run_time=1.2)
    s.add(sd.slices)
    s.remove(*bars)
    s.say("Push the fence away again, and watch the moth at two metres.",
          {"Push": [k.to(1, run_time=1.4), FadeIn(sd.far)], "the moth": [FadeIn(sd.dot), FadeIn(sd.drop), FadeIn(sd.level), FadeIn(sd.num)]})
    sd.fall(s)
    s.wait(2)
    # everything still to come
    parts = [bar(1 - 2.0 ** -j, 1 - 2.0 ** -(j + 1), color=WHITE, opacity=0.95).set_stroke(BLACK, 1.5) for j in range(1, 9)]
    names = [Tex(f"1/{d}", font_size=f).next_to(x, RIGHT, 0.2) for d, x, f in zip((2, 4, 8, 16), [bar(0, 0.5)] + parts, (54, 48, 40, 40))]
    names[0].shift(0.6 * UP), names[2].shift(0.06 * DOWN), names[3].shift(0.12 * UP)
    box = bar(0, 0.5, opacity=0).set_stroke(YELLOW, 4).set_z_index(5)
    s.say("It stops falling at a half, and I love the reason. The doublings still to come, a quarter, an eighth, a sixteenth and so on, only ever add up "
          "to the one it has already climbed.",
          {"a half": [FlashAround(sd.num), ShowCreation(box), FadeIn(names[0])], "a quarter": [FadeIn(parts[0]), FadeIn(names[1])],
           "an eighth": [FadeIn(parts[1]), FadeIn(names[2])], "a sixteenth": [FadeIn(parts[2]), FadeIn(names[3])],
           "and so on": LaggedStart(*[FadeIn(x) for x in parts[3:]], lag_ratio=0.3, run_time=1.2),
           "add up": [Group(*parts).animate(run_time=1.6).shift(TOP1 / 2 * DOWN), FadeOut(Group(*names), run_time=0.6)]}, hold=0.7)
    s.say("This moth has an even chance of never finding the lamp. [Pólya](Poya)'s one in three is messier, because of the grid, but it has the same cause.",
          {"never finding": Flash(sd.at(), color=MOTH)}, hold=0.5)
    s.clear()


# ================================================================ 7
@scene(title="The rocket")
def the_rocket(s):
    r = ValueTracker(2)
    sd = Side(moth, Fence(200), MOTH, globe=True, unit="")
    radii = Text("Earth radii", font_size=40, color=GREY_A).move_to(side(6, 0) + 0.45 * DOWN)
    c = side(0, 0)
    globe, world = [Circle(M, color=x, fill_opacity=0.45, stroke_width=3).move_to(c) for x in (LIGHT, EARTH)]
    at = lambda: side(r(), 1 - 1 / r())
    ship = live(lambda: pad(r(), at(), np.arctan(TOP1 / M / r() ** 2))).set_z_index(3)
    dot = Dot(side(2, 0.5), radius=0.11, color=MOTH)
    energy = Text("energy", font_size=40, color=CHANCE).move_to(sd.name)
    s.play(FadeIn(sd.axes), FadeIn(globe), FadeIn(sd.curve), FadeIn(sd.ruler), FadeIn(sd.slices), FadeIn(dot))
    shells = Group(*[Arc(0, a, radius=R * M, arc_center=c, color=GREY_B, stroke_width=2.5) for R, a in ((2, PI), (4, PI / 2))])
    w = np.arange(24) * TAU / 24 + TAU / 48
    rays = Group(*[Line(c + M * np.array([np.cos(a), np.sin(a), 0]), c + 9 * M * np.array([np.cos(a), np.sin(a), 0]), color=PULL, stroke_width=1.5,
                        opacity=0.6) for a in w])
    s.say("None of that needed a moth. Gravity spreads over spheres too, and twice as far from the Earth's centre it's a quarter as strong. If "
          "steepness is gravity, height is the energy it takes to climb.",
          {"a moth": FadeTransform(dot, ship),
           "Gravity": [FadeIn(world), FadeOut(globe), FadeIn(radii), ShowCreation(rays, lag_ratio=0, run_time=1.5), LaggedStart(*[FadeIn(x) for x in shells], lag_ratio=0.5),
                       Group(sd.curve, ship).animate.set_opacity(0.2), FadeOut(Group(sd.ruler, sd.slices, sd.ceiling))],
           "If steepness": [FadeOut(rays), FadeOut(shells), Group(sd.curve, ship).animate.set_opacity(1), FadeIn(Group(sd.ruler, sd.slices, sd.ceiling))],
           "height is": r.to(1, run_time=1.2), "the energy": FadeTransform(sd.name, energy)})
    km = Text("6,371 km up", font_size=44)
    flat = Polyline(np.array([side(x, np.log2(x) / 2) for x in np.linspace(1, 6.3, 90)]), color=ANT, stroke_width=3)
    flatname = Text("flat universe", font_size=48, color=ANT).move_to([-2.0, 3.0, 0])
    pulses = [bar(1 - 2.0 ** -j, 1 - 2.0 ** -(j + 1), color=WHITE, opacity=0.8) for j in range(1, 5)]
    s.say("The first Earth radius up costs half the price of leaving for good, the next doubling costs half of that, and a rocket with enough fuel can "
          "pay the whole bill, which in a flat universe would never end.",
          {"^ -> costs half": r.to(2), "costs half": FadeIn(km.next_to(side(2, 0.5), DR, 0.5)),
           "the next doubling -> whole bill": LaggedStart(*[Succession(FadeIn(b), FadeOut(b)) for b in pulses], lag_ratio=0.5),
           "the next doubling": FadeOut(km), "the next doubling -> whole bill": r.to(8.2, rate_func=rush_into),
           "in a flat -> $": ShowCreation(flat), "in a flat": FadeIn(flatname)}, hold=1.5)
    s.clear()


# ================================================================ 8
@scene(title="A ceiling")
def ceiling(s):
    sp = Space(**{**LEVEL, "zoom": 0.95, "center": (0.8, 0, 0)})
    ground = floor(sp).shift((0, 0, -ROOM))
    globe, halo = swept(sp, 1.0, ValueTracker(1), opacity=0.6), sp.glow((0, 0, 0), color=LIGHT, radius=2.2, opacity=0.35)
    P, high, grown = indoors(117), ValueTracker(6), ValueTracker(0)
    m = Walker(sp, MOTH_WALK, MOTH, n=400)
    lid = sp.surface(lambda r, a: (r * np.cos(a), r * np.sin(a), 0 * r + high()), (0, 9), (0, TAU), n=(20, 90), color=GREY_B, opacity=0.1, mesh=(9, 24), mesh_opacity=0.5, shade=0)
    s.play(FadeIn(Group(ground, globe, halo, m.trail, m.dot)), run_time=0.8)
    s.say("So far the moth has had all of space to get lost in. Suppose there's a ceiling above it, while the floor still goes on "
          "forever.",
          {"^ -> to get lost in": m.go(len(MOTH_WALK) - 1), "suppose": [FadeOut(Group(m.trail, m.dot)), sp.animate(run_time=2.5).orient(zoom=0.62, center=(0, 0, 0))],
           "a ceiling": [FadeIn(lid, run_time=0.5), high.to(ROOM, run_time=1.5)]})
    rho = ValueTracker(4)
    ball = swept(sp, 4, ValueTracker(1), color=WHITE, opacity=0.1, mesh=(24, 12), mesh_color=WHITE, mesh_opacity=0.35)

    def belt(R, tiles, color=CHANCE):
        return sp.surface(lambda a, z: (val(R) * np.cos(a), val(R) * np.sin(a), z), (0, TAU), (-ROOM, ROOM), n=(120, 6), color=color, opacity=0.6, mesh=(tiles, 2), mesh_color=WHITE, mesh_opacity=0.9, shade=0)
    b4, b8 = belt(4, 20), belt(8, 40)
    w = Walker(sp, P, MOTH)
    s.say("A fence far enough out is now only a belt between floor and ceiling, and twice as far out it's just twice as long. From there on every "
          "doubling costs the same again, and the moth is certain to find the lamp, however high the ceiling.",
          {"A fence": FadeIn(ball), "only a belt": [FadeOut(ball), FadeIn(b4)], "twice as far": [sp.animate(run_time=1.5).orient(zoom=0.55), FadeIn(b8)],
           "the moth is": [Group(b4, b8).animate.set_opacity(0.12), sp.animate(run_time=2).orient(zoom=0.8), FadeIn(w.dot), FadeIn(w.trail, run_time=0.1)], "the moth is -> $": w.go(len(P) - 1)}, hold=0.4)
    # the wood again, with a floor and a canopy
    g = np.random.default_rng(3)
    at = [(i + 0.5 + g.uniform(-.25, .25), j + 0.5 + g.uniform(-.25, .25)) for i in range(-9, 9) for j in range(-9, 9)]
    at = [q for q in at[::2] if np.hypot(*q) > 1.4]
    trunks = sp.curve(np.concatenate([[(*q, -ROOM), (*q, ROOM), [np.nan] * 3] for q in at]), color=GREEN_E, stroke_width=3, opacity=0.5)
    couple = Group(*[sp.dot((e, 0, 0), color=LIGHT, radius=0.16) for e in (-0.18, 0.18)])
    home = lambda P: np.r_[P, P[-1] * np.linspace(1, 0, 9)[1:, None] + g.uniform(-.08, .08, (8, 3))]
    Q = np.r_[home(indoors(153))[::-1], home(indoors(151))]     # out from the couple (a walk run backwards is as good a walk), then back by another way
    bird = Walker(sp, Q, MOTH)
    s.say("What settles it is how fast the fence grows as you back away. In an endless wood, with the ground below and the treetops above, even a bird "
          "flying at random would have kept running into that couple.",
          {"how fast": Group(b4, b8).animate.set_opacity(0.5), "In an endless": [FadeOut(Group(b4, b8, w.trail, w.dot, globe)), halo.animate.set_opacity(0.15), FadeIn(couple), FadeIn(trunks), sp.animate(run_time=3).orient(zoom=0.9)],
           "the treetops": lid.animate.set_color(GREEN), "a bird": [FadeIn(bird.dot), FadeIn(bird.trail, run_time=0.1)], "a bird -> $": bird.go(len(Q) - 1),
           "$": lambda: Flash(sp.project((0, 0, 0)), color=LIGHT, flash_radius=0.7, line_length=0.4)}, hold=3)
    s.clear()
