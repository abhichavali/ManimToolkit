"""Why a Kalman filter lets a worse answer improve a better one.

Open with: a claim that shouldn't be true, about one boat: blend a worse guess into a better one and beat both. On screen: the boat, large, as the fog comes in.
Aha: "a short step sideways hardly changes your distance from the boat": giving up a tenth of the radio saves 0.3 of rope and costs 0.03.
The picture: the boat. Guesses heap up around it, every arrow starts from it, the rope is tied to it, it sails, the storm rocks it, and it has the last shot.
The wish: halfway beats the radio, but why, and is halfway best? "Every blend at once, each with its miss as a length."
The slow step: two misses combine like the short sides of a right triangle (7 or 1 -> 49 and 1 -> 25 -> the arrow stands up, exactly halfway -> letters). Two scenes.
The hunt: "something had to be true, and I'll only name it at the very end." Planted on the thousand crossings, one hint at the right angle, paid off on the same heaps.
Their doubt: "both misses run along the bay, so what is up?" It stays open on purpose: it is the hint. Up means the two misses go together only by chance.
Example: 4 and 3, seven or one. Not special: any a and b, on the same column. Told, not derived: the similar triangles behind the share.
Chain: she should blend? | a thousand crossings say so, but why? | seven or one makes five, and 3, 4, 5 is a triangle: luck? | no, but is halfway best? | tie a rope and slide it
  | so how far along? | then sail on, round and round | but it all needed one thing: a storm takes it away, and then the best answer isn't even between the two.
Unlike the other examples: no troubled narrator and nothing confessed; the assumption is a hunt, and the end is a problem to take away, in the opening shot.
"""
from ltk import *

TITLE = "Two bad answers, one better one"
CAP, RAD, MIX, SEA, EXTRA = BLUE, ORANGE, YELLOW, TEAL, PINK

# ---- facts
miss = lambda k, a=4, b=3: np.hypot((1 - k) * a, k * b)                           # typical miss when the radio gets a share k
for a_, b_ in [(4, 3), (6.5, 3)]: assert ((a_ + b_)**2 + (a_ - b_)**2) / 2 == a_**2 + b_**2      # halfway between agreeing and disagreeing
assert ((4 + 3)**2, (4 - 3)**2) == (49, 1) and miss(.5) == 2.5 and abs(miss(.64) - 2.4) < 1e-9 and min(miss(k) for k in np.linspace(0, 1, 1001)) > 2.4 - 1e-9
assert round(.3 - (3 - miss(.9)), 2) == .03 and round(np.hypot(3, .4), 2) == 3.03  # saved 0.3, paid back 0.03; and the walk to one side
assert abs(10 + .64 * 5 - 13.2) < 1e-9
fix = lambda a, b=3: a * b / np.hypot(a, b)                                       # her error after a radio fix
drift = lambda r, q=3.2: np.hypot(r, q)                                           # and after the currents
A1 = drift(fix(10)); A2 = drift(fix(A1)); A3 = drift(fix(A2))
assert abs(drift(2.4) - 4) < 1e-9 and round(fix(10), 1) == 2.9 and [round(v, 2) for v in (A1, A2, A3)] == [4.30, 4.04, 4.00]
best = lambda c, a=4, b=3: (a * a - a * b * c) / (a * a + b * b - 2 * a * b * c)  # the radio's best share when the errors go together by c
assert best(0) == .64 and best(.75) == 1 and 17 < 10 + 5 * best(.9) < 18
STORM = .75                                                                       # then a tenth of her miss costs exactly what a tenth of the radio's saves
assert abs(.4 * STORM - .3) < 1e-9

# ---- a thousand crossings: how far each guess lands from the boat. A storm c makes the two misses go together and leaves their sizes alone
# The seed was picked so that this run sits close to theory (4, 3, 2.4) and its first crossing is easy to describe; PAIRS was picked to show an even split.
Z, W = np.random.default_rng(2109).standard_normal((2, 1000))
OFF_C = 4 * Z
off_r = lambda c=0: 3 * (c * Z + np.sqrt(1 - c * c) * W)
off_m = lambda c=0, k=.64: k * off_r(c) + (1 - k) * OFF_C
miss_in = lambda c, k=.64: float(np.sqrt(miss(k)**2 + 2 * c * (1 - k) * 4 * k * 3))  # the same blend in a storm
rms = lambda v: float(np.sqrt(np.mean(v**2)))
assert [round(rms(v), 1) for v in (OFF_C, off_r(), off_m())] == [4.0, 3.0, 2.4]
assert all(.65 < np.mean(abs(v) < w) < .69 for v, w in [(OFF_C, 4), (off_r(), 3), (off_m(), 2.4)])               # "two times out of three"
assert [round(v[0], 1) for v in (OFF_C, off_r(), off_m())] == [-3.1, 2.5, .5]                                     # the first crossing
PAIRS = range(482, 494)                                                           # twelve crossings in a row: six agree, and in the storm ten do
agree = lambda c: sum(OFF_C[i] * off_r(c)[i] > 0 for i in PAIRS)
assert agree(0) == 6 and agree(STORM) == 10 and abs(np.mean(OFF_C * off_r() > 0) - .5) < .02
assert [round(rms(v), 1) for v in (off_r(STORM), off_m(STORM))] == [3.0, 3.1] and round(miss_in(STORM), 1) == 3.1


# ---- the boat, floating at (x, y), and the bay: a number line in kilometers with bells standing on it
def boat(x, y, k=1, roll=0):
    p = lambda *pts: [(x + k * (a * np.cos(roll) - b * np.sin(roll)), y + k * (a * np.sin(roll) + b * np.cos(roll)), 0) for a, b in pts]
    part = lambda color, *pts: Polygon(*p(*pts), color=color, fill_opacity=1, stroke_width=0)
    return Group(Line(*p((.34, .2), (.34, .86)), color=GREY_A, stroke_width=2), part(GREY_C, (-.36, .5), (-.16, .5), (-.16, .76), (-.36, .76)),
                 part(GREY_B, (-.46, .18), (.2, .18), (.1, .54), (-.46, .54)), *[part(GREY_E, (a, .32), (a + .13, .32), (a + .13, .45), (a, .45)) for a in (-.37, -.16)],
                 part(WHITE, (-.66, .22), (.8, .28), (.52, -.12), (-.56, -.12)))


def bay(c, w, y):
    lo, hi = max(0, int(np.ceil(c - 7.3 / w))), int(np.floor(c + 7.3 / w))
    X = lambda km: (km - c) * w
    ticks = [Line((X(km), y - r, 0), (X(km), y + r, 0), color=GREY_B, stroke_width=1.5) for km in range(lo, hi + 1) for r in [.12 if km % 5 == 0 else .06]]
    return Group(Line((max(-7.3, X(0)), y, 0), (7.3, y, 0), color=GREY_B, stroke_width=2), *ticks)


def bell(mu, sd, color, c, w, y, rise=1, dim=1, top=2.1):
    if rise < .01 or dim < .01: return Group()
    km = np.linspace(max(mu - 3.2 * sd, c - 7.29 / w), min(mu + 3.2 * sd, c + 7.29 / w), 160)
    x = (km - c) * w
    pts = np.stack([x, y + rise * top * (4 / sd) * np.exp(-((km - mu) / sd)**2 / 2), 0 * x], 1)
    return Group(Polygon(*pts, (x[-1], y, 0), (x[0], y, 0), stroke_width=0, fill_color=color, fill_opacity=.18 * dim), Polyline(pts, color=color, stroke_width=3, opacity=dim))


FOG = """float hash(float2 q) { return fract(sin(dot(q, float2(127.1, 311.7))) * 43758.5453); }
float noise(float2 q) { float2 i = floor(q), f = fract(q); f = f*f*f*(f*(f*6.0 - 15.0) + 10.0);
  return mix(mix(hash(i), hash(i + float2(1,0)), f.x), mix(hash(i + float2(0,1)), hash(i + float2(1,1)), f.x), f.y); }
float2 turn(float2 q) { return float2(1.6*q.x + 1.2*q.y, 1.6*q.y - 1.2*q.x) + 5.3; }
float fbm(float2 q) { float2 a = turn(q), b = turn(a), c = turn(b), d = turn(c);
  return 0.42*noise(q) + 0.27*noise(a) + 0.16*noise(b) + 0.1*noise(c) + 0.05*noise(d); }"""


def fog(front, density, at=0):
    return Shader("""float n = fbm(float2((p.x + at)*0.4 + t*0.15, p.y*0.7 - t*0.04));
      float a = smoothstep(front - 1.5, front + 2.5, p.x + 4.0*(n - 0.5));
      a *= smoothstep(-2.7, -1.7, p.y) * (1.0 - smoothstep(-0.4, 2.2, p.y + 3.0*(n - 0.5)));
      a *= density * 0.96;
      return half4(half3(0.58, 0.62, 0.68) * (0.45 + 1.0*n) * a, a);""", (-7.11, 7.11), (-4, 4), height=8, uniforms=dict(t=now, front=front, density=density, at=at), helpers=FOG)


class Bay:
    """The opening shot: the boat where it really is, a guess on either side of it, and the blend."""
    c, w, y, k = 13, .55, -2.6, 2

    def __init__(self, rise=0, blend=0, mark=13.2, sd=2.4, km=12.6):
        T = ValueTracker
        X, y, self.km = self.X, self.y, km
        self.r1, self.r2, self.r3, self.mark, self.sd = T(rise), T(rise), T(blend), T(mark), T(sd)
        self.b1 = live(lambda: bell(10, 4, CAP, self.c, self.w, y, self.r1(), 1 - .5 * self.r3()))
        self.b2 = live(lambda: bell(15, 3, RAD, self.c, self.w, y, self.r2(), 1 - .5 * self.r3()))
        self.b3 = live(lambda: bell(self.mark(), self.sd(), MIX, self.c, self.w, y, self.r3()))
        self.line, self.ship = bay(self.c, self.w, y), boat(X(km), y, self.k)
        self.ten, self.fifteen = (self.number(v, str(v), col) for v, col in [(10, CAP), (15, RAD)])
        self.cap = Text("captain", color=CAP, font_size=40).move_to((X(6.6), y + 2.2, 0))
        self.rad = Text("radio", color=RAD, font_size=40).move_to((X(18.8), y + 2.6, 0))
        self.words = Group(self.ten, self.fifteen, self.cap, self.rad)

    def X(self, km): return (km - self.c) * self.w
    def number(self, km, text, color): return Tex(text, color=color, font_size=52).move_to((self.X(km), self.y - .55, 0)).set_backstroke(BLACK, 8)


# ---- three heaps around the boat: captain, radio, blend
ROWS, KM, TALL, BINS = (.7, -1.4, -3.5), 11 / 24, 1.5, np.arange(-12, 12.1, .8)


def heap(values, color, at, km, tall=0, bins=BINS, opacity=1):
    """The same bars as Pile, for a thousand misses that keep changing. Always this tall, or (tall=0) of constant area, so a narrow heap stands higher."""
    n, x = np.histogram(values, bins)[0], at[0] + bins * km
    unit = tall / n.max() if tall else .02
    return Group(*[Polygon((x[i] + .03, at[1], 0), (x[i + 1] - .03, at[1], 0), (x[i + 1] - .03, at[1] + unit * v, 0), (x[i] + .03, at[1] + unit * v, 0),
                           color=color, stroke_width=0, fill_opacity=.85 * opacity) for i, v in enumerate(n) if v])


def frame_of_heaps():
    names = Group(*[Text(t, color=col, font_size=40).move_to((-6.0, yy + .75, 0)) for t, col, yy in zip(("captain", "radio", "blend"), (CAP, RAD, MIX), ROWS)])
    lines = Group(*[Line((-5.5, yy, 0), (5.5, yy, 0), color=GREY_B, stroke_width=1.5) for yy in ROWS])
    return names, lines, DashedLine((0, 2.6, 0), (0, ROWS[2], 0), color=WHITE, stroke_width=1.5)


def span(half, color, y, x=0, km=KM):
    return Group(Line((x - half * km, y - .17, 0), (x + half * km, y - .17, 0), color=color, stroke_width=7))


# ---- the triangle: everything reads the same few trackers, and the boat floats at its corner
def seg(p, q, color, width=3, opacity=1):
    return Line(p, q, color=color, stroke_width=width, opacity=opacity) if np.linalg.norm(q - p) > .02 else Group()


def arr(p, q, color, opacity=1):
    return Arrow(p, q, buff=0, color=color, stroke_width=6, opacity=opacity) if np.linalg.norm(q - p) > .4 else seg(p, q, color, 6, opacity)


def corner(p, a, b, r=.32):
    u, v = (r * (np.array(q) - p) / (np.linalg.norm(np.array(q) - p) + 1e-9) for q in (a, b))
    return Polyline([p + u, p + u + v, p + v], color=WHITE, stroke_width=2.5)


def num(v): return str(round(v)) if abs(v - round(v)) < .005 else f"{v:.1f}" if abs(10 * v - round(10 * v)) < .05 else f"{v:.2f}"
def num1(v): return str(round(v)) if abs(v - round(v)) < .005 else f"{v:.1f}"


class Rig:
    """The boat at o; legs a (captain) and b (radio) with angle th between them; the blend takes shares sa and sb of them."""

    def __init__(self, a=4, b=3, sa=1, sb=1, th=PI / 2, o=(-4.3, -1.9), u=1, k=1.2, share=1):
        T = ValueTracker
        self.abc = T(0)                                           # 1: call the sides a and b instead of giving numbers
        self.a, self.b, self.sa, self.sb, self.th, self.ox, self.oy, self.u, self.k = T(a), T(b), T(sa), T(sb), T(th), T(o[0]), T(o[1]), T(u), T(k)
        self.share = T(share)                                     # how bright the two share arrows are
        flat = self.flat
        self.ship = live(lambda: boat(self.ox(), self.oy(), self.k()))
        self.ghosts = live(lambda: Group(seg(self.O(), self.A(), CAP, 3, .5), seg(self.O(), self.B(), RAD, 3, .5)))
        self.long = live(lambda: seg(self.A(), self.B(), GREY_A, 2.5))
        self.base = live(lambda: arr(self.O(), self.M(), RAD, self.share()))
        self.up = live(lambda: arr(self.M() + .16 * UP * flat(), self.E() + .16 * UP * flat(), CAP, self.share()))
        self.rope = live(lambda: seg(self.O(), self.E(), MIX, 5))
        self.end = live(lambda: Dot(self.E(), radius=.1, color=MIX))
        self.total = live(lambda: seg(self.O() + .8 * DOWN * flat(), self.E() + .8 * DOWN * flat(), MIX, 5))
        self.nB = live(lambda: Tex(self.name('b', self.b() * self.sb()), color=RAD, font_size=44).move_to((self.O() + self.M()) / 2 + .42 * DOWN))
        self.nA = live(lambda: Tex(self.name('a', self.a() * self.sa()), color=CAP, font_size=44).set_backstroke(BLACK, 8).move_to(
            (self.M() + self.E()) / 2 + .52 * UP * flat() + (.25 + .1 * len(self.name('a', self.a() * self.sa()))) * RIGHT * np.sin(self.th())))
        self.nT = live(lambda: Tex(num1(self.miss()), color=MIX, font_size=48).move_to(
            (self.O() + self.E()) / 2 + 1.2 * DOWN * flat() + ((.2 + .14 * len(num1(self.miss()))) * LEFT + .32 * UP) * np.sin(self.th())))
        self.square = live(lambda: corner(self.E(), self.O(), self.A()))
        self.square_up = live(lambda: corner(self.M(), self.O(), self.M() + UP))
        self.outA = live(lambda: Tex(num1(self.a()), color=CAP, font_size=48).move_to(self.beside(self.A(), 1)))
        self.outB = live(lambda: Tex(num1(self.b()), color=RAD, font_size=48).move_to(self.beside(self.B(), -1)))
        self.arrows = Group(self.base, self.up, self.nA, self.nB)

    def name(self, letter, v): return letter if self.abc() > .5 else num(v)
    def flat(self): return float(np.clip(10 * abs(np.cos(self.th())) - 9, 0, 1))   # 1 when the arrows lie along one line
    def O(self): return RIGHT * self.ox() + UP * self.oy()
    def A(self): return self.O() + self.u() * self.a() * (RIGHT * np.cos(self.th()) + UP * np.sin(self.th()))
    def B(self): return self.O() + self.u() * self.b() * RIGHT
    def M(self): return self.O() + self.sb() * (self.B() - self.O())
    def E(self): return self.M() + self.sa() * (self.A() - self.O())
    def beside(self, tip, side):
        v = (tip - self.O()) / np.linalg.norm(tip - self.O())
        return (tip + self.O()) / 2 + side * .42 * (UP * v[0] + LEFT * v[1])
    def mix(self, k, **kw): return [self.sb.to(k, **kw), self.sa.to(1 - k, **kw)]
    def miss(self): return np.linalg.norm(self.E() - self.O()) / self.u()
    def to(self, o, u): return [self.ox.to(o[0]), self.oy.to(o[1]), self.u.to(u)]


# ---- a thousand blends beside the rope: the bar under the heap reaches one rope length to each side
class Blends:
    x, y, km = 3.9, -2.3, .26

    def __init__(self, R):
        x, y, km = self.x, self.y, self.km
        self.bars = live(lambda: heap(R.sb() * off_r() * R.b() / 3 + R.sa() * OFF_C * R.a() / 4, MIX, (x, y), km, bins=np.arange(-12.5, 13)))
        self.width = live(lambda: span(R.miss(), MIX, y, x, km))
        self.radio = Group(span(3, RAD, y - .22, x, km), Text("radio alone", color=RAD, font_size=36).move_to((x, y - .85, 0)))
        self.line = Group(Line((x - 3.1, y, 0), (x + 3.1, y, 0), color=GREY_B, stroke_width=1.5))
        self.value = live(lambda: Tex(f"{R.miss():.1f}", color=MIX, font_size=72).move_to((x, 3.05, 0)))
        self.name = Text("a thousand of these blends", color=GREY_A, font_size=36).move_to((x, 2.25, 0))


@scene(title="A boat in the fog")
def in_the_fog(s):
    B, y = Bay(), Bay.y
    X = B.X
    km, front, density = ValueTracker(8.4), ValueTracker(9), ValueTracker(1)
    ship = live(lambda: boat(X(km()), y, B.k))
    s.frame.scale(.6).move_to((X(11), -1.35, 0))
    s.add(ship, fog(front, density), B.line)
    s.say("A boat is crossing a wide bay when the fog comes down, and the captain has to work out how far she's come from the engine and the clock.",
          {"^ -> $": km.to(B.km, rate_func=linear), "when the -> work out": front.to(-10, rate_func=linear)})
    h1, h2 = y + 2.1 * np.exp(-.5), y + 2.8 * np.exp(-.5)
    m1 = Arrow((X(10), h1, 0), (X(6), h1, 0), buff=0, color=CAP, stroke_width=4)
    m2 = Arrow((X(15), h2, 0), (X(18), h2, 0), buff=0, color=RAD, stroke_width=4)
    n1, n2 = Tex("4", color=CAP).next_to(m1, DOWN, .15), Tex("3", color=RAD).set_backstroke(BLACK, 8).next_to(m2, DOWN, .15)
    s.add(B.b1, B.b2, B.b3)
    s.say("She gets ten kilometers, but currents push a boat around without telling you, and a guess like hers is typically off by about four.",
          {"^": [s.frame.animate(run_time=2).reset(), density.to(.45, run_time=2)], "ten": FadeIn(B.ten, UP), "currents": [B.r1.to(1, run_time=1.6), FadeIn(B.cap, UP)], "typically off": GrowArrow(m1), "four": Write(n1)})
    s.say("Then a radio signal says fifteen, and the radio is the better of the two, typically off by only three.",
          {"fifteen": FadeIn(B.fifteen, UP), "the better": [B.r2.to(1, run_time=1.4), FadeIn(B.rad, UP)], "typically off": GrowArrow(m2), "three": Write(n2)})
    s.say("If you were the captain, what would you mark on the chart?", {"mark": Indicate(Group(B.ten, B.fifteen))}, hold=2.2)
    s.say("The Kalman filter in your phone is built on the claim that she should blend the two. Stirring a worse answer into a better one ought to spoil it, but the blend will typically land closer to the boat than either.",
          {"blend the two": [B.r3.to(1, run_time=1.8), FadeOut(Group(m1, m2, n1, n2))], "closer to the boat": Indicate(ship)}, hold=.8)
    s.clear()


@scene(title="A thousand crossings")
def a_thousand(s):
    t, big, low, px = ValueTracker(0), ValueTracker(2.6), ValueTracker(-1.2), ValueTracker(-4.5)
    ship, sea = live(lambda: boat(px(), low(), big())), live(lambda: Line((-7.3, low(), 0), (7.3, low(), 0), color=GREY_B, stroke_width=2))
    s.add(sea, ship)
    s.say("We can try it. Imagine this same foggy crossing a thousand times over, and drop a dot wherever a guess lands.", {"this same -> a dot": px.to(0)})
    first = [v[0] for v in (OFF_C, off_r(), off_m())]
    dots = [Dot((1.5 * v, -1.2, 0), radius=.15, color=col).set_z_index(1) for v, col in zip(first, (CAP, RAD, MIX))]
    tags = [Text(w, color=col, font_size=44).next_to(d, DOWN, .3) for d, w, col in zip(dots, ("captain", "radio", "blend"), (CAP, RAD, MIX))]
    across = Line(dots[0], dots[1], buff=0, color=MIX, stroke_width=5)
    s.say("On this first one the captain's guess falls three kilometers short, and the radio's goes two and a half too far. The blend, a little under two thirds of the way across, lands half a kilometer from the boat.",
          {"three kilometers": [FadeIn(dots[0], 2 * DOWN), FadeIn(tags[0])], "two and": [FadeIn(dots[1], 2 * DOWN), FadeIn(tags[1])],
           "a little -> across": ShowPassingFlash(across), "lands": [FadeIn(dots[2]), FadeIn(tags[2])], "half a": Flash(dots[2])}, hold=.3)
    names, lines, mid = frame_of_heaps()
    piles = [Pile(v, t, bins=BINS, width=11, height=TALL, origin=(0, yy, 0), color=col, labels=[], drops=1) for v, col, yy in zip((OFF_C, off_r(), off_m()), (CAP, RAD, MIX), ROWS)]
    s.say("Now give each of them a row, and let the other crossings run.",
          {"^": [FadeOut(Group(*tags)), big.to(1.2), low.to(2.6), *[d.animate.move_to((KM * v, yy + .08, 0)).scale(.6) for d, v, yy in zip(dots, first, ROWS)]], "a row": FadeIn(Group(names, lines, mid))})
    t.set_value(1); s.remove(*dots); s.add(*piles)
    s.play(t.to(16, run_time=2, rate_func=linear))
    s.play(t.to(1000, run_time=3.2, rate_func=lambda u: u**3))
    wide = [span(h, col, yy) for h, col, yy in zip((4, 3, 2.4), (CAP, RAD, MIX), ROWS)]
    off = [Tex(v, color=col, font_size=56).move_to((6.3, yy + .6, 0)) for v, col, yy in zip(("4", "3", "2.4"), (CAP, RAD, MIX), ROWS)]
    s.say("The captain's heap is the widest, the radio's is tighter, and the blend's is tighter still. Two times out of three, her guess is within four kilometers of the boat, the radio's within three, and the blend within two point four.",
          {"widest": Indicate(names[0]), "is tighter": Indicate(names[1]), "tighter still": Indicate(names[2]), "within four": [GrowFromCenter(wide[0]), FadeIn(off[0])], "within three": [GrowFromCenter(wide[1]), FadeIn(off[1])], "within two": [GrowFromCenter(wide[2]), FadeIn(off[2])]}, hold=.8)
    s.say("Something about these crossings had to be true for that to happen. I'll be leaning on it from here on without saying so, and I'll only name it at the very end, so see if you can catch it first.",
          {"these crossings": LaggedStart(*[Indicate(p) for p in piles], lag_ratio=.3), "the very end": Indicate(ship, scale_factor=1.25)}, hold=.6)
    s.clear()


@scene(title="Seven or one")
def seven_or_one(s):
    top, low = Rig(th=0, o=(-5.0, 1.9), u=.8, k=1.1), Rig(th=PI, o=(-5.0, -.7), u=.8, k=1.1)
    sea = [Line((-7.3, yy, 0), (.9, yy, 0), color=GREY, stroke_width=1.5) for yy in (1.9, -.7)]
    s.play(FadeIn(Group(*sea, top.ship, low.ship)), run_time=.7)
    lx, vx, ys = 1.5, 4.7, (1.9, -.7, -2.75)
    names = [Text(t, font_size=42, color=GREY_A).move_to((lx, yy, 0), LEFT) for t, yy in zip(("same way", "opposite ways", "typical"), ys)]
    put = lambda *texts: [Tex(t, font_size=56, color=MIX).move_to((vx, yy, 0), LEFT) for t, yy in zip(texts, ys)]
    plain, sq = put("7", "1"), put("7^2 = 49", "1^2 = 1", "25 = 5^2")
    s.say("To see why, take the smallest version there is. The radio is always off by exactly three and the captain by exactly four, each as likely to be ahead as behind.",
          {"exactly three": [GrowArrow(top.base), GrowArrow(low.base), FadeIn(top.nB), FadeIn(low.nB)], "exactly four": [GrowArrow(top.up), GrowArrow(low.up), FadeIn(top.nA), FadeIn(low.nA)], "as likely": [FadeIn(names[0], UP), FadeIn(names[1], UP)]})
    s.say("Blend them halfway, and her miss is half of the two added together, so let's find that total first. Miss the same way and it's seven, miss opposite ways and they mostly cancel, and leave one.",
          {"that total": [ShowCreation(top.total), ShowCreation(low.total)], "the same way": Indicate(names[0]), "seven": [FadeIn(top.nT), TransformFromCopy(top.nT, plain[0])], "opposite ways": Indicate(names[1]), "leave one": [FadeIn(low.nT), TransformFromCopy(low.nT, plain[1])]})
    rule = Line((lx, -1.75, 0), (6.9, -1.75, 0), color=GREY, stroke_width=2)
    s.say("What's typical, for a total that's sometimes seven and sometimes one? The usual way is to square them, average, and undo the square. A big miss counts for more that way, and near rocks I think it should.",
          {"What's typical": [FadeIn(names[2], UP), ShowCreation(rule)], "sometimes seven": Indicate(plain[0]), "sometimes one": Indicate(plain[1]), "square them": [FadeTransform(plain[0], sq[0]), FadeTransform(plain[1], sq[1])], "A big miss": Indicate(sq[0]["49"])})
    half = Tex(R"\frac{5}{2} = 2.5", font_size=64, color=MIX).move_to((-3.6, -2.95, 0))
    less = Tex("< 3", font_size=64, t2c={"3": RAD}).next_to(half, RIGHT, .3)
    s.say("Forty-nine and one average to twenty-five, and undoing the square gives five. Half of that is two and a half, already better than the radio's three.",
          {"Forty-nine": Indicate(sq[0]["49"]), "and one": Indicate(sq[1]["= 1"]), "twenty-five": FadeIn(sq[2]["25"], UP), "gives five": Write(sq[2]), "Half of": TransformFromCopy(sq[2]["5^2"], half), "better than": FadeIn(less, LEFT)}, hold=.8)
    s.say("And look, three, four, five. What I love about this is that nobody put a triangle in. We had a captain, a radio and some fog, and out comes the most famous right triangle there is.",
          {"^": [FadeOut(Group(low.ship, low.base, low.up, low.nA, low.nB, low.nT, low.total, *sea, *names, rule, *sq, half, less)), *top.to((-3.4, -2.4), 1.25), top.k.to(1.4)],
           "three": Indicate(top.nB), "four": Indicate(top.nA), "five": top.th.to(PI / 2, run_time=2.5), "right triangle": FadeIn(top.square_up)}, hold=1.2)


@scene(title="Straight up")
def straight_up(s):
    R = Rig(o=(-3.4, -2.4), u=1.25, k=1.4)
    s.add(R.ship, R.total, R.arrows, R.nT, R.square_up)
    # the squared distance from the boat, as a column: agree at the top, disagree at the bottom
    x0, x1, y0, H = 3.5, 4.2, -2.9, 5.3
    lev = lambda sq: y0 + H * sq / (R.a() + R.b())**2
    col = live(lambda: Polygon((x0, y0, 0), (x1, y0, 0), (x1, lev(R.miss()**2), 0), (x0, lev(R.miss()**2), 0), color=MIX, fill_opacity=.35, stroke_width=3))
    title = Text("squared distance", color=GREY_A, font_size=38).move_to((4.6, 3.3, 0))
    mid = lambda: lev(R.a()**2 + R.b()**2)
    half = live(lambda: DashedLine((x0 - .3, mid(), 0), (x1 + .7, mid(), 0), color=WHITE, stroke_width=2))
    more = live(lambda: Arrow((4.55, mid(), 0), (4.55, y0 + H, 0), buff=.04, color=EXTRA, stroke_width=5))
    less = live(lambda: Arrow((4.55, mid(), 0), (4.55, lev((R.a() - R.b())**2), 0), buff=.04, color=EXTRA, stroke_width=5))
    n = [Tex(t, font_size=50).move_to((5.05, max(lev(v), y0 + .15), 0), LEFT) for t, v in (("49", 49), ("25", 25), ("1", 1))]
    ab = lambda t, f, c=WHITE: live(lambda: Tex(t, font_size=50, color=c).move_to((5.05, f(), 0), LEFT))
    letters = [ab("(a+b)^2", lambda: y0 + H), ab("a^2 + b^2", mid), ab("(a-b)^2", lambda: max(lev((R.a() - R.b())**2), y0 + .2))]
    extra = [ab("+2ab", lambda: (mid() + y0 + H) / 2, EXTRA), ab("-2ab", lambda: (mid() + max(lev((R.a() - R.b())**2), y0 + .2)) / 2, EXTRA)]
    s.say("With numbers this friendly it could be luck. Here the two misses agree, pointing the same way, and this column is the squared distance from the boat, forty-nine.",
          {"^": [FadeOut(R.square_up), *R.to((-4.3, -1.9), 1), R.k.to(1.2)], "Here -> agree": R.th.to(0), "this column": [FadeIn(col, UP), FadeIn(title)], "forty-nine": FadeIn(n[0])})
    s.say("Swing the captain's arrow all the way round until they disagree, and the column sinks to one. Exactly halfway down, at twenty-five, the arrow stands straight up.",
          {"Swing -> disagree": R.th.to(PI, rate_func=linear), "to one": FadeIn(n[2]), "Exactly -> twenty-five": [R.th.to(PI / 2), ShowCreation(half)], "twenty-five": FadeIn(n[1]), "straight up": FadeIn(R.square_up)}, hold=1.5)
    s.say("It happens for any two arrows, a and b. Agreeing puts twice a times b on top of a squared plus b squared, disagreeing takes the same amount away, and halfway between them it's gone. We're left with Pythagoras, and the typical total is the long side.",
          {"^": [R.a.to(6.5), R.u.to(.74), FadeOut(R.nT), R.abc.to(1, run_time=.1), *[FadeTransform(n[i], letters[i]) for i in range(3)]], "Agreeing": [R.th.to(0), FadeOut(R.square_up)], "twice a": [GrowArrow(more), FadeIn(extra[0])],
           "disagreeing": R.th.to(PI), "same amount": [GrowArrow(less), FadeIn(extra[1])], "halfway": R.th.to(PI / 2), "it's gone": Indicate(letters[1]), "Pythagoras": FadeIn(R.square_up), "the long": Indicate(R.total)}, hold=.6)
    sea = Line((-7.3, -1.9, 0), (7.3, -1.9, 0), color=GREY_B, stroke_width=2)
    s.say("Both misses run along the bay, though, and no boat was ever off by four kilometers upward. For now, up is only a way of drawing that gets the distances right. If you're hunting, ask why it's a right angle and not some other.",
          {"^": [FadeOut(Group(col, title, half, more, less, *letters, *extra)), R.abc.to(0, run_time=.1), R.a.to(4), R.th.to(0), R.u.to(1), FadeIn(sea), FadeOut(R.square_up)], "upward": R.th.to(PI / 2), "the distances": [FadeIn(R.nT), Indicate(R.total)],
           "a right angle": FadeIn(R.square_up), "some other": FlashAround(R.square_up)}, hold=.8)
    s.play(FadeOut(sea), FadeOut(R.square_up), run_time=.5)


@scene(title="The rope")
def the_rope(s):
    R = Rig()
    H = Blends(R)
    s.add(R.ship, R.total, R.arrows, R.nT)
    s.say("So blending works, but I'd like to see why, and whether halfway is best. What would really help is every blend at once, each with its miss as a length.",
          {"every blend": [*R.to((-1.9, -2.6), 1.3), R.k.to(1.35)]})
    s.say("Halfway, both misses shrink by half, and a rope tied from the boat to the end of the arrows is as long as that blend is typically off, two and a half.",
          {"shrink by half": R.mix(.5), "a rope": [FadeIn(R.end), lambda: ShowPassingFlash(Line(R.O(), R.E(), buff=0, color=WHITE, stroke_width=9))],
           "that blend": [R.ox.to(-5.7), FadeIn(Group(H.line, H.bars, H.name), LEFT)], "two and": [TransformFromCopy(R.nT, H.value), FadeIn(H.width)]}, hold=.3)
    O = np.array([-5.7, -2.6, 0])
    tA, tB = Text("all captain", color=CAP, font_size=40).move_to(O + 5.5 * UP + .25 * RIGHT, LEFT), Text("all radio", color=RAD, font_size=40).move_to(O + 3.9 * RIGHT + .5 * DOWN)
    dA, dB = live(lambda: Dot(R.A(), radius=.1, color=CAP)), live(lambda: Dot(R.B(), radius=.1, color=RAD))
    s.say("Change the shares, and the end of the rope slides along this line, from all captain, four from the boat, to all radio, three from the boat.",
          {"this line": [FadeOut(Group(R.nA, R.nB, R.nT)), ShowCreation(R.long), ShowCreation(R.ghosts)], "all captain": [FadeIn(Group(tA, dA)), *R.mix(0)], "four from": FadeIn(R.outA), "all radio": FadeIn(Group(tB, dB)), "three from": FadeIn(R.outB)}, hold=.2)
    ring = lambda r, col, a0, a1: Arc(a0, a1 - a0, radius=r * 1.3, arc_center=O, color=col, stroke_width=2, opacity=.8)
    far, near = ring(3, RAD, 0, 95 * DEG), ring(2.7, MIX, -8 * DEG, 40 * DEG)
    s.play(*R.mix(1, rate_func=linear), run_time=4.3)
    s.play(*R.mix(.64), FadeIn(H.radio), ShowCreation(far), run_time=2.2)
    s.wait(1.2)
    s.say("Partway along, the rope is shorter than at either end, and the heap of a thousand such blends is at its narrowest. That's our two point four again.", {"either end": [Indicate(tA), Indicate(tB)], "narrowest": Indicate(H.width), "two point": Indicate(H.value)}, hold=.4)
    s.say("To see how that can happen, stand at all radio, three kilometers from the boat, and give up just a tenth of it. The radio's miss comes down from three to two point seven.",
          {"stand -> all radio": R.mix(1), "three kilometers -> a tenth": [s.frame.animate.scale(.5).move_to((-3.3, -1.7, 0)), FadeOut(Group(tB, R.outB, R.outA))]})
    n3 = Tex("3", color=RAD, font_size=30).move_to(O + (3.9 + .28) * RIGHT + .22 * DOWN)
    n27 = Tex("2.7", color=RAD, font_size=30).move_to(O + 1.3 * 2.05 * RIGHT + .25 * DOWN)
    n04 = Tex("0.4", color=CAP, font_size=30).set_backstroke(BLACK, 6).move_to(O + 2.95 * RIGHT + .74 * UP)
    s.play(R.sb.to(.9), FadeIn(n3), FadeIn(n27), ShowCreation(near), run_time=1.2)
    s.say("A tenth of the captain's miss comes in instead, that's point four, but it comes in sideways, and a short step sideways hardly changes your distance from the boat.",
          {"comes in instead": R.sa.to(.1), "point four": FadeIn(n04), "a short step": ShowPassingFlash(near.copy().set_stroke(MIX, 7), run_time=1.5), "the boat": Indicate(R.ship)}, hold=1.5)
    u = ValueTracker(0)
    at = lambda: O + 3.9 * RIGHT + 1.3 * u() * UP
    you, sight = live(lambda: Dot(at(), radius=.07, color=WHITE)), live(lambda: DashedLine(O, at(), color=WHITE, stroke_width=1.5))
    s.say("Imagine standing three kilometers away and walking four hundred meters to one side. You'd still be about three kilometers away.",
          {"standing": [FadeIn(you), FadeIn(sight), *[m.animate.set_opacity(.25) for m in (n04, n27)]], "walking -> side": u.to(.4), "still": ShowPassingFlash(far.copy().set_stroke(RAD, 7), run_time=1.5)})
    saved, paid = (Text(z, font_size=26, color=col).move_to((-1.5, yy, 0), LEFT) for z, col, yy in [("saves 0.3", RAD, -.6), ("pays 0.03", CAP, -1.05)])
    s.say("So she saves three tenths and pays back about three hundredths, and that's what the worse guess was good for.",
          {"^": [FadeOut(Group(you, sight)), *[m.animate.set_opacity(1) for m in (n04, n27)]], "saves": FadeIn(saved, UP), "pays": FadeIn(paid, UP)}, hold=1)
    s.play(s.frame.animate.reset(), *R.mix(.64), FadeOut(Group(near, n3, n27, n04, saved, paid)), FadeIn(Group(R.outA, R.outB)), run_time=1.6)
    s.clear(keep=[R.ghosts, R.long, R.total, R.end, R.base, R.up, R.ship, R.outA, R.outB, dA, dB])


@scene(title="How far along")
def how_far(s):
    R = Rig(sa=.36, sb=.64, o=(-5.7, -2.6), u=1.3, k=1.35)
    dA, dB = live(lambda: Dot(R.A(), radius=.1, color=CAP)), live(lambda: Dot(R.B(), radius=.1, color=RAD))
    s.add(R.ghosts, R.long, R.ship, R.total, R.end, R.base, R.up, R.outA, R.outB, dA, dB)
    head = Text("radio's share", color=RAD, font_size=44).move_to((3.7, 2.6, 0))
    eq = Tex(R"\frac{4^2}{4^2 + 3^2} = \frac{16}{25}", font_size=68).move_to((3.7, 1.1, 0))
    for part in eq["4^2"]: part.set_color(CAP)
    eq["3^2"].set_color(RAD)
    s.say("How far along should she go? The rope is shortest where it meets the line square on, and similar triangles turn that into a rule. The radio's share is her own miss squared, over the two squares added together. In other words, the more lost she is, the more she listens.",
          {"square on": [FadeIn(R.square), R.share.to(.3)], "The radio's share": FadeIn(head), "her own": TransformFromCopy(R.outA, eq["4^2"][0]), "the two squares": [TransformFromCopy(R.outA, eq["4^2"][1]), TransformFromCopy(R.outB, eq["3^2"])], "added": Write(eq), "the more she": Indicate(eq[R"\frac{16}{25}"])}, hold=.3)
    B = Bay(rise=1)
    ans = B.number(13.2, "13.2", MIX)
    s.clear()
    s.play(FadeIn(Group(B.ship, fog(-10, .45), B.line, B.b1, B.b2, B.words)), run_time=.8)
    s.add(B.b3)
    s.say("With a four and a three, for example, it's sixteen twenty-fifths of the way from ten to fifteen, at thirteen point two.",
          {"a four": Indicate(B.cap), "a three": Indicate(B.rad), "of the way -> fifteen": ShowPassingFlash(Line((B.X(10), B.y, 0), (B.X(13.2), B.y, 0), color=MIX, stroke_width=12)), "at thirteen": [B.r3.to(1), Write(ans)]}, hold=.8)


@scene(title="Sailing on")
def sailing_on(s):
    T, y, w = ValueTracker, Bay.y, Bay.w
    pos, e, sd, hue = T(12.6), T(.6), T(2.4), T(0)
    X = lambda km: (km - pos() - .4) * w
    B, clouds = Bay(rise=1, blend=1), fog(-10, .45, lambda: (pos() - 12.6) * w)
    ans = B.number(13.2, "13.2", MIX)
    est = live(lambda: bell(pos() + e(), sd(), interpolate_color(MIX, CAP, hue()), pos() + .4, w, y))
    off = live(lambda: Tex(f"{sd():.1f}", color=interpolate_color(MIX, CAP, hue()), font_size=56).set_backstroke(BLACK, 8).move_to((X(pos() + e()), y + 2.1 * 4 / sd() + .45, 0)))
    s.add(live(lambda: boat(X(pos()), y, B.k)), clouds, live(lambda: bay(pos() + .4, w, y)), B.b1, B.b2, B.words, ans, est)
    O, u = np.array([-6.2, 1.1, 0]), .7
    P, Q = O + 2.4 * u * RIGHT, O + 2.4 * u * RIGHT + 3.2 * u * UP
    tri = [arr(O, P, MIX), arr(P, Q, SEA), corner(P, O, Q, .25), seg(O, Q, CAP, 6)]
    nums = [Tex(t, color=c, font_size=44).move_to(p) for t, c, p in [("2.4", MIX, (O + P) / 2 + .35 * DOWN), ("3.2", SEA, (P + Q) / 2 + .5 * RIGHT), ("4", CAP, (O + Q) / 2 + .35 * LEFT + .15 * UP)]]
    def report(r):
        d = Dot((X(pos() + r), y, 0), radius=.15, color=RAD)
        return Succession(FadeIn(d, 3 * DOWN, run_time=.6), FadeOut(d, run_time=.8))
    s.say("Then she sails on, and the currents add a new miss, typically three point two, to the two point four she already had. Stand it up at a right angle, and she's back to four, until the radio speaks up again.",
          {"^": FadeOut(Group(B.b1, B.b2, B.words, ans)), "^ -> $": pos.to(24, rate_func=linear), "add a": FadeIn(off), "three point": [GrowArrow(tri[1]), FadeIn(nums[1])], "two point four": [GrowArrow(tri[0]), FadeIn(nums[0])],
           "right angle": FadeIn(tri[2]), "back to four": [ShowCreation(tri[3]), FadeIn(nums[2])], "three point -> back to four": [sd.to(4), hue.to(1), e.to(-2.4)], "speaks up": [lambda: report(2.5), sd.to(2.4), hue.to(0), e.to(.7)]}, hold=.3)
    # start badly lost: 10, then 2.9 | 4.3, 2.5 | 4.04, 2.4. One simulated voyage (seed 21): where the radio lands, how far off her mark is
    with s.say("Guess, drift, listen, and round again. That loop is the heart of a Kalman filter, and even if she starts out badly lost, a few rounds later nobody could tell.", hold=.5) as b:
        s.play(pos.to(30), sd.to(4), hue.to(1), e.to(-1.5), run_time=1.2)
        s.play(report(-1.4), sd.to(2.4), hue.to(0), e.to(-1), run_time=1)
        b.then("even if"); s.play(FadeOut(Group(*tri, *nums)), sd.to(10), hue.to(1), e.to(-7), run_time=1.2)
        for km, r, r0, before, e1, e0 in ((36, 1.1, fix(10), A1, .4, 5.2), (42, -5.4, fix(A1), A2, -1.9, 3.5), (48, -.1, fix(A2), A3, 1.2, -1.4)):
            s.play(report(r), sd.to(r0), hue.to(0), e.to(e1), run_time=.8)
            s.play(pos.to(km), sd.to(before), hue.to(1), e.to(e0), run_time=.95)
    s.clear()


@scene(title="What it needed")
def what_it_needed(s):
    c, rock, veil = ValueTracker(0), ValueTracker(0), ValueTracker(1)
    ship = live(lambda: boat(0, 2.6, 1.2, roll=rock() * np.sin(2.6 * now())))
    sea = Line((-7.3, 2.6, 0), (7.3, 2.6, 0), color=GREY_B, stroke_width=2)
    names, lines, mid = frame_of_heaps()
    now_off = lambda: miss_in(c())
    rows = list(zip((lambda: OFF_C, lambda: off_r(c()), lambda: off_m(c())), (lambda: 4, lambda: 3, now_off), (CAP, RAD, MIX), ROWS))
    bars = [live(lambda f=f, col=col, yy=yy: heap(f(), col, (0, yy), KM, TALL, opacity=veil())) for f, _, col, yy in rows]
    wide = [live(lambda h=h, col=col, yy=yy: span(h(), col, yy)) for _, h, col, yy in rows]
    off = [live(lambda h=h, col=col, yy=yy: Tex(num(round(h(), 1)), color=col, font_size=56).move_to((6.3, yy + .6, 0))) for _, h, col, yy in rows]
    # a few crossings, her guess joined to the radio's: slanted either way when the misses are unrelated, much the same way in a storm
    def pair(i):
        p, q = (KM * OFF_C[i], ROWS[0], 0), (KM * off_r(c())[i], ROWS[1], 0)
        return Group(Line(p, q, buff=0, color=WHITE, stroke_width=2.5), Dot(p, radius=.07, color=WHITE), Dot(q, radius=.07, color=WHITE))
    pairs = [live(lambda i=i: pair(i)) for i in PAIRS]
    s.play(FadeIn(Group(sea, ship, names, lines, *bars, *wide, *off, mid)), run_time=.8)
    s.say("Here are the thousand crossings again, and it's time to say what they needed. [pause 0.8] The captain's miss and the radio's miss had nothing to do with each other.",
          {"The captain's miss": Indicate(names[0]), "the radio's miss": Indicate(names[1])}, hold=.6)
    s.say("Join a few of her guesses to the radio's, and the lines run every which way. That's why the misses agreed only half the time, and why the arrow stood straight up.",
          {"Join": veil.to(.35), "her guesses -> every which way": LaggedStartMap(FadeIn, Group(*pairs), lag_ratio=.5)})
    s.say("Now imagine a storm that drags the boat and garbles the radio with it, so both guesses tend to miss the same way. She's still typically off by four and the radio by three, but look at the blend.",
          {"a storm -> same way": rock.to(.16), "drags -> same way": c.to(STORM), "She's still": [Indicate(names[0]), FadeOut(Group(*pairs)), veil.to(1)], "the radio by": Indicate(names[1]), "look at": Indicate(names[2])}, hold=.8)
    s.say("With the same recipe its heap is now wider than the radio's, and she'd do better to throw her own guess away.", {"wider": Indicate(off[2]), "throw": Dim(names[0], bars[0], wide[0], off[0])}, hold=.3)
    s.clear()
    R = Rig(o=(-5.1, -2.3), u=2.5, sb=.9, sa=.1, k=2.6)
    arcs = [Arc(-10 * DEG, 45 * DEG, radius=2.5 * r, arc_center=R.O(), color=col, stroke_width=2, opacity=.8) for r, col in [(3, RAD), (2.7, MIX)]]
    step = live(lambda: arr(R.M(), R.E(), CAP))
    paid = lambda: R.miss() - 2.7
    words = Group(Text("saves 0.3", color=RAD, font_size=52).move_to((3.3, 2.4, 0), LEFT), live(lambda: Text(f"pays {paid():.2f}" if paid() < .095 else f"pays {paid():.1f}", color=CAP, font_size=52).move_to((3.3, 1.5, 0), LEFT)))
    s.play(FadeIn(Group(*arcs, R.ship, R.total, R.base, step, R.end, words)), run_time=.8)
    s.say("That short step sideways leans away from the boat now, and the three tenths she saves, she pays straight back.",
          {"leans -> now": R.th.to(np.arccos(STORM)), "she saves": Indicate(words[0]), "pays": Indicate(words[1])}, hold=.6)
    s.say("So before you blend two answers, ask whether they could be wrong together.", hold=.3)
    s.clear()
    F = Bay(rise=1, mark=10 + 5 * best(.9), sd=2.8, km=17)
    roll = live(lambda: boat(F.X(17), F.y, F.k, roll=.06 * np.sin(2.6 * now())))
    far = F.number(10 + 5 * best(.9), "17.6", MIX)
    F.rad.move_to((F.X(14), F.y + 3.2, 0))
    s.play(FadeIn(Group(roll, fog(-10, .45), F.line, F.b1, F.b2, F.words)), run_time=.8)
    s.add(F.b3)
    s.say("And here's one to take with you. In a worse storm still, the captain says ten, the radio says fifteen, and her best mark is out past seventeen, beyond both.",
          {"says ten": Indicate(F.ten), "says fifteen": Indicate(F.fifteen), "past seventeen": [F.r3.to(1), FadeIn(far, UP)]}, hold=.5)
    s.say("Why is that no mistake? The hint is that one storm pushed both guesses, and pushed hers further.", hold=3)
