"""How a zebra gets its stripes: spreading can make a pattern.
OPEN WITH  the plain claim, run once: a gray zebra outline, one rule switched on at every point, and stripes come up in its coat.
AHA        A dark spot survives because spreading carries its brake next door faster than it carries the spot away. Movement: 18 blue dots stream through a wall, only 6 orange.
PICTURE    skin itself, always: the coat; a strip of it washing out; one cell with its two levels; two cells and the leak; three strips; a skin twice as long; two zebras.
WISH       "if something would carry the brake out of this cell and leave the activator": blocked by the brake catching up in a lone cell.
SLOW STEP  the two cells: made +18 +22, leaked -6 -18, net +12 +4, on (6, 2). Then in words: it brakes next door.
DOUBT      "the activator leaks too": answered inside the two cells, by running equal leaks.
EXAMPLE    Turing's 5a - 6b, 6a - 7b. Not special: any brake that wins at home and travels faster. (These leaks happen to be the fastest-growing width exactly.)
CHAIN      stripes appear, but one ingredient is spreading / so watch it alone: it flattens / so the reaction must do it, but alone it flattens too / but the reason it fails is a brake
           that stays, so let it leak: two cells grow / so what about a whole skin: one width wins / so a longer skin should get more stripes, and zebras do.
UNLIKE     no earlier videos. Known ones say "the inhibitor diffuses faster"; this one lets you add it up, and shows why there is a width."""
from ltk import *
import coat as C

TITLE = "How a zebra gets its stripes"
ACT, BRK = ORANGE, BLUE
colors({"a": ACT, "b": BRK})
J, DA, DB = C.J, C.DA, C.DB

# ---- facts
start = np.array([6., 2.])
assert np.allclose(J @ start, [18, 22]) and np.allclose([DA * 12, DB * 4], [6, 18]) and np.allclose(J @ start - [6, 18], 2 * start)
assert np.allclose(np.linalg.eigvals(J).real, -1, atol=1e-3)                                    # a lone cell always returns to balance
rate = lambda width: np.linalg.eigvals(J - (2 * PI / width) ** 2 * np.diag([DA, DB])).real.max()
assert rate(1.6) < 0 < rate(C.BEST) and rate(40) < 0 and abs(rate(C.BEST) - 2) < 1e-3
grows = lambda ratio: np.linalg.eigvals(J - 2 * DA * np.diag([1, ratio])).real.max() > 0
assert not grows(1.99) and grows(2.01)                                                         # the brake must leak more than twice as fast
lone = lambda t: np.array([6 + 24 * t, 2 + 24 * t]) * np.exp(-t)                                # solves x' = Jx from (6, 2)
even = lambda t: lone(t) * np.exp(-t)                                                           # two cells, both leaking at 0.5
pair = lambda t: start * np.exp(2 * t)                                                          # two cells, leaks 0.5 and 4.5

# ---- simulations
def noise(L, seed, amp=.12):
    n = int(L * 10); r = np.random.default_rng(seed)
    f = lambda: C.gaussian_filter(r.normal(size=n), 5, mode="reflect")
    x = f(), f(); return [amp * v / v.std() for v in x]
def ripple(width, L=40, amp=.25):
    x = (np.arange(int(L * 10)) + .5) / 10; w = amp * np.cos(2 * PI * x / width); return w, w / 3
SHORT, LONG = C.Strip(*noise(22.2, 4), 22.2, 12), C.Strip(*noise(44.4, 1), 44.4, 12)
N_SHORT, N_LONG = C.bands(SHORT(12)), C.bands(LONG(12))
assert (N_SHORT, N_LONG) == (5, 10), (N_SHORT, N_LONG)          # over 40 random starts: 5 or 6, and 9 to 12
NARROW, MIDDLE, WIDE = C.Strip(*ripple(1.6), 40, 14, cubic=False), C.Strip(*ripple(40 / 9), 40, 14), C.Strip(*ripple(40), 40, 14, cubic=False)
NOISE = C.Strip(*noise(40, 11), 40, 14)
STRIPED = C.Strip(SHORT(12), 0 * SHORT(12), 22.2, 8, react=False)

# ---- skin: balance is gray, more activator is darker
def tone(a):
    v = np.tanh(1.3 * np.asarray(a, float))
    return 0.56 - np.where(v > 0, 0.47, 0.40) * v
def skin_color(a):
    g = int(255 * float(tone(a))); return f"#{g:02x}{g:02x}{g:02x}"
def skin(row, width, height):
    g = (255 * tone(row)).astype(np.uint8)
    return Image(np.repeat(np.tile(g, (4, 1))[..., None], 3, 2), width=width).set_height(height, True)
def strip(f, t, width, height, at):
    img = live(lambda: skin(f(t()), width, height).move_to(at))
    return Group(img, Rectangle(width=width, height=height, color=GREY_B, stroke_width=1.5).move_to(at))

ZW, ZH = C.X1 - C.X0, C.Y1 - C.Y0
_m = {}
def zebra(name, t, size=9.4, at=ORIGIN, **k):
    """The outline with its coat at time t (a tracker), as an image with a clear background."""
    ts, f = C.coat(name=name, **k); h, w = f.shape[1:]
    if (w, h) not in _m: _m[w, h] = C.masks(w, h)
    near, far = _m[w, h]; alpha = (255 * np.maximum(near, far)).astype(np.uint8); dim = near + (1 - near) * .55
    def draw():
        u = float(np.interp(t(), ts, np.arange(len(ts)))); i = min(int(u), len(ts) - 2)
        a = (f[i] * (1 - u + i) + f[i + 1] * (u - i) - 128) / 60
        g = (255 * tone(a) * dim).astype(np.uint8)
        return Image(np.dstack([g, g, g, alpha]), width=size).move_to(at)
    k = size / ZW; c = np.array([(C.X0 + C.X1) / 2, (C.Y0 + C.Y1) / 2])
    P = lambda pts: [np.append((np.array(p) - c) * k, 0) + at for p in pts]
    rim = Polyline(P(list(C.smooth(C.NEAR)) + [C.smooth(C.NEAR)[0]]), color=GREY_B, stroke_width=1.5)
    eye = Dot(P([(4.18, 2.08)])[0], radius=.075 * k, color=BLACK)
    return Group(live(draw), rim, eye)
PLAINS = dict(name="plains", width=.36)
def at_body(x, y, width=9.4, at=ORIGIN):
    return np.array([(x - (C.X0 + C.X1) / 2) * width / ZW, (y - (C.Y0 + C.Y1) / 2) * width / ZW, 0]) + at

# ---- a cell: skin on top, the two levels inside, measured from balance
W, H, UNIT = 3.8, 3.9, .115
def cell(state, x):
    """state() -> (a, b). x is the center (a tracker)."""
    mid = lambda: np.array([x(), -.75, 0])
    box = live(lambda: Rectangle(width=W, height=H, color=GREY_B, stroke_width=2).move_to(mid()))
    top = live(lambda: Rectangle(width=W, height=.95, color=GREY_B, stroke_width=2, fill_color=skin_color(state()[0] / 9), fill_opacity=1).move_to(mid() + (H / 2 + .475) * UP))
    zero = live(lambda: DashedLine(mid() + (W / 2 - .25) * LEFT, mid() + (W / 2 - .25) * RIGHT, color=GREY_B, stroke_width=1.5))
    def bar(i, dx, col):
        def f():
            v = float(np.clip(state()[i], -15.5, 15.5)); y = v * UNIT
            return Rectangle(width=.8, height=max(abs(y), .02), color=col, fill_color=col, fill_opacity=.85, stroke_width=0).move_to(mid() + dx * RIGHT + y / 2 * UP)
        def g():
            v = state()[i]; y = float(np.clip(v, -15.5, 15.5)) * UNIT; sgn = 1 if v >= 0 else -1
            inside = abs(y) > 1.35
            return Tex(f"{v:+.0f}" if abs(v) >= .5 else "0", font_size=36, color=BLACK if inside else col).move_to(mid() + dx * RIGHT + (y + sgn * (-.27 if inside else .27)) * UP)
        return Group(live(f), live(g))
    return Group(top, box, zero, bar(0, -.8, ACT), bar(1, .8, BRK))

def rates(where=RIGHT * 3.4 + UP * .9):
    e1 = Tex(R"\frac{da}{dt} = 5a - 6b", font_size=60); e2 = Tex(R"\frac{db}{dt} = 6a - 7b", font_size=60)
    return Group(e1, e2).arrange(DOWN, buff=.7).move_to(where)


@scene(title="A coat with no map")
def gray_coat(s):
    t = ValueTracker(0); z = zebra(t=t, **PLAINS)
    s.add(z)
    s.say("This is the outline of a zebra, and for now its coat is one even gray, like an embryo's skin before any stripes are laid down.")
    s.say("I'm going to let two chemicals loose in this skin. They react, they spread, and every point follows exactly the same rule.",
          {"two chemicals -> $": t.to(3.2, rate_func=linear)})
    s.play(t.to(13.5, rate_func=rush_from), run_time=2.5)
    s.say("Nothing in that rule says where a dark band should go, and there's no drawing underneath to copy.")
    box = Rectangle(width=3.0, height=.34, color=YELLOW, stroke_width=3).move_to(at_body(-.35, .3))
    s.say("What I find strange is the spreading. That's what you'd use to get rid of a pattern, and this little strip of skin is enough to see it.",
          {"this little strip": ShowCreation(box)})
    s.play(FadeOut(z), box.animate.set_width(12, stretch=True).set_height(.9, stretch=True).move_to(2.2 * DOWN).set_color(GREY_B), run_time=1.2)


@scene(title="Spreading flattens")
def spreading(s):
    t = ValueTracker(0)
    sk = strip(STRIPED, t, 12, .9, 2.2 * DOWN)
    ax = Axes((0, 22.2), (-2, 2), width=12, height=3.4).move_to(.45 * UP)
    base = DashedLine(ax.c2p(0, 0), ax.c2p(22.2, 0), color=GREY_B, stroke_width=1.5)
    xs = (np.arange(222) + .5) / 10
    curve = live(lambda: Polyline([ax.c2p(x, y) for x, y in zip(xs, STRIPED(t()))], color=ACT, stroke_width=4))
    word = Text("$a$: amount of the dark chemical", font_size=36, color=ACT).to_corner(UL, buff=.5)
    s.add(sk[1]); s.play(FadeIn(sk[0]), run_time=.5)
    s.say("Here it is up close, and this curve is how much of the dark chemical there is at each place.",
          {"this curve": [ShowCreation(curve), FadeIn(base)], "dark chemical": FadeIn(word)})
    s.say("Now imagine switching the reactions off, so there's only spreading.", {"imagine": t.to(6, run_time=4)}, hold=.2)
    # one narrow bump, one wide
    u = ValueTracker(0)
    def bump(c, w):
        return lambda x: 3.0 * w * np.exp(-(x - c) ** 2 / (2 * (w * w + 2 * .5 * u()))) / np.sqrt(w * w + 2 * .5 * u())
    f1, f2 = bump(5.3, .7), bump(15.6, 2.4)
    both = lambda x: f1(x) + f2(x) - 1.7
    curve2 = live(lambda: Polyline([ax.c2p(x, y) for x, y in zip(xs, both(xs))], color=ACT, stroke_width=4))
    skin2 = live(lambda: skin(both(xs) * .8, 12, .9).move_to(2.2 * DOWN))
    s.play(FadeOut(base), FadeOut(curve), FadeIn(curve2), FadeIn(skin2), sk[1].animate.set_z_index(1), run_time=.8)
    peak = lambda c, w: np.array([ax.c2p(c, bump(c, w)(c) - 1.7)[0], ax.c2p(c, bump(c, w)(c) - 1.7)[1], 0])
    out = live(lambda: Group(*[Arrow(peak(5.3, .7) + d * .35 + .05 * DOWN, peak(5.3, .7) + d * 1.25 + .75 * DOWN, buff=0, color=YELLOW) for d in (LEFT, RIGHT)]))
    s.say("Look at the top of this narrow bump. The places on either side have less, and more leaks out than comes back.",
          {"either side": FadeIn(out)})
    s.say("This other bump is just as tall, but it bends more gently, and it takes far longer to go.",
          {"This other": FadeOut(out), "far longer -> $": u.to(2.2)})
    eq = Tex(R"\frac{\partial a}{\partial t} = D\, \frac{\partial^2 a}{\partial x^2}", font_size=60).move_to(2.6 * UP + .4 * RIGHT)
    s.say("You can measure a bend with a second derivative, and the rate of change at each spot is some constant times the bend there.",
          {"second derivative": FadeIn(eq[R"\frac{\partial^2 a}{\partial x^2}"]), "the rate of change": [FadeIn(eq[R"\frac{\partial a}{\partial t}"]), FadeOut(word)], "some constant": Write(eq)})
    s.say("The curly d's are there because the amount depends on place as well as time, and in time, this irons everything flat.",
          {"curly": Indicate(eq[R"\partial"]), "irons everything -> $": u.to(40)}, hold=.4)
    s.clear()


@scene(title="Reacting flattens too")
def one_cell(s):
    t, x = ValueTracker(0), ValueTracker(0); kick = ValueTracker(0)
    st = lambda: kick() * lone(t())
    c = cell(st, x)
    s.play(FadeIn(c[0]), FadeIn(c[1]), FadeIn(c[2]), run_time=.8)
    s.say("So it must be the reaction that builds stripes. Here's a single cell of skin, and this line inside it marks the balance where the skin stays gray.",
          {"this line": Indicate(c[2], color=YELLOW)})
    la = live(lambda: Tex(R"a", font_size=60).move_to((x() - .8, -2.35, 0))); lb = live(lambda: Tex(R"b", font_size=60).move_to((x() + .8, -2.35, 0)))
    na, nb = Text("activator", font_size=44, color=ACT).move_to((-3.6, -.4, 0)), Text("brake", font_size=44, color=BRK).move_to((3.2, -.4, 0))
    s.say("The orange one, the activator, darkens the skin and makes more of itself. It also makes this blue one, a brake, which clears both of them away.",
          {"orange": [FadeIn(c[3]), FadeIn(la), FadeIn(na), kick.to(1)], "blue one": [FadeIn(c[4]), FadeIn(lb), FadeIn(nb)]})
    eq = rates(); la0, lb0 = Tex("a", font_size=60).move_to((-4.1, -2.35, 0)), Tex("b", font_size=60).move_to((-2.5, -2.35, 0))
    s.play(x.to(-3.3), FadeOut(na), FadeOut(nb), run_time=1)
    s.say("In numbers, every unit of activator adds five to its own rate and six to the brake's, and every unit of brake takes off six and seven.",
          {"numbers": FadeIn(Group(eq[0][R"\frac{da}{dt} ="], eq[1][R"\frac{db}{dt} ="])),
           "adds five": TransformFromCopy(la0, eq[0]["5a"]), "six to": TransformFromCopy(la0, eq[1]["6a"]),
           "takes off six": TransformFromCopy(lb0, eq[0]["- 6b"]), "and seven": TransformFromCopy(lb0, eq[1]["- 7b"])})
    s.say("Suppose this cell has a head start, six extra activator and two extra brake.",
          {"six extra": Indicate(c[3][1]), "two extra": Indicate(c[4][1])})
    s.say("The activator climbs for a moment, but the brake climbs faster, catches up, and they sink back together until the cell is gray again.",
          {"climbs for": t.to(.75, run_time=1.8), "climbs faster -> $": t.to(7, rate_func=linear)})
    s.say("Each ingredient alone removes every difference you give it. What would you expect from both at once?", hold=1.8)
    s.play(t.to(0), x.to(-.2), FadeOut(eq, RIGHT), FadeOut(la), FadeOut(lb), run_time=1.5)


def wall(x=1.7):
    return Group(*[Line((x, y, 0), (x, y + .34, 0), color=GREY_B, stroke_width=6) for y in np.arange(-2.62, .9, .58)])

@scene(title="Two cells side by side")
def two_cells(s):
    t = ValueTracker(0); mode = ValueTracker(1); show = ValueTracker(0)
    L = lambda: pair(t()) if mode() > .5 else even(t())
    left, right = cell(L, ValueTracker(-.2)), cell(lambda: -show() * L(), ValueTracker(3.6))
    s.add(left)
    col = {"a": -4.5, "b": -3.0}
    def row(name, y, va, vb):
        return Group(Text(name, font_size=36).move_to((-6.75, y, 0), LEFT), Tex(va, font_size=48, color=ACT).move_to((col["a"], y, 0)), Tex(vb, font_size=48, color=BRK).move_to((col["b"], y, 0)))
    has, made, leaked, net = row("has", 2.2, "+6", "+2"), row("made", 1.0, "+18", "+22"), row("leaked", .1, "-6", "-18"), row("change", -1.2, "+12", "+4")
    sum_a, sum_b = Tex(R"5(6) - 6(2)", font_size=36).move_to((-4.7, .2, 0)), Tex(R"6(6) - 7(2)", font_size=36).move_to((-4.7, -.5, 0))
    s.say("Go back to that head start, and work out what this cell makes. Five sixes minus six twos is eighteen more activator. Six sixes minus seven twos is twenty-two more brake.",
          {"head start": [FadeIn(has[0]), TransformFromCopy(left[3][1], has[1]), TransformFromCopy(left[4][1], has[2])],
           "Five sixes": [FadeIn(made[0]), FadeIn(sum_a)], "eighteen": TransformFromCopy(sum_a, made[1]),
           "Six sixes": FadeIn(sum_b), "twenty-two": TransformFromCopy(sum_b, made[2])})
    s.say("The brake gains on the activator, and that's what kills the spot. What would really help is something that carries brake out of here, and leaves most of the activator.",
          {"gains": FlashAround(made[2]), "What would": [FadeOut(sum_a), FadeOut(sum_b)], "brake out": WiggleOutThenIn(left[4][0])})
    s.say("And we do know something that carries things out of a crowded place: spreading.", hold=.3)
    gate = wall()
    s.say("Imagine a second cell, as far below balance as this one is above, and let both chemicals leak through the wall.",
          {"second cell": [FadeIn(right), show.to(1, run_time=2)], "leak": FadeIn(gate)})
    s.say("The bigger the difference, the more gets through. The activator differs by twelve, and say half of that crosses each second, which is six.",
          {"differs by twelve": [Indicate(left[3][1]), Indicate(right[3][1])], "which is six": [FadeIn(leaked[0]), FadeIn(leaked[1])]})
    s.say("The brake differs by only four, but suppose it travels much better, and four and a half times that gets across: eighteen.",
          {"only four": [Indicate(left[4][1]), Indicate(right[4][1])], "eighteen": FadeIn(leaked[2])})
    line = Line((-6.75, -.55, 0), (-2.4, -.55, 0), color=GREY_B, stroke_width=2)
    s.say("Add it up. The activator made eighteen and lost six, and it's ahead by twelve. The brake made twenty-two, and lost nearly all of it.",
          {"add it up": ShowCreation(line), "ahead by": [FadeIn(net[0]), FadeIn(net[1])], "nearly all": FadeIn(net[2])})
    rng = np.random.default_rng(2)
    def dots(n, col, x0, x1):
        g = Group(*[Dot((x0 + dx, y, 0), radius=.075, color=col) for dx, y in zip(rng.uniform(-.3, .3, n), rng.uniform(-2.3, .7, n))])
        moves = [d.animate(run_time=1.5, path_arc=rng.uniform(-.5, .5)).set_x(x1 + rng.uniform(-.3, .3)) for d in g]
        return g, moves
    da, ma = dots(6, ORANGE, -1.0, 2.8); db, mb = dots(18, BLUE_B, .6, 4.4)
    s.say("The brake that this cell makes does most of its braking next door.",
          {"The brake": [FadeIn(da), FadeIn(db)], "makes": [LaggedStart(*mb, lag_ratio=.06), LaggedStart(*ma, lag_ratio=.2)]})
    s.play(FadeOut(da), FadeOut(db), t.to(.47, rate_func=linear), run_time=2.6)
    s.wait(3)
    s.say("The cell had six and two, and it gains twelve and four, the same three to one. In other words, a moment later you have this same picture, only taller, growing like e to the two t, while the skin next door turns pale.",
          {"^": t.to(0), "six and two": Indicate(Group(has[1], has[2])), "twelve and four": Indicate(Group(net[1], net[2])), "same picture -> two t": t.to(.47), "turns pale": Indicate(right[0], scale=1.05)})
    ghost = Group(leaked, net, line)
    eq2 = row("leaked", .1, "-6", "-2")
    s.say("You might object that the activator leaks too. It does, and if you give both the same slow leak, the brake stays home, catches up, and the two cells fade back to gray.",
          {"object": t.to(0), "same slow leak": [FadeOut(ghost), FadeIn(eq2)], 
           "the brake stays": [mode.to(0, run_time=.05)], "catches up -> $": t.to(3.2, rate_func=linear)}, hold=.3)
    s.say("This example is Alan Turing's, from nineteen fifty-two. And with a wall of the right thickness, any brake that leaks more than twice as fast as the activator will do.")
    s.play(FadeOut(Group(has, made, eq2, gate, left[1], left[2], left[3], left[4], right[1], right[2], right[3], right[4])), run_time=.8)
    s.play(FadeOut(left[0]), FadeOut(right[0]), run_time=.5)


@scene(title="One width wins")
def one_width(s):
    t = ValueTracker(0)
    e1 = Tex(R"\frac{\partial a}{\partial t} = 5a - 6b + \tfrac{1}{2}\, \frac{\partial^2 a}{\partial x^2}", font_size=54)
    e2 = Tex(R"\frac{\partial b}{\partial t} = 6a - 7b + \tfrac{9}{2}\, \frac{\partial^2 b}{\partial x^2}", font_size=54)
    eqs = Group(e1, e2).arrange(DOWN, buff=.45, aligned_edge=LEFT).move_to(2.1 * UP)
    n = 24; cells = Group(*[Square(.5, color=GREY_B, stroke_width=1.5, fill_color=skin_color(0), fill_opacity=1) for _ in range(n)]).arrange(RIGHT, buff=0).move_to(1.2 * DOWN)
    s.play(LaggedStartMap(FadeIn, cells, lag_ratio=.03), run_time=1)
    s.say("A real skin is a long row of cells, and these reaction-diffusion equations do the same bookkeeping at every spot: what's made there, plus what spreads in.",
          {"what's made": [FadeIn(e1[R"\frac{\partial a}{\partial t} = 5a - 6b"]), FadeIn(e2[R"\frac{\partial b}{\partial t} = 6a - 7b"])], "plus what": [Write(e1), Write(e2)]})
    ys, H1 = (2.35, 0, -2.35), 1.25
    ts = [ValueTracker(0) for _ in ys]
    strips = [strip(f, u, 9.6, H1, (1.7, y, 0)) for f, u, y in zip((NARROW, MIDDLE, WIDE), ts, ys)]
    tags = [Text(w, font_size=40).move_to((-6.7, y, 0), LEFT) for w, y in zip(("narrow", "in between", "wide"), ys)]
    s.play(FadeOut(eqs), cells.animate.set_width(9.6, stretch=True).set_height(H1, stretch=True).move_to((1.7, 0, 0)), run_time=.7)
    s.play(FadeOut(cells), *[FadeIn(st) for st in strips], *[FadeIn(g) for g in tags], run_time=.5)
    s.say("Think about three faint ripples. This narrow one bends so sharply that even the slow activator leaks away.",
          {"This narrow": Indicate(tags[0], color=YELLOW), "even the slow -> $": ts[0].to(3)})
    s.say("In the wide one, the brake is too far from the edge of its band to get out in time, so it catches up, as it did in the lone cell.",
          {"wide one": Indicate(tags[2], color=YELLOW), "so it catches -> $": ts[2].to(14)})
    s.say("But in between, the brake gets away and the activator doesn't.", {"in between": Indicate(tags[1], color=YELLOW), "gets away": ts[1].to(5, run_time=3.5, rate_func=linear)}, hold=1.2)
    v = ValueTracker(0); nz = strip(NOISE, v, 12, 1.6, ORIGIN + .3 * DOWN)
    s.play(*[FadeOut(Group(strips[i], tags[i])) for i in range(3)], FadeIn(nz), run_time=1)
    s.say("No skin is perfectly even, and a random unevenness like this has a little of every width in it. Watch what's left.",
          {"a little of every": v.to(3.2, run_time=3.5, rate_func=linear)})
    cub = Tex(R"\frac{\partial a}{\partial t} = 5a - 6b - a^3 + \tfrac{1}{2}\, \frac{\partial^2 a}{\partial x^2}", font_size=54).move_to(2.3 * UP)
    s.say("One more term, minus a cubed, stops the activator from growing forever, and the stripes settle.",
          {"minus a cubed": FadeIn(cub), "stops the activator -> $": v.to(14, rate_func=rush_from)})
    s.play(FadeOut(nz), FadeOut(cub), run_time=.7)


@scene(title="A ruler in the skin")
def ruler(s):
    v = ValueTracker(0); y1, y2 = 1.7, -1.3; k = 12.4 / 44.4
    short, long = strip(SHORT, v, 22.2 * k, 1.3, (0, y1, 0)), strip(LONG, v, 44.4 * k, 1.3, (0, y2, 0))
    br = Brace(short[1], UP); one = Text("one skin", font_size=40).next_to(br, UP, .15)
    br2 = Brace(long[1], DOWN); two = Text("twice as long", font_size=40).next_to(br2, DOWN, .15)
    s.play(FadeIn(short), FadeIn(long), run_time=.8)
    s.say("Here's something to predict. Take a skin, and another one that's twice as long. "
          "Does the long one get the same stripes at double the width, or twice as many?",
          {"Take a skin": [GrowFromCenter(br), FadeIn(one)], "twice as long": [GrowFromCenter(br2), FadeIn(two)]}, hold=2)
    s.play(v.to(12, rate_func=rush_from), run_time=3)
    s.say("We get five here and ten there, give or take one or two. The width comes from how fast these chemicals react and travel, and the skin's length isn't in that rule.",
          {"five": Indicate(one), "ten": Indicate(two)}, hold=.5)
    s.clear()


def finished(name, wide, at, **k):
    """A finished coat whose size follows the tracker `wide`."""
    ts, f = C.coat(name=name, **k); h, w = f.shape[1:]; near, far = C.masks(w, h)
    g = (255 * tone((f[-1] / 1.0 - 128) / 60) * (near + (1 - near) * .55)).astype(np.uint8)
    pic = np.dstack([g, g, g, (255 * np.maximum(near, far)).astype(np.uint8)])
    c = np.array([(C.X0 + C.X1) / 2, (C.Y0 + C.Y1) / 2]); q = C.smooth(C.NEAR, 5); q = np.vstack([q, q[:1]]) - c
    rim = live(lambda: Polyline([np.append(p * wide() / ZW, 0) + at for p in q], color=GREY_B, stroke_width=1.5))
    return Group(live(lambda: Image(pic, width=wide()).move_to(at)), rim)
R = 26 / 80                                         # stripes on a plains zebra against a Grevy's: also the ratio of the two embryos' lengths
assert abs(11 / 26 - .4) < .03 and abs(32 / 80 - .4) < .01      # mm of embryo per stripe (Bard)

@scene(title="Two zebras")
def two_zebras(s):
    w1, w2 = ValueTracker(6.5), ValueTracker(6.5)
    p1, p2 = np.array([-3.5, .4, 0]), np.array([3.5, .4, 0])
    plains = finished("plains", w1, p1, width=.36); grevy = finished("grevy", w2, p2, width=.36 * R, T=9, frames=2)
    n1, n2 = Text("plains zebra, about 26", font_size=40).move_to((-3.5, -2.7, 0)), Text("Grevy's zebra, about 80", font_size=40).move_to((3.5, -2.7, 0))
    s.play(FadeIn(plains), FadeIn(grevy), run_time=1)
    s.say("A plains zebra has about twenty-six broad stripes on its side, and a Grevy's zebra has around eighty narrow ones.",
          {"plains zebra": FadeIn(n1), "a Grevy's": FadeIn(n2)})
    m1, m2 = Text("3 weeks, 11 mm", font_size=40).move_to((-3.5, -2.7, 0)), Text("5 weeks, 32 mm", font_size=40).move_to((3.5, -2.7, 0))
    s.say("In the seventies Jonathan Bard proposed that both start with the same spacing, about four tenths of a millimeter, "
          "but the plains zebra gets its stripes at three weeks, and the Grevy's at five, in an embryo three times as long.",
          {"the same spacing": [w1.to(6.5 * R, run_time=2.5)], "at three weeks": FadeTransform(n1, m1), "at five": FadeTransform(n2, m2)}, hold=.3)
    n1b, n2b = Text("plains zebra", font_size=40).move_to((-3.5, -2.7, 0)), Text("Grevy's zebra", font_size=40).move_to((3.5, -2.7, 0))
    s.say("No embryo looks like this drawing, but let them grow, and the early stripes are stretched the most.",
          {"let them -> $": w1.to(6.5), "stretched": [FadeTransform(m1, n1b), FadeTransform(m2, n2b)]}, hold=1)
    t = ValueTracker(20); z = zebra(t=t, **PLAINS); maze = finished("maze", ValueTracker(9.4), ORIGIN, width=.36, guided=False, frames=2)
    s.play(*[FadeOut(m) for m in (plains, grevy, n1b, n2b)], FadeIn(z), run_time=1)
    s.say("I did help our first zebra. Left alone, this rule draws a maze, and I told the skin which way to run its stripes.",
          {"draws a maze": FadeIn(maze), "I told the skin": FadeOut(maze)})
    s.say("And nobody has caught the two chemicals in a real zebra yet, as far as I know.")
    s.say("Run it once more from gray, and each dark band is a place that happened to get slightly ahead, and each pale one is where its brake went.",
          {"^": t.to(0, run_time=.8), "each dark -> $": t.to(13.5, rate_func=rush_from)}, hold=2.3)
