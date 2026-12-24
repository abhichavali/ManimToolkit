"""One short scene each from five fields, each built around one question: heat, a wake, a membrane, a flame, a queue."""
from ltk import *

TITLE = "Five small questions"
EVEN = dict(rate_func=linear)


# ---------------------------------------------------------------- 1. heat beside walkers
@scene(title="What a crowd of wanderers looks like")
def heat_and_walkers(s):
    X, Y, D, T, s0 = (-5.5, 5.5), (-1.75, 1.75), 0.25, 8.0, 0.12
    t = ValueTracker(0)
    crowd = walk(6000, D, T, start=np.random.default_rng(3).normal(0, s0, (6000, 2)), box=(*X, *Y), seed=5)
    u = heat(lambda x, y: np.exp(-(x * x + y * y) / (2 * s0 * s0)), D, T, X, Y, n=330)
    stage = Rectangle(X[1] - X[0], Y[1] - Y[0], color=GREY_D, stroke_width=1.5).move_to(1.75 * UP)
    dots = Particles(crowd, t, x_range=X, y_range=Y, radius=0.022).move_to(stage)
    plate = Field(u, t, vmax=0.018, cmap=["#000000", "#5c1a12", "#CF5044", "#FF862F", "#FFEA94"]).move_to(stage)

    ax = Axes((*X, 1), (0, 0.5, 0.5), width=X[1] - X[0], height=2.9).move_to(1.95 * DOWN)
    ax.y_axis.set_opacity(0)
    edges = np.linspace(*X, 56)

    def columns():
        h = np.histogram(crowd(t())[:, 0], edges)[0] / 6000 / (edges[1] - edges[0])
        top = np.minimum(np.repeat(h, 2), 1.15)
        return Polygon(*ax.c2p(np.r_[X[0], np.repeat(edges, 2)[1:-1], X[1]], np.r_[0, top, 0]), color=BLUE, stroke_width=1.5, fill_opacity=0.35)

    xs = np.linspace(*X, 330)

    def bell():
        g = u.at(t()).sum(0)
        return ax.get_graph(lambda x: np.minimum(np.interp(x, xs, g / (g.sum() * (xs[1] - xs[0]))), 1.15), color=YELLOW, clip=False)

    one = 11
    path = lambda x: np.append(crowd(x)[one] * 1.0, 0) + stage.get_center()
    clock1 = ValueTracker(0)
    walker = live(lambda: Dot(path(clock1()), radius=0.07, color=BLUE))
    trail = TracedPath(lambda: path(clock1()), color=BLUE_E, stroke_width=1.5)
    s.add(trail)
    s.frame.scale(0.4).move_to(stage)
    s.say("This dot takes a tiny step in a random direction, and then another, and each step ignores all the ones before it.",
          FadeIn(stage), FadeIn(walker), {"tiny step -> $": clock1.to(4, **EVEN)})
    s.say("If you asked me where it'll be ten seconds from now, I'd have to say I don't know.", {"^ -> $": clock1.to(7.5, **EVEN)}, hold=0.4)
    s.say("Let's release six thousand of them from the same spot, since a crowd can be predictable even when nobody in it is. What shape would you expect?",
          FadeOut(walker), FadeOut(trail), {"six thousand": FadeIn(dots, scale=8)}, hold=2.0)
    s.play(t.to(6, run_time=4, **EVEN), s.frame.animate(run_time=2).reset())
    s.say("Counting them in thin columns gives us something like a bell.", {"columns": [FadeIn(ax), FadeIn(cols := live(columns))]})
    s.say("Now forget the dots for a moment. What I want to show you is this metal plate with one hot point in the middle.",
          t.to(0, run_time=1.6), {"plate": [FadeOut(dots), FadeIn(plate)], "forget": cols.animate.set_opacity(0.0)})
    s.say("This plate has no randomness in it at all. The rule for heat is that each spot moves toward the average of its neighbors, which means peaks come down and dips fill in.",
          {"each spot -> $": t.to(6, **EVEN), "average": FadeIn(curve := live(bell))})
    s.wait(0.5)
    s.say("Those are two very different rules, so watch what happens when I put the dots back and run both on one clock.",
          {"dots": [cols.animate.set_opacity(1), FadeIn(dots), FadeOut(plate)], "run both": t.to(1.1, run_time=1.8)})
    s.play(t.to(8, run_time=5, **EVEN))
    s.wait(0.8)

    # why: one step of the walk, column by column
    H, w, base = np.array([0, 0.5, 1.3, 2.6, 3.6, 2.2, 1.0, 0.4, 0]), 1.3, -2.6
    x0 = [(k - 4) * w for k in range(9)]
    half = lambda k, up: Rectangle(w * 0.86, H[k] / 2, color=BLUE, stroke_width=1.5, fill_opacity=0.55).move_to((x0[k], base + H[k] / 4 + (H[k] / 2 if up else 0), 0))
    low, high = {k: half(k, False) for k in range(1, 8)}, {k: half(k, True) for k in range(1, 8)}
    floor = Line((-6.2, base, 0), (6.2, base, 0), color=GREY_B, stroke_width=2)
    s.say("I didn't expect them to agree. To see why they do, let's look at one step, with columns wide enough to see, and pretend a dot can only go one column left or one column right.",
          {"one step": [FadeOut(m) for m in (stage, dots, ax, cols, curve)], "columns wide": [FadeIn(floor), LaggedStart(*[FadeIn(Group(low[k], high[k]), 0.3 * UP) for k in range(1, 8)], lag_ratio=0.08)]})
    s.say("About half of each column goes left, and the other half goes right.",
          {"goes left": LaggedStart(*[low[k].animate.shift(0.12 * LEFT).set_color(TEAL) for k in range(1, 8)], lag_ratio=0.03),
           "goes right": LaggedStart(*[high[k].animate.shift(0.12 * RIGHT).set_color(YELLOW) for k in range(1, 8)], lag_ratio=0.03)})
    rest = lambda k: H[k + 1] / 2 if k < 8 else 0                    # what column k now stands on: half of its right neighbor
    s.play(LaggedStart(*[low[k].animate.move_to((x0[k - 1], base + H[k] / 4, 0)) for k in range(1, 8)], lag_ratio=0.03),
           LaggedStart(*[high[k].animate.move_to((x0[k + 1], base + rest(k + 1) + H[k] / 4, 0)) for k in range(1, 8)], lag_ratio=0.03), run_time=2.2)
    k = 4
    eq = Tex(R"\tfrac12\,\text{left} + \tfrac12\,\text{right}", font_size=64, t2c={R"\text{left}": YELLOW, R"\text{right}": TEAL}).move_to((0, 2.9, 0))
    others = [m for j in range(1, 8) for m, q in ((low[j], k + 1), (high[j], k - 1)) if j != q]
    s.say("What this column holds now is half of what its left neighbor had, plus half of what its right neighbor had, and that's the average of its neighbors.",
          {"this column": [m.animate.set_opacity(0.18) for m in others], "left neighbor": TransformFromCopy(high[k - 1], eq[R"\tfrac12\,\text{left}"][0]),
           "right neighbor": [FadeIn(eq["+"]), TransformFromCopy(low[k + 1], eq[R"\tfrac12\,\text{right}"][0])]})
    s.say("And that was the rule for heat. These dots follow it without aiming for anything.", hold=1.5)
    s.clear()


# ---------------------------------------------------------------- 2. a steady wind that won't hold still
@scene(title="Why a wire sings in the wind")
def wake(s):
    t, q = ValueTracker(0), ValueTracker(0)
    post = Circle(radius=0.6, color=GREY_B, stroke_width=2, fill_color=GREY_E, fill_opacity=1, z_index=1).shift(4.2 * LEFT)
    slow, fast = flow(post, 2, Re=30, T=6), flow(post, 2, Re=150, T=32)
    rake = np.linspace(-1.7, 1.7, 17)
    calm = Particles(slow.tracers(12000, rake=rake), q, radius=0.018, color=BLUE_B)
    smoke = Particles(fast.tracers(12000, rake=rake), t, radius=0.018, color=BLUE_B)
    spin = Field(fast.vorticity, t, vmin=-5, vmax=5).set_z_index(-1)
    s.say("Blow air slowly past a post, and the smoke slides around it the same way on both sides, as you'd expect, since nothing here prefers one side.",
          FadeIn(calm), FadeIn(post), FadeIn(Text("simulated in two dimensions", font_size=32, color=GREY_C).to_corner(UL, buff=0.35)), q.to(3.2, run_time=8, **EVEN))
    s.say("Now turn the wind up. It's still perfectly steady, and the post is still perfectly round, so what should change?",
          q.to(5.4, run_time=7, **EVEN), hold=1.5)
    s.play(FadeOut(calm), FadeIn(smoke), t.to(5.5, run_time=6.5, **EVEN), run_time=None)
    s.say("The wake starts to swing from side to side, even though nothing we put in has any rhythm to it.", {"^ -> $": t.to(10, **EVEN)})
    s.say("To see where the rhythm comes from, let me color the air by which way it's turning, blue for clockwise and red for the other way, and stop it here.",
          {"^ -> $": t.to(12.7, **EVEN), "color": [FadeIn(spin), smoke.animate.set_opacity(0.25)]})
    big, strip = np.array([-2.35, 0.05, 0]), np.array([-2.75, -0.95, 0])
    s.say("Air that rubs along the post starts to spin, and each side keeps feeding the curl behind it. The blue one has grown so big that it's dragging red air across behind itself.",
          {"each side": LaggedStart(*[ShowPassingFlash(Arc(a, d, 0.75, post.get_center(), color=WHITE, stroke_width=5), time_width=0.5) for a, d in ((PI, -2.4), (PI, 2.4))], lag_ratio=0.5, run_time=1.6),
           "blue one": CircleIndicate(Circle(0.55).move_to(big), color=WHITE), "red air": CircleIndicate(Circle(0.45).move_to(strip), color=WHITE)})
    s.say("The red strip cuts the blue curl off from its supply, and it drifts away, and that leaves the red side with room to grow, until the same thing happens to it.",
          {"^ -> $": t.to(14.6, **EVEN)}, hold=0.3)
    spot = np.array([0.2, 0.0, 0])
    ax = Axes((0, 16, 1), (-2, 2, 1), width=6.8, height=1.7).to_corner(DR, buff=0.4)
    back = BackgroundRectangle(ax, buff=0.2, fill_opacity=0.75)
    t0 = 14.6
    v = lambda x: fast(spot[0], spot[1], x)[..., 1] if np.ndim(x) == 0 else np.array([fast(spot[0], spot[1], a)[1] for a in x])
    ts = np.linspace(t0, t0 + 18, 900)
    vs = v(ts)
    trace = live(lambda: ax.get_graph(lambda x: np.interp(x + t0, ts, vs), x_range=(0, max(t() - t0, 0.02)), color=YELLOW, n=600))
    pin = GlowDot(spot, radius=0.25)
    wind = live(lambda: Arrow(spot, spot + max(abs(np.interp(t(), ts, vs)), 0.02) * np.sign(np.interp(t(), ts, vs)) * 0.7 * UP, buff=0, color=YELLOW, thickness=3))
    s.say("If I put a sensor here and record only the sideways wind, those turns become a wave.",
          {"sensor": [FadeIn(pin), FadeIn(wind)], "record": [FadeIn(back), FadeIn(ax), FadeIn(trace)], "record -> $": t.to(t0 + 2.5, **EVEN)})
    s.play(t.to(t0 + 8, run_time=5, **EVEN))
    s.say("Around a wire three millimeters thick, in a strong breeze, it swings about seven hundred times a second, which is fast enough to hear.",
          {"^ -> $": t.to(t0 + 14, **EVEN), "fast enough": Sound(700, volume=0.35, run_time=2.5)}, hold=1.2)
    s.clear()


# ---------------------------------------------------------------- 3. ions through a membrane
@scene(title="Nobody pushes the ions")
def ions(s):
    m = Membrane(pores=[-5.6, -2.8, 0, 2.8, 5.6])
    t = ValueTracker(0)
    OPEN, T = 6.0, 190.0
    w = m.walkers(220, 20, T=T, D=4, open=(OPEN, INF), seed=11)
    crowd = Particles(w, t, color=YELLOW_D, radius=0.055)
    n1 = Integer(lambda: w.above(t()), font_size=60).to_corner(UL, buff=0.4).set_backstroke(BLACK, 12)
    n2 = Integer(lambda: 240 - w.above(t()), font_size=60).to_corner(DL, buff=0.4).set_backstroke(BLACK, 12)
    s.say("This is the wall of a cell, two molecules thick, with two hundred and twenty ions on one side and only twenty on the other.",
          FadeIn(m), {"ions": FadeIn(crowd), "two hundred": FadeIn(n1), "only twenty": FadeIn(n2), "^ -> $": t.to(OPEN - 0.5, **EVEN)})
    s.say("Let's open the gates.", LaggedStart(*[c.animate.set_open(1) for c in m.channels], lag_ratio=0.1), t.to(OPEN, **EVEN))
    s.play(t.to(15, run_time=6, **EVEN))
    s.say("They pour through as if they knew where there was room, which is a lot for an ion to know, so let's follow one.", {"^ -> $": t.to(19.5, **EVEN)})
    # ion 65 is above at 19.5, goes down about 1 later, and is back up around 25
    who = 65
    seen = [int(w.where[int(x * (len(w.ts) - 1) / T), who]) for x in (19.5, 22.5, 29.5)]
    assert seen == [1, -1, 1], f"the walk changed: pick another ion ({seen})"
    where = lambda: np.append(w(t())[who], 0)
    ring = live(lambda: Dot(where(), radius=0.11, color=WHITE))
    tail = TracedPath(where, color=WHITE, stroke_width=3, tail=2.5)
    s.say("Down it goes, and then right back up. It's only being knocked about by the water, and can't tell which side is crowded.",
          crowd.animate.set_opacity(0.3), FadeIn(ring), FadeIn(tail), {"^ -> $": t.to(29.5, **EVEN)})
    s.say("I've left out electric charge, and that means no ion here prefers a side. If each one is only wandering, what makes the crowd move down?", hold=2)
    a = Group(Arrow(0.45 * UP, 0.45 * DOWN, buff=0, color=YELLOW), Integer(lambda: w.down(t()), color=YELLOW)).arrange(RIGHT, 0.2)
    b = Group(Arrow(0.45 * DOWN, 0.45 * UP, buff=0, color=RED), Integer(lambda: w.up(t()), color=RED)).arrange(RIGHT, 0.2)
    tally = Group(a, b).arrange(RIGHT, 0.9).move_to(3.1 * UP + 3.6 * RIGHT)
    box = BackgroundRectangle(tally, buff=0.25, fill_opacity=0.85)
    s.say("Let me rewind, and this time count every crossing, both ways.",
          FadeOut(ring), FadeOut(tail), crowd.animate.set_opacity(1), {"rewind": t.to(OPEN, run_time=2), "count": [FadeIn(box), FadeIn(tally)]})
    s.play(t.to(28, run_time=6, **EVEN))
    s.say("Any one ion is as likely to stumble into a gate from above as from below. There are just eleven times as many above, and at first there are eleven times as many stumbles.", {"^ -> $": t.to(38, **EVEN)})
    s.play(crowd.animate.set_opacity(0.25), run_time=0.4)
    s.play(t.to(172, run_time=2.5))
    s.play(crowd.animate.set_opacity(1), run_time=0.4)
    s.say("And once the two sides match, the ions don't stop. As many go up as come down, and from the outside it looks as if it's over.", {"^ -> $": t.to(182, **EVEN)}, hold=1.5)
    s.clear()


# ---------------------------------------------------------------- 4. where the heat of a flame comes from
@scene(title="Why a flame is hot")
def flame(s):
    a = Molecule("O=O.C.O=O", style="ball", bond=1.15).move_to(1.9 * UP)
    b = Molecule("O.O=C=O.O", style="ball", bond=1.15, like=a).move_to(1.9 * UP)
    s.frame.scale(0.68).move_to(1.9 * UP)
    s.say("This is methane, the gas in a stove, with the two oxygen molecules it takes to burn it.",
          FadeIn(a.parts[1]), {"two oxygen": [FadeIn(a.parts[0], RIGHT), FadeIn(a.parts[2], LEFT)]})
    s.say("Each of these bonds holds two atoms together, and pulling one apart costs energy. Burning begins by pulling them all apart, so how can a flame be hot?",
          {"pulling one -> energy": [a.atoms[0].animate(rate_func=there_and_back).shift(0.3 * LEFT), a.atoms[1].animate(rate_func=there_and_back).shift(0.3 * RIGHT),
                                      a.bonds[0].animate(rate_func=there_and_back).stretch(1.9, 0)],
           "all apart": LaggedStart(*[Indicate(x, scale_factor=1.0) for x in a.bonds], lag_ratio=0.1)}, hold=2)
    UP1, NET = 2642, -808                       # kJ per mole, from average bond energies
    ax = Axes((0, 1, 1), (-1000, 3000, 1000), width=9.5, height=3.6).move_to(1.9 * DOWN)
    p = ValueTracker(0)

    def E(x):
        x = np.asarray(x, float)
        sm = lambda v: np.clip(v, 0, 1) ** 2 * (3 - 2 * np.clip(v, 0, 1))
        return UP1 * sm(x / 0.5) + (NET - UP1) * sm((x - 0.5) / 0.5)
    zero = DashedLine(ax.c2p(0, 0), ax.c2p(1, 0), color=GREY_C, stroke_width=1.5)
    side = Line(ax.c2p(0, -1000), ax.c2p(0, 3000), color=GREY_B, stroke_width=2)
    name = Text("energy put in (kJ per mole)", font_size=36, color=GREY_B).next_to(side, UP, 0.12).align_to(side, LEFT)
    line = live(lambda: ax.get_graph(E, x_range=(0, max(p(), 0.002)), color=YELLOW))
    ball = live(lambda: GlowDot(ax.c2p(p(), float(E(p()))), radius=0.25))
    s.say("Let's keep a tally of the energy we put in, and take it slowly.", {"^": s.frame.animate(run_time=1.3).reset(), "tally": [FadeIn(side), FadeIn(zero), FadeIn(name)], "slowly": [FadeIn(line), FadeIn(ball)]})
    up_ = Text("about 2640 to pull apart", font_size=32, color=RED).next_to(ax.c2p(0.4, 2500), LEFT, 0.3).shift(0.12 * RIGHT)
    dn = Text("about 3450 back", font_size=32, color=GREEN).next_to(ax.c2p(0.62, 2500), RIGHT, 0.3)
    s.say("Breaking the old bonds costs about twenty-six hundred kilojoules per mole. [pause 0.6] Then the same nine atoms find new partners, and since these bonds are stronger, the atoms fall into them harder.",
          {"^ -> $": [TransformMatchingAtoms(a, b, rate_func=linear), p.to(1, **EVEN)], "twenty-six hundred": FadeIn(up_, UP)}, hold=0.5)
    s.say("That gives back about thirty-four hundred and fifty, which is eight hundred more than we paid.", {"thirty-four": FadeIn(dn, DOWN)})
    gap = DoubleArrow(ax.c2p(1, 0), ax.c2p(1, NET), buff=0, color=YELLOW, thickness=3).shift(0.25 * RIGHT)
    s.say("That leftover is the flame. I used to think of fuel as something with energy packed inside it, and it's closer to say that carbon dioxide and water hold on tighter.",
          {"leftover": FadeIn(gap), "carbon dioxide": Indicate(b, scale_factor=1.08)})
    s.say("A real flame gets there in dozens of small steps, which I've drawn as one, but the total comes out the same.", {"the total": Indicate(gap)}, hold=1.5)
    s.clear()


# ---------------------------------------------------------------- 5. a line with nobody to blame
@scene(title="Why there's a line at all")
def queue(s):
    net = Network([("A", "R"), ("B", "R"), ("R", "C")], layout={"A": (-5.4, 3.0), "B": (-5.4, 0.2), "R": (0, 1.6), "C": (5.4, 1.6)}, radius=0.42)
    T = 40
    look = dict(service={"R": 5}, rate=2.25, capacity=10, T=T, speed=3)
    t, q = ValueTracker(3), ValueTracker(3)
    even = net.traffic([("A", "C"), ("B", "C")], q, regular=True, **look)
    rand = net.traffic([("A", "C"), ("B", "C")], t, seed=277, **look)
    ax = Axes((0, 25, 5), (0, 10, 5), width=11, height=2.2).move_to(2.35 * DOWN)
    lab = Text("waiting at R", font_size=36, color=GREY_B).next_to(ax, UP, 0.12).align_to(ax, LEFT)

    def trace(tr, clock, color):
        return live(lambda: ax.get_graph(lambda x: tr.waiting("R", x + 3), x_range=(0, max(clock() - 3, 0.05)), color=color, n=900, stroke_width=2.5))
    five = Text("5 per second", font_size=38, color=GREY_A).next_to(net.edge("R", "C"), UP, 0.25)
    four = Text("4.5 per second", font_size=38, color=GREY_A).move_to((-3.9, 1.6, 0))
    s.say("This router can pass on five packets every second, and only four and a half arrive, and you'd think this line would stay empty.",
          FadeIn(net), {"five packets": FadeIn(five), "four and a half": FadeIn(four), "stay empty": [FadeIn(even), FadeIn(ax), FadeIn(lab), FadeIn(c1 := trace(even, q, BLUE))]})
    s.play(q.to(10, run_time=6, **EVEN))
    s.say("And there isn't one, while they come evenly spaced. So let me keep the same average and the same router, but have the packets come at random moments, the way people click on things.",
          {"^ -> router": q.to(16, **EVEN), "random": [FadeOut(even), FadeIn(rand), FadeOut(c1)]})
    s.play(FadeIn(c2 := trace(rand, t, YELLOW)), t.to(16, run_time=12, **EVEN))
    assert max(rand.waiting("R", x) for x in np.linspace(3, 18, 600)) == 8
    s.say("The line got up to eight, and yet we aren't sending any more than before, so where does it come from?", {"^ -> $": t.to(18, **EVEN)}, hold=2)
    lull = live(lambda: Text("idle", font_size=38, color=RED).next_to(net["R"], UP, 0.15).set_opacity(float(rand.idle("R"))))
    s.say("Look at a quiet moment. The router sits idle, and that time is lost. It can't be saved up for the next burst.",
          FadeIn(lull), {"^ -> $": t.to(23, **EVEN)})
    s.say("So a burst adds to the line, but a lull can't take it below empty. The closer you run to full speed, the fewer lulls there are to catch up in, "
          "and at half speed you'd hardly see a line at all.", {"^ -> $": t.to(28, **EVEN)}, hold=1.5)
    s.clear()
