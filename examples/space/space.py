"""Three questions a flat picture can't answer: a cut, a lamp and a hill."""
from ltk import *

TITLE = "One dimension up"
CUT, SOLID, LIGHT = YELLOW_D, BLUE_D, YELLOW
colors({"A": YELLOW, R"\pi": TEAL, "y": PINK})


# ================================================================ 1
@scene(title="One straight cut")
def one_cut(s):
    corner = np.array([-1, -1, 1]) / 3 ** 0.5                    # the way to the corner nearest the camera
    across, up = np.array([1, -1, 0]) / 2 ** 0.5, np.array([1, 1, 2]) / 6 ** 0.5
    sp = Space(theta=-32 * DEG, phi=64 * DEG, zoom=1.75, persp=0.35)
    n, d = ValueTracker([0.0, 0, 1]), ValueTracker(1.3)          # the knife: which way it faces, how far from the middle
    floor, cube = sp.floor(6, z=-1), sp.cube(2, color=SOLID, mesh_opacity=0.9)
    cut = sp.slice(cube, normal=n, at=d, cut=True, color=CUT, stroke_width=5)
    s.play(FadeIn(sp), run_time=1)
    s.say("Imagine cutting a cube of cheese straight through. If the knife is level, this new face is a square, and if we tilt it, that square stretches into a rectangle.",
          {"If the knife -> square": d.to(0.35), "tilt it -> rectangle": [n.to([0, -0.55, 0.835]), d.to(0.2)]})
    s.say("Before I go on, try to picture this: is there a single straight cut that leaves a perfect hexagon?")
    s.checkpoint("1.1", "One straight cut through a cube. Can the new face be a regular hexagon?")
    s.wait(2)
    K, C = 1.75, np.array([3.7, 0, 0])                           # the flat copy: its scale and its place
    pic = sp.lift(cut, to=C, scale=K, center=lambda: d() * unit3(n()), fill_opacity=0.3, stroke_width=5)
    s.play(d.to(1.95), n.to(list(corner)), sp.animate.orient(center=1.95 * unit3((0.85, -0.53, 0))), run_time=1.8)
    s.say("What would help is to run into as many faces as we can, so aim at this corner. The first nibble is a triangle, one side for each of the three faces that meet here.",
          {"Aim -> nibble": d.to(1.25), "triangle": pic.go(run_time=1.5), "three faces -> $": d.to(0.9)})
    s.say("As it goes deeper, this triangle runs into the other three faces, and each of those shaves off one of its corners.",
          {"goes deeper -> $": d.to(0.0, run_time=4.5)}, hold=0.5)
    mids = np.array([(1, 0, 1), (0, 1, 1), (-1, 1, 0), (-1, 0, -1), (0, -1, -1), (1, -1, 0)], float)
    at = [C + K * np.array([p @ across, p @ up, 0]) for p in mids]
    dots, flat = sp.balls(mids, 0.07, color=WHITE), Group(*[Dot(p, radius=0.09) for p in at])
    ghost = sp.cube(2, opacity=0, mesh_opacity=0.55)
    diag = sp.dashed((1, -1, 1), (-1, 1, 1), color=WHITE, stroke_width=3)
    side = sp.line(mids[0] + 0.02 * corner, mids[1] + 0.02 * corner, color=RED, stroke_width=9)
    edges = Group(*[Line(at[i], at[(i + 1) % 6], color=RED, stroke_width=9) for i in range(6)])
    s.say("Halfway through, every corner of the cut sits in the middle of an edge. This red side joins the midpoints of two edges of one square face, "
          "and that makes it exactly half as long as the diagonal.",
          {"^": FadeIn(ghost), "every corner": [FadeIn(dots), LaggedStart(*[GrowFromCenter(x) for x in flat], lag_ratio=0.15)],
           "red side": [ShowCreation(side), ShowCreation(edges[0])], "diagonal": ShowCreation(diag)})
    s.say("The other five faces are the same square, and all six sides are equal. What I like about this is that you can count it before you see it: one cut, six faces, and each face gives one side.",
          {"^": FadeOut(diag), "six sides -> equal": ShowCreation(edges[1:], lag_ratio=0.3), "equal": FadeOut(side),
           "one cut -> $": [sp.animate.face(corner, at=ORIGIN, zoom=K), Group(pic, flat, edges).animate.shift(-C), FadeOut(floor)]}, hold=2)
    s.clear()


def unit3(v): return np.array(v, float) / np.linalg.norm(v)


# ================================================================ 2
@scene(title="The curve on the wall")
def lamp(s):
    k, D = np.tan(35 * DEG), 1.3                                 # the beam's half angle, and how far the board is from the bulb
    a = ValueTracker(90 * DEG)                                   # the board's tilt: 0 is a ceiling, 90 degrees a wall
    normal = lambda: np.array([np.sin(a()), 0, np.cos(a())])
    inside = lambda x, y, z: np.abs(z) * k - np.hypot(x, y)      # > 0 in the light

    def board(x, y): return D * np.sin(a()) - y * np.cos(a()), x, D * np.cos(a()) + y * np.sin(a())

    def lit(x, y, z):
        b = np.clip(inside(x, y, z) * 14 + 0.5, 0, 1) * 1.6 / (1 + (x * x + y * y + z * z) / 5)
        return np.clip(np.array([0.13, 0.13, 0.15]) + b[..., None] * np.array([0.85, 0.70, 0.30]), 0, 1)
    sp = Space(theta=-54 * DEG, phi=78 * DEG, zoom=0.98, center=(0.9, -0.3, 0.1), persp=0.45)
    floor = sp.floor(7, z=-3.4)
    wall = sp.surface(board, (-2.7, 2.7), (-3.4, 3.6), n=130, color_fn=lit, opacity=1, mesh=False, shade=0.15)
    edge = sp.contours(wall, [0.0], by=inside, color=LIGHT, stroke_width=5)
    stand = Group(sp.line((0, 0, -0.6), (0, 0, -3.4), color=GREY_C, stroke_width=7), sp.revolve(lambda z: 0 * z + 0.55, (-3.4, -3.3), axis="z", color=GREY_C, mesh=False),
                  sp.revolve(lambda z: 0.38 - 0.22 * z, (-0.714, 0.37), axis="z", color=GOLD_A, caps=False, mesh=False, opacity=0.95), sp.glow(radius=1.1, color=LIGHT))
    beam = Group(*[sp.surface(lambda r, t: (r * k * np.cos(t), r * k * np.sin(t), e * r), (0.3, 7), (0, TAU), n=(40, 72), color=LIGHT, opacity=0.13,
                              mesh=False, shade=0, fade=5, cut=(normal, D)) for e in (1, -1)])
    s.play(FadeIn(Group(floor, stand, wall)), run_time=1.5)
    s.say("If there's a lamp near a wall where you are, look at the edge of the light it throws. It has this shape. But the shade is round, so why isn't the light?",
          {"this shape": ShowCreation(edge, run_time=1.5)}, hold=1.5)
    s.say("The light only gets out through this round hole, and that means that what leaves the lamp is a cone.",
          {"round hole": FadeIn(beam, run_time=1.5)})
    C, K = np.array([4.45, -0.6, 0]), 0.78
    sheet = Rectangle(5.4 * K, 7 * K, color=GREY_C, stroke_width=2).move_to(C + [0, 0.1 * K, 0])
    pic = sp.lift(edge, to=C, scale=K, normal=normal, center=lambda: D * normal(), stroke_width=5)
    names = [Text(x, font_size=52, color=LIGHT).move_to((C[0], 2.85, 0)) for x in ("circle", "ellipse", "parabola", "hyperbola")]
    s.say("Swap the wall for a board that you're holding flat above the lamp, and there's the circle we'd expect.",
          {"Swap -> flat above": [a.to(0), sp.animate.orient(theta=-50 * DEG, phi=66 * DEG, zoom=0.93, center=(1.6, -1.4, 0.1))], "circle": [FadeIn(sheet), pic.go(run_time=1.5), FadeIn(names[0], UP)]})
    s.say("Now tilt it. This end moves away from the bulb, where the light has spread farther, and the circle stretches into an ellipse.",
          {"tilt it -> stretches": [a.to(32 * DEG), sp.animate(rate_func=rush_from).orient(theta=-64 * DEG, phi=84 * DEG, center=(1.4, -1.9, 0.1))], "ellipse": FadeTransform(names[0], names[1])})
    s.say("Keep going until the board runs along the edge of the beam, so that the light on this side never quite reaches it. The curve can't close any more, and it's a parabola.",
          {"^ -> beam": a.to(55 * DEG), "a parabola": FadeTransform(names[1], names[2])})
    s.say("And a wall is the same board, stood upright, where the light going down hits it too. That shape by your lamp is a hyperbola. In other words, these four curves are one cone, cut straight through at four angles.",
          {"stood upright -> hits it": a.to(90 * DEG), "hyperbola": FadeTransform(names[2], names[3])}, hold=2)
    s.clear()


# ================================================================ 3
@scene(title="Pi in the bell curve")
def bell(s):
    g = lambda r: np.exp(-r * r)
    side = dict(theta=0, phi=90 * DEG, zoom=2.3, center=(0, 0, 0.5), persp=0)
    sp = Space(**side)
    curve = sp.curve(lambda x: (x, 0 * x, g(x)), (-2.6, 2.6), color=YELLOW, stroke_width=4)
    base = sp.line((-2.8, 0, 0), (2.8, 0, 0), color=GREY_B, stroke_width=2)
    under = sp.surface(lambda x, v: (x, 0 * x, v * g(x)), (-2.6, 2.6), (0, 1), color=YELLOW, opacity=0.35, mesh=False, shade=0)
    area = Tex(R"A = \sqrt{\pi}", font_size=72).move_to((4.3, 2.4, 0))
    s.play(FadeIn(base), ShowCreation(curve, run_time=1.5))
    s.say("The area under this bell curve is exactly the square root of pi. Whenever pi turns up there should be a circle somewhere, and I can't see one here.",
          {"area": FadeIn(under), "square root": Write(area)}, hold=0.3)
    turn, op = ValueTracker(0.001), ValueTracker(0.0)
    hill = sp.surface(lambda t, r: (r * np.cos(t * turn()), r * np.sin(t * turn()), g(r)), (-PI, 0), (0, 2.6), n=(140, 60), color=SOLID, opacity=0.8,
                      mesh=(24, 9), mesh_opacity=0.3)
    right = np.array([np.cos(20 * DEG), -np.sin(20 * DEG), 0])
    s.say("What if the curve had more room? Spin it about its middle, and it sweeps out this hill, where every level is a circle.",
          {"^ -> more room": [sp.animate.orient(phi=60 * DEG, theta=-20 * DEG, persp=0.4, zoom=1.7, center=1.55 * right + [0, 0, 0.1]), FadeOut(area, UP)],
           "Spin": [FadeIn(hill, run_time=0.2), FadeOut(under), turn.to(2, run_time=2.5)]})
    rings = sp.contours(hill, 5, color=WHITE, stroke_width=3)
    r, un = ValueTracker(0.05), ValueTracker(0.0)

    def shell(q, v):                                             # a strip 2 pi r long, rolled up (un = 0) or flat (un = 1)
        R = r() / max(1 - un(), 1e-3)
        w = PI * r() * q
        return R * np.sin(w / R), -r() + R * (1 - np.cos(w / R)), v * g(r())
    strip = sp.surface(shell, (-1, 1), (0, 1), n=(120, 6), color=TEAL, opacity=0.95, mesh=False)
    e1 = Tex(R"V = \int_0^\infty 2\pi r \, e^{-r^2} \, dr = \pi", font_size=48).move_to((3.7, 2.9, 0))
    s.say("Peel it into thin rings. Each one unrolls into a strip like this, two pi r long and e to the minus r squared tall, and all of them together "
          "come to exactly pi.",
          {"^": ShowCreation(rings), "thin rings": [FadeOut(rings), hill.animate.set_fill(opacity=0.25), FadeIn(strip, run_time=0.3), r.to(0.75)],
           "unrolls": un.to(1, run_time=1.3), "two pi r": FadeIn(e1[R"2\pi r"], UP), "e to the": FadeIn(e1[R"e^{-r^2}"], UP),
           "all of them": [un.to(0, run_time=0.7), Write(e1)], "together -> $": r.to(2.4)})
    y = ValueTracker(-1.6)
    cut = sp.slice(hill, normal=DOWN, at=lambda: -y(), base=0, color=YELLOW, opacity=0.7)
    C, K = np.array([4.2, -1.5, 0]), 0.98
    pic = sp.lift(cut, to=C, scale=K, center=lambda: (0, y(), 0), fill_opacity=0.4)
    ghost = Polyline(np.array([C + K * np.array([x, g(x), 0]) for x in np.linspace(-2.6, 2.6, 80)]), color=GREY_B, stroke_width=2)
    size = Tex(R"A \cdot e^{-y^2}", font_size=52).move_to((4.2, -2.45, 0))
    s.say("But we could also have cut this same hill straight across. Every slice is the bell curve again, only lower, by a factor of e to the minus y squared.",
          {"^": [FadeOut(strip), hill.animate.set_fill(opacity=0.55), curve.animate.set_opacity(0.25)], "straight across": FadeIn(cut), "Every slice": y.to(-0.9, run_time=1),
           "bell curve again": [pic.go(run_time=1.2), FadeIn(ghost, time_span=(1, 1.6))], "only lower -> $": y.to(-0.45), "factor": Write(size)})
    e2 = Tex(R"V = A \cdot A", font_size=48).next_to(e1, DOWN, 0.45, aligned_edge=LEFT)
    s.say("Call the area under the curve A. This slice has area A times that factor, the factor is itself a bell curve, and the slices add up to A times A.",
          {"^ -> itself": y.to(0.0), "the slices -> $": y.to(1.8), "A times A": Write(e2)})
    e3 = Tex(R"A^2 = \pi", font_size=72).move_to((4.3, 2.4, 0))
    s.say("That's one hill, measured twice, and it tells us that A squared is pi. The circles were there all along, one dimension up.",
          {"measured twice": FadeOut(Group(cut, pic, ghost, size)), "A squared": [FadeOut(e1), ReplacementTransform(e2, e3)],
           "one dimension -> $": [sp.animate.orient(**side), hill.animate.set_fill(opacity=0.35), curve.animate.set_opacity(1), TransformMatchingTex(e3, area.copy())]}, hold=0.8)
    s.clear()
