"""Four questions answered by moving things: a map of the plane, a simple rule, five pieces of a triangle, circles in a circle."""
from ltk import *

TITLE = "Four small wonders"
EVEN = dict(rate_func=linear)
WHEEL = [RED, YELLOW, GREEN, BLUE, PINK, RED]


# ---------------------------------------------------------------- 1. a root nobody can write down
def quintic(z): return z ** 5 - z + 1


ROOTS = np.roots([1, 0, 0, 0, -1, 1])
FIRST = max((z for z in ROOTS if z.imag > 0), key=lambda z: z.real)    # the first pair a growing circle meets


@scene(title="A promise about an equation")
def promise(s):
    eq = Tex("z^5 - z + 1 = 0", font_size=110, t2c={"z": YELLOW})
    s.say("You can't solve this one with sums, products and roots, however clever you are. That was proved two hundred years ago, so how can I promise you that it has a solution at all?",
          Write(eq), {"promise": eq.animate(run_time=1.5).scale(1.12)}, hold=0.5)
    a = ComplexPlane((-1.6, 1.6), (-1.6, 1.6), unit_size=1.95, color=GREY_D, faded_line_ratio=0).move_to((-3.9, -0.6, 0))
    b = ComplexPlane((-5, 5), (-5, 5), unit_size=0.59, color=GREY_D, faded_line_ratio=0).move_to((3.85, -0.6, 0))
    left = Tex("z", font_size=66, color=YELLOW).next_to(a, UP, 0.25)
    right = Tex("z^5 - z + 1", font_size=66, t2c={"z": YELLOW}).next_to(b, UP, 0.15)
    zero = Circle(0.15, stroke_width=3.5).move_to(b.n2p(0))
    z = ValueTracker(0.9 + 0.5j)
    p = live(lambda: GlowDot(a.n2p(z()), radius=0.32))
    q = live(lambda: GlowDot(b.n2p(quintic(z())), radius=0.32))
    s.say("Read it as a machine that sends each number on the left to one on the right, and what we want is one that lands on zero.",
          ReplacementTransform(eq["z^5 - z + 1"][0], right), FadeOut(eq["= 0"]),
          {"machine": [FadeIn(a), FadeIn(b), FadeIn(left)], "left": FadeIn(p), "to one": TransformFromCopy(p, q), "what we want -> lands": z.to(-0.9 + 0.75j),
           "zero": [ShowCreation(zero), Flash(zero.get_center(), color=WHITE)]})
    r = ValueTracker(0.22)
    loop = live(lambda: color_along(Circle(1.95 * r(), stroke_width=6).move_to(a.n2p(0)), WHEEL, 72))
    image = Warp(loop, quintic, plane=a, to=b)
    phase = lambda: np.unwrap(np.angle(quintic(r() * np.exp(1j * np.linspace(0, TAU, 900)))))
    turns = Integer(lambda: round((phase()[-1] - phase()[0]) / TAU), font_size=120).move_to((-0.02, 0.2, 0))
    words = Text("times\naround\nzero", font_size=40).next_to((0, -0.4, 0), DOWN, 0.1)
    s.say("Let's not hunt for it point by point, and send in a whole circle at once. A small one lands as a small loop beside zero.",
          {"whole circle": [FadeOut(p), FadeOut(q), FadeIn(loop)], "lands": FadeIn(image), "beside": [FadeIn(turns), FadeIn(words)]})
    s.say("This big one runs five times around zero. Out there, the fifth power drowns out everything else.",
          {"^ -> runs": r.to(1.24), "five times": Indicate(turns, scale=1.4)}, hold=0.3)
    pins = Group(*[GlowDot(a.n2p(h), radius=0.4, color=WHITE) for h in (FIRST, FIRST.conjugate())])
    s.say("Now grow the small one slowly. Its loop bends but it can't tear. Right now it doesn't go around zero, later it does, and there's no way from one to the other without passing right through. In other words, somewhere on the way an input lands exactly on zero.",
          {"^ -> small": r.to(0.4), "bends -> tear": r.to(0.72), "Right now -> $": r.to(abs(FIRST), **EVEN)})
    s.play(FadeIn(pins), Flash(zero.get_center(), color=WHITE), run_time=1)
    view = DomainColoring(quintic, a, opacity=0.85)
    dots = Group(*[Dot(a.n2p(h), radius=0.09).set_backstroke(BLACK, 7) for h in ROOTS])
    s.say("Those two inputs are solutions, and each time the count jumps, the loop has swept over more. Color every input by where it goes, and you can see all five.",
          {"Those two": LaggedStart(*[Indicate(x, scale=1.8) for x in pins], lag_ratio=0.3), "each time -> more": r.to(1.24, **EVEN), "Color": [FadeIn(view), FadeOut(pins)], "see -> $": LaggedStartMap(FadeIn, dots, scale=3, lag_ratio=0.25)}, hold=1.5)
    s.clear()


# ---------------------------------------------------------------- 2. stay or go
@scene(title="Stay or go")
def stay_or_go(s):
    m = Mandelbrot(-0.5, 5.0)
    c = ValueTracker(-0.35 + 0.55j)
    grid = ComplexPlane((-3, 2), (-1.4, 1.4), color=GREY_C, faded_line_ratio=0, unit_size=FRAME_WIDTH / 5).move_to(m.n2p(-0.5))
    rule = Tex(R"z \to z^2 + c", font_size=72, t2c={"c": YELLOW}).to_corner(UL, buff=0.5).set_backstroke(BLACK, 10)
    dot = live(lambda: Dot(m.n2p(c()), color=YELLOW, radius=0.12))
    tag = live(lambda: Tex("c", color=YELLOW, font_size=60).next_to(m.n2p(c()), UL, 0.12).set_backstroke(BLACK, 8))
    n = ValueTracker(0)
    path = m.orbit(c, n=n, color=BLUE_B, radius=0.075, stroke_width=2.5)
    s.say("Pick a number c, start at zero, and keep doing one thing: square what you have, and add c.",
          FadeIn(grid), {"c": [FadeIn(dot), FadeIn(tag)], "zero": FadeIn(path), "square": Write(rule)})
    s.say("For this c, the point circles in and stays, but nudge c a little, and it hangs around for a while and then it's gone.",
          {"^ -> stays": n.to(60, rate_func=rush_into), "nudge -> little": c.to(-0.49 + 0.6j), "hangs -> $": c.to(-0.52 + 0.69j)}, hold=0.5)
    stays, goes = [-0.35 + 0.55j, -0.1 + 0.3j, -0.9 + 0.1j, 0.2 - 0.3j, -0.3 - 0.5j], [-0.52 + 0.69j, 0.45 + 0.62j, 0.75 - 0.2j, -1.2 - 0.6j]
    mark = lambda zs, col: Group(*[Circle(0.13, color=col, fill_color=BLACK if col == WHITE else col, fill_opacity=1, stroke_width=3).move_to(m.n2p(z)) for z in zs])
    home_, away = mark(stays, WHITE), mark(goes, BLUE)
    s.say("Every c has one of these two fates, and we can paint the ones that stay black and the ones that leave blue.",
          {"^ -> fates": c.to(0.45 + 0.62j), "paint": [FadeOut(path), FadeOut(dot), FadeOut(tag)],
           "stay": LaggedStartMap(FadeIn, home_, lag_ratio=0.2), "leave": LaggedStartMap(FadeIn, away, lag_ratio=0.2)})
    s.say("Before I fill in the rest, try to guess, with a rule this plain, what shape the black part is going to have.", hold=1.2)
    s.play(FadeIn(m.set_z_index(-1)), FadeOut(grid), run_time=2)
    s.play(FadeOut(home_), FadeOut(away), run_time=1)
    home = -0.7436423016578859 + 0.13182651981259472j       # the center of a copy, found by solving z_39 = 0
    size = live(lambda: Tex(Rf"\times {float(f'{5.0 / m.span:.2g}'):,.0f}".replace(",", "{,}"), font_size=66).to_corner(DL, buff=0.45).add_background_rectangle(opacity=0.75, buff=0.18))
    s.say("All of that comes from squaring and adding, and you'd think it gets simpler if we look closely enough.", {"look": [FadeOut(rule, UP), FadeIn(size)]})
    s.play(m.animate.zoom_to(home, 1e-5), run_time=8)
    s.say("We're half a million times closer, and here's the whole shape again, even though the rule says nothing about making copies of itself.",
          {"even though -> $": [m.animate.zoom_to(home, 1.6e-5), FadeOut(size)]}, hold=1)
    s.clear()


# ---------------------------------------------------------------- 3. scissors
@scene(title="A square hiding in a triangle")
def scissors(s):
    R = 2.9
    side = (3 * 3 ** 0.5 / 4 * R ** 2) ** 0.5
    k = dict(stroke_width=3, fill_opacity=0.35)
    tri = RegularPolygon(3, R, color=BLUE, **k).move_to((-3.5, -0.2, 0))
    square = Square(side, color=YELLOW, **k).move_to((3.5, -0.2, 0))
    s.say("Here are a triangle and a square with the same area. Could you cut one into pieces that make the other, and how many pieces would you need?",
          {"triangle": GrowFromCenter(tri), "square": GrowFromCenter(square), "cut": Indicate(tri), "make": Indicate(square)}, hold=1.2)
    here, there = dissect(tri, square)
    s.play(FadeOut(tri), FadeIn(here), square.animate.set_fill(opacity=0.0), run_time=0.7)
    s.add(ghost := here.copy().set_opacity(0.3))
    s.bring_to_back(ghost)
    s.play(Rearrange(here, there, lag_ratio=0.5), run_time=4)
    s.say("Five is enough, with nothing stretched and nothing left over.",
          {"^": FadeIn(Tex("5", font_size=170).move_to(tri.get_center() + 0.5 * DOWN).set_backstroke(BLACK, 12), scale=0.5)}, hold=0.4)
    s.clear()
    t = Polygon((-2.9, -1.6), (2.9, -1.6), (0.9, 2.0), color=BLUE, **k)
    one, two = dissect(t, Rectangle(5.8, 1.8).move_to((0, -0.7, 0)))
    flat, box = dissect(Rectangle(5.8, 1.8).move_to((0, -0.7, 0)), Square(10.44 ** 0.5).move_to((0, 0, 0)), colors=(BLUE, YELLOW))
    s.say("That isn't luck. Any triangle can be cut halfway up, and the two halves of its top swing down to make a rectangle, and with two more cuts that turns into a square.",
          {"^": GrowFromCenter(t), "cut": [FadeOut(t), FadeIn(one)], "swing -> rectangle": Rearrange(one, two, lag_ratio=0.1),
           "two more": [FadeOut(one), FadeIn(flat)], "turns -> $": Rearrange(flat, box, lag_ratio=0.1)}, hold=0.3)
    odd = Polygon((-2, -1.8), (0, -0.6), (2, -1.8), (0, 2.2), color=BLUE, **k).scale(1.35).move_to((-3.5, 0, 0))
    goal = Square((1.35 ** 2 * 5.6) ** 0.5, color=YELLOW, stroke_width=3).move_to((3.5, 0, 0))
    bits, home = dissect(odd, goal)
    s.play(FadeOut(flat, LEFT), GrowFromCenter(odd), FadeIn(goal), run_time=1)
    s.play(FadeIn(bits), run_time=0.5)
    s.remove(odd)
    s.add(left := bits.copy().set_opacity(0.25))
    s.bring_to_back(left)
    s.say("And since anything with straight sides splits into triangles, even this arrowhead has a square hiding in it.", {"splits -> $": Rearrange(bits, home, lag_ratio=0.2)}, hold=0.3)
    pyramid = Group(*[Line(p, q, color=BLUE, stroke_width=4) for p, q in (((-5, -1.6, 0), (-2.4, -2.1, 0)), ((-2.4, -2.1, 0), (-1.4, -0.7, 0)), ((-5, -1.6, 0), (-3, 1.9, 0)),
                                                                       ((-2.4, -2.1, 0), (-3, 1.9, 0)), ((-1.4, -0.7, 0), (-3, 1.9, 0)))],
                    DashedLine((-5, -1.6, 0), (-1.4, -0.7, 0), color=BLUE, stroke_width=2))
    x, y, d = 2.2, -1.5, np.array([0.75, 0.58, 0])   # side 2: the volume of the pyramid, whose edge is about 4
    f = [np.array([x + i, y + j, 0]) for i, j in ((0, 0), (2, 0), (2, 2), (0, 2))]
    cube = Group(Polygon(*f, color=YELLOW, stroke_width=4), *[Line(q, q + d, color=YELLOW, stroke_width=4) for q in f[1:]],
                 Line(f[1] + d, f[2] + d, color=YELLOW, stroke_width=4), Line(f[2] + d, f[3] + d, color=YELLOW, stroke_width=4),
                 Line(f[0], f[0] + d, color=YELLOW, stroke_width=2).set_dash(), Line(f[0] + d, f[1] + d, color=YELLOW, stroke_width=2).set_dash(), Line(f[0] + d, f[3] + d, color=YELLOW, stroke_width=2).set_dash())
    s.say("Now go up one dimension, to a regular tetrahedron and a cube with the same volume.", FadeOut(goal), FadeOut(left), FadeOut(bits, DOWN),
          {"dimension -> tetrahedron": LaggedStartMap(ShowCreation, pyramid, lag_ratio=0.1), "cube -> $": LaggedStartMap(ShowCreation, cube, lag_ratio=0.1)}, hold=0.3)
    edge = Line((-2.4, -2.1, 0), (-3, 1.9, 0), color=RED, stroke_width=9)
    angle = Tex(R"70.5287\ldots^\circ", font_size=72, color=RED).move_to((-3.2, -3.0, 0))
    s.say("This time it can't be done, even if I gave you a million pieces and all the patience in the world. These two faces of the tetrahedron meet at an angle that isn't any fraction of a full turn, and cutting can't get rid of that.",
          {"meet at": ShowCreation(edge), "angle": FadeIn(angle, UP), "get rid": Indicate(angle)}, hold=1.2)
    s.clear()


# ---------------------------------------------------------------- 4. whole numbers
@scene(title="Why are they all whole?")
def whole_circles(s):
    g = Apollonian(radius=3.75, smallest=0.018, labels=0.045)
    C, L, bends = g.circles, g.labels, [round(b) for b in g.bends]
    of = lambda *bs: [i for i, b in enumerate(bends) if b in bs]
    tag = lambda i: L[i - 1]
    both = lambda i: Group(C[i], *([tag(i)] if i - 1 < len(L) else []))
    s.say("These two circles sit side by side inside a third. They're half as wide, and that means they bend twice as much, so we'll call them two and two.",
          ShowCreation(C[0]), {"Two circles": LaggedStart(GrowFromCenter(C[1]), GrowFromCenter(C[2]), lag_ratio=0.3), "two and": FadeIn(tag(1)), "$": FadeIn(tag(2))})
    s.say("The biggest one that fits above bends exactly three times as much, and the gaps after that take six, eleven, fourteen and fifteen.",
          {"above": GrowFromCenter(Group(*[C[i] for i in of(3)])), "three": FadeIn(Group(*[tag(i) for i in of(3)])),
           **{w: FadeIn(Group(*[both(i) for i in of(b)]), scale=0.5) for w, b in (("six", 6), ("eleven", 11), ("fourteen", 14), ("fifteen", 15))}})
    s.say("I'd have expected a mess of decimals, and there isn't a single one, however far down you go. I find that wonderful, and a little absurd: what do circles know about whole numbers?", hold=1)
    top = max(of(3), key=lambda i: C[i].get_y())
    small = max(of(15), key=lambda i: C[i].get_y())
    three = [1, 2, top]
    dim = [both(i) for i in of(2, 3, 6, 11, 14, 15) if i not in three]
    s.say("Pick three that touch, ask for a fourth that touches them all, and you get two answers, a tiny one in the gap and a giant one wrapped around the outside.",
          Dim(*dim, C[0]), {"three": [C[i].animate.set_stroke(YELLOW, 4) for i in three],
                            "tiny": [both(small).animate.set_opacity(1), C[small].animate.set_stroke(RED, 5)], "giant": C[0].animate.set_opacity(1).set_stroke(RED, 5)})
    c = dict(t2c={"a": YELLOW, "b": YELLOW, "c": YELLOW, "x": RED})
    rule = Group(Tex("(a + b + c + x)^2", font_size=60, **c), Tex("= 2(a^2 + b^2 + c^2 + x^2)", font_size=60, **c)).arrange(DOWN, 0.2, aligned_edge=LEFT).move_to((7.1, 1.7, 0))
    total = Tex("x_1 + x_2 = 2(a + b + c)", font_size=60, t2c={"a": YELLOW, "b": YELLOW, "c": YELLOW, "x_1": RED, "x_2": RED}).move_to((7.1, -0.2, 0))
    nums = Tex("-1 + 15 = 2(2 + 2 + 3)", font_size=60, t2c={"-1": RED, "15": RED, "2 + 2 + 3": YELLOW}).next_to(total, DOWN, 0.6)
    s.say("Descartes found a rule for four touching circles, and I'll take it from him. What matters is that this unknown x appears squared. That gives us two solutions, and as in any quadratic, their sum is simple, here twice the other three.",
          s.frame.animate.shift(3.2 * RIGHT), {"rule": Write(rule), "unknown": FlashAround(rule[0]["x"][0]),
                                               "their sum": [FadeIn(total["x_1 + x_2"], UP), rule.animate.set_opacity(0.45)], "twice": FadeIn(total["= 2(a + b + c)"], LEFT)})
    s.say("Here that's fifteen and minus one, where the minus is for the giant circle, which curves the other way.",
          {"fifteen": TransformFromCopy(tag(small), nums["15"][0]), "minus one": [TransformFromCopy(C[0], nums["-1"][0]), FadeIn(nums["+"][0])],
           "curves": [FadeIn(nums["="]), FadeIn(nums["2(2 + 2 + 3)"][0])]}, hold=0.3)
    rest = [i for i in range(len(bends)) if bends[i] > 15]
    s.say("Once these four are whole, the next one is whole too. You only ever double, add and take away, and that can't make a fraction. It goes on like that all the way down.",
          s.frame.animate.reset(), [C[i].animate.set_stroke(BLUE, 1.5) for i in (*three, small)], C[0].animate.set_stroke(WHITE, 2), Undim(*dim),
          FadeOut(Group(rule, total, nums), RIGHT),
          {"double": LaggedStart(*[FadeIn(C[i], scale=0.3) for i in rest], lag_ratio=0.02, run_time=2.5)})
    s.say("It does lean on the first four, though. Start with circles that bend by some other numbers, and the same rule fills every gap with decimals.",
          FadeIn(Group(*[tag(i) for i in rest if i - 1 < len(L)])), {"^ -> four": s.frame.animate.scale(0.2).move_to(C[small].get_center() + 0.12 * DOWN)})
    s.wait(1)
    s.clear()
