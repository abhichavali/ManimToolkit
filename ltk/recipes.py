"""The recipe gallery: short scenes to print, copy and adapt. `recipe()` lists them, `recipe("name")` prints one.
It is an ordinary video file: `ltk check ltk/recipes.py -s name` draws it."""
from ltk import *

if __name__ != "_ltk_video":  # imported for recipe(): mark the scenes without registering them as someone's video
    def scene(f):
        f._scene_title = None
        return f

TITLE = "LTK recipes"


# ---------- formulas and their pictures
@scene
def term_from_picture(s):
    """Each symbol flies out of the picture into the formula (a ring unrolls into a strip)."""
    r, dr, u = 1.2, 0.22, ValueTracker(0)

    def band():  # an arc of fixed length whose curvature falls from 1/r to 0
        k, q = max(1 - u(), 1e-3) / r, np.linspace(-PI * r, PI * r, 200)
        edge = lambda d: np.stack([(1 / k + d) * np.sin(k * q), 1 / k - (1 / k + d) * np.cos(k * q)], 1)
        at = np.array([-4.5 + 7.1 * u(), -1.7 + 0.7 * u()])
        return Polygon(np.concatenate([edge(-dr / 2), edge(dr / 2)[::-1]]) + at, color=YELLOW, fill_opacity=0.9, stroke_width=1)
    disk = Circle(2, color=BLUE, fill_color=BLUE_E, fill_opacity=0.6, stroke_width=2).move_to((-4.5, -0.5, 0))
    strip = live(band)
    eq = Tex(R"dA = 2\pi r \cdot dr", font_size=72, t2c={R"2\pi r": YELLOW, "dr": TEAL}).move_to((2.6, 1.6, 0))
    slot = Annulus(r - dr / 2, r + dr / 2, color=BLACK, opacity=0.7).move_to(disk)
    radius = Group(Line(disk.get_center(), disk.get_center() + r * UR / 2 ** 0.5, stroke_width=2), Tex("r").move_to(disk).shift((0.2, 0.65, 0)))
    s.play(FadeIn(Group(disk, slot)), FadeIn(strip), FadeIn(radius))
    s.play(FadeInFromPoint(eq["dA ="], strip.get_center()), u.to(1, run_time=2.5))
    brace = Brace(strip, DOWN)
    around, thick = brace.get_tex(R"2\pi r", color=YELLOW), Tex("dr", color=TEAL, font_size=36).next_to(strip, RIGHT, 0.12)
    s.play(GrowFromCenter(brace), FadeIn(around, UP), FadeIn(thick, LEFT))
    s.play(LaggedStart(TransformFromCopy(around, eq[R"2\pi r"][0], path_arc=-PI / 3), FadeIn(eq[R"\cdot"]),
                       TransformFromCopy(thick, eq["dr"][0], path_arc=PI / 3), lag_ratio=0.4), run_time=2)
    s.wait()


@scene
def box_and_wiggle(s):
    """A box travels to a symbol, then that symbol wiggles so the graph says what it does (cues on spoken words)."""
    k, w = ValueTracker(0.35), ValueTracker(4)
    ax = Axes((0, 8), (-1.2, 1.2), width=12, height=4.2, x_label="t").to_edge(DOWN, buff=0.4)
    eq = Tex(R"x(t) = e^{-kt} \cos(\omega t)", font_size=72, t2c={"k": RED, R"\omega": TEAL}).to_edge(UP, buff=0.6)
    env = live(lambda: Group(*[ax.get_graph(lambda t: c * np.exp(-k() * t), color=RED, stroke_width=1.5).set_dash() for c in (1, -1)]))
    wave = live(lambda: ax.get_graph(lambda t: np.exp(-k() * t) * np.cos(w() * t), color=BLUE))
    s.add(ax, eq)
    s.play(ShowCreation(wave, rate_func=linear))
    box = SurroundingRectangle(eq["k"][0], buff=0.04)
    s.say("This k says how quickly it dies out, and omega says how often it swings.",
          {"k": ShowCreation(box), "how quickly": FadeIn(env), "quickly -> out": k.to(1.3, rate_func=there_and_back),
           "omega": [box.animate.surround(eq[R"\omega"][0], 0.04), FadeOut(env)],
           "often -> swings": w.to(9, rate_func=there_and_back)})


@scene
def rewrite_a_line(s):
    """Formula to formula: shared symbols glide, key_map says what replaces what, the old line stays as a ghost."""
    c = {"s": YELLOW}
    a = Tex(R"\frac{d}{dt} e^{st} = s \cdot e^{st}", font_size=90, t2c=c)
    b = Tex(R"\frac{d}{dt} e^{i\omega t} = i\omega \cdot e^{i\omega t}", font_size=90, t2c={R"i\omega": TEAL}).shift(1.2 * DOWN)
    s.play(Write(a))
    s.play(a.animate.shift(1.4 * UP), FlashAround(a["s"][1]))
    s.play(TransformMatchingTex(a.copy(), b, key_map={"s": R"i\omega"}, path_arc=PI / 4), a.animate.set_opacity(0.35), run_time=2)
    note = Brace(b[R"i\omega"][1], DOWN).set_color(TEAL)
    s.play(GrowFromCenter(note), FadeIn(note.get_text("a quarter turn, at speed $\\omega$", color=TEAL), DOWN))
    s.wait()


@scene
def term_by_term(s):
    """An approximation improves one term at a time; each term wears the color of the curve it makes."""
    ax = Axes((-7, 7), (-2.2, 2.2), width=13, height=4.6).to_edge(DOWN, buff=0.3)
    terms = ["1", R"- \frac{x^2}{2}", R"+ \frac{x^4}{24}", R"- \frac{x^6}{720}"]
    cols = [RED, GOLD, GREEN, TEAL]
    eq = Tex(R"\cos(x) \approx " + " ".join(terms), font_size=60, t2c=dict(zip(terms, cols))).to_edge(UP, buff=0.4)
    coef = [1, -1 / 2, 1 / 24, -1 / 720]
    curve = lambda n: ax.get_graph(lambda x: sum(coef[j] * x ** (2 * j) for j in range(n)), color=cols[n - 1], stroke_width=4)
    s.add(ax, eq[R"\cos(x) \approx"][0])
    s.play(ShowCreation(ax.get_graph(np.cos, color=WHITE, stroke_width=2)))
    now_ = curve(1)
    s.play(FadeIn(eq["1"][0], UP), ShowCreation(now_))
    for n in (2, 3, 4):
        s.add(now_.copy().set_opacity(0.3))
        s.play(FadeIn(eq[terms[n - 1]][0], UP), Transform(now_, curve(n)), run_time=1.3)
    s.wait()


@scene
def wrong_guess(s):
    """A tempting wrong guess is written, checked against a picture, crossed out and repaired."""
    a, b, k = 2.8, 1.5, dict(stroke_width=2, fill_opacity=0.5)
    at = np.array([-2.15, -3.6, 0])
    rect = lambda x, y, w, h, c, t: Group(Rectangle(w, h, color=c, **k), Tex(t)).move_to(at + [x + w / 2, y + h / 2, 0])
    A, B = rect(0, b, a, a, BLUE, "a^2"), rect(a, 0, b, b, TEAL, "b^2")
    gaps = Group(rect(0, 0, a, b, RED, "ab"), rect(a, b, b, a, RED, "ab"))
    frame = Square(a + b, stroke_width=2).move_to(at + [(a + b) / 2, (a + b) / 2, 0])
    bad = Tex("(a + b)^2 = a^2 + b^2", font_size=72, t2c={"a^2": BLUE, "b^2": TEAL}).to_edge(UP, buff=0.7)
    good = Tex("(a + b)^2 = a^2 + 2ab + b^2", font_size=72, t2c={"a^2": BLUE, "b^2": TEAL, "2ab": RED}).move_to(bad)
    cross = Cross(bad["a^2 + b^2"][0])
    s.add(bad["(a + b)^2 ="][0], frame)
    s.say("It's tempting to say a squared plus b squared. But look, two rectangles are missing.",
          {"a squared": [FadeIn(A), TransformFromCopy(A[1], bad["a^2"][0])], "plus": FadeIn(bad["+"][1]),
           "b squared": [FadeIn(B), TransformFromCopy(B[1], bad["b^2"][0])],
           "But": ShowCreation(cross), "two rectangles": LaggedStartMap(FadeIn, gaps, lag_ratio=0.4)})
    s.play(FadeOut(cross), TransformMatchingTex(bad, good), TransformFromCopy(gaps, good["2ab"][0]), run_time=1.5)
    s.wait()


@scene
def sliding_brace(s):
    """A brace slides along a sum, group by group, and each group drops into a growing total."""
    groups = [R"\frac{1}{2}", R"\frac{1}{3} + \frac{1}{4}", R"\frac{1}{5} + \frac{1}{6} + \frac{1}{7} + \frac{1}{8}"]
    eq = Tex("1 + " + " + ".join(groups) + R" + \cdots", font_size=60).to_edge(UP, buff=0.8)
    line = NumberLine((0, 3), width=11, include_numbers=True, font_size=30).shift(2.2 * DOWN)
    unit = line.get_unit_size()
    block = lambda x, w, c: Rectangle(w * unit, 0.7, color=c, fill_opacity=0.6, stroke_width=2).move_to(line.n2p(x + w / 2) + 0.36 * UP)
    s.add(eq, line)
    s.play(FadeInFromPoint(block(0, 1, BLUE), eq["1"][0].get_center()))
    brace = Brace(eq[groups[0]][0], DOWN)
    tag = brace.get_tex(R"\ge \tfrac{1}{2}", color=YELLOW)
    s.play(GrowFromCenter(brace), FadeIn(tag, DOWN), run_time=0.7)
    for i, g in enumerate(groups):
        if i:
            to = Brace(eq[g][0], DOWN)
            s.play(Transform(brace, to), tag.animate.next_to(to, DOWN, 0.15))
        s.play(FadeInFromPoint(block(1 + i / 2, 0.5, [TEAL, GREEN, GOLD][i]), tag.get_center()))
    s.play(Indicate(eq[R"\cdots"], scale=1.5))
    s.wait()


# ---------- grids, rows, lists
@scene
def light_a_diagonal(s):
    """Dim everything but one diagonal of a grid: all pairs, grouped by i + j."""
    colors({**{f"a_{i}": BLUE for i in range(4)}, **{f"b_{i}": YELLOW for i in range(4)}})
    grid = Square(1).get_grid(4, 4, height=5, group_by_rows=True).set_stroke(GREY_B, 1).move_to((-3.4, -0.4, 0))
    top = Group(*[Tex(f"b_{j}").next_to(grid[0][j], UP, 0.2) for j in range(4)])
    left = Group(*[Tex(f"a_{i}").next_to(grid[i][0], LEFT, 0.25) for i in range(4)])
    cell = [[Tex(f"a_{i} b_{j}", font_size=40).move_to(grid[i][j]) for j in range(4)] for i in range(4)]
    s.add(grid, top, left)
    s.play(LaggedStart(*[FadeIn(c, 0.3 * DOWN) for row in cell for c in row], lag_ratio=0.05))
    cap = RoundedRectangle(1.0, 0.9, 0.4, color=TEAL, stroke_width=2).rotate(PI / 4).move_to(cell[0][0])
    for n in range(4):
        diag = [cell[i][n - i] for i in range(n + 1)]
        rest = [c for row in cell for c in row if c not in diag]
        row = Tex(f"c_{n} = " + " + ".join(f"a_{i} b_{n - i}" for i in range(n + 1)), font_size=40)
        row.next_to((0.2, 2.0 - 1.1 * n, 0), RIGHT, 0)
        to = RoundedRectangle(1.0 + 1.768 * n, 0.9, 0.4, color=TEAL, stroke_width=2).rotate(PI / 4).move_to(Group(*diag))
        s.play(*[c.animate.set_opacity(1) for c in diag], *[c.animate.set_opacity(0.2) for c in rest],
               ShowCreation(cap) if n == 0 else ReplacementTransform(cap, to), run_time=0.8)
        cap = to if n else cap
        s.play(FadeIn(row[f"c_{n} ="]), *[FadeIn(p) for p in row.subs if p.char == "+"], *[TransformFromCopy(c, row[f"a_{i} b_{n - i}"][0]) for i, c in enumerate(diag)])
    s.wait()


@scene
def slide_and_multiply(s):
    """Two rows slide past each other; whatever lines up multiplies live, and each total joins a list."""
    a, b, n, w = [1, 2, 3, 4], [2, 1, 3], ValueTracker(-1), 1.1
    row = lambda v, c: Group(*[Group(Square(w, color=c, stroke_width=2, fill_opacity=0.2), Integer(k)) for k in v]).arrange(RIGHT, buff=0)
    top, bot = row(a, BLUE).move_to(2.4 * UP), row(b[::-1], YELLOW).move_to(1.2 * UP)
    bot.add_updater(lambda m: m.set_x(top[0].get_x() + (n() - 1) * w))

    def products():  # visible only while the rows are lined up
        k = round(n())
        hit = [i for i in range(4) if 0 <= k - i < 3]
        t = Tex(" + ".join(Rf"{a[i]} \cdot {b[k - i]}" for i in hit) + f" = {sum(a[i] * b[k - i] for i in hit)}" if hit else "0")
        return t.move_to(0.4 * DOWN).set_opacity(max(0, 1 - 5 * abs(n() - k)) if hit else 0)
    total = live(products)
    out = Group(*[Integer(v, color=TEAL, font_size=60) for v in np.convolve(a, b)]).arrange(RIGHT, buff=0.9).move_to(2.4 * DOWN)
    s.add(top, bot, total)
    for k, v in enumerate(out):
        s.play(n.to(k), run_time=0.7)
        s.play(TransformFromCopy(total[-len(str(np.convolve(a, b)[k])):], v), run_time=0.7)
    s.wait()


@scene
def word_becomes_numbers(s):
    """A word turns into a long column of numbers, and a grid of adjustable numbers turns that column into another one."""
    r = np.random.default_rng(2)
    v, W, u = r.normal(0, 3, 300), r.normal(0, 2, (40, 300)), ValueTracker(0)
    word = Text("queen", font_size=60).move_to((-5.4, 0, 0))
    col = Numbers(v, rows=8, font_size=40).move_to((-1.2, 0, 0))
    s.play(Write(word))
    s.play(TransformFromCopy(word, col, lag_ratio=0.02), run_time=1.6)
    grid = live(lambda: Numbers(W + 0.8 * np.sin(u() + W * 9) * min(u(), 1), rows=8, cols=6, font_size=34, top=6).move_to((-2.6, 0, 0)))
    s.play(FadeOut(word), col.animate.move_to((2.9, 0, 0)), FadeIn(grid, RIGHT))
    s.play(u.to(8), run_time=3, rate_func=linear)                    # training: every weight drifts a little
    out = live(lambda: Numbers((W + 0.8 * np.sin(u() + W * 9) * min(u(), 1)) @ v / 20, rows=8, font_size=40).move_to((5.9, 0, 0)))
    s.play(FadeIn(Tex("=", font_size=60).move_to((4.4, 0, 0))), TransformFromCopy(col, out))
    s.play(u.to(14), run_time=3, rate_func=linear)
    s.wait(0.5)


@scene
def odd_numbers_make_squares(s):
    """Dots arrive in L-shaped layers, one, three, five, seven: every layer completes a bigger square, and the sum says so."""
    n, gap, o = 6, 0.8, np.array([-5.2, -2.4, 0])
    cols = color_gradient([BLUE, YELLOW], n)
    layer = lambda k: [(i, k) for i in range(k)] + [(k, j) for j in range(k, -1, -1)]
    total = Group(*[Tex(str(2 * k + 1), font_size=60, color=cols[k]) for k in range(n)])
    line = Group(*[m for k in range(n) for m in ([Tex("+", font_size=60)] if k else []) + [total[k]]]).arrange(RIGHT, 0.2).move_to((3.2, 1.2, 0))
    for k in range(n):
        dots = Group(*[Dot(o + gap * np.array([i, j, 0]), 0.24, color=cols[k]) for i, j in layer(k)])
        s.play(LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.12), *[FadeIn(m, LEFT) for m in line[max(2 * k - 1, 0):2 * k + 1]], run_time=0.9)
        box = SurroundingRectangle(Group(*[Dot(o + gap * np.array([i, j, 0]), 0.24) for i, j in ((0, 0), (k, k))]), buff=0.12, color=WHITE)
        sq = Tex(f"= {k + 1}^2", font_size=60).next_to(line[2 * k], DOWN, 0.5).set_x(3.2)
        s.play(FadeIn(box, rate_func=there_and_back), FadeIn(sq), run_time=0.6)
        if k < n - 1:
            s.play(FadeOut(sq), run_time=0.3)
    s.wait()


@scene
def flip_finds_itself(s):
    """Sixteen bits, one of them flipped by noise: four yes-or-no questions about halves of the square corner it (Hamming's code)."""
    r = np.random.default_rng(3)
    bits = r.integers(0, 2, 16)
    for p in (1, 2, 4, 8):                                            # choose the four check bits so that every half has an even number of ones
        bits[p] = (sum(bits[i] for i in range(16) if i & p) - bits[p]) % 2
    bad = 13
    bits[bad] ^= 1
    grid = Square(1.25).get_grid(4, 4, height=5.6).move_to((-3, 0, 0)).set_stroke(GREY_B, 2)
    nums = Group(*[Tex(str(b), font_size=60).move_to(c) for b, c in zip(bits, grid)])
    s.play(FadeIn(grid), LaggedStartMap(FadeIn, nums, lag_ratio=0.03))
    left = set(range(16))
    for row, p in enumerate((1, 2, 4, 8)):
        half = [i for i in range(16) if i & p]
        glow = Group(*[grid[i].copy().set_fill(BLUE, 0.45) for i in half])
        odd = sum(bits[i] for i in half) % 2
        say = Text(f"{sum(bits[i] for i in half)} ones here: " + ("odd, so it's in" if odd else "even, so it isn't"), font_size=40, color=RED if odd else GREEN)
        s.play(FadeIn(glow), FadeIn(say.move_to((3.6, 2.1 - 1.3 * row, 0)), LEFT), run_time=0.8)
        out = {i for i in left if bool(i & p) != bool(odd)}
        s.play(FadeOut(glow), *[nums[i].animate.set_opacity(0.15) for i in out], run_time=0.8)
        left -= out
    here = nums[left.pop()]
    s.play(FlashAround(here), here.animate.set_color(YELLOW).scale(1.3))
    s.play(Transform(here, Tex(str(1 - bits[bad]), font_size=78, color=GREEN).move_to(here)))
    s.wait()


# ---------- one number drives everything
@scene
def graph_area_tangent(s):
    """Graph, area, tangent and a live number all driven by one tracker."""
    f = lambda x: 1.8 + 1.1 * np.sin(x) + 0.12 * x
    x = ValueTracker(1.35)
    ax = Axes((0, 9), (0, 4.5), width=12.5, height=6, x_label="x").shift(0.2 * DOWN)
    g = ax.get_graph(f, color=BLUE)
    area = live(lambda: ax.get_area(g, (0, x()), color=BLUE, opacity=0.35))
    edge = live(lambda: ax.get_v_line_to_graph(x(), g, color=BLUE))
    tan = live(lambda: ax.get_tangent_line(x(), g, length=3.2, stroke_width=3))
    dot = live(lambda: Dot(ax.i2gp(x(), g), color=YELLOW))
    lab = live(lambda: Group(Tex("f' =", font_size=40), DecimalNumber(ax.slope(x(), g), font_size=40, include_sign=True))
               .arrange(RIGHT, buff=0.15).set_color(YELLOW).move_to(dot.get_center() + [-2 * np.sin(tan.get_angle()), 0.75, 0]))
    s.play(ShowCreation(ax), ShowCreation(g))
    s.play(FadeIn(Group(area, edge, tan, dot, lab)))
    s.play(x.to(8), run_time=5)
    s.play(x.to(PI / 2 + 0.11), run_time=2)
    s.wait()


@scene
def second_plot(s):
    """A second graph is traced below by the same tracker: area above becomes height below."""
    t = ValueTracker(0.01)
    v, d = (lambda t: 1.5 + 1.2 * np.sin(1.2 * t)), (lambda t: 1.5 * t + 1 - np.cos(1.2 * t))
    hi = Axes((0, 8), (0, 3), width=10.5, height=2.7).to_edge(UP, buff=0.6)
    lo = Axes((0, 8), (0, 14, 2), width=10.5, height=2.9, x_label="t").to_edge(DOWN, buff=0.4).match_x(hi)
    lo.shift(hi.c2p(0, 0) * RIGHT - lo.c2p(0, 0) * RIGHT)
    g = hi.get_graph(v, color=BLUE)
    area = live(lambda: hi.get_area(g, (0, t()), color=TEAL, opacity=0.5))
    trace = live(lambda: lo.get_graph(d, x_range=(0, t()), color=TEAL))
    link = live(lambda: DashedLine(hi.i2gp(t(), g), lo.c2p(t(), 0), color=GREY_B, stroke_width=1.5))
    bar = live(lambda: Line(lo.c2p(t(), 0), lo.c2p(t(), d(t())), color=TEAL, stroke_width=5))
    names = Group(Tex("v(t)", color=BLUE).next_to(hi.c2p(8, v(8)), RIGHT, 0.2), Tex(R"\int v\,dt", font_size=40, color=TEAL))
    names[1].add_updater(lambda m: m.next_to(lo.c2p(t(), d(t())), UL, 0.05).set_opacity(min(1, t() / 1.5)))
    s.add(hi, lo, g, area, link, bar, trace, names, live(lambda: Dot(lo.c2p(t(), d(t())), color=TEAL)))
    s.play(t.to(8, rate_func=linear), run_time=6)
    s.wait()


@scene
def split_screen(s):
    """Split screen: one tracker drives the thing you see (a spring) and the hidden thing behind it (a turning arrow)."""
    t, R, c = ValueTracker(0), 1.9, np.array([3.6, -0.3, 0])
    z = lambda: R * np.array([np.cos(t()), np.sin(t()), 0])
    y = lambda: c[1] + z()[1]
    u = np.linspace(0, 1, 160)
    spring = live(lambda: Polyline(np.stack([-3.6 + 0.3 * np.sin(18 * PI * u) * (np.abs(u - 0.5) < 0.45), 3.3 + u * (y() + 0.4 - 3.3)], 1), color=GREY_B, stroke_width=2.5))
    mass = live(lambda: Square(0.8, color=BLUE, fill_opacity=0.8, stroke_width=2).move_to((-3.6, y(), 0)))
    ring = Circle(R, color=GREY_B, stroke_width=1.5).move_to(c)
    axes = Group(Line(c + 2.5 * LEFT, c + 2.5 * RIGHT, color=GREY_D, stroke_width=1.5), Line(c + 2.5 * DOWN, c + 2.5 * UP, color=GREY_D, stroke_width=1.5))
    arrow = live(lambda: Vector(z(), start=c, color=YELLOW))
    link = live(lambda: DashedLine((-3.2, y(), 0), c + z(), color=WHITE, stroke_width=1.5))
    part = live(lambda: Line(c, c + z() * UP, color=BLUE, stroke_width=6))
    name = live(lambda: Tex(R"e^{i\omega t}", color=YELLOW).next_to(c + 1.12 * z(), z() / R, 0.1).set_backstroke(BLACK, 8))
    wall = Line((-5, 3.3, 0), (-2.2, 3.3, 0), stroke_width=3)
    s.add(Line(4 * UP, 4 * DOWN, color=GREY_B, stroke_width=2), wall, spring, mass)
    s.play(t.to(TAU, rate_func=linear), run_time=3)
    s.play(FadeIn(Group(axes, ring, link, part, arrow, name)), t.to(1.35 * TAU, rate_func=linear), run_time=1.05)
    s.play(t.to(3.1 * TAU, rate_func=linear), run_time=5.25)


@scene
def driven_bars(s):
    """A bar chart answers to a parameter with its own slider (softmax temperature)."""
    T, x = ValueTracker(1), np.array([1.0, 2.0, 0.4, 3.0, 1.6])
    p = lambda: np.exp(x / T()) / np.exp(x / T()).sum()
    eq = Tex(R"p_i = \frac{e^{x_i / T}}{\sum_j e^{x_j / T}}", t2c={"T": YELLOW}).to_corner(UL, buff=0.6)
    chart = live(lambda: BarChart(p(), width=7.5, height=4.6, y_max=1, labels=[f"x_{i + 1}" for i in range(5)]).move_to((2.6, -2.6, 0), DOWN))
    nums = live(lambda: Group(*[Tex(Rf"{100 * v:.0f}\%", font_size=32).next_to(b, UP, 0.12) for v, b in zip(p(), chart.bars)]))
    line = NumberLine((0, 4), width=3.4, include_numbers=True).move_to((-4.3, -1.2, 0))
    knob = live(lambda: Triangle(radius=0.15, color=YELLOW, fill_opacity=1, stroke_width=0).rotate(PI).next_to(line.n2p(T()), UP, 0.05))
    val = live(lambda: Tex(f"T = {T():.2f}", color=YELLOW, font_size=40).next_to(knob, UP, 0.12))
    s.play(FadeIn(eq), FadeIn(chart), FadeIn(nums), FadeIn(Group(line, knob, val)))
    s.play(T.to(0.15), run_time=2)
    s.play(T.to(4), run_time=3)
    s.play(T.to(1), run_time=1.5)


# ---------- calculus and probability
@scene
def camera_dive(s):
    """The camera dives into a curve until it looks straight; labels keep their size on screen."""
    f, x0, h = (lambda x: 0.12 * x ** 3 - 0.9 * x), 2.4, 0.1
    ax = Axes((-4, 4), (-3, 3), width=12, height=6.8)
    g = ax.get_graph(f, n=3000)
    p, q = ax.i2gp(x0, g), ax.i2gp(x0 + h, g)
    corner = np.array([q[0], p[1], 0])
    k = lambda: s.frame.get_width() / FRAME_WIDTH  # 1 now, small once we're inside: multiply sizes and gaps by it
    run, rise = Line(p, corner, color=GREEN, stroke_width=3), Line(corner, q, color=RED, stroke_width=3)
    dx = live(lambda: Tex("dx", color=GREEN).scale(k()).next_to(run, DOWN, 0.15 * k()))
    dy = live(lambda: Tex("dy", color=RED).scale(k()).next_to(rise, RIGHT, 0.15 * k()))
    dot = live(lambda: GlowDot(p, radius=0.25 * k()))
    s.play(ShowCreation(ax), ShowCreation(g))
    s.play(FadeIn(dot))
    s.play(s.frame.animate.scale(0.035).move_to((p + q) / 2), run_time=4)
    s.play(ShowCreation(run), FadeIn(dx), run_time=0.7)
    s.play(ShowCreation(rise), FadeIn(dy), run_time=0.7)
    s.wait()
    s.play(s.frame.animate.reset(), FadeOut(Group(dx, dy), run_time=0.7), run_time=2)


@scene
def riemann_refine(s):
    """Rectangles split in half again and again while the running total settles."""
    f = lambda x: 0.6 + 0.25 * x + 0.9 * np.sin(1.1 * x) ** 2
    ax = Axes((0, 6), (0, 3.2), width=11.5, height=5, x_label="x").to_edge(DOWN, buff=0.5)
    g = ax.get_graph(f, color=WHITE)
    cuts = [ax.get_riemann_rectangles(g, dx=6 / n, fill_opacity=0.8, colors=(BLUE, TEAL)) for n in (6, 12, 24, 48, 96)]
    sums = [sum(f(6 / n * np.arange(n))) * 6 / n for n in (6, 12, 24, 48, 96)]
    total, n = ValueTracker(sums[0]), ValueTracker(6)
    lab = live(lambda: Tex(Rf"\sum_{{i=1}}^{{{round(n())}}} f(x_i)\,\Delta x = {total():.3f}", font_size=54).next_to(ax.c2p(0, 2.7), UR, 0.4))
    s.add(ax)
    s.play(LaggedStartMap(FadeIn, cuts[0], lag_ratio=0.15), ShowCreation(g), FadeIn(lab))
    for a, b, v in zip(cuts, cuts[1:], sums[1:]):
        halves = Group(*[a[i // 2].copy().stretch(0.5, 0, about_edge=[LEFT, RIGHT][i % 2]) for i in range(len(b))])
        s.remove(a)
        s.play(ReplacementTransform(halves, b), total.to(v), n.to(len(b)), run_time=1.2)
        s.bring_to_front(g)
        s.wait(0.2)
    s.play(FlashAround(lab))


@scene
def histogram_to_bell(s):
    """A lopsided distribution, added to itself, turns into a bell curve."""
    die = np.array([0.3, 0.1, 0.05, 0.15, 0.05, 0.35])
    ax = Axes((-3.5, 3.5), (0, 0.8, 0.1), width=12, height=6, y_axis_config=dict(include_ticks=False)).to_edge(DOWN, buff=0.5)

    def bars(n):  # the sum of n rolls, recentered and rescaled so that every n fits the same axes
        p = np.array([1.0])
        for _ in range(n):
            p = np.convolve(p, die)
        k = np.arange(len(p))
        mu = p @ k
        sd = np.sqrt(p @ (k - mu) ** 2)
        out = [Polygon(ax.c2p([(j - mu - 0.5) / sd, (j - mu + 0.5) / sd, (j - mu + 0.5) / sd, (j - mu - 0.5) / sd], [0, 0, y * sd, y * sd]),
                       color=BLUE, fill_opacity=0.6, stroke_width=1) for j, y in enumerate(p) if abs(j - mu) < 3.5 * sd]
        return Group(*out).set_submobject_colors_by_gradient(BLUE, GREEN)
    count = lambda n: Text(f"sum of {n} rolls" if n > 1 else "one loaded die").to_corner(UL, buff=0.6)
    now_, lab = bars(1), count(1)
    s.play(FadeIn(ax), LaggedStartMap(FadeIn, now_), FadeIn(lab))
    for n in (2, 3, 6, 30):
        new, l2 = bars(n), count(n)
        s.play(ReplacementTransform(now_, new), FadeOut(lab, 0.4 * UP), FadeIn(l2, 0.4 * UP), run_time=1.1)
        now_, lab = new, l2
    bell = ax.get_graph(lambda x: np.exp(-x ** 2 / 2) / np.sqrt(TAU), color=YELLOW, stroke_width=4)
    s.play(ShowCreation(bell), FadeIn(Tex(R"\frac{1}{\sqrt{2\pi}} e^{-x^2/2}", color=YELLOW).move_to((4.3, 1.6, 0)), LEFT), run_time=1.5)
    s.wait()


@scene
def look_closer(s):
    """A magnifying glass rides along a curve: however bent it is, its neighborhood is a straight line, and the line's slope is read off live."""
    ax = Axes((-3, 3), (-2, 2), width=9, height=6).shift(2.4 * LEFT)
    f = lambda x: np.sin(2 * x) + 0.3 * np.cos(4 * x)
    g, x, k = ax.get_graph(f, color=BLUE), ValueTracker(-2.2), ValueTracker(2)
    s.play(ShowCreation(ax), ShowCreation(g))
    glass = Magnifier(lambda: ax.i2gp(x(), g), to=(5, 1.4, 0), power=k, radius=1.9)
    dot = live(lambda: Dot(ax.i2gp(x(), g), color=YELLOW, radius=0.06))
    slope = live(lambda: Tex(f"\\text{{slope }} {ax.slope(x(), g):+.2f}", font_size=48).next_to(glass.ring, DOWN, 0.4))
    s.play(FadeIn(glass), FadeIn(dot))
    s.play(k.to(30), FadeIn(slope), run_time=2)
    s.play(x.to(2.2), run_time=5)
    s.wait()


@scene
def trap_the_limit(s):
    """A limit as a game: you pick how close (the yellow band), I answer with how near (the green strip), and the curve stays in the box."""
    f, a = lambda x: 0.4 * x * x + 0.6, 1.5
    ax = Axes((0, 3), (0, 3), width=8, height=6.4)
    g, L, eps = ax.get_graph(f, color=BLUE, stroke_width=5), f(a), ValueTracker(0.8)
    delta = lambda: a - math.sqrt(max((L - eps() - 0.6) / 0.4, 0)) if eps() < L - 0.6 else a
    delta_ = lambda: min(delta(), math.sqrt((L + eps() - 0.6) / 0.4) - a)
    box = lambda x0, x1, y0, y1, c: Polygon(*[ax.c2p(*q) for q in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], color=c, fill_opacity=0.25, stroke_width=1.5)
    band = live(lambda: box(0, 3, L - eps(), L + eps(), YELLOW))
    strip = live(lambda: box(a - delta_(), a + delta_(), 0, 3, GREEN))
    says = live(lambda: Group(Tex(Rf"\varepsilon = {eps():.2f}", color=YELLOW), Tex(Rf"\delta = {delta_():.2f}", color=GREEN)).arrange(DOWN, 0.3).to_corner(UR, buff=0.7))
    s.play(ShowCreation(ax), ShowCreation(g))
    s.play(FadeIn(band), FadeIn(says))
    s.play(FadeIn(strip))
    s.play(eps.to(0.12), run_time=4)
    s.wait()


@scene
def pour_into_a_box(s):
    """A bumpy area levels out like water into a box of the same area, so an integral becomes a width (or an average height)."""
    ax = Axes((0, 24, 4), (0, 1.2, 0.5), width=11, height=4.6)
    hill = lambda x: (x / 10) ** 10 * np.exp(10 - x)
    area = pour(ax, hill, (0, 40), height=1, color=TEAL)
    ghost = ax.get_graph(hill, color=TEAL, stroke_width=1.5).set_opacity(0.6)
    s.play(ShowCreation(ax), FadeIn(area))
    s.add(ghost)
    s.play(area.go(run_time=3))
    left, right, _, total = area.box()
    brace = Brace(Line(ax.c2p(left, 0), ax.c2p(right, 0)), DOWN, color=YELLOW)
    s.play(GrowFromCenter(brace), FadeIn(brace.get_tex(f"{total:.2f}", color=YELLOW, font_size=56), UP))
    s.wait()


@scene
def overlap_you_can_measure(s):
    """Two shapes and what they share, kept exact as one slides: conditional probability as a share of an area."""
    b = Circle(2, color=YELLOW, fill_opacity=0.15).shift(1.2 * RIGHT + 0.3 * DOWN)
    a = Circle(1.6, color=BLUE, fill_opacity=0.15).shift(2.2 * LEFT + 0.3 * DOWN)
    both = live(lambda: Intersection(a, b, color=GREEN, fill_opacity=0.8))
    names = Group(Tex("A", color=BLUE).next_to(a, UL, -0.3).always.next_to(a, UL, -0.3), Tex("B", color=YELLOW).next_to(b, UR, -0.3))
    share = live(lambda: Tex(Rf"P(A \mid B) = {get_area(both) / get_area(b):.2f}", font_size=60, t2c={"A": BLUE, "B": YELLOW}).to_corner(UL))
    s.play(GrowFromCenter(a), GrowFromCenter(b), FadeIn(names))
    s.play(FadeIn(both), FadeIn(share))
    s.play(a.animate.shift(2.6 * RIGHT), run_time=3)
    s.wait()


@scene
def circle_draws_sine(s):
    """A point goes round a circle while its height is carried across to a graph: the wave is the circle, seen over time."""
    a, R = ValueTracker(0), 1.6
    c = np.array([-4.6, 0, 0])
    ax = Axes((0, 2 * TAU, PI), (-1, 1), width=8.4, height=2 * R, x_label=R"\theta").move_to((2.2, 0, 0))
    ax.shift((0, -ax.c2p(0, 0)[1], 0))
    ax.x_axis.add_numbers({PI: R"\pi", TAU: R"2\pi", 3 * PI: R"3\pi", 2 * TAU: R"4\pi"}, font_size=36).set_backstroke(BLACK, 8).set_z_index(1)
    tip = lambda: c + R * np.array([np.cos(a()), np.sin(a()), 0])
    here = lambda: ax.c2p(a(), np.sin(a()))
    arm = live(lambda: Group(Line(c, tip(), color=WHITE, stroke_width=3), Line((tip()[0], 0, 0), tip(), color=RED, stroke_width=5)))
    link = live(lambda: Group(DashedLine(tip(), here(), color=GREY_B, stroke_width=1.5), Line(ax.c2p(a(), 0), here(), color=RED, stroke_width=5)))
    wave = live(lambda: ax.get_graph(np.sin, x_range=(0, max(a(), 0.01)), color=YELLOW, stroke_width=4))
    ends = live(lambda: Group(GlowDot(tip(), color=YELLOW), GlowDot(here(), color=YELLOW)))
    s.play(ShowCreation(Circle(R, color=BLUE).move_to(c)), ShowCreation(ax))
    s.play(FadeIn(Group(arm, link, wave, ends)))
    s.play(a.to(2 * TAU), run_time=8, rate_func=linear)
    s.wait()


@scene
def square_grows(s):
    """What x squared gains when x grows a little: two thin strips and one crumb, and the crumb vanishes first."""
    x, d, o, k = 2.0, ValueTracker(0.001), np.array([-5.4, -2.6, 0]), 1.9
    box = lambda x0, y0, x1, y1, c, op=0.75: Polygon(*[o + k * np.array([p, q, 0]) for p, q in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], color=c, fill_color=c, fill_opacity=op, stroke_width=1)
    side = live(lambda: box(x, 0, x + d(), x, TEAL))
    roof = live(lambda: box(0, x, x, x + d(), TEAL))
    crumb = live(lambda: box(x, x, x + d(), x + d(), RED, 0.9))
    labels = Group(Tex("x", font_size=48).move_to(o + k * np.array([x / 2, -0.17, 0])), Tex("x", font_size=48).move_to(o + k * np.array([-0.17, x / 2, 0])))
    thin = live(lambda: Tex("dx", font_size=40, color=TEAL).move_to(o + k * np.array([x + d() / 2, -0.17, 0])))
    eq = Tex(R"d(x^2) = 2x\,dx + dx^2", font_size=60, t2c={R"2x\,dx": TEAL, "dx^2": RED}).move_to((3.2, 1.4, 0))
    s.play(FadeIn(box(0, 0, x, x, BLUE, 0.45)), FadeIn(labels))
    s.play(FadeIn(Group(side, roof, crumb)), FadeIn(thin), d.to(0.6), run_time=1.5)
    s.play(FadeIn(eq["d(x^2) ="]), TransformFromCopy(Group(side, roof), eq[R"2x\,dx"][0]), run_time=1.5)
    s.play(FadeIn(eq["+"]), TransformFromCopy(crumb, eq["dx^2"][0]))
    share = Tex(R"\frac{\text{crumb}}{\text{strips}} =", font_size=48, t2c={R"\text{crumb}": RED, R"\text{strips}": TEAL}).move_to((2.4, -0.8, 0))
    s.play(FadeIn(share), FadeIn(DecimalNumber(lambda: d() / (2 * x), 3, 48).next_to(share, RIGHT, 0.25)))
    s.play(d.to(0.02), run_time=4)
    s.play(eq["dx^2"][0].animate.set_opacity(0.25), eq["+"].animate.set_opacity(0.25))
    s.wait()


@scene
def balls_make_a_bell(s):
    """Balls bounce left or right at every peg, a fair coin each time, and the heap at the bottom is a bell curve (a Galton board)."""
    rows, n, t = 9, 400, ValueTracker(0)
    r = np.random.default_rng(5)
    turn = r.integers(0, 2, (n, rows)) * 2 - 1
    col = np.concatenate([np.zeros((n, 1)), np.cumsum(turn, 1)], 1) / 2      # where each ball is after each row, in pegs
    px, py, top, floor = 0.62, 0.42, 3.3, -3.6
    start = np.arange(n) * 0.045 * (np.arange(n) > 0)
    slot = (col[:, -1] + rows / 2).round().astype(int)
    rank = np.array([np.sum(slot[:i] == slot[i]) for i in range(n)])         # how many are already in its slot
    size = 0.055
    rest_x, rest_y = col[:, -1] * px + ((rank % 5) - 2) * 0.105, floor + size + (rank // 5) * 0.105

    def balls(u):
        a = (u - start) / 0.22                                               # rows fallen so far
        i = np.clip(a.astype(int), 0, rows - 1)
        f = np.clip(a - i, 0, 1)
        x = (col[np.arange(n), i] * (1 - f) + col[np.arange(n), i + 1] * f) * px
        y = top - (i + f) * py + 0.12 * np.sin(PI * f)
        fall = np.clip((a - rows) / 2.2, 0, 1)
        x, y = np.where(a > rows, col[:, -1] * px + (rest_x - col[:, -1] * px) * fall, x), np.where(a > rows, (top - rows * py) + (rest_y - top + rows * py) * fall ** 2, y)
        return np.where((a < 0)[:, None], 99.0, np.stack([x, y], 1))
    pegs = DotCloud([((j - i / 2) * px, top - i * py - 0.12, 0) for i in range(rows) for j in range(i + 1)], color=GREY_B, radius=0.05)
    walls = Group(*[Line((x, floor, 0), (x, floor + 1.7, 0), color=GREY_D, stroke_width=2) for x in (np.arange(rows + 2) - rows / 2 - 0.5) * px], Line((-3.4, floor, 0), (3.4, floor, 0), color=GREY_B))
    s.play(FadeIn(pegs), FadeIn(walls))
    s.play(FadeIn(Particles(balls, t, color=YELLOW, radius=size)), run_time=0.2)
    s.play(t.to(float(start[-1]) + 3), run_time=11, rate_func=linear)
    sd = rows ** 0.5 / 2 * px
    bell = Polyline([(x, floor + n * px / (sd * TAU ** 0.5) * np.exp(-x * x / 2 / sd ** 2) / 5 * 0.105, 0) for x in np.linspace(-3.4, 3.4, 120)], color=BLUE, stroke_width=5)
    s.play(ShowCreation(bell))
    s.wait()


@scene
def bounce_to_a_fixed_point(s):
    """Feed a rule its own output, drawn as a staircase between two lines; turn one knob and it settles, then alternates, then never repeats."""
    k = ValueTracker(2.7)
    rule = lambda x, r: r * x * (1 - x)
    left = Axes((0, 1), (0, 1), width=5, height=5, x_label="x").move_to((-3.8, -0.2, 0))
    right = Axes((2.6, 4, 0.2), (0, 1), width=6, height=5, x_label="r").move_to((3.4, -0.2, 0))

    def stairs():
        x, pts = 0.12, [(0.12, 0)]
        for _ in range(60):
            y = rule(x, k())
            pts += [(x, y), (y, y)]
            x = y
        p = [left.c2p(*q) for q in pts]
        return Group(Polyline(p[:60], color=YELLOW, stroke_width=1.5, opacity=0.5), Polyline(p[60:], color=YELLOW, stroke_width=3))
    rs, x = np.linspace(2.6, 4, 1400), np.full(1400, 0.4)
    for _ in range(400):
        x = rule(x, rs)
    kept = []
    for _ in range(60):
        x = rule(x, rs)
        kept.append(np.stack([rs, x], 1))
    where = np.concatenate(kept)[np.argsort(np.tile(rs, 60), kind="stable")]
    pts = right.c2p(where[:, 0], where[:, 1])
    dots = live(lambda: DotCloud(pts[:max(1, int(np.searchsorted(where[:, 0], k())))], color=BLUE_B, radius=0.008))
    s.play(FadeIn(left), ShowCreation(left.get_graph(lambda x: x, color=GREY_B)), FadeIn(live(lambda: left.get_graph(lambda x: rule(x, k()), color=BLUE, stroke_width=4))))
    s.play(FadeIn(live(stairs)), run_time=0.8)
    s.play(FadeIn(right), FadeIn(dots), FadeIn(live(lambda: Line(right.c2p(k(), 0), right.c2p(k(), 1), color=YELLOW, stroke_width=1.5))))
    s.play(k.to(3.2), run_time=3, rate_func=linear)
    s.play(k.to(3.99), run_time=7, rate_func=linear)
    s.wait()


@scene
def needles_know_pi(s):
    """Drop needles on a lined floor and count the ones that cross a line: twice the drops over the crossings heads for pi (Buffon)."""
    n, gap, t = 3000, 1.0, ValueTracker(0)
    r = np.random.default_rng(12)
    c, a = np.stack([r.uniform(-6.6, 1.6, n), r.uniform(-3.5, 3.5, n)], 1), r.uniform(0, PI, n)
    h = np.stack([np.cos(a), np.sin(a)], 1) * gap / 2
    A, B = c - h, c + h
    hit = np.floor(A[:, 1] + 0.5) != np.floor(B[:, 1] + 0.5)
    cum = np.cumsum(hit)
    count = lambda: max(int(10 ** t()), 1)

    def fallen(which, color):
        def f():
            i = np.flatnonzero(which[:count()])
            return Segments(A[i], B[i], color=color, stroke_width=2 if count() < 300 else 1.2)
        return live(f)
    s.play(ShowCreation(Segments([(-7.1, y) for y in np.arange(-3.5, 4)], [(2.1, y) for y in np.arange(-3.5, 4)], color=GREY_B, stroke_width=2)))
    s.play(FadeIn(fallen(~hit, BLUE)), FadeIn(fallen(hit, YELLOW)), run_time=0.3)
    side = Group(Text("dropped"), Text("crossing", color=YELLOW), Tex(R"\frac{2 \cdot \text{dropped}}{\text{crossing}}", font_size=44)).arrange(DOWN, 1.0, aligned_edge=RIGHT).move_to((3.7, 0, 0))
    s.play(FadeIn(side), *[FadeIn(m.next_to(l, RIGHT, 0.35)) for l, m in zip(side, (Integer(lambda: count()), Integer(lambda: cum[count() - 1], color=YELLOW),
                                                                                  DecimalNumber(lambda: 2 * count() / max(cum[count() - 1], 1), 3, 60)))])
    s.play(t.to(np.log10(n) + 1e-9), run_time=9, rate_func=linear)
    s.wait()


# ---------- vectors, maps, the plane
@scene
def sum_to_a_line(s):
    """A fan of arrows stacks tip to tail, closes into a loop, then collapses into one long line."""
    N, turn, u = 16, ValueTracker(TAU / 16), ValueTracker(0)
    cols = color_gradient([BLUE, TEAL, YELLOW], N)

    def arrows():
        z = np.exp(1j * turn() * np.arange(N)) * (2.6 * (1 - u()) + 0.75 * u())
        tails = np.cumsum(z) - z
        base = (tails - np.mean(tails + z / 2)) * u() - 0.6j  # kept centered while it curls
        return Group(*[Vector((v.real, v.imag), start=(p.real, p.imag, 0), color=c) for v, p, c in zip(z, base, cols)])
    chain = live(arrows)
    size = lambda: abs(np.exp(1j * turn() * np.arange(N)).sum())
    lab = Group(Tex(R"\left| \sum_{n=0}^{15} e^{i n \theta} \right| =", font_size=54, t2c={R"\theta": YELLOW}), DecimalNumber(size, 1, font_size=54))
    lab[1].next_to(lab[0], RIGHT, 0.2)
    lab.to_corner(UR, buff=0.6)
    first = arrows()
    s.play(LaggedStartMap(GrowArrow, first, lag_ratio=0.1), run_time=1.5)
    s.remove(first)
    s.add(chain)
    s.play(u.to(1), run_time=2)
    s.play(FadeIn(lab))
    s.play(turn.to(0), run_time=3)
    s.wait()


@scene
def epicycles(s):
    """Rotating circles draw any outline (a glyph, an SVG path); more circles, sharper drawing."""
    n = ValueTracker(4)
    e = Epicycles("M0 -30 C-20 -60 -70 -35 -45 5 C-30 28 -10 40 0 55 C10 40 30 28 45 5 C70 -35 20 -60 0 -30 Z", n=n)
    lab = live(lambda: Group(Integer(round(n()), font_size=72, color=BLUE), Text("circles", font_size=48)).arrange(RIGHT, 0.25).to_corner(UL, buff=0.6))
    s.play(FadeIn(e.ghost()), FadeIn(e), FadeIn(lab))
    s.play(e.t.to(1, rate_func=linear), run_time=4)
    s.play(e.t.to(1.6, rate_func=linear), n.to(60), run_time=4)
    s.wait()


@scene
def linear_map(s):
    """A matrix moves the whole grid; the basis vectors carry its columns and one square carries the determinant."""
    M, k = [[1.5, 0.5], [-0.5, 1.5]], 1.4
    plane = NumberPlane((-12, 12), (-8, 8), unit_size=k)
    ghost = NumberPlane((-6, 6), (-3, 3), unit_size=k, color=GREY_D, faded_line_ratio=0)
    sq = Polygon((0, 0), (k, 0), (k, k), (0, k), color=YELLOW, fill_opacity=0.45, stroke_width=2)
    i, j = Vector(k * RIGHT, color=GREEN), Vector(k * UP, color=RED)

    def area():
        p = sq.get_vertices()[:, :2] / k
        return abs(np.linalg.det([p[1] - p[0], p[3] - p[0]]))
    lab = live(lambda: Tex(f"{area():.2f}", font_size=40).move_to(sq).set_backstroke(BLACK, 5))
    det, mat, val = eq = Group(Tex(R"\det"), Matrix(M), Tex("= 2.50", t2c={"2.50": YELLOW})).arrange(RIGHT, buff=0.25).to_corner(UL, buff=0.5)
    mat.cols[0].set_color(GREEN)
    mat.cols[1].set_color(RED)
    back = BackgroundRectangle(eq, buff=0.2)
    s.add(ghost, plane, sq, i, j, lab)
    s.wait(0.5)
    s.play(*[m.animate.apply_matrix(M) for m in (plane, sq, i, j)], run_time=3)
    s.play(FadeIn(back), FadeIn(mat.brackets), FadeInFromPoint(mat.cols[0], i.get_end()), FadeInFromPoint(mat.cols[1], j.get_end()))
    s.play(FadeIn(det), FadeIn(val["="]), TransformFromCopy(lab, val["2.50"][0]))
    s.wait()


@scene
def complex_warp(s):
    """A grid bends under a complex map, and every stage of the motion means something: (1 + z/n)^n on its way to e^z."""
    v = ValueTracker(1)  # 1/n
    w = Warp(Grid((-0.95, 1.2), (-PI, PI), (0.25, PI / 8), plane=None), lambda z: (1 + z * v()) ** (1 / v()), t=lambda: 1)
    plane = ComplexPlane((-7, 7), (-4, 4), color=GREY_D, faded_line_ratio=0)
    eq = Tex(R"z \to \left(1 + \frac{z}{n}\right)^{n}", font_size=54, t2c={"n": YELLOW}).to_corner(UL, buff=0.5).set_backstroke(BLACK, 8)
    n = live(lambda: Tex(f"n = {1 / v():.1f}" if v() > 0.011 else R"n \to \infty", color=YELLOW).next_to(eq, DOWN, 0.4).align_to(eq, LEFT).set_backstroke(BLACK, 8))
    s.add(plane, w, eq, n)
    s.wait(0.5)
    s.play(v.to(0.001), run_time=5)
    s.wait()


@scene
def phase_portrait(s):
    """Points ride a vector field and leave fading tails: every swing of a damped pendulum ends at rest."""
    F = lambda p: np.stack([p[..., 1], -np.sin(p[..., 0]) - 0.15 * p[..., 1]], -1)
    ax = Axes((-7, 7), (-3.6, 3.6), width=14, height=7.2, x_label=None)
    field = VectorField(lambda x, y: F(np.array([x, y])), (-6.5, 6.5, 0.6), (-3.3, 3.3, 0.6), axes=ax, opacity=0.6)
    path, dt = [np.array([[-6.6, 2.7], [-2.7, -0.3], [0.2, 1.9], [3, -0.4], [6.6, -2.7]])], 0.02
    for _ in range(500):  # midpoint steps, computed once
        path.append(path[-1] + dt * F(path[-1] + dt / 2 * F(path[-1])))
    path, t = np.array(path), ValueTracker(0)
    at = lambda i: ax.c2p(*[np.interp(t(), np.arange(501) * dt, path[:, i, k]) for k in (0, 1)])
    s.play(LaggedStartMap(FadeIn, field, lag_ratio=0.01), FadeIn(ax))
    names = Group(Tex(R"\theta").next_to(ax.c2p(7, 0), UL, 0.15), Tex(R"\dot\theta").next_to(ax.c2p(0, 3.6), DR, 0.15)).set_backstroke(BLACK, 6)
    s.add(names)
    for i, c in enumerate([YELLOW, TEAL, WHITE, PINK, YELLOW]):
        s.add(TracedPath(lambda: at(i), tail=2.5, color=c, stroke_width=4), live(lambda: GlowDot(at(i), color=c, radius=0.25)))
    s.play(t.to(10, rate_func=linear), run_time=7)


@scene
def plane_to_surface(s):
    """A flat colored plane tilts and rises: height shows the second output that 2D had no room for."""
    h, f = ValueTracker(0), lambda x, y: 1 / ((x + 1j * y) ** 2 + 1)
    sp = Space(theta=0, phi=0)
    axes = sp.axes((-3, 3), (-3, 3), (0, 3))
    surf = sp.graph(lambda x, y: h() * np.minimum(abs(f(x, y)), 9), (-3, 3), (-3, 3), n=160, opacity=0.85, mesh=(12, 12),
                    color_fn=lambda x, y, z, u, v: f(x, y), z_clip=(-0.01, 3))
    eq = Tex(R"f(s) = \frac{1}{s^2 + 1}").to_corner(UL, buff=0.5)
    poles = Group(*[sp.label(t, (0, y, 0), direction=RIGHT, font_size=48) for t, y in (("i", 1), ("-i", -1))])
    s.play(FadeIn(axes), FadeIn(surf), Write(eq))
    s.play(FadeIn(poles))
    s.play(sp.animate.orient(theta=-50 * DEG, phi=65 * DEG, center=(0, 0, 0.8)), h.to(1, time_span=(1, 3.5)), FadeOut(poles), run_time=3.5)
    s.play(FadeIn(Tex(R"\text{height} = |f(s)|", font_size=40).next_to(eq, DOWN, 0.4, aligned_edge=LEFT)),
           sp.animate.orient(theta=-75 * DEG), run_time=3)


@scene
def domain_coloring(s):
    """A function seen all at once: hue is the angle of f(z), rings are its size, and a tracker moves two of its poles."""
    a = ValueTracker(0.4)
    plane = ComplexPlane((-7.2, 7.2), (-4.1, 4.1), color=WHITE, faded_line_ratio=0, line_opacity=0.15, axis_width=1)
    pic = DomainColoring(lambda z: (z ** 3 - 1) / (z ** 2 + a() ** 2), plane)
    eq = Tex(R"f(z) = \frac{z^3 - 1}{z^2 + a^2}", t2c={"a": YELLOW}).to_corner(UL, buff=0.5)
    poles = live(lambda: Group(*[Circle(0.12, color=YELLOW, stroke_width=3).move_to(plane.n2p(k * a() * 1j)) for k in (1, -1)]))
    s.play(FadeIn(pic), FadeIn(plane))
    s.play(FadeIn(BackgroundRectangle(eq, buff=0.2, fill_opacity=0.75)), Write(eq), FadeIn(poles))
    s.play(a.to(2.6), run_time=4)
    s.play(a.to(1), run_time=2)


@scene
def arrows_that_only_stretch(s):
    """A matrix knocks almost every arrow off its own line; the two directions that only stretch are the ones to remember (eigenvectors)."""
    M, u = np.array([[2, 1], [1, 2]]) / 1.5, ValueTracker(0)
    now_ = lambda v: ((1 - u()) * np.eye(2) + u() * M) @ v
    plane = NumberPlane((-8, 8), (-5, 5))
    angles = np.arange(24) * TAU / 24
    keeps = lambda a: min(abs(np.sin(a - PI / 4)), abs(np.sin(a + PI / 4))) < 1e-6
    lines = Group(*[Line(-9 * d, 9 * d, color=GREY_B, stroke_width=1).set_opacity(0.4) for a in angles[:12] for d in [np.array([np.cos(a), np.sin(a), 0])]])
    arrows = live(lambda: Group(*[Arrow(ORIGIN, (*now_(1.7 * np.array([np.cos(a), np.sin(a)])), 0), buff=0, color=BLUE) for a in angles if not keeps(a)]))
    stay = live(lambda: Group(*[Arrow(ORIGIN, (*now_(1.7 * np.array([np.cos(a), np.sin(a)])), 0), buff=0, color=YELLOW, thickness=5) for a in angles if keeps(a)]))
    s.play(FadeIn(plane.set_opacity(0.5)), FadeIn(lines))
    s.play(FadeIn(arrows), FadeIn(stay))
    s.play(u.to(1), run_time=3)
    s.play(arrows.animate.set_opacity(0.25), lines.animate.set_opacity(0.1))
    s.play(FadeIn(Tex(R"\times 2", font_size=54, color=YELLOW).move_to((2.9, 2.2, 0))), FadeIn(Tex(R"\times \tfrac{2}{3}", font_size=54, color=YELLOW).move_to((-1.4, 1.15, 0))))
    s.wait()


@scene
def shadow_is_the_product(s):
    """One arrow's shadow on another, times the other's length: a dot product you can watch go through zero and change sign."""
    a, o, w = ValueTracker(0.35), np.array([-2.6, -0.9, 0]), 3.2
    v = lambda: 2.6 * np.array([np.cos(a()), np.sin(a()), 0])
    foot = lambda: o + np.array([v()[0], 0, 0])
    col = lambda: BLUE if v()[0] > 0 else RED
    base = Arrow(o, o + w * RIGHT, buff=0, color=YELLOW, thickness=5)
    s.play(ShowCreation(Line(o + 3.4 * LEFT, o + 5 * RIGHT, color=GREY_D)), GrowArrow(base), FadeIn(Tex("w", color=YELLOW).next_to(base, DOWN, 0.2).shift(1.3 * RIGHT)))
    arm = live(lambda: Group(Arrow(o, o + v(), buff=0, color=WHITE, thickness=5), Tex("v").move_to(o + v() * 1.14),
                             DashedLine(o + v(), foot(), color=GREY_B, stroke_width=2), Line(o, foot(), color=col(), stroke_width=12)))
    bar = live(lambda: Rectangle(0.9, max(abs(v()[0] * w) / 3, 0.01), color=col(), fill_opacity=0.8, stroke_width=1).move_to((5.1, -0.9, 0), DOWN if v()[0] > 0 else UP))
    s.play(FadeIn(arm))
    s.play(FadeIn(Line((4.2, -0.9, 0), (6, -0.9, 0), color=GREY_B)), FadeIn(bar), FadeIn(live(lambda: DecimalNumber(v()[0] * w, 1, 48, color=col(), include_sign=True).move_to((5.1, 2.6, 0)))),
           FadeIn(Tex(R"v \cdot w").move_to((5.1, 3.3, 0))))
    s.play(a.to(PI / 2), run_time=2.5)
    s.wait(0.5)
    s.play(a.to(PI * 0.92), run_time=2.5)
    s.wait()


@scene
def symmetries_make_a_table(s):
    """The six ways to put a triangle back in its place, and what any two of them make together: a table with a pattern in it."""
    turns = [(k * TAU / 3, False) for k in range(3)] + [(k * TAU / 3, True) for k in range(3)]
    mat = lambda g: np.array([[np.cos(g[0]), -np.sin(g[0])], [np.sin(g[0]), np.cos(g[0])]]) @ np.diag([-1 if g[1] else 1, 1])
    G = [mat(g) for g in turns]
    which = lambda m: next(i for i, g in enumerate(G) if np.allclose(g, m))
    cols = [BLUE_E, BLUE_C, BLUE_A, RED_E, RED_C, RED_A]
    corner = [np.array([np.cos(q), np.sin(q)]) for q in (PI / 2, PI / 2 + TAU / 3, PI / 2 - TAU / 3)]

    def tri(m, c, size=0.4, at=ORIGIN):
        p = [np.append(size * (m @ q), 0) + at for q in corner]
        return Group(Polygon(*p, color=c, fill_color=c, fill_opacity=0.55, stroke_width=2), *[Dot(q, size * 0.16, color=k) for q, k in zip(p, (YELLOW, GREEN, WHITE))])
    big = live(lambda: tri(shape(), cols[int(done())], 1.7, np.array([-4.3, 0, 0])))
    done, ang, flip = ValueTracker(0), ValueTracker(0), ValueTracker(1)
    shape = lambda: np.array([[np.cos(ang()), -np.sin(ang())], [np.sin(ang()), np.cos(ang())]]) @ np.diag([flip(), 1])
    side, o = 0.92, np.array([-0.2, 2.55, 0])
    at = lambda i, j: o + side * np.array([j + 1, -i - 1, 0])
    heads = Group(*[tri(G[k], cols[k], 0.34, at(k, -1)) for k in range(6)], *[tri(G[k], cols[k], 0.34, at(-1, k)) for k in range(6)])
    s.play(FadeIn(big))
    s.play(ang.to(TAU / 3), run_time=1)
    done.set_value(1)
    s.play(flip.to(-1), run_time=1)
    done.set_value(which(G[1] @ np.diag([-1, 1])))
    s.play(LaggedStartMap(FadeIn, heads, lag_ratio=0.05))
    cells = [[Group(Square(side, color=cols[c], fill_opacity=0.35, stroke_width=1).move_to(at(i, j)), tri(G[c], cols[c], 0.3, at(i, j))) for j in range(6) for c in [which(G[i] @ G[j])]] for i in range(6)]
    s.play(LaggedStart(*[FadeIn(cells[i][j], scale=0.6) for i in range(6) for j in range(6)], lag_ratio=0.06), run_time=4)
    s.wait()


# ---------- structure: trees, graphs, proofs, lines
@scene
def recursion_tree(s):
    """A problem splits level by level while the cost of each level is tallied at the side (a loop over spoken words)."""
    W, cols = 8.5, [BLUE, TEAL, GREEN, GOLD]

    def level(k):
        m, w = 2 ** k, W / 2 ** k - 0.16
        name = "n" if k == 0 else Rf"n/{m}"
        return Group(*[Group(Rectangle(w, 0.7, 0.08, color=cols[k], fill_opacity=0.45, stroke_width=2), Tex(name, font_size=44 - 5 * k))
                       .move_to((-6.3 + W * (i + 0.5) / m, 2.7 - 1.35 * k, 0)) for i in range(m)])
    rows = [level(k) for k in range(4)]
    costs = Group(*[Tex(("" if k == 0 else Rf"{2 ** k} \cdot \frac{{n}}{{{2 ** k}}} = ") + "n", font_size=44).next_to(rows[k], RIGHT, 0.5) for k in range(4)])
    for k, c in enumerate(costs):
        c["n"][-1].set_color(YELLOW)
        c.shift((6.2 - c.get_x(RIGHT)) * RIGHT)
    links = [Group(*[Line(rows[k][i // 2], c, buff=0.06, color=GREY_C, stroke_width=1.5) for i, c in enumerate(rows[k + 1])]) for k in range(3)]
    with s.say("One problem becomes two of half the size, then four, then eight. And every level costs the same.") as b:
        b("One"), s.play(FadeIn(rows[0]), FadeIn(costs[0]), run_time=0.6)
        for k, word in enumerate(["two", "four", "eight"]):
            b(word), s.play(TransformFromCopy(rows[k], rows[k + 1]), ShowCreation(links[k]), FadeIn(costs[k + 1], LEFT), run_time=0.8)
        b("every level"), s.play(LaggedStart(*[Indicate(c["n"][-1:], scale=1.5) for c in costs], lag_ratio=0.3))
    total = Tex(R"\text{total} = n \log_2 n", t2c={"n": YELLOW}).to_edge(DOWN, buff=0.45)
    s.play(TransformFromCopy(Group(*[c["n"][-1] for c in costs]), total), run_time=1.2)
    s.wait()


@scene
def search_frontier(s):
    """A search spreads through a network: yellow is the frontier, blue is done, and the route is read off backward."""
    pts = np.array([(x + 0.55 * (y % 2), 0.95 * y, 0) for y in range(-3, 4) for x in np.arange(-6, 6.1, 1.1)])
    pts += np.random.uniform(-0.24, 0.24, pts.shape) * [1, 1, 0]
    near = [[j for j in range(len(pts)) if 0 < np.hypot(*(pts[i] - pts[j])[:2]) < 1.22] for i in range(len(pts))]
    start, goal = int(np.argmin(pts @ [1, 0.4, 0])), int(np.argmax(pts @ [1, 0.4, 0]))
    back, waves = {start: None}, [[start]]
    while waves[-1]:
        new = {j: i for i in waves[-1] for j in near[i] if j not in back}
        back.update(new)
        waves.append(list(new))
    edges = Group(*[Line(pts[i], pts[j], color=GREY_D, stroke_width=1.5) for i in range(len(pts)) for j in near[i] if i < j])
    dots = Group(*[Dot(p, radius=0.09, color=GREY_B) for p in pts])
    found = {j: Line(pts[i], pts[j], color=BLUE_D, stroke_width=3) for j, i in back.items() if i is not None}
    s.add(edges, dots, Circle(0.25, color=RED, stroke_width=3).move_to(pts[goal]))
    for a, b in zip(waves, waves[1:]):
        s.play(*[dots[i].animate.set_color(BLUE) for i in a], *[ShowCreation(found[j]) for j in b],
               *[dots[j].animate.set_color(YELLOW).scale(1.5) for j in b], run_time=0.45)
        s.bring_to_front(dots)
    route = [goal]
    while back[route[-1]] is not None:
        route.append(back[route[-1]])
    s.play(edges.animate.set_opacity(0.3), *[l.animate.set_opacity(0.3) for l in found.values()], ShowCreation(Polyline(pts[route], color=YELLOW, stroke_width=6)), run_time=1.5)
    s.wait()


@scene
def pieces_proof(s):
    """A proof by moving pieces: two triangles slide and one square's worth of space becomes two."""
    a, b, k = 1.9, 3.3, dict(color=BLUE, fill_color=BLUE_E, fill_opacity=1, stroke_width=2)
    S, o = a + b, np.array([-6, -2.6, 0])
    poly = lambda *p, **q: Polygon([o + [x, y, 0] for x, y in p], **q)
    T = [poly((0, 0), (a, 0), (0, b), **k), poly((S, 0), (S, a), (a, 0), **k), poly((S, S), (b, S), (S, a), **k), poly((0, S), (0, b), (b, S), **k)]
    hole = dict(color=YELLOW, fill_opacity=0.25, stroke_width=2)
    c2 = Group(poly((a, 0), (S, a), (b, S), (0, b), **hole), Tex("c^2", font_size=72).move_to(o + [S / 2, S / 2, 0]))
    a2 = Group(poly((0, b), (a, b), (a, S), (0, S), **hole), Tex("a^2", font_size=60).move_to(o + [a / 2, b + a / 2, 0]))
    b2 = Group(poly((a, a), (S, a), (S, S), (a, S), **hole), Tex("b^2", font_size=72).move_to(o + [a + b / 2, a + b / 2, 0]))
    sides = Group(Tex("a").next_to(o + [a / 2, 0, 0], DOWN, 0.15), Tex("b").next_to(o + [a + b / 2, 0, 0], DOWN, 0.15))
    eq = Tex("c^2 = a^2 + b^2", font_size=90).move_to((3.6, 0, 0))
    s.play(LaggedStartMap(FadeIn, Group(*T), lag_ratio=0.2), FadeIn(poly((0, 0), (S, 0), (S, S), (0, S), stroke_width=2)), FadeIn(sides))
    s.play(FadeIn(c2))
    s.play(TransformFromCopy(c2[1], eq["c^2"][0]))
    s.play(FadeOut(c2), T[2].animate.shift((-b, -a, 0)), run_time=1.5)
    s.play(T[3].animate.shift((a, -b, 0)), run_time=1.5)
    s.play(FadeIn(a2), FadeIn(b2))
    s.play(FadeIn(eq["="]), FadeIn(eq["+"]), TransformFromCopy(a2[1], eq["a^2"][0]), TransformFromCopy(b2[1], eq["b^2"][0]))
    s.wait()


@scene
def line_stretch(s):
    """A function as a map from one number line to another: a small window shows how much it stretches there."""
    f, x = (lambda x: x + np.sin(x)), ValueTracker(0.4)
    ticks = {k * PI: t for k, t in enumerate(["0", R"\pi", R"2\pi", R"3\pi", R"4\pi"])}
    lo, hi = [NumberLine((0, 4 * PI, PI), width=12.4).shift(y * UP) for y in (-2.2, 1.4)]
    lo.add_numbers(ticks, font_size=32)
    hi.add_numbers(ticks, font_size=32, direction=UP)
    xs = np.linspace(0, 4 * PI, 61)
    cols = color_gradient([BLUE, TEAL, BLUE], 61)
    rays = Group(*[Line(lo.n2p(v), hi.n2p(f(v)), color=c, stroke_width=1.5, opacity=0.8) for v, c in zip(xs, cols)])
    dots = Group(*[Dot(lo.n2p(v), radius=0.045, color=c) for v, c in zip(xs, cols)])
    eq = Tex(R"x \to x + \sin x", font_size=54).to_edge(UP, buff=0.35)
    s.add(lo, hi, dots, eq)
    s.play(LaggedStart(*[AnimationGroup(ShowCreation(r), TransformFromCopy(d, d.copy().move_to(r.get_end()))) for r, d in zip(rays, dots)], lag_ratio=0.03), run_time=2)
    w, bar = 0.45, lambda ln, p, q: Line(ln.n2p(p), ln.n2p(q), color=YELLOW, stroke_width=9)
    win = live(lambda: Group(Polygon(lo.n2p(x() - w), lo.n2p(x() + w), hi.n2p(f(x() + w)), hi.n2p(f(x() - w)), color=YELLOW, fill_opacity=0.25, stroke_width=0),
                             bar(lo, x() - w, x() + w), bar(hi, f(x() - w), f(x() + w))))
    lab = live(lambda: Tex(Rf"\times {(f(x() + w) - f(x() - w)) / (2 * w):.2f}", color=YELLOW, font_size=54).next_to(win, RIGHT, 0.2).set_y(-0.4).set_backstroke(BLACK, 10))
    s.play(FadeIn(win), FadeIn(lab), rays.animate.set_opacity(0.45))
    s.play(x.to(PI), run_time=2.5)
    s.play(x.to(2 * PI), run_time=2.5)


@scene
def heat_flow(s):
    """An equation of motion in two views: the rod's color and its temperature curve, smoothing out together."""
    t, k = ValueTracker(0), np.arange(1, 60)
    xs = np.linspace(0, 1, 241)
    u0 = np.where((xs > 0.12) & (xs < 0.3), 1.0, 0) + np.where((xs > 0.55) & (xs < 0.62), 0.75, 0) + 0.5 * (xs > 0.85)
    c = np.array([2 * np.trapezoid(u0 * np.cos(PI * n * xs), xs) for n in k])
    u = lambda x: np.trapezoid(u0, xs) + (c * np.exp(-(PI * k) ** 2 * t() - 0.0004 * k ** 2)) @ np.cos(PI * np.outer(k, x))
    ax = Axes((0, 1, 0.25), (0, 1.15, 0.5), width=12, height=4, x_label="x").shift(0.7 * UP)
    curve = live(lambda: ax.get_graph(u, color=GOLD, n=241))
    fill = live(lambda: ax.get_area(u, (0, 1), color=GOLD, opacity=0.15))
    rod = live(lambda: Image(ramp("heat", 0.12 + 0.8 * np.tile(u(xs), (4, 1))), width=12).set_height(0.7, True).next_to(ax.c2p(0.5, 0), DOWN, 1.2))
    rim = live(lambda: SurroundingRectangle(rod, buff=0, color=GREY_B, stroke_width=1.5))
    eq = Tex(R"\frac{\partial u}{\partial t} = \alpha \frac{\partial^2 u}{\partial x^2}", t2c={"u": GOLD}).to_corner(UR, buff=0.5)
    s.play(FadeIn(Group(ax, fill, curve, rod, rim)), FadeIn(eq))
    s.play(t.to(0.002), run_time=2)
    s.play(t.to(0.06), run_time=4)
    s.wait()


@scene
def angle_that_stays(s):
    """Drag a point round a circle: the angle it sees never changes, and the picture says why (two triangles with equal sides)."""
    O, r, u = ORIGIN, 3.0, ValueTracker(75 * DEG)
    at = lambda t: r * np.array([math.cos(t), math.sin(t), 0])
    A, B = at(200 * DEG), at(-20 * DEG)
    circle, chord = Circle(r, color=GREY_B), Polyline([A, O, B], color=BLUE, stroke_width=4)
    P = lambda: at(u())
    arms = live(lambda: Polyline([A, P(), B], color=YELLOW, stroke_width=5))
    spine = live(lambda: DashedLine(O, P(), color=GREY_B, stroke_width=2))
    deg = lambda p, q, w: math.degrees(math.acos(np.dot(p - q, w - q) / np.linalg.norm(p - q) / np.linalg.norm(w - q)))
    seen = live(lambda: Group(Angle(A, P(), B, radius=0.6, color=YELLOW), Tex(Rf"{deg(A, P(), B):.0f}^\circ", font_size=44, color=YELLOW).move_to(P() + 1.15 * normalize(normalize(A - P()) + normalize(B - P())))))
    middle = Group(Angle(B, O, A, radius=0.5, color=BLUE), Tex(R"140^\circ", font_size=44, color=BLUE).move_to(0.95 * DOWN))
    s.play(ShowCreation(circle), ShowCreation(chord), FadeIn(middle))
    s.play(ShowCreation(arms), FadeIn(seen))
    s.play(u.to(150 * DEG), run_time=2)
    s.play(u.to(20 * DEG), run_time=3)
    s.play(FadeIn(spine))
    s.wait()


@scene
def times_table_on_a_clock(s):
    """Join n to k times n around a clock of 200 numbers, and let k grow: hearts and flowers out of multiplication."""
    n, r, k = 200, 3.7, ValueTracker(2)
    ring = Circle(r, color=GREY_D, stroke_width=2)
    a = np.arange(n) * TAU / n
    on = lambda q: r * np.stack([np.cos(q + PI), np.sin(q + PI)], 1)
    webs = live(lambda: Group(*[Segments(on(a[i:i + 20]), on(k() * a[i:i + 20]), color=c, stroke_width=1.6) for i, c in zip(range(0, n, 20), color_gradient([BLUE, TEAL, YELLOW, TEAL, BLUE], 10))]))
    says = live(lambda: Tex(Rf"n \to {k():.1f}\,n", font_size=60).to_corner(UL))
    s.play(ShowCreation(ring), FadeIn(webs), FadeIn(says))
    for goal in (3, 5, 12):
        s.play(k.to(goal), run_time=2.2)
        s.wait(0.6)


@scene
def primes_draw_spirals(s):
    """Put each prime p at distance p and angle p radians, then back away: arms appear, and thin out into rays."""
    N = 40000
    sieve = np.ones(N, bool)
    sieve[:2] = False
    for i in range(2, int(N ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = False
    p = np.flatnonzero(sieve).astype(float)
    pts, span = np.stack([p * np.cos(p), p * np.sin(p)], 1), ValueTracker(math.log(40))
    dots = Particles(lambda t: pts * 3.9 / math.exp(t), span, x_range=(-7.2, 7.2), y_range=(-4, 4), color=YELLOW, radius=0.017)
    says = live(lambda: Text(f"primes up to {math.exp(span()):,.0f}", font_size=40).set_backstroke(BLACK, 12).to_corner(UL))
    s.play(FadeIn(dots), FadeIn(says))
    s.play(span.to(math.log(3000)), run_time=4)
    s.play(span.to(math.log(N)), run_time=4)
    s.wait()


@scene
def paths_make_pascal(s):
    """Count the ways down a street grid corner by corner: each number is the two above it, and one route is walked through them."""
    gap, top = 1.05, np.array([0, 3.3, 0])
    at = lambda n, k: top + gap * np.array([(k - n / 2) * 1.25, -n, 0])
    nums = [[Tex(str(choose(n, k)), font_size=46).move_to(at(n, k)) for k in range(n + 1)] for n in range(7)]
    s.play(FadeIn(nums[0][0]))
    for n in range(1, 7):
        roads = Group(*[Line(at(n - 1, k), at(n, k + j), color=GREY_D, stroke_width=3, buff=0.32) for k in range(n) for j in (0, 1)])
        s.play(ShowCreation(roads, lag_ratio=0.05), run_time=0.4)
        s.play(LaggedStart(*[AnimationGroup(*[TransformFromCopy(nums[n - 1][j], nums[n][k]) for j in (k - 1, k) if 0 <= j < n]) for k in range(n + 1)], lag_ratio=0.1), run_time=0.8)
    way = [0, 0, 1, 1, 2, 3, 3]
    s.play(ShowCreation(Polyline([at(n, k) for n, k in enumerate(way)], color=YELLOW, stroke_width=34).set_opacity(0.35).set_z_index(-1)), run_time=2)
    s.play(FlashAround(nums[6][3]))
    s.wait()


@scene
def chain_settles(s):
    """A crowd hops between three places by fixed odds: everyone keeps moving, yet the shares settle to the same numbers from any start."""
    P = np.array([[0.7, 0.2, 0.1], [0.3, 0.4, 0.3], [0.2, 0.3, 0.5]])
    names, cols = ["home", "work", "park"], [BLUE, YELLOW, GREEN]
    spots = [np.array(q) for q in ((-4.6, 1.8, 0), (-1.0, 1.8, 0), (-2.8, -1.8, 0))]
    r, n, T = np.random.default_rng(1), 300, 12
    where = [np.zeros(n, int)]
    for _ in range(T):
        where.append(np.array([r.choice(3, p=P[w]) for w in where[-1]]))
    jitter, t = r.normal(0, 0.33, (n, 2)), ValueTracker(0)

    def crowd(u):
        i, e = min(int(u), T - 1), smooth(clip((u - int(u)) * 1.6, 0, 1)) if u < T else 1.0
        a, b = (np.array([spots[w][:2] for w in where[j]]) for j in (i, i + 1))
        return a + (b - a) * e + jitter
    counts = np.array([np.bincount(w, minlength=3) / n for w in where])
    share = lambda u: [np.interp(u, range(T + 1), counts[:, c]) for c in range(3)]
    ax = Axes((0, T, 2), (0, 1, 0.5), width=5.4, height=4.6).move_to((3.9, 0, 0))
    lines = live(lambda: Group(*[Polyline([ax.c2p(j, share(j)[c]) for j in [*range(int(t()) + 1), t() + 0.001]], color=cols[c], stroke_width=4) for c in range(3)]))
    s.play(*[FadeIn(Group(Circle(1.05, color=c).move_to(p), Text(w, font_size=40, color=c).move_to(p + 1.4 * UP))) for w, c, p in zip(names, cols, spots)], FadeIn(ax))
    s.play(FadeIn(Particles(crowd, t, color=WHITE, radius=0.035)), FadeIn(lines))
    s.play(t.to(T), run_time=9, rate_func=linear)
    s.wait()


# ---------- fields, crowds, molecules, cells, networks (fields.md)
@scene
def wake_of_anything(s):
    """Steady wind past a shape: smoke first, then the same air colored by its spin, and a probe that draws a wave."""
    post, t = Rectangle(0.5, 1.5, color=GREY_B, stroke_width=2, fill_color=GREY_E, fill_opacity=1, z_index=1).rotate(0.35).shift(4.4 * LEFT), ValueTracker(0)
    f = flow(post, 2, Re=130, T=12)
    smoke = Particles(f.tracers(9000, rake=np.linspace(-2, 2, 17)), t, radius=0.018, color=BLUE_B)
    spin = Field(f.vorticity, t, vmin=-5, vmax=5).set_z_index(-1)
    ax, at = Axes((0, 12, 2), (-2, 2, 1), width=5.5, height=1.6).to_corner(DR, buff=0.4), (0.5, 0.0)
    ts = np.linspace(0, 12, 400)
    v = np.array([f(*at, a)[1] for a in ts])
    s.add(post, smoke)
    s.play(t.to(4), run_time=3, rate_func=linear)
    s.play(FadeIn(spin), smoke.animate.set_opacity(0.3), FadeIn(BackgroundRectangle(ax, buff=0.2, fill_opacity=0.75)), FadeIn(ax), FadeIn(GlowDot((*at, 0), radius=0.25)), run_time=0.8)
    s.add(live(lambda: ax.get_graph(lambda x: np.interp(x, ts, v), x_range=(0, max(t(), 0.02)), color=YELLOW, n=400)))
    s.play(t.to(12), run_time=6, rate_func=linear)


@scene
def waves_through_slits(s):
    """Water waves meet a wall with two gaps, and the calm lines behind it are where the two rings cancel."""
    gaps, t = [-0.9, 0.9], ValueTracker(0)
    edges = [-4.0, *[y + d for y in gaps for d in (-0.22, 0.22)], 4.0]
    wall = Group(*[Rectangle(0.18, b - a, color=GREY_B, stroke_width=0, fill_opacity=1, z_index=1).move_to((-2.6, (a + b) / 2, 0)) for a, b in zip(edges[::2], edges[1::2])])
    u = wave(c=2.0, T=9, source=(-6.2, 0), freq=2.2, wall=wall)
    s.add(Field(u, t, vmin=-0.5, vmax=0.5, relief=1), wall)
    s.play(t.to(9), run_time=9, rate_func=linear)


@scene
def stripes_from_noise(s):
    """Two chemicals and one rule at every point: rings grow from a few seeds, break, and fill the plane with stripes (Turing's idea)."""
    t = ValueTracker(0)
    s.add(Field(gray_scott(0.037, 0.06, T=6000, seeds=6), t, cmap=["#04121A", "#1C758A", "#9CDCEB", "#FFFFFF"]))
    s.play(t.to(6000), run_time=8, rate_func=linear)


@scene
def gas_finds_its_curve(s):
    """Disks that all start at one speed, and only ever collide, spread into the same curve of speeds."""
    t, box = ValueTracker(0), (-6.4, -0.4, -2.6, 2.6)
    g = gas(500, T=9, box=box, radius=0.055, speed=1.5, seed=2)
    speeds = lambda: np.hypot(*((g(t() + 0.02) - g(t())) / 0.02).T)
    ax, e = Axes((0, 4.5, 1), (0, 0.8, 0.2), width=5.6, height=4.4, x_label=R"\text{speed}").move_to(3.6 * RIGHT + 0.1 * DOWN), np.linspace(0, 4.5, 28)

    def bars():
        h = np.minimum(np.histogram(speeds(), e)[0] / 500 / (e[1] - e[0]), 0.95)
        return Polygon(*ax.c2p(np.r_[0, np.repeat(e, 2)[1:-1], 4.5], np.r_[0, np.repeat(h, 2), 0]), color=BLUE, stroke_width=1.5, fill_opacity=0.4)
    s.add(Rectangle(6, 5.2, color=GREY_B).move_to((-3.4, 0, 0)), Particles(g, t, color="speed", radius=0.055), ax, live(bars))
    s.play(t.to(4.5), run_time=6, rate_func=lambda u: u ** 3)
    s.play(ShowCreation(ax.get_graph(lambda v: 2 * v / 1.5 ** 2 * np.exp(-(v / 1.5) ** 2), color=YELLOW)), t.to(6.5, rate_func=linear), run_time=2.5)


@scene
def atoms_change_partners(s):
    """A reaction atom by atom, with the energy it costs and gives back on the same clock."""
    a, p = Molecule("[H][H].[H][H].O=O", style="ball", bond=1.2).move_to(1.9 * UP), ValueTracker(0)
    b = Molecule("O.O", style="ball", bond=1.2, like=a).move_to(1.9 * UP)
    ax = Axes((0, 1, 1), (-600, 1500, 500), width=9, height=3.4).move_to(1.9 * DOWN)
    up, net = 1370, -482                                       # kJ for 2 H2 + O2, from average bond energies
    ease = lambda v: np.clip(v, 0, 1) ** 2 * (3 - 2 * np.clip(v, 0, 1))
    E = lambda x: up * ease(np.asarray(x) / 0.5) + (net - up) * ease((np.asarray(x) - 0.5) / 0.5)
    s.add(a, DashedLine(ax.c2p(0, 0), ax.c2p(1, 0), color=GREY_C, stroke_width=1.5), Text("energy put in", font_size=40, color=GREY_B).next_to(ax.c2p(0, 1400), RIGHT, 0.2),
          live(lambda: ax.get_graph(E, x_range=(0, max(p(), 0.002)), color=YELLOW)), live(lambda: GlowDot(ax.c2p(p(), float(E(p()))), radius=0.25)))
    s.play(TransformMatchingAtoms(a, b, rate_func=linear), p.to(1, rate_func=linear), run_time=6)
    s.play(GrowArrow(Arrow(ax.c2p(1, 0), ax.c2p(1, net), buff=0, color=YELLOW).shift(0.3 * RIGHT)))
    s.wait()


@scene
def gates_let_them_through(s):
    """Ions wander through open gates both ways; two counters show that only the crowding makes a flow."""
    m, t = Membrane(pores=[-4, 0, 4]), ValueTracker(0)
    w = m.walkers(200, 20, T=60, D=4, open=(3, INF), seed=4)
    count = lambda n, color, y: live(lambda: Integer(n(t()), font_size=72, color=color).set_backstroke(BLACK, 12).move_to((6.6, y, 0), RIGHT))
    s.add(m, Particles(w, t, color=YELLOW_D, radius=0.055), count(w.down, YELLOW, 3.3), count(w.up, RED, -3.3))
    s.play(t.to(3), run_time=1.5, rate_func=linear)
    s.play(LaggedStart(*[c.animate.set_open(1) for c in m.channels], lag_ratio=0.2), run_time=0.8)
    s.play(t.to(30), run_time=7, rate_func=linear)


@scene
def two_ions_two_doors(s):
    """Sodium and potassium, each with its own door and its own clock: how a nerve's voltage goes up and comes back."""
    m, t = Membrane(pores=[-3, 3]), ValueTracker(0)
    sodium = m.walkers(160, 18, T=30, D=4, open=(3, 12), through=[0], pull=-4, seed=1)
    potassium = m.walkers(12, 150, T=30, D=4, open=(12, 30), through=[1], pull=4, seed=2)
    charge = lambda: sodium.down(t()) - sodium.up(t()) - potassium.up(t()) + potassium.down(t())
    s.add(m, Particles(sodium, t, color=ORANGE, radius=0.055), Particles(potassium, t, color=BLUE_B, radius=0.055),
          live(lambda: Text(f"charge inside: {charge():+d}", font_size=48).set_backstroke(BLACK, 12).to_corner(DL)))
    for door, a, b in ((0, 3, 12), (1, 12, 26)):
        s.play(t.to(a), run_time=1, rate_func=linear)
        s.play(m.channels[door].animate.set_open(1), run_time=0.4)
        s.play(t.to(b), run_time=3, rate_func=linear)
        s.play(m.channels[door].animate.set_open(0), run_time=0.4)


@scene
def line_at_the_router(s):
    """Packets from two senders meet at one router: the line that builds there is drawn below on the same clock."""
    net, t = Network([("A", "R"), ("B", "R"), ("R", "C")], layout={"A": (-5.4, 3.0), "B": (-5.4, 0.2), "R": (0, 1.6), "C": (5.4, 1.6)}, radius=0.42), ValueTracker(0)
    tr = net.traffic([("A", "C"), ("B", "C")], t, rate=2.4, service={"R": 5}, capacity=10, T=24, speed=3, seed=39)
    ax = Axes((0, 20, 5), (0, 10, 5), width=11, height=2.2).move_to(2.3 * DOWN)
    s.add(net, tr, ax, Text("waiting at R", font_size=40, color=GREY_B).next_to(ax, UP, 0.12, aligned_edge=LEFT),
          live(lambda: ax.get_graph(lambda x: tr.waiting("R", x), x_range=(0, max(t(), 0.05)), color=YELLOW, n=900)))
    s.play(t.to(20), run_time=9, rate_func=linear)


@scene
def spike_down_a_nerve(s):
    """A thing drawn as itself, colored by its own value: a pulse runs down a branching nerve, with the graph of one branch above it."""
    pulse = lambda x, t: np.exp(-(((x - 2.4 * t) / 0.55) ** 2))
    trunk = ParametricCurve(lambda u: (u, 0.3 * np.sin(1.2 * u) - 1.6, 0), (-6.4, 1))
    fork = trunk.get_end()
    arms = [ParametricCurve(lambda u: fork + np.array([u, k * u + 0.12 * np.sin(3 * u), 0]), (0, 5)) for k in (0.3, -0.25)]
    t = ValueTracker(0)
    nerve = Wire([(trunk, (0, 7.6)), (arms[0], (7.6, 13)), (arms[1], (7.6, 13))], pulse, t, thickness=0.28)
    ax = Axes((0, 13), (0, 1), width=12.4, height=1.8, x_label="x").shift(2.2 * UP)
    graph = live(lambda: ax.get_graph(lambda x: pulse(x, t()), color=YELLOW))
    s.play(FadeIn(nerve), FadeIn(ax), FadeIn(graph))
    s.play(t.to(6, run_time=5, rate_func=linear))
    s.wait()


@scene
def follow_the_flow(s):
    """An equation as a wind: its flow lines, a crowd carried along them, and one solution you can follow (a damped pendulum)."""
    wind = lambda x, y: (y, -np.sin(x) - 0.15 * y)
    ax = Axes((-7, 7, PI), (-3, 3), width=13.4, height=6.6, x_label=R"\theta", y_label=R"\dot\theta")
    lines = StreamLines(wind, ax, gap=0.45)
    s.play(FadeIn(ax), lines.draw(run_time=2.5))
    t = ValueTracker(0)
    crowd = Particles(drift(wind, n=1200, T=8, box=(-7, 7, -3, 3)), t, axes=ax, tail=0.4, color="speed", radius=0.03)
    one = ode(lambda q: wind(*q), (-3.0, 0.6), 8)              # one(t) is where it is at time t
    dot = live(lambda: GlowDot(ax.c2p(*one(t())), color=WHITE, radius=0.3))
    path = live(lambda: Polyline([ax.c2p(*one(u)) for u in np.linspace(0, max(t(), 0.01), 200)], stroke_width=5))
    s.play(lines.animate.fade(0.8), FadeIn(crowd), FadeIn(path), FadeIn(dot))
    s.play(t.to(8, run_time=8, rate_func=linear))
    s.wait()


# ---------- maps of the plane, fractals, curves and cuts (maps.md)
@scene
def warp_anything(s):
    """A map acts on a grid, a word and a dot at once; whatever must follow a point asks the warp where it is now."""
    eq = Tex(R"z \to z^2", font_size=64, t2c={"z": YELLOW}).to_corner(UL, buff=0.5).set_backstroke(BLACK, 10)
    plane = ComplexPlane((-7, 7), (-4, 4), color=GREY_D, faded_line_ratio=0)
    stuff = Group(Grid((0, 2.6), (-2, 2), 0.5), Text("bend", font_size=60).move_to((1.5, 0.55, 0)), Dot(plane.n2p(1.5 - 1j), color=RED, radius=0.12))
    w = Warp(stuff, lambda z: z ** 2, plane=plane)
    lab = live(lambda: Tex("1.5 - i" if w.t() < 0.5 else "1.25 - 3i", color=RED, font_size=48).next_to(w.at(1.5 - 1j), DR, 0.1).set_backstroke(BLACK, 8))
    s.add(plane)
    s.play(ShowCreation(w), FadeIn(lab))
    s.play(FadeIn(eq))
    s.play(w.t.to(1), run_time=4)
    s.wait()


@scene
def order_matters(s):
    """Two maps in two orders, side by side: a list of maps is done one after another."""
    turn, shear = [[0, -1], [1, 0]], [[1, 1], [0, 1]]
    t = ValueTracker(0)
    for x, maps, words in ((-3.6, [turn, shear], "turn, then shear"), (3.6, [shear, turn], "shear, then turn")):
        plane = NumberPlane((-3, 3), (-3, 3), color=GREY_D, faded_line_ratio=0).move_to((x, -0.5, 0))
        ell = Polygon(*plane.c2p([0, 1.5, 1.5, 0.6, 0.6, 0], [0, 0, 0.6, 0.6, 2, 2]), color=YELLOW, fill_opacity=0.5, stroke_width=3)
        basis = [Vector(plane.c2p(*v) - plane.c2p(0, 0), start=plane.c2p(0, 0), color=c) for v, c in (((1, 0), GREEN), ((0, 1), RED))]
        s.add(plane, Warp(Group(ell, *basis), maps, t, plane=plane), Text(words, font_size=44).move_to((x, 3.2, 0)))
    s.wait(0.5)
    s.play(t.to(1), run_time=2)
    s.wait(0.4)
    s.play(t.to(2), run_time=2)
    s.wait()


@scene
def loop_and_image(s):
    """Inputs on the left, outputs on the right: as a loop of inputs grows, its image winds around zero once more for each root inside."""
    f, r, k = (lambda z: (z ** 3 - z + 1) / 3), ValueTracker(0.3), 1.45
    a, b = [ComplexPlane((-2.2, 2.2), (-2.2, 2.2), unit_size=k, color=GREY_D, faded_line_ratio=0).move_to((x, -0.45, 0)) for x in (-3.6, 3.6)]
    names = Group(Tex("z", font_size=54).next_to(a, UP, 0.15), Tex(R"\tfrac{1}{3}(z^3 - z + 1)", font_size=48).next_to(b, UP, 0.1))
    loop = live(lambda: color_along(Circle(k * r(), stroke_width=5).move_to(a.n2p(0)), [RED, YELLOW, GREEN, BLUE, PINK, RED], 60))
    image = Warp(loop, f, plane=a, to=b)
    zero = Circle(0.13, stroke_width=3).move_to(b.n2p(0))

    def winding():
        phase = np.unwrap(np.angle(f(r() * np.exp(1j * np.linspace(0, TAU, 600)))))
        return round((phase[-1] - phase[0]) / TAU)
    turns = Integer(winding, font_size=90, color=YELLOW).move_to((0, -0.45, 0))
    s.play(FadeIn(Group(a, b, names, zero)), FadeIn(loop))
    s.play(FadeIn(image), FadeIn(turns))
    s.play(r.to(1.6), run_time=8, rate_func=linear)
    s.wait()


@scene
def julia_and_orbit(s):
    """A dot dragged over the Mandelbrot set picks c; its orbit and the Julia set beside it answer at once."""
    m = Mandelbrot(-0.5, 3.2, width=7, height=8).shift(3.55 * LEFT)
    c = ValueTracker(-0.12 + 0.74j)
    dot = live(lambda: Dot(m.n2p(c()), color=YELLOW, radius=0.1).set_backstroke(BLACK, 6))
    j = Julia(c, 3.4, width=7, height=8).shift(3.55 * RIGHT)
    lab = Tex("z^2 + c", font_size=54, t2c={"c": YELLOW}).to_edge(UP, buff=0.35).shift(3.55 * RIGHT)
    s.play(FadeIn(m), FadeIn(j), FadeIn(lab))
    s.play(FadeIn(m.orbit(c, n=40, color=WHITE, radius=0.05)), FadeIn(dot))
    for to in (-0.4 + 0.59j, 0.285 + 0.01j, -0.8 + 0.156j):
        s.play(c.to(to), run_time=2.5)
    s.wait()


@scene
def fractal_dive(s):
    """A dive of a billion times, at an even pace, with the magnification counting up."""
    m = Mandelbrot()
    zoom = live(lambda: Tex(Rf"\times {10 ** (np.log10(5.4 / m.span) % 1):.1f} \cdot 10^{{{int(np.log10(5.4 / m.span))}}}" if m.span < 0.5 else Rf"\times {5.4 / m.span:.0f}",
                            font_size=54).to_corner(DL, buff=0.45).add_background_rectangle(buff=0.15))
    s.play(FadeIn(m), FadeIn(zoom))
    s.play(m.animate.zoom_to(-0.743643887037151 + 0.131825904205330j, 5e-9), run_time=14)
    s.wait()


@scene
def newton_basins(s):
    """Every point is colored by the root it falls to; drag a root and the whole picture follows. The path is one starting point's steps."""
    root = ValueTracker(-0.5 + 0.87j)
    n = Newton([1, root, -0.5 - 0.87j], span=5)
    dots = live(lambda: Group(*[Dot(n.n2p(n.root(i)), radius=0.11).set_backstroke(BLACK, 8) for i in range(3)]))
    path = n.orbit(-0.62 + 0.1j, n=12, color=WHITE, stroke_width=3)
    s.play(FadeIn(n), FadeIn(dots))
    s.play(FadeIn(path))
    s.play(root.to(-1.3 + 0.3j), run_time=4)
    s.play(root.to(0.3 + 1.1j), run_time=4)


@scene
def curve_that_splits(s):
    """A curve given by an equation, its inside and its neighbors, all following one tracker: two islands merge into one."""
    plane = ComplexPlane((-3.6, 3.6), (-2.05, 2.05), unit_size=1.95, color=GREY_D, faded_line_ratio=0)
    size, a = (lambda x, y: np.hypot(x - 1, y) * np.hypot(x + 1, y)), ValueTracker(0.6)
    f = lambda x, y: size(x, y) - a()
    eq = live(lambda: Tex(Rf"|z - 1|\,|z + 1| = {a():.2f}", font_size=60, color=YELLOW).to_edge(UP, buff=0.3).set_backstroke(BLACK, 14))
    s.add(plane, Contours(size, plane, levels=np.arange(0.25, 6, 0.25), colors=(BLUE_E, BLUE_E), stroke_width=1.5))
    s.play(FadeIn(Region(f, plane, color=YELLOW, opacity=0.25)), FadeIn(Implicit(f, plane, stroke_width=5)), FadeIn(eq))
    s.play(a.to(1), run_time=2.5)
    s.wait(0.5)
    s.play(a.to(1.6), run_time=2.5)
    s.wait()


@scene
def cut_and_rearrange(s):
    """One polygon is cut into pieces that move, without stretching or flipping, into another of the same area."""
    tri = RegularPolygon(3, 2.7).move_to((-3.6, 0, 0))
    side = (3 * 3 ** 0.5 / 4 * 2.7 ** 2) ** 0.5
    here, there = dissect(tri, Square(side).move_to((3.6, 0, 0)))
    s.play(FadeIn(here.copy().set_opacity(0.25)), LaggedStartMap(FadeIn, here, lag_ratio=0.2))
    s.play(Rearrange(here, there, lag_ratio=0.35), run_time=4)
    s.wait()


@scene
def line_fills_square(s):
    """A curve grows more detailed by rewriting itself; each order morphs into the next, colored by distance along it."""
    at = lambda n: color_along(LSystem("hilbert", n, height=7.2, stroke_width=max(2.5, 9 - 1.3 * n)), n=128)
    curve = at(1)
    s.play(ShowCreation(curve, lag_ratio=1, rate_func=linear), run_time=1.5)
    for n in range(2, 7):
        s.wait(0.3)
        new = at(n)
        s.play(ReplacementTransform(curve, new), run_time=1.2)
        curve = new
    s.wait()


# ---------- things that behave: mechanics, light, chance, algorithms (play.md)
@scene
def blocks_count_pi(s):
    """Blocks collide at exact times while the same motion hops around a circle: every hit is one chord of equal angle."""
    c = collide([1, 100], [0, -1.6], [2.4, 5.2])
    t, R = ValueTracker(0), 1.7
    b = Blocks(c, t, origin=6.3 * LEFT + 3.2 * DOWN, length=12.6)
    P = c.v * np.sqrt(c.masses)                               # energy is a circle in these coordinates
    P = P / np.hypot(*P[0]) * R
    mid = np.array([4.2, 1.6, 0])
    ring = Circle(R, color=GREY_B, stroke_width=2).move_to(mid)
    hops = live(lambda: Polyline([mid + pt(q) for q in P[: c.count(t()) + 1]] + [mid + pt(P[c.count(t())])], color=YELLOW, stroke_width=2.5))
    dot = live(lambda: Dot(mid + pt(P[c.count(t())]), radius=0.1, color=YELLOW))
    n = live(lambda: Integer(c.count(t()), font_size=144).move_to(2.6 * LEFT + 1.6 * UP))
    s.add(b, ring, hops, dot, n)
    s.play(t.to(c.T + 2, run_time=8, rate_func=linear))


@scene
def why_light_bends(s):
    """Wavefronts slow down in water, one end before the other, so the line of march turns; the angle is a tracker."""
    a, t = ValueTracker(0.7), ValueTracker(0)
    water = Rectangle(14.3, 4, color=BLUE, stroke_width=0, fill_opacity=0.2).move_to(2 * DOWN)

    def source():                                             # a beam aimed at the origin, always 7 away
        d = np.array([np.sin(a()), -np.cos(a()), 0])
        side, p = np.array([-d[1], d[0], 0]), -5.5 * d
        return beam(p + 1.2 * side, p - 1.2 * side, 9, angle=a() - PI / 2)
    light = Rays(source, {water: 1.6}, t=t, fronts=0.45)
    up = DashedLine(2.5 * UP, 3.5 * DOWN, color=GREY_B, stroke_width=1.5)
    s.add(water, up, light)
    s.play(t.to(10, run_time=5, rate_func=linear))
    s.play(a.to(1.15), run_time=2)
    s.play(a.to(0), run_time=2.5)


@scene
def race_down(s):
    """Beads slide down different curves from the same point; the shortest road loses, and so does the steepest."""
    A, B, t = np.array([-5.5, 3, 0]), np.array([5, -2.2, 0]), ValueTracker(0)
    f = lambda k: lambda u: A + (B - A) * np.array([u ** k, u, 0])
    ways = [(ParametricCurve(f(k), n=2000, color=c, stroke_width=3), c) for k, c in ((1, BLUE), (2.6, YELLOW), (20, RED))]
    runs = [slide(w, T=4) for w, _ in ways]
    beads = [Body(r, t, color=c, radius=0.16) for r, (_, c) in zip(runs, ways)]
    times = [live(lambda: DecimalNumber(min(t(), r.arrival), font_size=54, color=c, unit=R"\,\text{s}").move_to((3.4, 3.2 - 0.8 * i, 0), LEFT)) for i, (r, (_, c)) in enumerate(zip(runs, ways))]
    s.add(*[w for w, _ in ways], *beads, *times)
    s.wait(0.5)
    s.play(t.to(max(r.arrival for r in runs) + 0.1, run_time=6, rate_func=linear))


@scene
def swing_and_phase(s):
    """One solved motion in two views: a real pendulum, and its point in the plane of angle and speed."""
    p, t = pendulum(2.6, 1, T=10, damping=0.25), ValueTracker(0)
    sw = Swing(p, t, origin=3.8 * LEFT + 0.3 * UP, scale=2.4, radius=0.2)
    ax = Axes((-3, 3), (-8, 8, 4), width=6, height=5.6).move_to(3.4 * RIGHT)
    names = Group(Text("angle", font_size=40, color=BLUE).next_to(ax.c2p(3, 0), UP, 0.2).shift(0.4 * LEFT), Text("speed", font_size=40, color=GREEN).next_to(ax.c2p(0, 8), RIGHT, 0.2))
    path = Trail(lambda x: p(x)[:, 0], t, ax, color=YELLOW, head=0.11)
    s.add(sw.trail(tail=0.8, color=BLUE), sw, sw.velocity(scale=0.12), ax, names, path)
    s.play(t.to(10, run_time=10, rate_func=linear))


@scene
def samples_settle(s):
    """Samples fall one by one, then by the hundred, and the pile settles onto the curve it was always going to be."""
    r, t = np.random.default_rng(4), ValueTracker(0)
    rolls = r.integers(1, 7, (6000, 2))
    pile = Pile(rolls.sum(1), t, width=9, height=4.6, origin=1.6 * LEFT + 2.8 * DOWN)
    dice = live(lambda: Group(*[Die(int(v)) for v in rolls[min(int(t()), 5999)]]).arrange(RIGHT, 0.2).move_to(5 * RIGHT + 2 * UP))
    n = live(lambda: Integer(int(t()), font_size=60).move_to(5 * RIGHT + 0.7 * UP))
    s.add(pile, dice, n)
    s.play(t.to(12, run_time=6, rate_func=linear))
    s.play(FadeIn(pile.curve([(6 - abs(k - 7)) / 36 for k in range(2, 13)])), FadeOut(dice))
    s.play(t.to(6000, run_time=7, rate_func=lambda u: u ** 4))


@scene
def bayes_square(s):
    """Chances as areas: cut a square by cause, then by evidence, keep what was seen, and stretch it back to a whole."""
    sq = Split(0.2, [0.5, 0.5], size=5.4, names=["spam", "not"], parts=["free", ""], colors=(RED, BLUE)).move_to(2.6 * LEFT + 0.3 * DOWN)
    s.add(sq)
    s.play(sq.animate.set(given=[0.7, 0.1]), run_time=2)
    s.play(sq.animate.keep(0))
    s.play(sq.animate(run_time=2).given(0))
    p = sq.posterior(0)[0]
    eq = Tex(Rf"\frac{{0.2 \cdot 0.7}}{{0.2 \cdot 0.7 + 0.8 \cdot 0.1}} = {p:.2f}", font_size=48, t2c={"0.7": RED_B, "0.1": BLUE}).move_to(3.7 * RIGHT)
    s.play(FadeIn(eq, LEFT))
    s.wait()


@scene
def watch_your_code(s):
    """Your own function, recorded as it runs: its listing, its cells and its variables on one clock."""
    def find(a, x):
        lo, hi = 0, len(a) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if a[mid] < x:
                lo = mid + 1
            elif a[mid] > x:
                hi = mid - 1
            else:
                return mid
    run, t = Run(find, [2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233], 34, watch="lo hi mid"), ValueTracker(0)
    cells = run.cells(t, size=1.1, origin=2.1 * UP, span="lo hi", index=True)
    text = Code("""
        mid = (lo + hi) // 2
        if a[mid] < 34:
            lo = mid + 1
        elif a[mid] > 34:
            hi = mid - 1""", font_size=40, t2c={"lo": YELLOW, "hi": TEAL, "mid": ORANGE}).move_to(2.1 * DOWN)
    s.add(cells, text)
    for k in range(1, run.T + 1):
        s.play(t.to(k), run_time=0.8)
        s.wait(0.5)


@scene
def flood_or_aim(s):
    """Two searches of one maze, cell for cell: one spreads evenly, one knows where the goal is."""
    g, t = maze(27, 25, loops=0.25, seed=5), ValueTracker(0)
    two = [search(g, how) for how in ("bfs", "astar")]
    for x, f, name in zip((-3.5, 3.5), two, ("spreads evenly", "simply aims")):
        b = Board(f, t, height=5.6).move_to((x, -0.5, 0))
        s.add(b, Text(name, font_size=42).next_to(b, UP, 0.25, aligned_edge=LEFT),
              live(lambda: Integer(f.count(t()), font_size=48, color=YELLOW).move_to((x + 2.8, 2.78, 0), RIGHT)))
    s.play(t.to(max(f.T for f in two), run_time=9, rate_func=linear))


@scene
def network_learns(s):
    """A small network trains in front of you: the boundary it draws, the weights behind it and the error, all on the training clock."""
    r = np.random.default_rng(2)
    X = r.uniform(-2.8, 2.8, (260, 2))
    y = (np.hypot(*X.T) < 1.7).astype(int)
    net, t = train(X, y, hidden=(4,), steps=1200), ValueTracker(0)
    ax = Axes((-3, 3), (-3, 3), width=6.4, height=6.4).move_to(3.5 * LEFT)
    s.add(Field(net, t, axes=ax, n=100, vmin=0, vmax=1, cmap=["#10303A", "#101010", "#6B4A12"]),
          *[DotCloud(ax.c2p(*X[y == k].T), radius=0.055, color=c) for k, c in enumerate((BLUE, YELLOW_D))],
          Neurons(net, t, origin=3.6 * RIGHT + 0.7 * UP, width=5, height=4.2),
          live(lambda: Tex(Rf"\text{{error }} {net.loss(t()):.3f}", font_size=54).move_to(3.6 * RIGHT + 2.9 * DOWN)))
    s.play(t.to(1200, run_time=8, rate_func=rush_into))


@scene
def roll_downhill(s):
    """Three walkers go downhill on the same map with different step sizes: one crawls, one arrives, one overshoots further every time."""
    f = lambda x, y: 0.12 * x ** 2 + 0.9 * y ** 2
    grad = lambda q: np.array([0.24 * q[0], 1.8 * q[1]])
    ax = NumberPlane((-7, 7), (-3.6, 3.6)).set_opacity(0.15)
    s.play(FadeIn(ax), FadeIn(Contours(f, ax, levels=14)))
    k, paths = ValueTracker(0), []
    for step in (0.08, 0.6, 1.12):
        q = [np.array([-6.0, 2.2])]
        for _ in range(24):
            q.append(q[-1] - step * grad(q[-1]))
        paths.append([ax.c2p(*v) for v in q])
    upto = lambda ps: (lambda u, i: ps[:i + 1] + [ps[i] + (u - i) * (ps[min(i + 1, len(ps) - 1)] - ps[i])])(k(), min(int(k()), len(ps) - 1))
    walks = Group(*[live(lambda: Group(Polyline(upto(ps), color=c, stroke_width=4), *[Dot(v, 0.05, color=c) for v in upto(ps)[:-1]], GlowDot(upto(ps)[-1], color=c, radius=0.35))) for ps, c in zip(paths, (BLUE, YELLOW, RED))])
    names = Group(*[Text(f"step {a}", font_size=36, color=c) for a, c in ((0.08, BLUE), (0.6, YELLOW), (1.12, RED))]).arrange(RIGHT, 0.8).to_edge(DOWN, buff=0.25).set_backstroke(BLACK, 10)
    s.play(FadeIn(walks), FadeIn(names))
    s.play(k.to(24), run_time=7, rate_func=linear)
    s.wait()


@scene
def who_listens_to_whom(s):
    """Words that look at one another: each row's weights add up to one, big dots are strong ties, and one row pours into a new word."""
    words = ["the", "bright", "blue", "star", "burned"]
    A = np.array([[1, 0, 0, 0, 0], [0.3, 0.7, 0, 0, 0], [0.1, 0.2, 0.7, 0, 0], [0.05, 0.4, 0.45, 0.1, 0], [0.05, 0.05, 0.1, 0.7, 0.1]])
    grid = Square(1).get_grid(5, 5, height=5.2).set_stroke(GREY_D, 1.5).shift(2.2 * LEFT + 0.5 * DOWN)
    cell = lambda i, j: grid[5 * i + j].get_center()
    rows = Group(*[Text(w, font_size=38, color=YELLOW).next_to(grid[5 * i], LEFT, 0.25) for i, w in enumerate(words)])
    cols = Group(*[Text(w, font_size=38, color=BLUE).next_to(grid[j], UP, 0.2) for j, w in enumerate(words)]).level()
    dots = Group(*[Group(*[Dot(cell(i, j), 0.46 * math.sqrt(A[i, j]), color=BLUE) for j in range(5) if A[i, j]]) for i in range(5)])
    s.play(FadeIn(rows), FadeIn(cols), FadeIn(grid))
    s.play(LaggedStart(*[LaggedStartMap(GrowFromCenter, r, lag_ratio=0.1) for r in dots], lag_ratio=0.3), run_time=2)
    s.play(FlashAround(rows[3]), *[dots[i].animate.set_opacity(0.2) for i in (0, 1, 2, 4)])
    new = Text("star", font_size=64, color=YELLOW).move_to((4.6, 0.3, 0))
    s.play(*[TransformFromCopy(d, new) for d in dots[3]], run_time=1.5)
    s.play(FadeIn(Text("40% bright, 45% blue", font_size=36, color=BLUE).next_to(new, DOWN, 0.3), UP))
    s.wait()


@scene
def winding_machine(s):
    """Wrap a sound around a circle, faster and faster: its center of mass jumps when the winding matches a note inside the sound."""
    g = lambda t: 1 + 0.5 * (np.cos(TAU * 2 * t) + np.cos(TAU * 3 * t))
    f, ts = ValueTracker(0.3), np.linspace(0, 6, 1500)
    top = Axes((0, 6), (0, 2), width=12.5, height=1.7, x_label="t").to_edge(UP, buff=0.35)
    left = Axes((-2, 2), (-2, 2), width=4.4, height=4.4).move_to((-4, -1.5, 0)).set_opacity(0.4)
    right = Axes((0, 4), (0, 0.4, 0.2), width=6.4, height=3.6, x_label="f").move_to((3, -1.5, 0))
    z = lambda q: g(ts) * np.exp(-1j * TAU * q * ts)
    mass = lambda q: z(q).mean()
    wound = live(lambda: Polyline(left.c2p(z(f()).real, z(f()).imag), color=YELLOW, stroke_width=2.5))
    center = live(lambda: GlowDot(left.c2p(mass(f()).real, mass(f()).imag), color=RED, radius=0.3))
    trace = live(lambda: Polyline([right.c2p(q, min(abs(mass(q)), 0.4)) for q in np.arange(0.3, f() + 0.02, 0.01)], color=RED, stroke_width=4))
    s.play(ShowCreation(top), ShowCreation(top.get_graph(g, color=YELLOW)))
    s.play(FadeIn(left), FadeIn(right), FadeIn(wound), FadeIn(center), FadeIn(trace))
    s.play(f.to(3.8), run_time=9, rate_func=linear)
    s.wait()


@scene
def row_times_column(s):
    """A matrix product worked out entry by entry, each row and column boxed as its products add up."""
    t = ValueTracker(0)
    s.add(MatProduct([[1, 2], [0, 3], [4, -1]], [[2, 5], [3, 1]], t, font_size=64))
    s.play(t.to(2, run_time=6, rate_func=linear))
    s.play(t.to(6, run_time=4, rate_func=linear))
    s.wait(0.5)


# ---------- space: when the third dimension is the reason (space.md)
@scene
def slice_and_lift(s):
    """A cut slides through a solid; its exact shape leaves the picture and lies flat beside it, with its area."""
    sp, x = Space(theta=-35 * DEG, phi=66 * DEG, center=(1.9, -1.35, 0)), ValueTracker(2.6)
    ring = sp.torus(1.7, 0.75, mesh=False)
    cut = sp.slice(ring, normal=(-1, -1, 0), at=x, cut=True)              # cut=True opens the solid at the same plane
    pic = sp.lift(cut, to=(3.6, 0.6), scale=1.3, center=lambda: x() * np.array([-1, -1, 0]) / 2 ** 0.5)
    s.play(FadeIn(sp.floor(6, z=-1.2)), FadeIn(ring), FadeIn(cut))
    s.play(x.to(1.5))
    s.play(pic.go(), FadeIn(Tex(R"\text{area}").move_to((3.0, -2, 0))), FadeIn(DecimalNumber(cut.area, color=YELLOW).move_to((4.4, -2, 0))))
    s.play(x.to(0), run_time=5)


@scene
def spin_a_curve(s):
    """A flat graph sweeps out a solid as the view tilts; then the solid is opened to show a disc of radius f(x)."""
    f, x = lambda x: 0.6 + 0.35 * np.sin(1.4 * x) + 0.12 * x, ValueTracker(5)
    sp = Space(theta=0, phi=0, zoom=1.5, center=(2.5, 0, 0))
    ax, curve = sp.axes((0, 5), (-2, 2), (-2, 2)), sp.curve(lambda x: (x, f(x), 0 * x), (0, 5))
    s.play(FadeIn(ax), ShowCreation(curve))
    solid = sp.revolve(f, (0, 5), color=TEAL, mesh=(24, 10))
    s.play(sp.animate.orient(theta=-28 * DEG, phi=62 * DEG), ShowCreation(solid), run_time=3)
    disc = sp.slice(solid, normal=RIGHT, at=x, cut=True)
    s.play(FadeIn(disc), sp.animate.orient(theta=48 * DEG), run_time=2)
    s.play(x.to(1.2), run_time=4)


@scene
def contour_map(s):
    """Level curves drop off a hill onto the floor, the view turns overhead, and the 3D picture has become the map."""
    f = lambda x, y: 2 * np.exp(-(x * x + y * y) / 2) + 1.2 * np.exp(-((x - 2) ** 2 + (y + 1.2) ** 2))
    sp, drop = Space(theta=-35 * DEG, phi=62 * DEG, zoom=1.15, center=(0, 0, 0.6)), ValueTracker(0)
    hill = sp.graph(f, (-3, 4), (-3, 3), opacity=0.55, mesh=False)
    lines = sp.contours(hill, 9, color=[BLUE, YELLOW, RED], drop=drop, stroke_width=3)
    s.play(Rise(hill))
    s.play(ShowCreation(lines), run_time=2)
    s.play(drop.to(1), hill.animate.set_fill(opacity=0.12), run_time=2)
    s.play(FadeOut(hill), sp.animate.face(OUT, at=(0.5, 0, 0)), run_time=2.5)
    p = np.array([-0.9, 1.1])
    d = np.array(hill.slope(*p))
    s.play(FadeIn(sp.ball((*p, 0.02), 0.09)), GrowArrow(sp.arrow((*p, 0.03), (*(p + d), 0.03), color=YELLOW)))      # straight across the lines
    s.wait()


@scene
def columns_to_volume(s):
    """A volume as square columns that get thinner until they fill the space under the surface."""
    f = lambda x, y: 3 * np.exp(-(x * x + y * y) / 1.2)
    sp, n = Space(theta=-35 * DEG, phi=64 * DEG, zoom=1.35, center=(0, 0, 1.1)), ValueTracker(3)
    cols = sp.columns(f, (-2, 2), (-2, 2), n=n, color=[BLUE_E, BLUE, YELLOW])
    total = lambda: sum(f(*np.meshgrid(*[-2 + 4 / k * (np.arange(k) + 0.5)] * 2)).sum() * (4 / k) ** 2 for k in [int(n())])
    s.play(Rise(cols))
    s.play(FadeIn(sp.graph(f, (-2, 2), (-2, 2), color=WHITE, opacity=0.12, mesh=8)), FadeIn(DecimalNumber(total, font_size=56).to_corner(UR)))
    for k in (5, 10, 30):
        n.set_value(k)
        s.wait(1)
    sp.spin(6)
    s.wait(2)


@scene
def lamp_shadow(s):
    """A lamp on top of a glass globe throws its circles onto the floor: stereographic projection."""
    sp, tip = Space(theta=-35 * DEG, phi=66 * DEG, zoom=1.6, center=(0.9, -0.4, 0.6)), ValueTracker(0)
    globe, lamp = sp.sphere(1, (0, 0, 1), opacity=0.35, rim=1, mesh=False), (0, 0, 2)

    def ring(q):                                                          # a circle at angle q from the bottom, the whole set tipped over
        def f(t):
            x, y, z = np.sin(q) * np.cos(t), np.sin(q) * np.sin(t), -np.cos(q)
            return x * np.cos(tip()) - z * np.sin(tip()), y, 1 + x * np.sin(tip()) + z * np.cos(tip())
        return sp.curve(f, (0, TAU), color=TEAL, stroke_width=3)
    rings = Group(*[ring(q) for q in (0.35, 0.7, 1.05, 1.4)])
    marks = Group(*[sp.shadow(r, light=lamp, color=YELLOW, opacity=0.9) for r in rings])
    s.play(FadeIn(sp.floor(9)), FadeIn(globe), FadeIn(sp.glow(lamp, radius=0.5)))
    s.play(LaggedStart(*[ShowCreation(r) for r in rings]), LaggedStart(*[ShowCreation(m) for m in marks]))
    s.play(tip.to(0.9), run_time=4)                                       # the shadows shift and grow, and stay circles


@scene
def globe_to_map(s):
    """The Earth, with equal discs on it, unrolls into the usual flat map: the discs go along and show what gets stretched."""
    r = 0.12                                                              # equal discs on the globe, drawn in (longitude, latitude)
    discs = [Polygon(*[(a + r * np.cos(t) / np.cos(b), b + r * np.sin(t), 0) for t in np.linspace(0, TAU, 40)[:-1]], color=YELLOW, fill_opacity=0.6, stroke_width=1)
             for b in (-1.05, -0.5, 0, 0.5, 1.05) for a in np.arange(-2.6, 3, 0.65)]
    sp = Space(zoom=1.5)
    earth = sp.earth(2, paint=discs)
    sp.orient(**earth.facing(35, -60))
    s.play(FadeIn(earth))
    s.play(sp.animate.orient(**earth.facing(10, 0)), run_time=2)
    s.play(earth.unroll("mercator", width=9), sp.animate.face(RIGHT, zoom=0.95), run_time=4)
    s.wait()


@scene
def planes_fly_straight(s):
    """A string pulled tight over the globe is the shortest way; flatten the globe and that straight way turns into the odd curve on every flight map."""
    a, b = (52.5, 13.4), (37.8, -122.4)                                    # Berlin, San Francisco
    sp = Space(zoom=1.6)
    earth = sp.earth(2)
    sp.orient(**earth.facing(62, -50))
    ends = Group(*[sp.dot(lambda p=p: earth.place(*p, up=0.02), color=RED, radius=0.07) for p in (a, b)])
    way = earth.route(a, b, stroke_width=5)
    s.play(FadeIn(earth), FadeIn(ends))
    s.play(ShowCreation(way), run_time=1.5)
    s.wait(0.5)
    s.play(sp.animate.orient(**earth.facing(15, 0)), run_time=1.5)
    s.play(earth.unroll("mercator", width=9), sp.animate.face(RIGHT, zoom=0.95), run_time=3)
    ruler = sp.dashed(lambda: earth.place(*a, up=0.03), lambda: earth.place(*b, up=0.03), color=WHITE, stroke_width=3)
    s.play(ShowCreation(ruler))
    s.wait()


@scene
def true_size(s):
    """The map in every classroom slides into one with honest areas: Greenland flattens, Africa grows, and the shapes pay for it."""
    t = ValueTracker(0)
    m = WorldMap("mercator", to="equal_area", t=t).shift(0.3 * DOWN)
    names = [Text(n, font_size=40).to_corner(UL) for n in ("right angles everywhere", "right areas everywhere")]
    here = [live(lambda p=p: Text(n, font_size=30, color=c).move_to(m.place(*p)).set_backstroke(BLACK, 5)) for n, p, c in (("Greenland", (73, -41), YELLOW), ("Africa", (8, 20), YELLOW))]
    s.play(FadeIn(m), FadeIn(names[0]))
    s.play(*[FadeIn(x) for x in here])
    s.play(t.to(1), FadeTransform(names[0], names[1]), run_time=4)
    s.wait()


@scene
def long_summer_days(s):
    """Why summer days are long: the Earth leans, so in June a town up north spends most of its daily circle in the light, and in December most of it in the dark."""
    turn, year = ValueTracker(0), ValueTracker(0)
    sp = Space(theta=0, phi=78 * DEG, zoom=1.5)
    earth = sp.earth(2, tilt=23.4 * DEG, turn=turn)
    night = earth.night(lambda: (np.cos(year()), -np.sin(year()), 0))     # the sun: on the right in June, on the left in December
    town = sp.dot(lambda: earth.place(52, 13, up=0.02), color=RED, radius=0.08)
    month = live(lambda: Text("June" if year() < PI / 2 else "December", font_size=48).to_corner(UL))
    s.play(FadeIn(earth), FadeIn(night), FadeIn(month))
    s.play(ShowCreation(sp.line(-2.6 * earth.axis, 2.6 * earth.axis, color=WHITE)), ShowCreation(earth.parallel(52)), FadeIn(town))
    s.play(turn.to(TAU), run_time=4, rate_func=linear)
    s.play(year.to(PI), run_time=1.5)
    s.play(turn.to(2 * TAU), run_time=4, rate_func=linear)
    s.wait(0.5)


@scene
def ride_a_knot(s):
    """A tube grows along a knot, then the camera follows a bead that carries its tangent and normal arrows."""
    f = lambda t: ((2 + np.cos(3 * t)) * np.cos(2 * t), (2 + np.cos(3 * t)) * np.sin(2 * t), np.sin(3 * t))
    sp, t = Space(phi=40 * DEG, theta=0, zoom=1.1), ValueTracker(0)
    knot = sp.tube(f, (0, TAU), r=0.16, color=[BLUE_E, BLUE, TEAL], n=(500, 18))
    s.play(ShowCreation(knot, run_time=3))
    at = lambda i: (lambda: sp.frame_at(f, t())[0] + (1.3 * sp.frame_at(f, t())[i] if i else 0))
    s.play(FadeIn(sp.ball(at(0), 0.3)), *[GrowArrow(sp.arrow(at(0), at(i), color=c, thickness=4)) for i, c in ((1, YELLOW), (2, RED))])
    sp.steer(lambda: dict(center=0.35 * at(0)(), zoom=1.2, theta=0.5 * t()), ramp=1.5)
    s.play(t.to(TAU / 2), run_time=6, rate_func=linear)
    sp.steer(None)
    s.wait(1.5)


@scene
def flow_in_space(s):
    """Paths of a 3D system with pulses running along them, colored by speed (here Lorenz's weather model)."""
    F = lambda x, y, z: (10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z)
    sp = Space(theta=20 * DEG, phi=78 * DEG, zoom=0.15, center=(0, 0, 25))
    seeds = np.random.default_rng(1).normal(size=(10, 3)) + (1, 1, 20)
    paths = sp.stream(F, seeds, time=5, n=600, flow=0.12, stroke_width=3)
    s.play(ShowCreation(paths, run_time=4, rate_func=linear))
    sp.spin(12)
    s.wait(4)


# ---------- things with a body: crowds, money, scales (API.md)
@scene
def crowd_sorts_itself(s):
    """Three hundred people, some of them ill: a test picks its people out, and you can see how many of those are false alarms."""
    r = np.random.default_rng(1)
    ill = np.arange(300) % 10 == 3
    hit = np.where(ill, r.random(300) < 0.9, r.random(300) < 0.1)
    c = Crowd(300, width=9, look="person", color=GREY_B).shift(0.5 * DOWN)
    s.play(FadeIn(c))
    s.play(c.recolor(ill, YELLOW))
    s.wait(0.5)
    kind = [("ill" if a else "well") + ("+" if b else "-") for a, b in zip(ill, hit)]
    s.play(c.sort(kind, order=["ill-", "ill+", "well+", "well-"], color={"well+": RED}), run_time=2.5)
    a, b = c.block("ill+"), c.block("well+")
    s.play(ShowCreation(Union(a, b).set_fill(BLACK, 0).set_stroke(WHITE, 2)), *[FadeIn(m) for m in Group(Integer(sum(ill & hit), color=YELLOW).next_to(a, UP), Integer(sum(~ill & hit), color=RED).next_to(b, UP)).level()])
    s.wait()


@scene
def crowd_takes_steps(s):
    """Everyone in a crowd flips a coin and steps left or right, again and again: nobody aims for the middle, but the crowd makes a bell."""
    n, r = 400, np.random.default_rng(7)
    at = np.cumsum(r.integers(0, 2, (9, n)) * 2 - 1, 0)
    ax = NumberLine((-10, 10, 2), width=13).shift(3 * DOWN)
    ax.add_numbers()
    c = Crowd(n, width=3.6, color=BLUE, cols=20)
    me = 137
    s.play(FadeIn(ax), FadeIn(c), run_time=0.6)
    s.play(c.recolor([me], YELLOW), run_time=0.5)
    for k in (0, 2, 4, 8):
        s.play(c.stack(at[k], axes=ax, side=7), run_time=1.5)
    s.play(CircleIndicate(Dot(c.at(me))))
    s.wait()


@scene
def balance_an_equation(s):
    """Two boxes and three weights against eleven: do the same to both sides, and the scales stay level until one box stands alone."""
    x, left, right = 4, ValueTracker(11), ValueTracker(11)
    sc = Scales(left, right, width=6.4, height=4.6, soft=8).shift(0.3 * DOWN)
    unit = lambda: Circle(0.17, color=GOLD, fill_color=GOLD, fill_opacity=0.9, stroke_width=1)
    box = lambda: Group(b := Square(0.75, color=BLUE, fill_color=BLUE_E, fill_opacity=1), Tex("x", font_size=44).move_to(b))
    boxes, ones, units = Group(box(), box()), Group(*[unit() for _ in range(3)]).arrange_in_grid(2, 2, buff=0.05), Group(*[unit() for _ in range(11)]).arrange_in_grid(3, 4, buff=0.06)
    sc.hold(0, Group(*boxes, ones).arrange(RIGHT, 0.14, aligned_edge=DOWN))
    sc.hold(1, units)
    eq = [Tex(t, font_size=64, t2c={"x": BLUE}).to_edge(UP, 0.4) for t in ("2x + 3 = 11", "2x = 8", "x = 4")]
    take = lambda ms: LaggedStart(*[FadeOut(m, UP) for m in ms], lag_ratio=0.15)
    s.play(FadeIn(sc), FadeIn(boxes), FadeIn(ones), FadeIn(units), Write(eq[0]))
    s.play(take(ones), left.to(8, run_time=1.2))
    s.play(take(units[:3]), right.to(8, run_time=1.2), TransformMatchingTex(eq[0], eq[1]))
    s.wait(0.5)
    s.play(take([boxes[1]]), take(units[3:7]), left.to(x, run_time=1.2), right.to(x, run_time=1.2), TransformMatchingTex(eq[1], eq[2]))
    s.wait()


# ---------- crowds, clouds, circuits, secrets
@scene
def epidemic_in_a_crowd(s):
    """People wander, and whoever stands close to someone ill may catch it: the famous curve is only a head count of this picture."""
    n, T, dt, r = 420, 24, 0.1, np.random.default_rng(4)
    box = np.array([3.1, 3.3])
    x, v, sick = r.uniform(-box, box, (n, 2)), r.normal(0, 0.5, (n, 2)), np.full(n, -1.0)      # sick: when they fell ill (-1: never)
    sick[np.argmin((x ** 2).sum(1))] = 0
    P, S = [], []
    for t in np.arange(0, T + dt / 2, dt):
        ill = (sick >= 0) & (t - sick < 5)
        S.append(np.where(ill, 1, np.where(sick >= 0, 2, 0)))
        P.append(x.copy())
        near = (((x[:, None] - x[ill][None]) ** 2).sum(-1) < 0.35 ** 2).sum(1)
        sick[(sick < 0) & (r.random(n) < 1 - (1 - 0.028) ** near)] = t + dt
        v += 0.5 * r.normal(0, 1, (n, 2)) * dt ** 0.5 - 0.5 * v * dt
        x = x + v * dt
        v, x = np.where(abs(x) > box, -v, v), np.clip(x, -box, box)
    ts, S = np.arange(len(P)) * dt, np.array(S)
    colors3 = [BLUE, RED, GREY_D]
    t = ValueTracker(0)
    crowd = Group(*[Particles(Traj(ts, np.where((S == k)[..., None], P, 99.0)), t, radius=0.06, color=c) for k, c in enumerate(colors3)])
    room = Rectangle(2 * box[0] + 0.2, 2 * box[1] + 0.2, stroke_color=GREY_B, stroke_width=1)
    Group(crowd, room).shift(3.4 * LEFT)
    ax = Axes((0, T, 6), (0, n, 100), width=5.4, height=3.6, x_label="t").move_to((3.8, -0.8, 0))
    now_ill = np.array([(S == 1).sum(1), (S != 0).sum(1)])
    curve = lambda k: lambda u: np.interp(u, ts, now_ill[k])
    area = live(lambda: ax.get_area(ax.get_graph(curve(0), x_range=(0, max(t(), 0.05))), (0, max(t(), 0.05)), color=RED, opacity=0.6))
    ill = live(lambda: Group(Integer(curve(0)(t()), color=RED), Text("ill right now", font_size=32)).arrange(RIGHT, 0.25).move_to((3.8, 2.3, 0)))
    s.play(FadeIn(room), FadeIn(crowd), FadeIn(ax), FadeIn(area), FadeIn(ill))
    s.play(t.to(T, rate_func=linear), run_time=9)
    s.wait()


@scene
def cloud_of_chances(s):
    """Where is the electron? Look once and get one dot. Look ten thousand times, and the dots draw the shape of the orbital."""
    r = np.random.default_rng(2)
    p = r.uniform(-9, 9, (900000, 3))
    d = np.linalg.norm(p, axis=1)
    amp = p[:, 2] * np.exp(-d / 2)                       # hydrogen's 2p wave, in Bohr radii
    keep = r.random(len(p)) < amp ** 2 / 2.17
    P, sign = p[keep][:9000] / 2.2, amp[keep][:9000]
    k = ValueTracker(1)
    sp = Space(theta=-35 * DEG, phi=74 * DEG)
    dots = Group(*[sp.points(lambda q=P[sign * e > 0], w=np.flatnonzero(sign * e > 0): q[:max(1, np.searchsorted(w, k()))], color=c, radius=0.03) for e, c in ((1, BLUE), (-1, YELLOW))])
    core = sp.dot((0, 0, 0), color=RED, radius=0.09)
    count = live(lambda: Group(Integer(k()), Text("looks" if k() > 1.5 else "look", font_size=36)).arrange(RIGHT, 0.2).to_corner(UL))
    s.play(FadeIn(core), FadeIn(sp.axes((-4, 4), (-4, 4), (-4, 4), color=GREY_D)), FadeIn(dots), FadeIn(count))
    sp.spin(6)
    s.play(k.to(12, rate_func=linear), run_time=2)
    s.play(k.to(len(P), rate_func=lambda u: u ** 3), run_time=5)
    s.wait(1.5)


@scene
def window_over_a_picture(s):
    """A three by three window slides over a picture; nine products and one sum make each new pixel, and out come the edges."""
    n = 12
    y, x = np.mgrid[0:n, 0:n] - (n - 1) / 2
    pic = np.clip(4.7 - np.hypot(x, y), 0, 1) * np.where(np.hypot(x + 1, y + 1) < 2.2, 0.35, 1.0)
    K = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]]) / 8
    pad = np.pad(pic, 1)
    out = np.array([[(pad[i:i + 3, j:j + 3] * K).sum() for j in range(n)] for i in range(n)])
    t, side = ValueTracker(0), 0.44
    at = lambda i, j, m: m.get_corner(UL) + side * np.array([j + 0.5, -i - 0.5, 0])
    grid = lambda: Square(side, stroke_color=GREY_D, stroke_width=1).get_grid(n, n, buff=0)
    A, B = grid().shift(3.9 * LEFT), grid().shift(3.9 * RIGHT)
    for c, v in zip(A, pic.flat):
        c.set_fill(interpolate_color(BLACK, WHITE, float(v)), 1)
    here = lambda: divmod(min(int(t()), n * n - 1), n)
    done = live(lambda: Group(*[c.copy().set_fill(interpolate_color(BLACK, TEAL if v > 0 else RED, min(1.0, 1.6 * abs(float(v)))), 1) for c, v in zip(B[:int(t()) + 1], out.flat)]))
    window = live(lambda: Square(3 * side, color=YELLOW, stroke_width=3).move_to(at(*here(), A)))
    target = live(lambda: Square(side, color=YELLOW, stroke_width=3).move_to(at(*here(), B)))
    beam = live(lambda: Group(*[Line(window.get_corner(c), target.get_corner(c), color=YELLOW, stroke_width=1, opacity=0.5) for c in (UR, DR)]))
    kernel = Matrix([["-1", "-1", "-1"], ["-1", "8", "-1"], ["-1", "-1", "-1"]]).scale(0.7).move_to((0, 2.4, 0))
    s.play(FadeIn(A), FadeIn(B), FadeIn(kernel))
    s.play(*[FadeIn(m) for m in (done, window, target, beam)])
    s.play(t.to(3 * n, rate_func=linear), run_time=3)
    s.play(t.to(n * n, rate_func=linear), run_time=3)
    s.play(*[FadeOut(m) for m in (window, target, beam)])
    s.wait()


@scene
def charges_go_round(s):
    """A battery fills a capacitor through a lamp: the charges slow down as the plates fill, the lamp fades, and the curve says both."""
    w, h, tau = 6.4, 3.8, 2.2
    t = ValueTracker(0)
    q, i = lambda u: 1 - np.exp(-u / tau), lambda u: np.exp(-u / tau)
    c = np.array([-3.3, 0.2])
    corners = c + np.array([[w / 2, 0.2], [w / 2, h / 2], [-w / 2, h / 2], [-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, -0.2]])      # from plate to plate
    lens = np.r_[0, np.cumsum(np.linalg.norm(np.diff(corners, axis=0), axis=1))]
    on_wire = lambda d: np.stack([np.interp(d, lens, corners[:, k]) for k in (0, 1)], -1)
    n = 44
    flow = Particles(lambda u: on_wire((np.arange(n) / n * lens[-1] + 6 * q(u)) % lens[-1]), t, radius=0.06, color=YELLOW).set_z_index(-1)      # electrons, from the upper plate to the lower
    wire = Polyline(corners, color=GREY_B, stroke_width=2).set_z_index(-2)
    plates = Group(*[Line((c[0] + w / 2 - 0.6, y, 0), (c[0] + w / 2 + 0.6, y, 0), stroke_width=5) for y in (c[1] + 0.2, c[1] - 0.2)])
    cell = Thing("battery", height=0.7).rotate(PI / 2).move_to((c[0] - w / 2, c[1], 0))
    lamp = Bulb(lambda: i(t())).move_to((c[0], c[1] + h / 2, 0))
    behind = Group(*[Rectangle(w, h, stroke_width=0, fill_color=BLACK, fill_opacity=1).move_to(m) for m, w, h in ((cell, 0.8, 1.3), (lamp, 1.1, 1.2))])
    signs = live(lambda: Group(*[Tex(g, font_size=30, color=k).move_to((c[0] + w / 2 - 0.45 + 0.3 * j, y, 0)) for g, k, y in (("+", RED, c[1] + 0.45), ("-", BLUE, c[1] - 0.45)) for j in range(int(4 * q(t()) + 0.3))]))
    ax = Axes((0, 10, 2), (0, 1.1, 0.5), width=5, height=3.2, x_label="t").move_to((4, 0, 0))
    curves = live(lambda: Group(*[ax.get_graph(f, x_range=(0, max(t(), 0.02)), color=k) for f, k in ((i, YELLOW), (q, RED))]))
    names = Group(Text("current", font_size=32, color=YELLOW), Text("charge on the plates", font_size=32, color=RED)).arrange(RIGHT, 0.5).next_to(ax, UP, 0.3).level()
    s.play(*[FadeIn(m) for m in (wire, behind, cell, lamp, plates, ax, names)])
    s.play(FadeIn(flow), FadeIn(signs), FadeIn(curves), run_time=0.5)
    s.play(t.to(10, rate_func=linear), run_time=7)
    s.wait()


@scene
def shared_secret_in_paint(s):
    """Two people agree on a secret color while someone watches every message: mixing paint is easy, and unmixing it is not."""
    base, a, b = np.array(rgb("#F2D95C")[:3]), np.array(rgb("#D0453B")[:3]), np.array(rgb("#3F7FD9")[:3])
    mix = lambda *k: hexof(tuple(np.exp(np.mean(np.log(np.array(k) + 0.02), axis=0))))      # like filters: the order can't matter
    pot = lambda col, at: Circle(0.42, fill_color=col, fill_opacity=1, stroke_color=WHITE, stroke_width=2).move_to(at)
    X, rows = 4.7, (1.5, 0.1, -1.4, -2.9)
    who = Group(*[Group(Thing("person", height=1.1, color=k), Text(n, font_size=34)).arrange(DOWN, 0.15).move_to((x, 3, 0)) for n, x, k in (("Ada", -X, RED), ("Ben", X, BLUE))])
    eve = Group(Thing("eye", height=0.6, color=GREY_B), Text("sees everything in between", font_size=30, color=GREY_B)).arrange(DOWN, 0.15).move_to((0, 3, 0))
    walls = Group(*[DashedLine((x, 3.6, 0), (x, -3.7, 0), color=GREY_D) for x in (-2.7, 2.7)])
    s.play(FadeIn(who), FadeIn(eve), FadeIn(walls))
    open_pot = pot(hexof(tuple(base)), (0, rows[0], 0))
    secret = pot(hexof(tuple(a)), (-X - 0.9, rows[1], 0)), pot(hexof(tuple(b)), (X + 0.9, rows[1], 0))
    s.play(FadeIn(open_pot))
    got = pot(hexof(tuple(base)), (-X + 0.4, rows[1], 0)), pot(hexof(tuple(base)), (X - 0.4, rows[1], 0))
    s.play(*[TransformFromCopy(open_pot, g) for g in got], *[GrowFromCenter(m) for m in secret])
    mixed = pot(mix(base, a), (-X, rows[2], 0)), pot(mix(base, b), (X, rows[2], 0))
    s.play(*[TransformFromCopy(g, m) for g, m in zip(got, mixed)], *[TransformFromCopy(g, m.copy()) for g, m in zip(secret, mixed)])
    sent = mixed[1].copy().move_to((-X + 0.4, rows[3], 0)), mixed[0].copy().move_to((X - 0.4, rows[3], 0))
    seen = mixed[0].copy().move_to((-0.8, rows[2], 0)), mixed[1].copy().move_to((0.8, rows[2], 0))      # what the eye is left with
    s.play(*[TransformFromCopy(m, e) for m, e in zip(mixed, seen)], run_time=1.2)
    s.play(TransformFromCopy(seen[0], sent[1]), TransformFromCopy(seen[1], sent[0]), run_time=1.2)
    again = secret[0].copy().move_to((-X - 0.9, rows[3], 0)), secret[1].copy().move_to((X + 0.9, rows[3], 0))
    s.play(*[TransformFromCopy(g, m) for g, m in zip(secret, again)])
    same = pot(mix(base, a, b), (-X, rows[3], 0)).scale(1.3), pot(mix(base, a, b), (X, rows[3], 0)).scale(1.3)
    s.play(*[ReplacementTransform(Group(g, h), m) for g, h, m in zip(sent, again, same)])
    s.play(*[FlashAround(m) for m in same])
    s.wait()


@scene
def the_crowd_moves(s):
    """Selection: nobody changes, but each year the slowest third leaves no children, and the crowd as a whole gets faster."""
    n, r = 240, np.random.default_rng(3)
    trait = np.round(r.normal(3, 1, n)).clip(1, 9)
    ax = NumberLine((0, 10), width=13).shift(2.9 * DOWN)
    ax.add_numbers()
    c = Crowd(n, width=5.4, cols=30, look="person", color=GREY_B).shift(0.4 * UP)
    year = ValueTracker(0)
    s.play(FadeIn(ax), FadeIn(c), FadeIn(live(lambda: Text(f"year {int(year())}", font_size=40).to_corner(UL))))
    s.play(c.stack(trait, axes=ax, side=7))
    mean = ValueTracker(trait.mean())
    s.play(FadeIn(live(lambda: Arrow(ax.n2p(mean()) + 1.0 * DOWN, ax.n2p(mean()) + 0.45 * DOWN, buff=0, color=YELLOW))))
    for k in range(5):
        lost = np.argsort(trait + r.normal(0, 0.01, n))[:n // 3]
        s.play(c.recolor(lost, RED), run_time=0.5)
        alive = np.setdiff1d(np.arange(n), lost)
        trait[lost] = np.round(r.choice(trait[alive], len(lost)) + r.normal(0, 0.8, len(lost))).clip(1, 9)      # the empty places go to the others' children
        year.set_value(k + 1)
        s.play(c.stack(trait, axes=ax, side=7, color={v: GREY_B for v in range(11)}), mean.to(trait.mean()), run_time=1.3)
    s.wait()


# ---------- the index
def recipe(*names):
    """No name: every name, by subject. An exact name (or part of just one): its source. Any other word: a line for each recipe that mentions it."""
    import difflib
    import inspect
    import re
    import textwrap
    all_ = {k: f for k, f in globals().items() if hasattr(f, "_scene_title")}
    show = lambda ks: print("\n".join(f"{k:{max(map(len, ks))}}  {all_[k].__doc__.splitlines()[0]}" for k in ks))
    if not names:                                     # names say most of it, and a line for each would cost its reader four times as much
        src = inspect.getsource(inspect.getmodule(recipe))
        for head, body in re.findall(r"^# -{6,} ([^\n]+)\n(.*?)(?=^# -{6,} |\Z)", src, re.M | re.S):
            ks = [k for k in re.findall(r"^@scene[^\n]*\ndef (\w+)", body, re.M) if k in all_]
            if ks:
                print(textwrap.fill(f"{head}: " + " ".join(ks), 170, subsequent_indent="  ", break_on_hyphens=False))
        return print("ltk recipe NAME .. prints them; ltk recipe WORD says what each one that mentions it does")
    for name in names:
        hit = [name] if name in all_ else [k for k in all_ if name in k]
        if len(hit) == 1:
            print(inspect.getsource(all_[hit[0]]).rstrip() + "\n")
            continue
        said = [k for k in all_ if name.lower() in (k + " " + all_[k].__doc__).lower()] or [k for k in all_ if name.lower() in inspect.getsource(all_[k]).lower()]
        if said:
            show(said)
        elif close := difflib.get_close_matches(name, all_, 1, 0.5):
            print(inspect.getsource(all_[close[0]]).rstrip() + "\n")
        else:
            raise KeyError(f"no recipe {name!r}; there are: {', '.join(all_)}")


# ---------- gears, light, orbits, chords, data, gates
@scene
def gears_that_mesh(s):
    """Twelve teeth drive eighteen: the marks only line up again after a number of teeth that both 12 and 18 divide, which is 36."""
    turn = ValueTracker(0)
    small = Gear(12, turn, size=0.75).shift(3 * LEFT)
    big = small.mate(18)
    teeth = live(lambda: Tex(f"{turn() / TAU * 12:.0f}", font_size=72).to_edge(DOWN, buff=0.4))
    s.play(FadeIn(small), FadeIn(big), FadeIn(teeth))
    s.play(turn.to(TAU), run_time=2)
    s.play(turn.to(3 * TAU), run_time=4)
    s.play(Flash(small, color=WHITE), Flash(big, color=WHITE))
    s.wait(0.5)


@scene
def color_of_heat(s):
    """Heat something: the bump of light it gives off climbs and slides toward blue, and the color it glows is what the eye makes of the part it can see."""
    T = ValueTracker(2000)
    ax = Axes((0, 2000, 500), (0, 1.1, 0.5), width=8, height=4).to_edge(RIGHT, buff=0.5)
    planck = lambda nm, t: 1 / (nm ** 5 * np.expm1(1.4388e7 / (nm * t)))
    top = planck(2.898e6 / 6500, 6500)
    rainbow = Group(*[Rectangle(ax.c2p(n + 5, 0)[0] - ax.c2p(n, 0)[0] + 0.01, 4, stroke_width=0, fill_color=wavelength(n), fill_opacity=0.45).move_to(ax.c2p(n + 2.5, 0.55)) for n in range(380, 750, 5)])
    curve = live(lambda: ax.plot(lambda nm: planck(nm, T()) / top, x_range=(60, 2000), color=WHITE))
    ball = live(lambda: Group(GlowDot((-4.6, 0.4, 0), color=kelvin(T()), radius=2.2), Circle(1, stroke_width=0, fill_color=kelvin(T()), fill_opacity=1).move_to((-4.6, 0.4, 0))))
    heat = live(lambda: Tex(f"{100 * round(T() / 100)}\\text{{ K}}", font_size=54).move_to((-4.6, -1.6, 0)))
    s.play(FadeIn(ball), FadeIn(heat), FadeIn(ax), FadeIn(rainbow))
    s.play(ShowCreation(curve))
    s.play(T.to(6500), run_time=5)
    s.wait(0.5)


@scene
def a_chord_on_the_keys(s):
    """Three keys, their three waves, and the sum your ear gets: it repeats because the pitches are close to 4 : 5 : 6."""
    k = Keyboard("C4", 1, width=6, labels=True).to_edge(DOWN, buff=0.4)
    notes, colors = ("C4", "E4", "G4"), (BLUE, YELLOW, RED)
    t = np.linspace(0, 0.03, 900)
    wave = lambda ys, y, color, h: Polyline(np.stack([-6 + 400 * t, y + h * ys, 0 * t], 1), color=color, stroke_width=3)
    waves = [wave(np.sin(TAU * k.freq(n) * t), 3.5 - 0.65 * i, c, 0.25) for i, (n, c) in enumerate(zip(notes, colors))]
    s.play(FadeIn(k))
    for n, c, w in zip(notes, colors, waves):
        s.play(k.press(n, color=c), ShowCreation(w), run_time=0.8)
    total = wave(sum(np.sin(TAU * k.freq(n) * t) for n in notes), 0.9, WHITE, 0.2)
    s.play(*[TransformFromCopy(w, total) for w in waves])
    s.wait()
    s.play(k.release())


@scene
def rainbow_in_a_drop(s):
    """One ray at a time through a raindrop: as it enters higher, the way out turns back at 42 degrees, so light piles up there, at a slightly different angle for each color."""
    drop = Circle(1.5, color=BLUE, stroke_width=2, fill_color=BLUE_E, fill_opacity=0.4).move_to((1.5, 1, 0))
    way = lambda h: float(np.degrees(4 * np.arcsin(h / 1.333) - 2 * np.arcsin(h)))      # how far from straight back the light comes out, h = 0 to 1
    h = ValueTracker(0.05)
    ray = Rays(lambda: beam((-7.2, 1 + 1.5 * h(), 0), (-7.2, 1 + 1.5 * h(), 0), n=1, angle=0), glass={drop: 1.333}, inside=1)
    angle = live(lambda: Tex(rf"{way(h()):.0f}^\circ", font_size=72).to_corner(UR))
    s.play(FadeIn(drop), FadeIn(ray), FadeIn(angle))
    s.play(h.to(0.86), run_time=3)
    s.play(h.to(0.995), run_time=1.5)
    many = Rays(beam((-7.2, 1.05), (-7.2, 2.49), n=40), glass={drop: 1.333}, inside=1, width=1, opacity=0.5)
    s.play(FadeOut(ray), FadeOut(angle), FadeIn(many))
    s.wait()
    split = Rays(beam((-7.2, 2.29), (-7.2, 2.29), n=1, angle=0), glass={drop: 1.333}, inside=1, spread=0.012, width=3)
    s.play(FadeOut(many), FadeIn(split))
    s.wait()


@scene
def prism_splits_white(s):
    """White light goes in, and every color bends by its own amount: a beam enters the prism, and the rainbow grows out of the far side."""
    far = ValueTracker(0)
    prism = Triangle().set_height(3.4).set_stroke(BLUE_B, 2).set_fill(BLUE_E, 0.35)
    light = Rays(beam((-7, -1.75), (-7, -1.75), n=1, angle=15 * DEG), glass={prism: 1.5}, t=far, spread=0.03, width=4)
    white = Rays(beam((-7, -1.75), (-7, -1.75), n=1, angle=15 * DEG), walls=[prism], t=far, color=WHITE, width=5, opacity=1)
    s.add(light, white)
    s.play(FadeIn(prism))
    s.play(far.to(18), run_time=4, rate_func=linear)
    s.wait()


@scene
def equal_times_equal_areas(s):
    """Kepler's second law: a comet hurries near the sun and dawdles far away, yet the line to the sun sweeps the same area every month."""
    way = gravity([1, 1e-9], [[0, 0], [1, 0]], [[0, 0], [0, 1.25]], T=2 * PI / (2 - 1.25 ** 2) ** 1.5)
    at = np.array([3.6, 0, 0])                                            # where the sun stands
    P = lambda t: at + 1.9 * np.array([*way(t)[1], 0])
    year, n = way.ts[-1], 12
    sun, t = GlowDot(at, color=YELLOW, radius=0.9), ValueTracker(0)
    path = Polyline([P(x) for x in np.linspace(0, year, 300)], color=GREY_B, stroke_width=1.5)
    comet = live(lambda: Dot(P(t()), radius=0.1))
    piece = lambda a, b, c: Polygon(at, *[P(x) for x in np.linspace(a, b, 24)], color=c, stroke_width=1, fill_opacity=0.6)
    s.play(FadeIn(sun), ShowCreation(path), FadeIn(comet))
    done = live(lambda: Group(*[piece(k * year / n, min((k + 1) * year / n, t()), [BLUE, TEAL][k % 2]) for k in range(n) if t() > k * year / n + 1e-3]))
    s.add(done, path, comet, sun)
    s.play(t.to(year), run_time=8, rate_func=linear)
    s.wait()


@scene
def sheet_to_doughnut(s):
    """Glue opposite edges of a sheet: yellow to yellow makes a tube, red to red makes a doughnut. The arrows say which way each edge runs."""
    roll, bend = ValueTracker(0.001), ValueTracker(0.001)
    R, r = 1.9, 0.75

    def f(u, v):                                                          # u, v from -pi to pi; roll and bend go from flat (0) to closed (1)
        y, z = r / roll() * np.sin(roll() * v), r / roll() * (1 - np.cos(roll() * v))
        k = R / bend()
        return (k - z) * np.sin(bend() * u), k - (k - z) * np.cos(bend() * u) - R * bend(), y
    sp = Space(theta=-20 * DEG, phi=65 * DEG, zoom=0.95)
    sheet = sp.surface(f, (-PI, PI), (-PI, PI), n=(96, 48), color=BLUE_D, mesh=(16, 8))
    edge = lambda a, b, c: Group(Line(a, b, color=c, stroke_width=14), Triangle(color=c, fill_opacity=1).scale(0.3).rotate(np.arctan2(*(np.array(b) - a)[1::-1]) - PI / 2).move_to((np.array(a) + b) / 2))
    m = PI - 0.08
    seams = sp.wrap(sheet, *[edge((-PI, y, 0), (PI, y, 0), YELLOW) for y in (-m, m)], *[edge((x, -PI, 0), (x, PI, 0), RED) for x in (-m, m)], res=300)
    s.play(FadeIn(sheet), FadeIn(seams))
    s.play(roll.to(1), run_time=3)
    s.play(bend.to(1), sp.animate.orient(theta=160 * DEG, phi=50 * DEG, zoom=1.5), run_time=3)
    s.wait()


@scene
def squares_on_the_misses(s):
    """Least squares, drawn as squares: each point's miss is the side of a real square, and the best line is the one with the least paint."""
    x = np.array([0.6, 1.5, 2.4, 3.3, 4.1, 5.2]); y = np.array([1.4, 1.1, 2.5, 2.3, 3.6, 3.3])
    ax = Axes((0, 6), (0, 5), width=7.2, height=6).to_edge(LEFT, buff=0.5)
    a, b = ValueTracker(0.0), ValueTracker(2.4)                           # slope and height at x = 0
    ab = np.polyfit(x, y, 1)
    miss = lambda: y - (a() * x + b())
    line = live(lambda: ax.plot(lambda t: a() * t + b(), color=YELLOW))
    unit = float(ax.c2p(1, 0)[0] - ax.c2p(0, 0)[0])

    def one(p, q, m):
        w = abs(m) * unit
        return Rectangle(w, w, color=RED, stroke_width=1.5, fill_opacity=0.35).move_to(ax.c2p(p, q - m / 2) + [-w / 2 if m > 0 else w / 2, 0, 0])
    paint = live(lambda: Group(*[one(p, q, m) for p, q, m in zip(x, y, miss())]))
    total = live(lambda: Rectangle(1.6, 0.35 * float(np.sum(miss() ** 2)), color=RED, stroke_width=1.5, fill_opacity=0.6).move_to((4.6, -2.6, 0), aligned_edge=DOWN))
    name = Text("all the paint", font_size=40).move_to((4.6, -3.1, 0))
    s.play(FadeIn(ax), LaggedStart(*[GrowFromCenter(Dot(ax.c2p(*p), radius=0.1)) for p in zip(x, y)]))
    s.play(ShowCreation(line))
    s.play(FadeIn(paint), FadeIn(total), FadeIn(name))
    s.play(a.to(0.95), b.to(-0.2), run_time=2)
    s.play(a.to(ab[0]), b.to(ab[1]), run_time=2)
    s.wait()


@scene
def gates_that_add(s):
    """Five gates that add three bits: the signal runs through from left to right, and the two outputs are the sum, written in twos and ones."""
    g = Logic("half = a ^ b; ones = half ^ c; twos = a & b | half & c", width=11, height=4.6).shift(0.9 * UP)
    bits = lambda *names: [g.value(n) for n in names]
    total = live(lambda: Tex(r"{} + {} + {} = {}{}_2".format(*bits("a", "b", "c", "twos", "ones")), font_size=64).to_edge(DOWN, buff=0.6))
    s.play(FadeIn(g), FadeIn(total))
    for a, b, c in ((1, 0, 0), (1, 1, 0), (1, 1, 1)):
        s.play(g.run(a=a, b=b, c=c), run_time=2)
        s.wait(0.5)
    s.play(Indicate(total))
    s.wait(0.5)
