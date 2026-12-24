"""The four benchmark scenes of manim_scenes.py, ported one to one (same content, colors, timing: 10.0 s each)."""
from ltk import *

colors({"a": BLUE, "b": GREEN, "c": YELLOW})


@scene
def A_equation_morph(s):
    e1 = Tex("a^2 + b^2 = c^2", font_size=120).set_color(WHITE)
    e2, e3 = Tex("a^2 = c^2 - b^2", font_size=120, t2c={"a^2": BLUE, "b^2": GREEN, "c^2": YELLOW}), \
        Tex(R"a = \sqrt{c^2 - b^2}", font_size=120, t2c={"a": BLUE, "b^2": GREEN, "c^2": YELLOW})
    s.play(Write(e1), run_time=2)
    s.wait(0.5)
    s.play(*[e1[p].animate.set_color(c) for p, c in (("a^2", BLUE), ("b^2", GREEN), ("c^2", YELLOW))], run_time=1)
    s.play(TransformMatchingTex(e1, e2), run_time=2)
    s.play(Indicate(e2["c^2"]), run_time=1)
    s.wait(0.5)
    s.play(TransformMatchingTex(e2, e3), run_time=2)
    s.play(Indicate(e3, scale=1.1, color=WHITE), run_time=1)


@scene
def B_live_graph(s):
    t, a = ValueTracker(1.0), ValueTracker(1.2)
    f = lambda x: 2.2 + a() * np.sin(x) + 0.1 * x
    ax = Axes((0, 7), (0, 5), width=11, height=6)
    ax.add_coordinate_labels(font_size=36)
    graph = live(lambda: ax.get_graph(f, (0, 6.8), color=BLUE, stroke_width=5))
    area = live(lambda: ax.get_area(f, (0, t()), color=TEAL, opacity=0.4))
    tan = live(lambda: ax.get_tangent_line(t(), f, length=2, stroke_width=5))
    dot = live(lambda: Dot(ax.i2gp(t(), f), radius=0.1, color=RED))
    s.play(ShowCreation(ax), run_time=1)
    s.play(ShowCreation(graph), run_time=1.5)
    s.play(FadeIn(area), FadeIn(tan), FadeIn(dot), run_time=0.5)
    s.play(t.to(6), run_time=4)
    s.play(a.to(-0.6), run_time=2)
    s.play(t.to(3), run_time=1)


@scene
def C_product_grid(s):
    n, dx, dy, x0, y0 = 8, 1.35, 0.8, -4.4, 2.6
    cols = Group(*[Tex(f"a_{i + 1}").move_to((x0 + i * dx, y0 + 0.9)) for i in range(n)])
    rows = Group(*[Tex(f"b_{j + 1}").move_to((x0 - 1.4, y0 - j * dy)) for j in range(n)])
    cells = [[Tex(f"a_{i + 1} b_{j + 1}", font_size=40, t2c={f"a_{i + 1}": BLUE, f"b_{j + 1}": GREEN}).move_to((x0 + i * dx, y0 - j * dy))
              for i in range(n)] for j in range(n)]
    s.play(Write(cols), Write(rows), run_time=1)
    s.play(LaggedStart(*[TransformFromCopy(Group(cols[i], rows[j]), cells[j][i]) for j in range(n) for i in range(n)],
                       lag_ratio=0.05), run_time=6)
    diag = Group(*[cells[j][i] for j in range(n) for i in range(n) if i + j == n - 1])
    rest = Group(*[cells[j][i] for j in range(n) for i in range(n) if i + j != n - 1])
    s.play(rest.animate.set_opacity(0.15), diag.animate.set_color(YELLOW), run_time=1.5)
    s.play(LaggedStart(*[Indicate(c) for c in diag], lag_ratio=0.1), run_time=1.5)


FREQ = [1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6]
RAD = [1.60, 0.80, 0.50, 0.40, 0.30, 0.25, 0.20, 0.16, 0.13, 0.10, 0.08, 0.06]
PHASE = [0.7 * k for k in range(12)]


@scene
def D_epicycles(s):
    plane, t = ComplexPlane((-7, 7), (-4, 4)), ValueTracker(0)
    F, Rd, Ph = map(np.array, (FREQ, RAD, PHASE))

    def joints():
        return plane.n2p(np.concatenate([[0], np.cumsum(Rd * np.exp(1j * (TAU * F * t() + Ph)))]))

    def machine():
        P = joints()
        return Group(*[Circle(radius=r, color=BLUE_B, stroke_width=1.5, opacity=0.5).move_to(P[k]) for k, r in enumerate(RAD)],
                     *[Arrow(P[k], P[k + 1], buff=0) for k in range(len(RAD))])
    m = live(machine)
    s.play(ShowCreation(plane), run_time=1)
    s.play(FadeIn(m), run_time=0.5)
    s.add(TracedPath(lambda: joints()[-1], stroke_width=4))
    s.play(t.to(1), rate_func=linear, run_time=8)
    s.wait(0.5)
