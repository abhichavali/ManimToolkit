"""Baseline benchmark: four 10.0 s scenes in plain Manim Community (no narration, no mtk helpers).
Frame is Manim's default: 14.222 x 8 units, 1920x1080, black background."""
import numpy as np
from manim import *


class A_EquationMorph(Scene):
    def construct(self):
        eq1 = MathTex("a^2", "+", "b^2", "=", "c^2", font_size=120)
        eq2 = MathTex("a^2", "=", "c^2", "-", "b^2", font_size=120)
        eq3 = MathTex("a", "=", r"\sqrt{", "c^2", "-", "b^2", "}", font_size=120)
        col = {"a^2": BLUE, "a": BLUE, "b^2": GREEN, "c^2": YELLOW}
        for eq in (eq2, eq3):
            for part in eq:
                part.set_color(col.get(part.get_tex_string(), WHITE))
        self.play(Write(eq1), run_time=2)                                         # 0.0 - 2.0
        self.wait(0.5)                                                            # 2.0 - 2.5
        self.play(eq1[0].animate.set_color(BLUE), eq1[2].animate.set_color(GREEN),
                  eq1[4].animate.set_color(YELLOW), run_time=1)                   # 2.5 - 3.5
        self.play(TransformMatchingTex(eq1, eq2), run_time=2)                     # 3.5 - 5.5
        self.play(Indicate(eq2[2]), run_time=1)                                   # 5.5 - 6.5
        self.wait(0.5)                                                            # 6.5 - 7.0
        self.play(TransformMatchingTex(eq2, eq3), run_time=2)                     # 7.0 - 9.0
        self.play(Indicate(eq3, color=WHITE, scale_factor=1.1), run_time=1)       # 9.0 - 10.0


class B_LiveGraph(Scene):
    def build(self, t0=1.0):
        t, a = ValueTracker(t0), ValueTracker(1.2)
        f = lambda x: 2.2 + a.get_value() * np.sin(x) + 0.1 * x
        df = lambda x: a.get_value() * np.cos(x) + 0.1
        ax = Axes(x_range=[0, 7, 1], y_range=[0, 5, 1], x_length=11, y_length=6,
                  axis_config={"include_numbers": True})
        graph = always_redraw(lambda: ax.plot(f, x_range=[0, 6.8], color=BLUE, stroke_width=5))
        area = always_redraw(lambda: ax.get_area(graph, x_range=[0, t.get_value()], color=TEAL, opacity=0.4))

        def tangent():
            x = t.get_value()
            p = ax.c2p(x, f(x))
            d = ax.c2p(x + 1, f(x) + df(x)) - p
            d = 2 * d / np.linalg.norm(d)
            return Line(p - d, p + d, color=YELLOW, stroke_width=5)

        tan = always_redraw(tangent)
        dot = always_redraw(lambda: Dot(ax.c2p(t.get_value(), f(t.get_value())), radius=0.1, color=RED))
        return t, a, ax, graph, area, tan, dot

    def construct(self):
        t, a, ax, graph, area, tan, dot = self.build()
        self.play(Create(ax), run_time=1)                                         # 0.0 - 1.0
        self.play(Create(graph), run_time=1.5)                                    # 1.0 - 2.5
        self.play(FadeIn(area), FadeIn(tan), FadeIn(dot), run_time=0.5)           # 2.5 - 3.0
        self.play(t.animate.set_value(6), run_time=4)                             # 3.0 - 7.0
        self.play(a.animate.set_value(-0.6), run_time=2)                          # 7.0 - 9.0
        self.play(t.animate.set_value(3), run_time=1)                             # 9.0 - 10.0


class C_ProductGrid(Scene):
    def construct(self):
        n, dx, dy, x0, y0 = 8, 1.35, 0.8, -4.4, 2.6
        cols = VGroup(*[MathTex(f"a_{i + 1}", color=BLUE).move_to([x0 + i * dx, y0 + 0.9, 0]) for i in range(n)])
        rows = VGroup(*[MathTex(f"b_{j + 1}", color=GREEN).move_to([x0 - 1.4, y0 - j * dy, 0]) for j in range(n)])
        cells = [[MathTex(f"a_{i + 1}", f"b_{j + 1}", font_size=40).move_to([x0 + i * dx, y0 - j * dy, 0])
                  for i in range(n)] for j in range(n)]
        for row in cells:
            for c in row:
                c[0].set_color(BLUE)
                c[1].set_color(GREEN)
        self.play(Write(cols), Write(rows), run_time=1)                           # 0.0 - 1.0
        self.play(LaggedStart(*[TransformFromCopy(VGroup(cols[i], rows[j]), cells[j][i])
                                for j in range(n) for i in range(n)],
                              lag_ratio=0.05), run_time=6)                        # 1.0 - 7.0
        diag = VGroup(*[cells[j][i] for j in range(n) for i in range(n) if i + j == n - 1])
        rest = VGroup(*[cells[j][i] for j in range(n) for i in range(n) if i + j != n - 1])
        self.play(rest.animate.set_opacity(0.15), diag.animate.set_color(YELLOW), run_time=1.5)  # 7.0 - 8.5
        self.play(LaggedStart(*[Indicate(c, color=YELLOW) for c in diag], lag_ratio=0.1), run_time=1.5)  # 8.5 - 10.0


FREQ = [1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6]
RAD = [1.60, 0.80, 0.50, 0.40, 0.30, 0.25, 0.20, 0.16, 0.13, 0.10, 0.08, 0.06]
PHASE = [0.7 * k for k in range(12)]


class D_Epicycles(Scene):
    def construct(self):
        plane = ComplexPlane(x_range=[-7, 7, 1], y_range=[-4, 4, 1])
        t = ValueTracker(0)

        def joints():
            z, out = 0j, [0j]
            for n, r, p in zip(FREQ, RAD, PHASE):
                z += r * np.exp(1j * (TAU * n * t.get_value() + p))
                out.append(z)
            return [plane.n2p(w) for w in out]

        def machine():
            P = joints()
            circles = VGroup(*[Circle(radius=r, color=BLUE_B, stroke_width=1.5, stroke_opacity=0.5).move_to(P[k])
                               for k, r in enumerate(RAD)])
            arrows = VGroup(*[Arrow(P[k], P[k + 1], buff=0, color=WHITE, stroke_width=4, tip_length=0.18,
                                    max_tip_length_to_length_ratio=0.3) for k in range(len(RAD))])
            return VGroup(circles, arrows)

        m = always_redraw(machine)
        path = TracedPath(lambda: joints()[-1], stroke_color=YELLOW, stroke_width=4)
        self.play(Create(plane), run_time=1)                                      # 0.0 - 1.0
        self.play(FadeIn(m), run_time=0.5)                                        # 1.0 - 1.5
        self.add(path)
        self.play(t.animate.set_value(1), rate_func=linear, run_time=8)           # 1.5 - 9.5
        self.wait(0.5)                                                            # 9.5 - 10.0


class B_Still(B_LiveGraph):
    """The state of B at t = 3.5, a = 1.2 (its 5.0 s frame), nothing played: one edit-and-look still (manim -s)."""

    def construct(self):
        _t, _a, *mobs = self.build(t0=3.5)
        self.add(*mobs)
