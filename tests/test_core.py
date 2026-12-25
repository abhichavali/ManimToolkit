"""Core tests for LTK: any frame is a pure function of time, and everything API.md promises works.

    .venv/bin/python tests/test_core.py [name ...]     one line per failing case, then a summary (~20 s)
    for i in 1 2 3; do .venv/bin/python tests/test_core.py --part $i/3 & done; wait     the same in a third of the time

Voice timing is estimated (no model). A case marked known= fails for a reason we haven't fixed; it doesn't fail the run."""
import math
import os
import random
import re
import sys
import tempfile
import time
import traceback
import wave as wavfile
os.environ["LTK_VOICE"] = "off"  # never start recording in the background


os.environ["LTK_X264"] = "1"  # starting the hardware encoder takes a second or more on a busy machine; one test uses it
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402

import ltk  # noqa: E402
from ltk import *  # noqa: E402,F401,F403
from ltk import anim as A, voice  # noqa: E402
from ltk.mob import CLOCK  # noqa: E402
from ltk.render import Painter, frame, gl, render, render_scene, still  # noqa: E402
from ltk.scene import CueError, Scene, SceneError, load  # noqa: E402

CASES, W, H = [], 192, 108


def case(fn=None, known=None):
    if fn is None:
        return lambda f: case(f, known)
    CASES.append((fn.__name__, fn, known))
    return fn


def table(name, rows, known=()):
    """One case per row: rows = {label: function}."""
    for k, f in rows.items():
        CASES.append((f"{name}[{k}]", f, "listed" if k in known else None))


def build(f, name="t"):
    s = Scene(name, voice.estimate)
    np.random.seed(0)
    random.seed(0)
    try:
        f(s)
    finally:
        s.finish()
    s.duration = max(s.duration, 1 / 60)
    return s


def grab(p, sc, t):
    """(redrawn, pixels) drawing on top of whatever p's surface held, as the renderer does."""
    import skia
    _, surf = gl().target(W, H)
    gl().gr.resetContext()
    new = p.draw(surf.getCanvas(), sc, t)
    surf.flushAndSubmit()
    out = np.zeros((H, W, 4), np.uint8)
    surf.readPixels(skia.ImageInfo.Make(W, H, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType), out, W * 4, 0, 0)
    return new, out[:, :, :3]


def shot(sc, t):
    """A frame drawn from scratch, by a painter that has seen nothing else."""
    return grab(Painter(W, H), sc, t)[1]


def far(a, b):
    return int(np.abs(a.astype(int) - b.astype(int)).max())


def drift(a, b):
    return float(np.abs(a.astype(int) - b.astype(int)).mean())


def same(a, b, what, tol=0):
    d = far(a, b)
    assert d <= tol, f"{what}: pixels differ by up to {d} ({int((np.abs(a.astype(int) - b.astype(int)).max(2) > tol).sum())} pixels)"


def pure(sc, n=24, what=""):
    """In order with static frames skipped == shuffled == each from scratch."""
    ts = sorted({round(x * 60) / 60 for x in np.linspace(0, sc.duration - 1 / 60, n)})
    p, seq = Painter(W, H), []
    for t in ts:
        seq.append(grab(p, sc, t)[1])
    q, order = Painter(W, H), list(range(len(ts)))
    random.Random(1).shuffle(order)
    for i in order:
        same(seq[i], grab(q, sc, ts[i])[1], f"{what} in order vs shuffled at t={ts[i]:.3f}")
    for i in order[:8]:
        same(seq[i], shot(sc, ts[i]), f"{what} in order vs from scratch at t={ts[i]:.3f}")


def raises(kind, f, *words):
    try:
        f()
    except kind as e:
        for w in words:
            assert w in str(e), f"message lacks {w!r}: {e}"
        return str(e)
    raise AssertionError(f"no {kind.__name__}")


def near(a, b, tol=1e-6, what=""):
    d = np.abs(np.asarray(a, float) - np.asarray(b, float)).max()
    assert d <= tol, f"{what or 'values'}: {np.round(a, 4)} should be {np.round(b, 4)}"


# ---------------------------------------------------------------- every animation class
def _stage():
    a = Square(1.5, color=BLUE, fill_opacity=0.6).shift(2.5 * LEFT + UP)
    b = Circle(radius=0.8, color=RED, fill_opacity=0.5).shift(2.5 * RIGHT + UP)
    g = Group(*[Dot(radius=0.25, color=c).shift(k * RIGHT + 2 * DOWN) for k, c in ((-3, RED), (-1.5, GREEN), (0, BLUE))])
    e = Tex("x + y = z").shift(3 * RIGHT + 2 * DOWN)
    return a, b, g, e


def _saved(a):
    a.save_state()
    a.shift(DOWN).set_color(GREEN)
    return Restore(a)


def _target(a):
    a.target = a.copy().shift(DOWN).scale(0.5).set_color(YELLOW)
    return MoveToTarget(a)


# name -> (animation of (a, b, g, e), kind). kind: "move" = no jump at the start; "in" = first appears; "jump" = may jump
# (TransformFromCopy starts as a copy lying on its source, which shows when the source is see-through)
ANIMS = {
    "Animate": (lambda a, b, g, e: a.animate(path_arc=1.0).rotate(PI / 2).shift(DOWN).scale(1.5).set_color(GREEN), "move"),
    "Animate group": (lambda a, b, g, e: g.animate(lag_ratio=0.5).shift(UP).set_color(YELLOW), "move"),
    "TrackTo": (lambda a, b, g, e: ValueTracker(0).to(3), "move"),
    "Rotate": (lambda a, b, g, e: Rotate(a, PI / 3, about_point=ORIGIN), "move"),
    "Rotating": (lambda a, b, g, e: Rotating(a, run_time=1), "move"),
    "MoveAlongPath": (lambda a, b, g, e: MoveAlongPath(a, Line(a.get_center(), ORIGIN)), "move"),
    "FadeIn": (lambda a, b, g, e: FadeIn(Square().shift(DOWN), UP), "in"),
    "FadeIn lagged": (lambda a, b, g, e: FadeIn(g.copy().shift(UP), lag_ratio=0.5, scale=2), "in"),
    "FadeOut": (lambda a, b, g, e: FadeOut(a, DOWN), "move"),
    "FadeOut lagged": (lambda a, b, g, e: FadeOut(g, lag_ratio=0.5), "move"),
    "FadeInFromPoint": (lambda a, b, g, e: FadeInFromPoint(Square(), b.get_center()), "in"),
    "FadeOutToPoint": (lambda a, b, g, e: FadeOutToPoint(a, b.get_center()), "move"),
    "Write": (lambda a, b, g, e: Write(Tex("a^2 + b^2")), "in"),
    "ShowCreation": (lambda a, b, g, e: ShowCreation(Group(Line(DOWN, UP), Circle(radius=2))), "in"),
    "Uncreate": (lambda a, b, g, e: Uncreate(a), "move"),
    "GrowFromPoint": (lambda a, b, g, e: GrowFromPoint(Square(), b.get_center()), "in"),
    "GrowFromCenter": (lambda a, b, g, e: GrowFromCenter(Square()), "in"),
    "GrowFromEdge": (lambda a, b, g, e: GrowFromEdge(Square(), LEFT), "in"),
    "GrowArrow": (lambda a, b, g, e: GrowArrow(Arrow(a, b)), "in"),
    "ShowIncreasingSubsets": (lambda a, b, g, e: ShowIncreasingSubsets(g.copy().shift(2 * UP)), "jump"),
    "ShowSubmobjectsOneByOne": (lambda a, b, g, e: ShowSubmobjectsOneByOne(g.copy().shift(2 * UP)), "jump"),
    "ReplacementTransform": (lambda a, b, g, e: ReplacementTransform(a, Circle().shift(DOWN)), "move"),
    "ReplacementTransform 3 to 1": (lambda a, b, g, e: ReplacementTransform(g, Square()), "move"),
    "ReplacementTransform 1 to 3": (lambda a, b, g, e: ReplacementTransform(a, g.copy().shift(2 * UP), lag_ratio=0.4), "move"),
    "TransformFromCopy": (lambda a, b, g, e: TransformFromCopy(b, Circle().shift(DOWN)), "jump"),
    "Transform": (lambda a, b, g, e: Transform(a, b, path_arc=PI / 2), "move"),
    "Transform 1 to 3": (lambda a, b, g, e: Transform(a, g.copy().shift(2 * UP)), "move"),
    "Transform 3 to 1": (lambda a, b, g, e: Transform(g, b), "move"),
    "Transform tex": (lambda a, b, g, e: Transform(e, Tex("x = z - y + 1").move_to(e)), "move"),
    "MoveToTarget": (lambda a, b, g, e: _target(a), "move"),
    "TransformMatching": (lambda a, b, g, e: TransformMatchingTex(e, Tex("x = z - y").move_to(e), path_arc=1), "move"),
    "FadeTransform": (lambda a, b, g, e: FadeTransform(a, Tex("abc")), "move"),
    "FadeTransform group": (lambda a, b, g, e: FadeTransform(g, Square(), stretch=False), "move"),
    "FadeTransformPieces": (lambda a, b, g, e: FadeTransformPieces(g, g.copy().shift(2 * UP)), "move"),
    "Restore": (lambda a, b, g, e: _saved(a), "jump"),
    "Swap": (lambda a, b, g, e: Swap(a, b), "move"),
    "Indicate": (lambda a, b, g, e: Indicate(a), "move"),
    "FlashAround": (lambda a, b, g, e: FlashAround(e), "move"),
    "FlashUnder": (lambda a, b, g, e: FlashUnder(e), "move"),
    "ShowPassingFlash": (lambda a, b, g, e: ShowPassingFlash(b), "move"),
    "ShowCreationThenFadeOut": (lambda a, b, g, e: ShowCreationThenFadeOut(Square()), "in"),
    "ShowCreationThenFadeAround": (lambda a, b, g, e: ShowCreationThenFadeAround(e), "move"),
    "CircleIndicate": (lambda a, b, g, e: CircleIndicate(e), "move"),
    "Flash": (lambda a, b, g, e: Flash(ORIGIN), "move"),
    "WiggleOutThenIn": (lambda a, b, g, e: WiggleOutThenIn(a), "move"),
    "ApplyWave": (lambda a, b, g, e: ApplyWave(g), "move"),
    "Dim": (lambda a, b, g, e: Dim(a, b), "move"),
    "Undim": (lambda a, b, g, e: Undim(a), "move"),
    "AnimationGroup": (lambda a, b, g, e: AnimationGroup(a.animate.shift(DOWN), FadeOut(b)), "move"),
    "LaggedStart": (lambda a, b, g, e: LaggedStart(*[d.animate.shift(UP) for d in g], lag_ratio=0.3), "move"),
    "Succession": (lambda a, b, g, e: Succession(a.animate.shift(DOWN), a.animate.shift(RIGHT), FadeOut(a)), "move"),
    "LaggedStartMap": (lambda a, b, g, e: LaggedStartMap(FadeIn, g.copy().shift(2 * UP), shift=UP, lag_ratio=0.3), "in"),
    "Wait": (lambda a, b, g, e: A.Wait(1), "move"),
}


def _one_anim(make, kind):
    def run():
        def common(s):
            parts = _stage()
            s.add(*parts)
            s.wait(1)
            return parts
        plain = build(lambda s: (common(s), s.wait(3)))
        T = {}

        def acted(s):
            parts = common(s)
            s.play(make(*parts))
            T["end"] = s.t
            s.wait(0.5)
            T["final"] = [m.copy() for m in s.on_screen()]
        sc = build(acted)
        for t in (0.0, 0.5, 0.99):
            same(shot(plain, t), shot(sc, t), f"changes the past (t={t}, starts at 1)")
        if kind == "move":
            d = drift(shot(plain, 1.0), shot(sc, 1.0001))
            assert d < 0.35, f"jumps when it starts (mean change {d:.2f})"
        elif kind == "in":
            d = drift(shot(plain, 1.0), shot(sc, 1.0001))
            assert d < 0.1, f"visible before it comes in (mean change {d:.2f})"
        end = build(lambda s: (s.add(*T["final"]), s.wait(1)))
        same(shot(sc, T["end"] + 0.25), shot(end, 0.5), "the picture afterwards isn't the mobs' final state", 2)
        d = drift(shot(sc, T["end"] - 1e-6), shot(sc, T["end"] + 1e-6))
        assert d < 0.35, f"jumps when it ends (mean change {d:.2f})"
        pure(sc, 14)
    return run


table("anim", {k: _one_anim(*v) for k, v in ANIMS.items()})


@case
def only_a_shape_that_is_really_there_covers_text():
    from ltk.check import lint_scene

    def under(shape):
        def f(s):
            s.add(Tex("x^2 + 1"), shape())
            s.wait(1)
        return any("covered" in m for _, m in lint_scene(build(f)))
    assert under(lambda: Rectangle(4, 2, fill_opacity=1)) and under(lambda: Circle(radius=2, fill_opacity=1).shift(RIGHT))
    assert not under(lambda: Annulus(inner_radius=2, outer_radius=3, fill_opacity=1)), "text inside a ring"
    assert not under(lambda: VectorField(lambda x, y: (np.ones_like(x), y))), "text between arrows"


@case
def clipped_narration_is_reported():
    from ltk.check import lint_words
    clipped = "It stops. Nobody told it to stop. Seven hold it. So what changed here? " * 25
    talk = "I'd like to know why this one stops at a half, when these steps that are left only add up to what we've already climbed. " * 14 + "Imagine these halves as tiles. For example, take four of them. " * 2
    argued = "I think it stops at a half, so the steps that are left add up to what we climbed, because each is half of the last. " * 14
    assert "average" in lint_words(clipped) and "four words" in lint_words(clipped) and "tic" in lint_words(clipped)
    assert lint_words(talk) is None and lint_words("It stops.") is None
    assert "nothing to do" in lint_words(argued) and "twice" in lint_words(argued) and "confess" not in lint_words(argued)
    assert "confessing" in lint_words(talk + "I picked these numbers. I'm skipping a step. This bothers me. ") and '", which" ' in lint_words(talk.replace(", when", ", which"))
    assert "so/because" in lint_words(argued) and "points" in lint_words(argued)


@case
def crowds_scales_and_other_things():
    from ltk import props
    props._check()
    x = ValueTracker(1)

    def f(s):
        c = Crowd(60, width=5, look="person").shift(2 * UP)
        s.play(FadeIn(c), run_time=0.3)
        s.play(c.sort([i % 3 for i in range(60)], color={1: RED}))
        b = [c.block(k) for k in (0, 1, 2)]
        assert b[0].get_right()[0] < b[1].get_left()[0] < b[2].get_left()[0] and abs(b[1].get_width() - b[2].get_width()) < 1e-6
        near(c.at(0)[:2], [c.block(0).get_left()[0] + 0.08 + c.d / 2, c.block(0).get_top()[1] - 0.08 - c.d * c.tall / 2], 1e-5, "the first one stands in the corner")
        ax = NumberLine((0, 4), width=8).shift(3 * DOWN)
        s.play(c.stack([i % 5 for i in range(60)], axes=ax), run_time=1)
        near(c.at(7)[0] - ax.n2p(2)[0], 0, c.d * 2, "over its number")
        x = ValueTracker(1)
        sc = Scales(x, 1, width=3)
        m = sc.hold(0, Square(0.4))
        s.add(sc, m, Coins(lambda: 7.5 * x(), per=5, room=30).shift(4 * LEFT), Tank(lambda: x() / 3).shift(4 * RIGHT), Dial(x, 0, 3).shift(5 * RIGHT), Clock(x), Bulb(lambda: x() / 2))
        s.play(x.to(2), run_time=1)
        near(m.now().get_bottom()[1] if hasattr(m, "now") else m.get_bottom()[1], m.get_bottom()[1], 1e-9)
        s.wait(0.5)
        s.sc, s.m = sc, m
    sc = build(f)
    CLOCK.scene = sc
    pure(sc, 10, "things")
    try:
        Thing("fone")
        raise AssertionError("an unknown drawing must say what there is")
    except ValueError as e:
        assert "phone" in str(e) and "flask" in str(e)


@case
def text_that_can_hardly_be_read_is_reported():
    from ltk.check import lint_scene

    def f(s):
        a, b = Square(2, fill_color=YELLOW, fill_opacity=0.8).shift(3 * LEFT), Square(2, fill_color=BLUE_E, fill_opacity=1)
        c = Square(2, fill_color=YELLOW, fill_opacity=0.8).shift(3 * RIGHT)
        ax = NumberLine((0, 1, 0.25), width=8).shift(3 * DOWN)
        ax.add_numbers({0.25: R"\tfrac14", 0.5: R"\tfrac12"})
        s.add(a, b, c, Tex("+150").move_to(a), Tex("ok").move_to(b), Tex("2f", color=BLACK).move_to(c), ax)
        s.wait(1)
    said = [m for _, m in lint_scene(build(f))]
    assert sum("hard to read" in m for m in said) == 1 and any("+150" in m for m in said if "hard to read" in m), said
    assert any("tiny" in m and "tfrac" in m for m in said), said


@case
def finished_scenes_are_rendered_ahead():
    import tempfile
    from types import SimpleNamespace
    from ltk import cli
    from ltk.scene import load
    started, keep, env = [], cli._python, {k: os.environ.pop(k, None) for k in ("LTK_VOICE", "LTK_AHEAD")}
    cli._python = lambda code, v: started.append(code) or SimpleNamespace(pid=0, wait=lambda: 1)
    try:
        with tempfile.TemporaryDirectory() as d:
            f, text = os.path.join(d, "v.py"), "from ltk import *\n@scene\ndef one(s):\n    s.add(Dot())\n    s.wait(0.2)\n@scene\ndef two(s):\n    s.add(Square())\n    s.wait(0.2)\n"

            def look(t):
                open(f, "w").write(t)
                v = load(f)
                cli._later(v, True)
                return [s.name for s in cli._settled(v, cli._codes(v))]
            assert look(text) == [] and not started, "seen once, it may still change"
            assert look(text) == ["one", "two"] and len(started) == 1 and "work" in started[0]
            assert look(text.replace("Square", "Circle")) == ["one"], "an edited scene waits again"
            cli.work(SimpleNamespace(file=f))
            assert len([x for x in os.listdir(os.path.join(d, "out", ".ltk")) if x.endswith(".mp4") and ".one-" in x]) == 1
            assert look(text.replace("Square", "Circle")) == ["two"], "one is there already"
            open(cli._note(load(f), ".rendering"), "w").write(str(os.getpid()))
            cli.work(SimpleNamespace(file=f))
            assert look(text.replace("Square", "Circle")) == ["two"], "it leaves the machine to the user's own render"
    finally:
        cli._python = keep
        os.environ.update({k: x for k, x in env.items() if x is not None})


@case
def circuits_from_formulas():
    def f(s):
        g = Logic("half = a ^ b; ones = half ^ c; twos = a & b | half & c", width=10)
        assert g.inputs == ["a", "b", "c"] and sorted(g.outputs) == ["ones", "twos"]
        s.add(g)
        for n in range(8):
            a, b, c = n & 1, n >> 1 & 1, n >> 2
            s.play(g.run(a=a, b=b, c=c), run_time=0.25)
            assert 2 * g.value("twos") + g.value("ones") == a + b + c, n
        assert g.point("a")[0] < g.point("half")[0] < g.point("ones")[0]
        near(s.t, 2, 1e-6, "a run lasts as long as it is told to")
    pure(build(f), 6, "logic")
    try:
        Logic("a & b")
    except ValueError as e:
        assert "name = " in str(e)
    else:
        raise AssertionError("a formula without a name must say how to write one")


@case
def the_earth_flat_and_round():
    from ltk.earth import PROJECTIONS, _land
    assert len(_land()) == 128 and abs(km((40.7, -74), (48.9, 2.4)) - 5839) < 5 and km((10, 20), (10, 20)) == 0 and abs(km((0, 0), (0, 180)) - 20015) < 5
    t = ValueTracker(0)

    def f(s):
        for n in PROJECTIONS:
            m = WorldMap(n)
            assert m.get_width() <= 12.01 and m.get_height() <= 7.01 and max(m.get_width() / 12, m.get_height() / 7) > 0.99, n
        m = WorldMap().shift((1, 0.5, 0)).scale(0.5, about_point=ORIGIN)
        near(m.place(0, 0)[:2], [0.5, 0.25], 1e-6, "a place goes where the map goes")
        near(m.place(0, 90)[0] - m.place(0, 0)[0], 1.5, 1e-6)
        r = m.route((40.7, -74), (48.9, 2.4))
        near(r.get_left()[0], m.place(40.7, -74)[0], 1e-3)
        t = ValueTracker(0)
        q = WorldMap("mercator", to="equal_area", t=t)
        way = q.route((52.5, 13.4), (37.8, -122.4))
        s.add(q, way)
        high = q.place(73, -41)[1]
        s.play(t.to(1), run_time=1)
        assert abs(q.place(73, -41)[1] - high) > 0.5
        sp = Space()
        e = sp.earth(2)
        s.add(e, e.route((52.5, 13.4), (37.8, -122.4), up=0.3))
        near(e.place(90, 0), [0, 0, 2], 1e-2)
        near(e.place(0, 90), [0, 2, 0], 1e-2)
        near(np.linalg.norm(e.place(45, 45, up=0.5)), 2.5, 1e-2, "up is away from the middle")
        day = ValueTracker(0)
        w = sp.earth(2, tilt=0.4, turn=day)
        near(w.place(90, 0), 2 * w.axis, 1e-2)
        before, line = w.place(52, 13), float(w.place(52, 13) @ w.axis)
        day.set_value(1)
        near(float(w.place(52, 13) @ w.axis), line, 1e-2, "a place goes round the axis")
        assert np.linalg.norm(w.place(52, 13) - before) > 0.5
        f = w.facing(52, 13)
        near([np.sin(f["phi"]) * np.sin(f["theta"]), -np.sin(f["phi"]) * np.cos(f["theta"]), np.cos(f["phi"])], w.place(52, 13) / 2, 1e-2, "the camera looks straight down on it")
        s.add(w, w.night(lambda: (np.cos(day()), np.sin(day()), 0)), w.parallel(52))
        s.play(day.to(2), run_time=0.5)
        s.play(e.unroll("mercator", width=9), run_time=1)
        near(e.place(0, 90), [2, 9 / 4, 0], 1e-2, "on the unrolled map")
        s.wait(0.2)
    pure(build(f), 6, "earth")
    try:
        WorldMap("flat")
        raise AssertionError("an unknown projection must say what there is")
    except ValueError as e:
        assert "mollweide" in str(e)


@case
def an_animation_keeps_its_own_run_time():
    x, y, z = ValueTracker(0), ValueTracker(0), ValueTracker(0)

    def f(s):
        s.play(x.to(1, run_time=0.5), y.to(1), run_time=2, rate_func=linear)
        near(s.t, 2)
        s.play(x.to(0, run_time=3), y.to(0), run_time=1)
        near(s.t, 5)
        s.play(z.to(1, run_time=0.5), run_time=1)
        near(s.t, 6, 1e-6, "play(run_time=) is the least it takes")
    build(f)
    x, y, z = (q.tr["v"] for q in (x, y, z))
    near([x.at(0.25), x.at(0.5), y.at(1.0), y.at(3.0), z.at(5.5)], [0.5, 1, 0.5, 0, 1])

    def g(s):
        c = Crowd(20)
        s.play(c.sort([i % 2 for i in range(20)]), run_time=1)
        near(s.t, 1, 1e-6, "a method's usual time gives way")
        s.play(c.line_up(run_time=3), run_time=1)
        near(s.t, 4)
    build(g)


@case
def field_inside_an_outline():
    ring = Annulus(1.0, 2.0).shift(LEFT * 3)
    s = Scene("s", voice.estimate)
    f = Field(lambda x, y, t: np.ones_like(x), vmin=0, vmax=1, cmap=[WHITE, WHITE], inside=ring)
    s.add(f)
    s.play(f.animate.shift(RIGHT * 6), run_time=1)
    s.finish()
    at = lambda t, x: int(shot(s, t)[H // 2, round((x + 64 / 9) * W * 9 / 128)].max())
    assert at(0, -4.5) > 240 and at(0, -1.5) > 240 and max(at(0, -3), at(0, 1.5), at(0, 4.5)) < 10, "only the ring shows it"
    assert at(1, 4.5) > 240 and max(at(1, 3), at(1, -4.5)) < 10, "and it moves with the field"


@case
def check_says_what_is_slow_and_how_much_too_long():
    import contextlib
    import io
    from ltk import cli
    text = """from ltk import *
import time
def heavy():
    time.sleep(0.4)
@scene
def one(s):
    heavy()
    for k in range(6): s.say("This is a line of narration, and it goes on for a while so that the whole thing lasts long enough to be over.")
"""
    from ltk import check as C
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "v.py")
        with open(f, "w") as h:
            h.write(text)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(["check", f, "--max", "0.5", "--no-board"])
        assert re.search(r"Over 0.5 minutes by about \d+ words", out.getvalue()), out.getvalue()
        with C.Slowest(f) as slow:
            load(f)
        assert "heavy (v.py:4)" in (slow.report(6) or "") and slow.report(1) is None, slow.report(6)


@case
def only_unseen_pictures_are_shown_again():
    import contextlib
    import io
    from PIL import Image
    from ltk import cli
    text = """from ltk import *
@scene
def one(s):
    c = Circle(); s.play(ShowCreation(c)); s.play(c.animate.shift(RIGHT)); s.wait()
@scene
def two(s):
    s.add(*[Line((-6, y / 14, 0), (-3, y / 14, 0), color=YELLOW, stroke_width=2) for y in range(-40, 40)])      # what JPEG blurs most
    c = Square(color=BLUE); s.play(ShowCreation(c)); s.play(c.animate.shift(LEFT)); s.wait()
"""
    with tempfile.TemporaryDirectory() as d:
        f, board = os.path.join(d, "v.py"), os.path.join(d, ".ltk", "board")

        def check(a, b, read=()):
            for r in read:                                        # opening a file is what marks it as seen
                p = os.path.join(board, r)
                os.utime(p, (os.stat(p).st_mtime + 1, os.stat(p).st_mtime))
            with open(f, "w") as h:
                h.write(text.replace(a, b))
            with contextlib.redirect_stdout(io.StringIO()) as o:
                cli.main(["check", f, "--no-voice"])
            return o.getvalue()
        assert "new" not in check("", "") and "new.jpg" not in check("BLUE", "RED"), "nothing has been looked at yet"
        got = check("BLUE", "GREEN", ("one.jpg", "two.jpg"))
        assert "one.jpg  (nothing new)" in got and "two.jpg  (" in got and "new.jpg" in got, got
        n = int(re.search(r"\((\d+) pictures\)", got)[1])
        assert "(%d pictures)" % n in check("BLUE", "GREEN"), "still not looked at"
        assert Image.open(os.path.join(board, "new.jpg")).width > 1000            # this looks at it, too
        assert check("BLUE", "GREEN", ("new.jpg",)).count("(nothing new)") == 2


@case
def recipes_are_found_by_word():
    import contextlib
    import io
    from ltk.recipes import recipe

    def said(*a):
        with contextlib.redirect_stdout(io.StringIO()) as o:
            recipe(*a)
        return o.getvalue()
    assert said("crowd").count("\n") >= 4 and "@scene" not in said("crowd") and "crowd_sorts_itself" in said("crowd")
    assert said("crowd_sorts").count("@scene") == 1 and said("heat_flow", "race_down").count("@scene") == 2 and said("heat_flw").count("@scene") == 1
    names = said()
    assert "coulomb" not in names and len(names) < 3500 and all(k in names.split() for k in ("epicycles", "gates_that_add", "heat_flow", "crowd_sorts_itself"))
    try:
        recipe("qqqqqq")
        raise AssertionError("an unknown recipe must say so")
    except KeyError:
        pass


@case
def a_run_of_graphs_is_noticed():
    from ltk.check import graph_run

    def plot(s):
        ax = Axes((0, 1), (0, 1), width=5, height=4)
        s.play(FadeIn(ax))
        s.wait(4)

    def thing(s):
        ax = Axes((0, 1), (0, 1), width=5, height=4)      # a guide that is never shown
        s.add(Circle().move_to(ax.c2p(0.5, 0.5)))
        s.wait(4)
        s.play(FadeIn(BarChart([1, 2])))

    def bars(s):
        s.add(BarChart([1, 2]))
        s.wait(2)
    a, b, c = build(plot), build(thing), build(bars)
    assert len(graph_run([a, c, a, b, a])) == 3 and graph_run([b, b]) == []


@case
def sounds_are_what_they_say():
    import wave as wavfile
    from ltk import sound

    def draw(s):
        x = ValueTracker(0)
        s.play(Sound([440, 660]), run_time=2)
        s.play(x.to(10), Clicks([1, 2, 4, 8], clock=x), run_time=3, rate_func=linear)
        s.play(Sound(lambda: 200 + 20 * x()), x.to(0), run_time=1)
        s.play(Sound(lambda t: np.sin(TAU * 300 * t)), run_time=1)
    s = build(draw)
    heard = []
    for t0, d, p in sound.clips(s):
        with wavfile.open(p) as w:
            heard.append(np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32767)

    def pitch(x):
        f = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        return float(np.fft.rfftfreq(len(x), 1 / sound.SR)[f.argmax()])
    a, k, glide, wave_ = heard
    f = np.abs(np.fft.rfft(a[:sound.SR]))
    assert set(np.argsort(f)[-2:]) == {440, 660}, "a chord has both its notes"
    on = np.flatnonzero(np.abs(k) > 0.05) / sound.SR
    on = on[np.r_[True, np.diff(on) > 0.1]]
    assert len(on) == 4 and np.abs(on - [0.3, 0.6, 1.2, 2.4]).max() < 0.01, on
    assert pitch(glide[:4000]) > 340 > 260 > pitch(glide[-4000:]) and abs(pitch(wave_) - 300) < 2


@case
def lopsided_and_slide_like_scenes_are_reported():
    from ltk.check import lint_scene
    said = lambda f: " ".join(m for _, m in lint_scene(build(f)))
    line = "This is a line of narration that goes on for a little while."

    def corner(s):
        s.add(Square(2, fill_opacity=1).move_to(LEFT * 4))
        for i in range(6): s.say(line, hold=1)

    def slides(s):
        for i in range(6): s.say(line, FadeIn(Square(2, fill_opacity=1).shift(RIGHT * 3 * (-1) ** i)))

    def evolving(s):
        q = Square(2, fill_opacity=1)
        s.add(q)
        for i in range(6): s.say(line, q.animate.shift(RIGHT * (-1) ** i))
    a, b, c = said(corner), said(slides), said(evolving)
    assert "right half" in a, a
    assert "slides" in b and "half of" not in b, b
    assert "slides" not in c and "half of" not in c, c


@case
def black_frames_and_forgotten_live_things_are_reported():
    from ltk.check import lint_scene
    line = "This is a line of narration that goes on for a little while."

    def late(s):
        for i in range(3): s.say(line)
        s.say(line, FadeIn(Square(2, fill_opacity=1)))

    def forgot(s):
        x = ValueTracker(0)
        q, other = live(lambda: Square(1 + x())), live(lambda: Circle(1 + x()))
        s.play(FadeIn(q))
        s.say(line, x.to(1))

    def guide(s):
        x = ValueTracker(0)
        q = live(lambda: Square(1 + x()))
        tip = live(lambda: Dot(q.get_corner(UR)))
        s.play(FadeIn(tip))
        s.say(line, x.to(1))
    a, b, c = (" ".join(m for _, m in lint_scene(build(f, f.__name__))) for f in (late, forgot, guide))
    assert "black from 0" in a and "never shown" not in a, a
    assert "1 live() thing(s) never shown" in b and "black" not in b, b
    assert "never shown" not in c, c


@case
def hold_comes_after_a_block_and_is_not_an_overrun():
    from ltk.check import lint_scene

    def f(s, late=0.0):
        q = Square(2, fill_opacity=1)
        s.add(q)
        with s.say("Here is a line that says something.", hold=3) as b:
            s.wait(b.t1 - b.t0 + late)
            s.play(q.animate.shift(RIGHT), run_time=0.5)
        s.end = s.t - b.t1
    a, b = build(f), build(lambda s: f(s, 3.0))
    assert abs(a.end - 3.5) < 0.02 and abs(b.end - 6.5) < 0.02, (a.end, b.end)
    said = [" ".join(m for _, m in lint_scene(x)) for x in (a, b)]
    assert "past its last word" not in said[0] and "run 3.5 s past" in said[1], said


@case
def markup_for_the_voice_is_not_shown():
    from ltk.voice import shown
    t = "George [Pólya](Poya) left. [pause 0.6] Then [Cooley](Kooley)'s list."
    assert shown(t) == "George Pólya left. Then Cooley's list.", shown(t)
    assert shown(t, t.index("Cooley")) == "Cooley's list.", shown(t, t.index("Cooley"))


@case
def a_tracker_swings_along_an_arc():
    def f(s):
        z, p, x = ValueTracker(1 + 0j), ValueTracker([2.0, 0.0, 0.0]), ValueTracker(0.0)
        s.play(z.to(1j, path_arc=PI / 2), p.to([0, 2, 5], path_arc=PI / 2), run_time=2, rate_func=linear)
        s.z, s.p = z, p
        try:
            s.play(x.to(1, path_arc=1))
        except TypeError as e:
            assert "complex" in str(e)
        else:
            assert False, "a plain number has no arc"
    s = build(f)
    z, p = s.z.tr["v"], s.p.tr["v"]
    assert abs(z.at(1.0) - np.exp(0.25j * PI)) < 1e-9 and abs(z.at(2.0) - 1j) < 1e-9, (z.at(1.0), z.at(2.0))
    assert np.allclose(p.at(1.0), [2 ** 0.5, 2 ** 0.5, 2.5]) and np.allclose(p.at(2.0), [0, 2, 5]), (p.at(1.0), p.at(2.0))


@case
def dashed_lines_draw_at_every_stage():
    def draw(s):
        d = DashedLine(LEFT * 3, RIGHT * 3)
        s.play(ShowCreation(d), run_time=1.0)
        s.play(Uncreate(d), run_time=1.0)
    s = build(draw)
    ink = [int(frame(s, t, W).astype(int).sum()) for t in (0.0, 1e-9, 1e-5, 0.3, 0.6, 1 - 1e-9, 1.0, 1 + 1e-9, 1.5, 2 - 1e-9)]
    assert ink[0] <= ink[3] < ink[4] < ink[6] and abs(ink[5] - ink[6]) < 0.02 * ink[6], ink


@case
def then_never_moves_back():
    s = Scene()
    with s.say("one two three four five six seven eight") as b:
        b("two")
        s.play(FadeIn(Circle()), run_time=1.0)
        t = s.t
        b.then("three")
        assert s.t == t, "moved back"
        b.then("eight")
        assert s.t > t and abs(s.t - b.time("eight", search_from=0)) < 1e-6
        b("eight")


@case
def every_animation_class_is_covered():
    have = {type(v[0](*_stage())).__name__ for v in ANIMS.values()}
    want = {n for n, c in vars(A).items() if isinstance(c, type) and issubclass(c, A.Anim) and c is not A.Anim and c.__name__ == n}
    assert not want - have, f"no test for {', '.join(sorted(want - have))}"


# ---------------------------------------------------------------- combinations on one timeline
def _overlap(s):
    a = Square(1, color=BLUE, fill_opacity=1).shift(3 * LEFT)
    s.add(a)
    s.wait(0.5)
    s.play(a.animate.shift(2 * RIGHT), a.animate.set_color(RED), Indicate(a))
    s.play(LaggedStart(a.animate.shift(UP), a.animate.rotate(PI / 4), a.animate.scale(2), lag_ratio=0.4))
    s.play(a.animate(run_time=2).shift(RIGHT), Indicate(a, run_time=1), WiggleOutThenIn(a, run_time=0.5))


def _fades(s):
    a = Tex("abc")
    for _ in range(2):
        s.play(FadeIn(a, UP), run_time=0.5)
        s.wait(0.2)
        s.play(FadeOut(a, UP), run_time=0.5)
        s.wait(0.2)
    s.play(Write(a), run_time=0.5)
    s.play(Uncreate(a), run_time=0.5)
    s.play(ShowCreation(a), run_time=0.5)


def _updaters(s):
    dot, x = Dot(LEFT, radius=0.2), ValueTracker(0)
    lab = Tex("p").always.next_to(dot, UP)
    line = live(lambda: Line(ORIGIN, dot.get_center() + UP, color=YELLOW))
    end = live(lambda: Dot(line.get_end(), color=RED, radius=0.15 + 0.05 * x()))
    num = DecimalNumber(x).to_corner(UL)
    s.add(dot, lab, line, end, num, TracedPath(lab, stroke_width=6), TracedPath(dot, tail=0.5))
    s.play(dot.animate.shift(2 * RIGHT), x.to(-2))
    x.set_value(5)
    s.wait(0.5)
    x.set_value(1)
    s.play(dot.animate(path_arc=PI).shift(2 * LEFT))
    lab.clear_updaters()
    s.play(dot.animate.shift(DOWN), x.to(3))
    lab.add_updater(lambda m: m.next_to(dot, RIGHT))
    s.play(line.animate.set_color(GREEN), dot.animate.shift(UP))
    s.wait(0.3)


def _copies(s):
    a = Square(1, color=TEAL, fill_opacity=0.7)
    s.play(FadeIn(a), run_time=0.4)
    with s.say("one two three four five six seven eight") as b:
        b("two")
        s.play(a.animate.shift(3 * RIGHT).rotate(1), run_time=2)
        b("four")
        c = a.copy().set_color(RED)
        s.play(TransformFromCopy(a, c.shift(2 * DOWN)))
        b("six")
        d = a.copy()
        s.add(d.shift(2 * UP))
    s.play(FadeOut(a), c.animate.scale(2))


def _camera(s):
    g = Group(*[Tex(str(i)).shift(2 * i * RIGHT) for i in range(-3, 4)])
    fixed = Tex(R"\text{title}").to_edge(UP).fix_in_frame()
    s.add(g, fixed)
    s.play(s.frame.animate.scale(0.5).move_to(g[1]))
    s.wait(0.5)
    s.play(s.frame.animate.shift(2 * RIGHT))
    s.play(s.frame.animate.reset())
    s.wait(0.3)


def _graphs(s):
    ax, k = Axes((-3, 3), (-2, 2), width=6, height=4), ValueTracker(1)
    g = live(lambda: ax.get_graph(lambda x: np.tan(k() * x)))
    area = live(lambda: ax.get_area(g, (0, k()), color=RED))
    s.play(ShowCreation(ax), run_time=0.5)
    s.add(area, g)
    s.play(k.to(0.4))
    s.play(ax.animate.shift(RIGHT).scale(0.6), k.to(1.2))
    s.wait(0.5)


def _mixed(s):
    a, b, sel = Square(1).shift(LEFT), Circle(1).shift(RIGHT), ValueTracker(0)
    s.add(live(lambda: a if sel() < 0.5 else b))
    s.play(a.animate.shift(UP))
    s.wait(0.2)
    sel.set_value(1)
    s.play(b.animate.shift(DOWN))
    s.add(live(lambda: Square(0.5).shift(2 * UP).rotate(now())), Shader("return half4(p.x, p.y, 0, 1);", height=1).shift(2 * DOWN))
    s.wait(0.5)


def _structure(s):
    eq = Tex("a = b")
    box = live(lambda: SurroundingRectangle(eq["b"], buff=0.1))
    g = Group(Dot(3 * LEFT))
    around = live(lambda: SurroundingRectangle(g))
    s.add(eq, box, g, around)
    s.wait(0.3)
    s.play(Transform(eq, Tex(R"a + 1 = \frac{b}{2}").shift(DOWN)))
    d = Dot(3 * LEFT + 2 * UP)
    g.add(d)
    s.play(FadeIn(d))
    g.remove(d)
    s.wait(0.3)
    eq.become(Tex("b + b"))
    s.wait(0.3)


def _crowd(s):
    g = Group(*[Tex(c).shift((k % 10 - 4.5) * RIGHT + (k // 10 - 1) * UP) for k, c in enumerate("abcdefghijklmnopqrstuvwxyzabcd")])
    s.play(FadeIn(g, lag_ratio=0.1), run_time=0.5)
    s.wait(0.2)
    s.play(Dim(g[3:9]), g[20].animate.scale(3).set_color(RED), run_time=0.5)
    g[20].set_z_index(5)
    s.add(Square(3, color=BLUE, fill_opacity=0.5))
    s.wait(0.2)
    g[25].set_z_index(9)
    s.play(Undim(g[3:9]), g[::2].animate.shift(0.5 * UP), s.frame.animate.shift(RIGHT), run_time=0.5)
    s.bring_to_back(g[20])
    s.wait(0.2)
    s.remove(g[10:14])
    s.wait(0.2)
    s.clear(keep=g[:3])
    s.wait(0.2)


SCENES = dict(crowd=_crowd, overlap=_overlap, fades=_fades, updaters=_updaters, copies=_copies, camera=_camera, graphs=_graphs, mixed=_mixed, structure=_structure)
table("pure", {k: (lambda f=f: pure(build(f), 40)) for k, f in SCENES.items()})


def _prefix(f):
    """Cut the scene off after its k-th action: the frames up to there must not change when the rest is added."""
    def run():
        class Stop(Exception):
            pass

        def cut(k):
            def g(s):
                n = [0]

                def wrap(old):
                    def new(*a, **kw):
                        r = old(*a, **kw)
                        n[0] += 1
                        if n[0] == k:
                            raise Stop
                        return r
                    return new
                s.play, s.wait = wrap(s.play), wrap(s.wait)
                try:
                    f(s)
                    raise_done.append(1)
                except Stop:
                    pass
            return g
        raise_done = []
        full = build(f)
        for k in range(1, 12):
            part = build(cut(k))
            if raise_done:
                break
            for t in np.linspace(0, part.duration - 0.02, 5):
                same(shot(part, t), shot(full, t), f"what comes after action {k} (t={part.duration:.2f}) changes t={t:.2f}")
    return run


table("no_leak", {k: _prefix(f) for k, f in SCENES.items() if k != "copies"})


@case
def static_frames_are_skipped():
    def f(s):
        s.add(Tex("still"), live(lambda: Dot(UP)))
        s.wait(1)
        s.play(FadeIn(Square()))
        s.wait(1)
    sc, p = build(f), Painter(W, H)
    n = sum(grab(p, sc, i / 30)[0] for i in range(90))
    assert 28 <= n <= 34, f"{n} of 90 frames drawn; about 31 change"


@case
def fadeout_wins_over_other_animations():
    for flip in (0, 1):
        def f(s):
            a = Square(2, fill_opacity=1)
            s.add(a)
            acts = [FadeOut(a), a.animate.shift(UP)]
            s.play(*(acts[::-1] if flip else acts))
            s.wait(1)
        assert shot(build(f), 1.5).max() == 0, "still on screen after FadeOut + .animate in one play"


def _midway(first, then):
    """An animation that starts while another on the same mob is halfway picks up from there."""
    def run():
        def f(s, go=True):
            a, b, g, e = _stage()
            s.add(b)
            s.play(first(a, g))
            s.wait(1.5)
            if go:
                s.t = 0.5
                s.play(then(a, g))
        sc, plain = build(f), build(lambda s: f(s, False))
        same(shot(sc, 0.49), shot(plain, 0.49), "changes the past")
        d = drift(shot(plain, 0.5), shot(sc, 0.5001))
        assert d < 0.35, f"jumps when it starts (mean change {d:.2f})"
        pure(sc, 20)
    return run


_FIRST = dict(shift=lambda a, g: [m.animate.shift(2 * DOWN) for m in (a, g)], fade=lambda a, g: [FadeIn(m, UP) for m in (a, g)],
              grow=lambda a, g: [GrowFromCenter(m) for m in (a, g)])
_THEN = dict(animate=lambda a, g: a.animate.set_color(RED).shift(RIGHT), fadeout=lambda a, g: FadeOut(g, UP), dim=lambda a, g: Dim(a, g),
             transform=lambda a, g: Transform(a, Circle()), replacement=lambda a, g: ReplacementTransform(g, Square().shift(UP)),
             fadetransform=lambda a, g: FadeTransform(a, Tex("abc")), indicate=lambda a, g: Indicate(a), wiggle=lambda a, g: WiggleOutThenIn(g))
table("midway", {f"{t} during {f}": _midway(_FIRST[f], _THEN[t]) for f in _FIRST for t in _THEN})


@case(known="tracks are written forward in time; going back needs the later animation recomputed")
def writing_an_earlier_animation_after_a_later_one():
    def f(s):
        a = T["a"] = Dot()
        s.add(a)
        s.t = 2
        s.play(a.animate.shift(RIGHT))
        s.t = 1
        s.play(a.animate.shift(UP), run_time=0.5)
        s.wait(3)
    T = {}
    build(f)
    near(T["a"].tr["m"].at(4)[4:], T["a"].get_center()[:2], 1e-9, "where it ends up")


@case
def coming_back_during_the_exit():
    def f(s):
        a = T["a"] = Square(2, fill_opacity=1)
        s.add(a)
        s.wait(0.5)
        s.play(FadeOut(a, DOWN), run_time=2)
        s.t = 1.5
        s.play(FadeIn(a), run_time=0.5)
        s.wait(2)
    T = {}
    sc = build(f)
    end = build(lambda s: (s.add(Square(2, fill_opacity=1)), s.wait(1)))
    for t in (2.1, 2.49, 2.51, 3.5):
        same(shot(sc, t), shot(end, 0.5), f"back on screen at t={t}")
    near([T["a"].tr["fade"].at(t) for t in (1.4999, 1.5)], [0.5, 0], 1e-2)
    pure(sc, 30)


@case
def fix_in_frame_starts_when_it_is_called():
    def f(s, fix=True):
        a = Square(1, fill_opacity=1).shift(2 * RIGHT)
        s.add(a)
        s.frame.shift(RIGHT)
        s.wait(1)
        if fix:
            a.fix_in_frame()
        s.wait(1)
    sc, old = build(f), build(lambda s: f(s, False))
    same(shot(sc, 0.5), shot(old, 0.5), "before the call")
    assert far(shot(sc, 1.5), shot(old, 1.5)) > 100, "fix_in_frame did nothing"
    pure(sc, 12)


@case
def mistyped_options_are_errors():
    a = Dot()
    for f in (lambda: a.animate(run_tme=2), lambda: LaggedStart(FadeIn(a), run_tme=2), lambda: FadeIn(a, run_tme=2), lambda: Circle(colour=RED)):
        raises(TypeError, f)
    x = Dot()
    build(lambda s: s.play(LaggedStart(x.animate.shift(RIGHT)), rate_func=linear))
    near(x.tr["m"].at(0.25)[4], 0.25, 1e-9, "play(rate_func=) reaches inside groups")


@case
def emphasis_rides_on_motion():
    def f(s):
        a = T["a"] = Dot(3 * LEFT, radius=0.3)
        s.add(a)
        s.play(a.animate(run_time=2, rate_func=linear).shift(4 * RIGHT), Indicate(a))
    T = {}
    build(f)
    xs = [T["a"].tr["m"].at(t)[4] for t in np.linspace(0, 2, 41)]
    assert max(abs(np.diff(xs))) < 0.45, f"jumps while moving: {np.round(xs, 2)}"
    near(xs[-1], 1)


@case
def time_span_in_lagged_start():
    def f(s):
        a, b = T["m"] = Dot(LEFT), Dot(RIGHT)
        s.add(a, b)
        s.play(LaggedStart(a.animate.shift(UP), b.animate(time_span=(1, 2)).shift(UP), lag_ratio=0))
    T = {}
    sc = build(f)
    near(sc.duration, 2)
    near([T["m"][1].tr["m"].at(t)[5] for t in (0.9, 1.5, 2)], [0, 0.5, 1], 1e-6, "b over (1, 2)")


@case
def run_times():
    def end(*a, **k):
        return build(lambda s: s.play(*a, **k)).duration
    near(end(FadeIn(Dot())), 1)
    near(end(FadeIn(Dot(), run_time=2)), 2)
    near(end(FadeIn(Dot(), run_time=2), run_time=3), 3)
    near(end(FadeIn(Dot(), time_span=(1, 1.5))), 1.5)
    near(end(LaggedStart(FadeIn(Dot()), FadeIn(Dot()), lag_ratio=0.5)), 1.5)
    near(end(Succession(FadeIn(Dot()), FadeIn(Dot(), run_time=2))), 3)
    near(end(ValueTracker(0).to(1, run_time=4)), 4)
    near(end(ValueTracker(0).to(1), run_time=2), 2)
    long = Tex("a+b+c+d+e+f+g+h+i+j")
    near(end(Write(long)), 2)
    near(end(LaggedStart(Write(long.copy()))), 2)


@case
def animate_is_the_same_as_doing_it():
    def f(s):
        a, b = Tex("abc"), Tex("abc")
        s.add(a)
        s.wait(0.1)
        s.play(a.animate.rotate(1).shift(UP).scale(1.5).set_color(RED).set_opacity(0.5).next_to(ORIGIN, DOWN).set_width(3))
        b.rotate(1).shift(UP).scale(1.5).set_color(RED).set_opacity(0.5).next_to(ORIGIN, DOWN).set_width(3)
        for x, y in zip(a.leaves(), b.leaves()):
            near(x.s["m"], y.s["m"], 1e-9)
            near(x.s["fill"], y.s["fill"])
            near(x.s["op"], y.s["op"])
    build(f)


@case
def rotation_keeps_its_size():
    def f(s):
        a = T["a"] = Line(ORIGIN, RIGHT)
        s.add(a)
        s.play(a.animate.rotate(PI, about_point=ORIGIN).shift(UP))
    T = {}
    build(f)
    for t in np.linspace(0, 1, 11):
        m = T["a"].tr["m"].at(t)
        near(math.hypot(m[0], m[2]), 1, 1e-9, f"length at t={t:.1f}")


@case
def restore_brings_back_everything():
    def f(s):
        a = Square(1, color=BLUE)
        s.add(a)
        a.save_state()
        s.play(a.animate.shift(RIGHT).set_color(RED).set_opacity(0.3))
        s.play(Transform(a, Circle(2)))
        s.play(Restore(a))
        near(a.get_center(), ORIGIN)
        near([a.get_width(), a.leaves()[0].get("op")], [1, 1], 1e-3)
        e = Tex("x")
        e.save_state()
        s.play(Transform(e, Tex("a + b")))
        s.play(Restore(e))
        assert len(e.leaves()) == 1, f"{len(e.leaves())} glyphs after Restore"
        a.save_state()
        c = a.copy()
        c.shift(UP)
        c.restore()
        near(c.get_center(), a.get_center(), 1e-9, "a copy restores itself")
        s.wait(0.2)
    pure(build(f), 20)


@case
def transform_then_parts():
    def f(s):
        e = Tex("x")
        s.add(e)
        s.play(Transform(e, Tex("x + y").shift(UP)))
        assert e["y"][0].leaves()[0].staged(), "e['y'] isn't what's on screen"
        s.play(e["y"].animate.set_color(RED))
        s.wait(0.2)
    assert (shot(build(f), 2.1)[:, :, 0].astype(int) - shot(build(f), 2.1)[:, :, 1] > 60).any(), "y didn't turn red"


@case
def module_level_mob_in_two_scenes_is_an_error():
    d = Dot()
    build(lambda s: s.add(d), "first")
    raises(ValueError, lambda: build(lambda s: s.add(d)), "first", "copy")
    x = ValueTracker(0)
    build(lambda s: s.play(x.to(1)), "first")
    raises(ValueError, lambda: build(lambda s: s.play(x.to(2))), "first")


@case
def live_follows_the_loop_variable_and_other_lives():
    def f(s):
        x = ValueTracker(1)
        ls = [live(lambda: Dot((k * x(), 0, 0))) for k in range(3)]
        tip = live(lambda: Dot(ls[2].get_center() + UP))
        arrow = live(lambda: Arrow(ORIGIN, (x(), x(), 0), buff=0))
        s.add(*ls, tip, arrow)
        near([m.get_x() for m in ls], [0, 1, 2])
        x.set_value(2)
        near([m.get_x() for m in ls], [0, 2, 4])
        near(tip.get_center(), (4, 1, 0))
        near(arrow.get_end(), (2, 2, 0), 1e-6, "tip of a live arrow")
        arrow.shift(UP)
        near(arrow.get_end(), (2, 3, 0), 1e-6, "tip of a live arrow that was moved")
        near(arrow.get_start(), (0, 1, 0), 1e-6)
        near(arrow.copy().get_center(), arrow.get_center(), 1e-6, "copy of a moved live")
        s.wait(1)
    build(f)
    raises(ValueError, lambda: build(lambda s: (d := Dot(), live(lambda: d.shift(UP)))), "already exists")
    raises(TypeError, lambda: live(lambda: 3), "returns a mob")


@case
def become_in_place_and_not():
    def f(s):
        a = Square(2, fill_opacity=1)
        s.add(a)
        s.wait(1)
        a.become(Tex("ab"))
        s.wait(1)
    sc = build(f)
    assert shot(sc, 0.5)[H // 2, W // 2].max() > 200, "the square vanished from the past"
    raises(ValueError, lambda: build(lambda s: s.play(Square().animate.become(Tex("ab")))), "Transform")


# ---------------------------------------------------------------- API.md
@case
def every_name_in_the_api_exists():
    txt = open(os.path.join(ROOT, "plugin/skills/ltk/API.md")).read()
    code = " ".join(re.findall(r"`([^`]+)`", re.sub(r"```.*?```", lambda m: "`" + m[0].replace("`", " ") + "`", txt, flags=re.S)))
    code = re.sub(r'R?"[^"]*"|#[^\n]*|\S*\$\S*', " ", code)
    names = set(re.findall(r"(?<![\w.\\])([A-Z][A-Za-z]+)\b", code)) - {"R", "X", "Y", "TITLE", "None", "True", "False", "For", "Positions", "Cooley", "Kooley"}
    missing = [n for n in sorted(names) if not hasattr(ltk, n) and not re.fullmatch(r"[A-Z]_?[A-E]?", n)]
    assert not missing, f"not exported: {missing}"
    ax = Axes()
    pool = [ax, ComplexPlane(), NumberLine((0, 10), width=8), BarChart([1]), Matrix([[1]]), Cells([1]), Tex("x"), ax.get_graph(np.sin), Scene("x"), Scene("x").frame, np]
    pool += [Scene("y").say("one"), Space(), StreamLines(lambda x, y: (1, 0), x_range=(0, 1), y_range=(0, 1))] + [c for c in vars(ltk).values() if isinstance(c, type)]
    CLOCK.scene = None
    meths = set(re.findall(r"(?<=[\w)\]])\.([a-z]\w+)|`\.([a-z]\w+)", "`" + "` `".join(re.findall(r"`([^`]+)`", txt.replace("```", "")))))
    meths = {a or b for a, b in meths} - {"py", "mp4", "vtt", "json", "jpg", "png", "md", "target"}
    gone = [n for n in sorted(meths) if not any(hasattr(o, n) for o in pool)]
    assert not gone, f"no such method: {gone}"


@case
def every_name_in_the_other_guides_exists():
    import ltk.recipes as recipes
    known = set(dir(ltk)) | {"Z"}
    for n in ("fields", "maps", "play", "space", "craft", "SKILL"):
        txt = open(os.path.join(ROOT, f"plugin/skills/ltk/{n}.md")).read()
        code = " ".join(re.findall(r"`([^`]+)`", re.sub(r"```.*?```", lambda m: "`" + m[0].replace("`", " ") + "`", txt, flags=re.S)))
        calls = set(re.findall(r"(?<![\w.])([A-Za-z_]\w+)\(", re.sub(r'R?"[^"]*"|#[^\n]*', " ", code)))
        gone = [c for c in sorted(calls) if c[0].isupper() and c not in known]
        assert not gone, f"{n}.md: not exported: {gone}"
        for r in re.findall(r"`(?:ltk recipe )?([a-z]+(?:_[a-z]+){2,})`", txt):
            assert hasattr(recipes, r) or r in txt.split("```python")[-1], f"{n}.md: no recipe {r}"


def _opts(s):
    for c in (Line, DashedLine, Circle, Dot, Ellipse, Arc, Sector, Annulus, Square, Rectangle, RoundedRectangle, RegularPolygon, Triangle):
        m = c(color=RED, stroke_width=(0, 3, 0), fill_opacity=0.5, fill_color=BLUE, opacity=0.5)
        assert m.leaves()[0].s["op"] == 0.5 and hexof(m.leaves()[0].s["fill"]) == BLUE.lower(), c.__name__
        s.add(m)
    a, b = Dot(2 * LEFT), Square().shift(2 * RIGHT)
    s.add(Arrow(a, b, buff=0.1, path_arc=1), DoubleArrow(a, b), Vector(UP), GlowDot(UP, color=RED), Polyline([(0, 0), (1, 1), (2, 0)], smooth=True),
          Polygon((0, 0), (1, 0), (0, 1)), ParametricCurve(lambda t: (t, t * t), (0, 1)), SurroundingRectangle(b, buff=.1), BackgroundRectangle(b),
          Underline(b), Cross(b), Checkmark(), Exmark(), DotCloud(np.random.rand(50, 2)), Brace(b, DOWN).get_tex("n"), Brace(b, LEFT).get_text("hi"))
    g = Square(1).get_grid(8, 8, height=6, group_by_rows=True)
    assert len(g) == 8 and len(g[0]) == 8
    near(g.get_height(), 6)
    s.add(VectorField(lambda x, y: (y, -x), (-2, 2, 1), (-2, 2, 1)), Image(np.zeros((4, 4, 3), np.uint8)),
          Heatmap(lambda X, Y: X * Y, Axes((0, 1), (0, 1), width=2, height=2)), Title("Hi"), Integer(ValueTracker(3)))
    line = Line(a, b)
    near(line.get_start()[0], a.get_right()[0], 1e-6, "a line between mobs starts at the edge")
    m = Matrix([[1, 2], [3, 4]])
    assert len(m.elements) == 4 and len(m.rows) == 2 and len(m.cols[0]) == 2 and len(m.brackets) == 2
    s.add(m)
    n = m.copy()
    n.rows[0].set_color(RED)
    assert m.rows[0].get_color() != n.elements[0].get_color(), "a copied matrix's rows are the original's"
    ch = BarChart([1, 2, 3], labels=["a", "b", "c"])
    s.play(ch.animate.set_values([3, 2, -1]))
    near(ch.bars[0].get_height() / ch.bars[1].get_height(), 1.5)
    s.wait(0.1)


@case
def shapes_and_options():
    sc = build(_opts)
    frame(sc, sc.duration - 0.05, W)


@case
def placing():
    sq, d = Square(2), Dot()
    near(d.next_to(sq, DOWN, buff=.25, aligned_edge=LEFT).get_corner(UL), (-1, -1.25, 0))
    near(sq.copy().to_edge(UP).get_top(), (0, 3.5, 0))
    near(sq.copy().to_corner(UL).get_corner(UL), (-FRAME_WIDTH / 2 + 0.5, 3.5, 0))
    near(sq.copy().align_to((5, 5, 0), RIGHT).get_right(), (5, 0, 0))
    g = Group(Square(1), Square(2), Square(1)).arrange(DOWN, buff=.5, aligned_edge=LEFT)
    near([m.get_left()[0] for m in g], [-1] * 3)
    near(g.get_center(), ORIGIN)
    near(sq.copy().fit(1, 5).get_width(), 1)
    near(sq.copy().fit(9, 9).get_width(), 2)
    near(sq.copy().set_x(3).set_y(1).get_center(), (3, 1, 0))
    near(d.copy().match_x(sq).get_x(), 0)
    near(Dot((9, 9, 0)).shift_onto_screen().get_top()[1], 3.75)
    near(Square(1).surround(sq, buff=0.5).get_width(), 3)
    near(Rectangle(4, 2).replace(sq).get_width(), 2)
    near(Group(*[Square(1) for _ in range(6)]).arrange_in_grid(2, 3, buff=0).get_width(), 3)
    near(Line(ORIGIN, RIGHT).put_start_and_end_on(UP, 2 * UP).get_end(), (0, 2, 0))


# ---------------------------------------------------------------- coordinates, graphs, numbers, formulas
@case
def coordinates_follow_the_axes():
    def f(s):
        for ax in (Axes((-1, 5), (-2, 3), width=6, height=3, x_label="t"), NumberPlane((-3, 3), (-2, 2)), Axes((2, 6), (10, 20), width=5, height=4)):
            def check(what):
                u, v = np.linspace(*ax.x_range[:2], 4), np.linspace(*ax.y_range[:2], 4)
                for x, y in zip(u, v):
                    near(ax.p2c(ax.c2p(x, y)), (x, y), 1e-6, f"p2c(c2p) {what}")
                near(ax.c2p(u, v)[2], ax.c2p(u[2], v[2]), 1e-9, "arrays")
                near(ax.x_axis.n2p(u[1]), ax.c2p(u[1], min(max(0, ax.y_range[0]), ax.y_range[1])), 1e-6, f"x axis {what}")
                near(ax.y_axis.n2p(v[1]), ax.c2p(min(max(0, ax.x_range[0]), ax.x_range[1]), v[1]), 1e-6, f"y axis {what}")
            check("as made")
            ax.shift(UP).scale(0.5).rotate(0.3).to_edge(LEFT)
            check("after shift, scale, rotate")
            ax = ax.copy().shift(RIGHT)
            check("of a copy")
            s.add(ax)
            s.play(ax.animate.scale(1.5).shift(DOWN))
            check("after .animate")
            dot = live(lambda: Dot(ax.c2p(ax.x_range[0], ax.y_range[0])))
            s.add(dot)
            s.play(ax.animate.shift(RIGHT))
            CLOCK.t, CLOCK.scene = s.t - 0.5, s
            near(dot.get_center(), ax.c2p(ax.x_range[0], ax.y_range[0]), 1e-6, "live halfway")
            CLOCK.t = None
            near(dot.get_center(), ax.c2p(ax.x_range[0], ax.y_range[0]), 1e-6, "live")
            s.clear()
    build(f)
    pl = ComplexPlane((-3, 3), (-2, 2)).scale(0.5)
    near([pl.p2n(pl.n2p(1 + 2j)).real, pl.p2n(pl.n2p(1 + 2j)).imag], [1, 2])


def _runs(g):
    return [p for p, _ in g.leaves()[0].s["geom"].contours()]


@case
def graphs_are_cut_at_poles_and_limits():
    ax = Axes((-5, 5), (-3, 3))
    y = lambda g: np.array([ax.p2c(np.append(q, 0) + np.append(g.leaves()[0].s["m"][4:], 0))[1] for p in _runs(g) for q in p])
    for name, f, n in (("tan", np.tan, 3), ("1/x", lambda x: 1 / x, 2), ("1/x^2", lambda x: 1 / x ** 2, 2), ("exp", np.exp, 1), ("sin", np.sin, 1),
                       ("steep", lambda x: 1e4 * x, 1), ("scalar only", lambda x: math.sin(x) if x > 0 else 0, 1), ("constant", lambda x: 2, 1),
                       ("sqrt", np.sqrt, 1), ("cubic", lambda x: x ** 3 - 4 * x, 3)):
        g = ax.get_graph(f)
        ys = y(g)
        assert ys.min() >= -3.001 and ys.max() <= 3.001, f"{name} leaves the axes: {ys.min():.2f}..{ys.max():.2f}"
        assert len(_runs(g)) == n, f"{name}: {len(_runs(g))} pieces, expected {n}"
    near([y(ax.get_graph(lambda x: 100 * x)).min(), y(ax.get_graph(lambda x: 100 * x)).max()], [-3, 3], 1e-3, "reaches the limits")
    sc = build(lambda s: (s.add(ax.get_graph(lambda x: 100 + 0 * x)), s.wait(1)))
    assert shot(sc, 0.5).max() == 0, "a graph entirely off the axes shows something"
    assert y(ax.get_graph(lambda x: x ** 2, clip=False)).max() > 20
    g = ax.get_graph(lambda x: x ** 2 / 4, x_range=(0, 2))
    near(ax.p2c(ax.i2gp(2, g)), (2, 1))
    near(ax.slope(2, g), 1, 1e-5)
    near(ax.get_v_line(ax.c2p(2, 1)).get_start(), ax.c2p(2, 0))
    near(ax.get_h_line(ax.c2p(2, 1)).get_start(), ax.c2p(0, 1))
    near(ax.get_v_line_to_graph(2, g).get_end(), ax.c2p(2, 1))
    assert len(ax.get_riemann_rectangles(g, dx=0.5)) == 4
    ax.get_area(g, (0, 1), color=RED, opacity=0.5), ax.get_tangent_line(1, g), ax.get_graph_label(g, "f(x)"), ax.add_coordinate_labels()
    ax.x_axis.add_numbers({PI: R"\pi"}), ax.get_parametric_curve(lambda t: (t, t), (0, 1))


@case
def numbers():
    txt = lambda m: "".join(g.char for g in (m.now() if isinstance(m, Live) else m).leaves()).replace("\u2212", "-")
    for v, k, want in ((3.14159, {}, "3.14"), (-0.001, {}, "0.00"), (-1.5, dict(num_decimal_places=1), "-1.5"), (12345.678, {}, "12,345.68"),
                       (2, dict(include_sign=True), "+2.00"), (50, dict(unit="%", num_decimal_places=0), "50%")):
        assert txt(DecimalNumber(v, **k)) == want, f"{v} shows as {txt(DecimalNumber(v, **k))}, not {want}"
    x = ValueTracker(2)
    d, i = DecimalNumber(x), Integer(lambda: x() * 2)
    for v, want, two in ((-2, "-2.00", "-4"), (0, "0.00", "0"), (-0.004, "0.00", "0"), (1.6, "1.60", "3")):
        x.set_value(v)
        assert (txt(d), txt(i)) == (want, two), f"{v}: {txt(d)} and {txt(i)}, not {want} and {two}"


@case
def formula_parts():
    e = Tex(R"\frac{d}{dt} e^{st} = s e^{st}")
    assert len(e["e^{st}"]) == 2 and len(e["s"]) == 3 and len(e["e^{st}"][0].leaves()) == 3
    raises(ValueError, lambda: e["q"], "q", "s")
    t = Text("flip it, with $x^2$ inside", wrap=6)
    assert len(t["with"][0].leaves()) == 4 and len(t["$x^2$"]) == 1
    near(Tex("x").get_center(), ORIGIN)
    c = Tex("x + y", t2c={"x": RED})
    assert hexof(c["x"][0].leaves()[0].s["fill"]) == RED.lower()
    d = c.copy()
    d["y"].set_color(BLUE)
    assert hexof(c["y"][0].leaves()[0].s["fill"]) == "#ffffff", "coloring a copy's part colored the original"
    raises(TypeError, lambda: Tex("x", colour=RED), "colour")


# ---------------------------------------------------------------- narration
@case
def cues():
    s = Scene("c", voice.estimate)
    b = s.say("The even-odd rule: flip it, slide it, then flip it again \u2014 don't stop. x squared!")
    w = b.clip.words
    at = lambda i: max(b.t0, b.t0 + w[i].start - 0.12)
    ws = [x.text.lower().strip(".,:!") for x in w]
    i1, i2 = [i for i, x in enumerate(ws) if x == "flip"]
    near(b.time("flip"), at(i1), 1e-9, "first flip")
    near(b.time("flip"), at(i2), 1e-9, "second flip")
    b.last = -1
    near(b.time("Flip it, slide"), at(i1), 1e-9, "punctuation and case")
    for p in ("even-odd", "even odd", "even-odd rule"):
        b.last = -1
        near(b.time(p), at(1), 1e-9, p)
    b.last = -1
    near(b.time("don't stop"), at(ws.index("don't")), 1e-9)
    near([b.time("^"), b.time("$"), b.time(1.5)], [b.t0, b.t1, b.t0 + 1.5])
    raises(CueError, lambda: b.time("jump"), "jump", "flip it")
    CLOCK.scene = None


@case
def cue_ranges():
    T = {}

    def f(s):
        x = T["x"] = ValueTracker(0)
        T["b"] = s.say("It grows and grows, and then it settles down.", {"grows -> settles": x.to(1), "^": FadeIn(Dot())})
        near(s.t, T["b"].t1 + 0.3)
    build(f)
    g, b = T["x"].tr["v"].segs[0], T["b"]
    b.last = -1
    near([g.t0, g.t1], [b.time("grows"), b.time("settles", end=True, search_from=0)])
    raises(CueError, lambda: build(lambda s: s.say("one two three", {"three -> one": FadeIn(Dot())})), "before")

    def block(s):
        with s.say("First, the second, and the third thing.") as b:
            b("second")
            near(s.t, max(0, b.t0 + b.clip.words[2].start - 0.12))
            s.play(FadeIn(Dot()), run_time=b.to("third"))
            near(s.t, b.t0 + next(w for w in b.clip.words if w.text.startswith("third")).end)
        assert s.t >= b.t1
        box = Square()
        s.say("Now look there.", box.animate.shift(2 * RIGHT), {"there": lambda: FadeIn(T.setdefault("lab", Dot()).next_to(box, UP))})
        near(T["lab"].get_x(), 2)
    build(block)


# ---------------------------------------------------------------- video files, errors, cache
HEAD = "from ltk import *\n"


class Dir:
    def __enter__(self):
        self.t = tempfile.TemporaryDirectory(prefix="ltk-test-")
        self.d = self.t.name
        return self

    def __exit__(self, *a): self.t.cleanup()

    def put(self, name, text):
        p = os.path.join(self.d, name)
        open(p, "w").write(text)
        return p

    def load(self, text, speak=voice.estimate, **k): return load(self.put("v.py", text), speak=speak, **k)


@case
def errors_point_at_the_line():
    with Dir() as d:
        bad = {
            '    s.say("hello there", {"bye": FadeIn(Dot())})': "bye",
            '    s.play(Tex("x")["y"].animate.shift(UP))': "y",
            '    s.play(Dot().animate.shfit(UP))': "shift",
            '    s.add(3)': "int",
            '    s.play(FadeIn(Dot(), shfit=UP))': "shfit",
            '    x = Dot().shft(UP)': "shift",
            '    s.add(live(lambda: Line(nope(), UP)))': "nope",
        }
        for line, word in bad.items():
            v = d.load(HEAD + "@scene\ndef a(s):\n    s.wait(1)\n" + line + "\n    s.wait(1)\n")
            assert v.errors and v.errors[0].line == 5 and word in str(v.errors[0]), f"{line.strip()}: {v.errors and v.errors[0]}"
        e = raises(SceneError, lambda: d.load(HEAD + "x = (  # scene\n"))
        assert "v.py:2" in e or "v.py:3" in e, e
        d.put("helper_err.py", HEAD + "def go():\n    return Dot().nope()\n")
        v = d.load(HEAD + "import helper_err\n@scene\ndef a(s):\n    helper_err.go()\n")
        assert "helper_err.py" in v.errors[0].path and v.errors[0].line == 3, f"{v.errors[0].path}:{v.errors[0].line}"


BASE = HEAD + '''import random
from helper_mod import size
K = 1.0
UNUSED = 5
colors({"x": BLUE})

def shape():
    return Square(K)

@scene
def one(s):
    s.add(shape(), Tex("x"))
    s.say("Hello there.")

@scene
def two(s):
    s.add(Circle(size), Dot((random.random(), np.random.rand(), 0)))
    s.say("Good bye.")

@scene
def three(s):
    s.wait(0.31)
'''


@case
def cache_keys_change_exactly_when_they_should():
    keys = lambda v: {s.name: s.key for s in v.scenes}
    with Dir() as d:
        d.put("helper_mod.py", "size = 1.0\n")
        k0 = keys(d.load(BASE))
        assert len(set(k0.values())) == 3
        assert keys(d.load(BASE)) == k0, "loading twice gives other keys"

        def changed(text, helper="size = 1.0\n", **k):
            d.put("helper_mod.py", helper)
            k1 = keys(d.load(text, **k))
            return {n for n in k1 if k1[n] != k0.get(n)}
        for what, text, want in (
                ("a scene", BASE.replace("0.31", "0.32"), {"three"}),
                ("a constant", BASE.replace("K = 1.0", "K = 2.0"), {"one"}),
                ("a helper function", BASE.replace("Square(K)", "Square(2 * K)"), {"one"}),
                ("the narration", BASE.replace("Good bye", "Good bye now"), {"two"}),
                ("colors", BASE.replace('"x": BLUE', '"x": RED'), {"one", "two", "three"}),
                ("an unused constant", BASE.replace("UNUSED = 5", "UNUSED = 6"), set()),
                ("a comment", BASE.replace("K = 1.0", "# note\n\nK = 1.0"), set()),
                ("a new scene", BASE + "\n\n@scene\ndef four(s):\n    s.wait(1)\n", {"four"})):
            got = changed(text)
            assert got == want, f"{what} changed: re-renders {sorted(got)}, expected {sorted(want)}"
        assert changed(BASE, "size = 2.0\n") == {"one", "two", "three"}, "a sibling file changed"
        slow = lambda text, **k: voice.estimate(text, speed=0.9)
        assert changed(BASE, speak=slow) == {"one", "two"}, "the voice clips changed"

        def nudged(text, **k):
            c = voice.estimate(text)
            c.words[-1].start -= 0.05
            return c
        assert changed(BASE, speak=nudged) == {"one", "two"}, "only a word's time changed"


@case
def a_scene_alone_is_the_same_scene():
    with Dir() as d:
        d.put("helper_mod.py", "size = 1.0\n")
        text = BASE.replace('    s.add(shape()', '    colors({"x": RED}); random.random(); np.random.rand(3)\n    s.add(shape()') \
            .replace("s.wait(0.31)", 's.add(Tex("x")); s.wait(0.31)')
        full = d.load(text)
        for i, n in enumerate(("one", "two", "three")):
            alone = d.load(text, only=[n]).scenes[0]
            same(shot(alone, 0.2), shot(full.scenes[i], 0.2), n)
            assert alone.key == full.scenes[i].key, n
        v = d.load(HEAD + "@scene\ndef a(s): s.wait(1)\n@scene\ndef a(s): s.wait(2)\n")
        assert len({s.name for s in v.scenes}) == 2, "two scenes with one name"


# ---------------------------------------------------------------- the mp4
def _beep(d, text, **k):
    """A clip whose sound is silent but for a click at 0.5 s."""
    x = np.zeros(int(1.0 * 24000), np.int16)
    i = int(0.5 * 24000)
    x[i:i + 480] = 20000
    p = os.path.join(d, f"{abs(hash(text))}.wav")
    with wavfile.open(p, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(24000), w.writeframes(x.tobytes())
    return voice.Clip(text, p, 1.0, [voice.Word(text, 0.5, 0.9, 0, len(text))], False)


MOVIE = HEAD + '''
def go(s, wait, line):
    box = Square(6, color=WHITE, fill_opacity=1)
    s.wait(wait)
    b = s.say(line)
    s.t = b.t0 + 0.5
    s.add(box); s.wait(0.2); s.remove(box)
    s.t = b.t1 + 0.4

@scene(title="First")
def a(s): go(s, 0.517, "one")
@scene
def b(s): go(s, 0.233, "two")
@scene
def c(s): go(s, 0.391, "three")
'''


@case
def the_mp4():
    import av
    import ltk.render as R
    R._engine = lambda: "test"  # or someone editing ltk/ during the run invalidates the cache
    with Dir() as d:
        v = d.load(MOVIE, speak=lambda text, **k: _beep(d.d, text))
        assert not v.errors, v.errors[0]
        out = os.path.join(d.d, "v.mp4")
        for fps, h in ((30, 90), (60, 180)):
            os.environ["LTK_X264"] = "" if fps == 30 else "1"
            st = render(v, out, fps=fps, height=h)
            assert all(x[1] for x in st["scenes"])
            c = av.open(out)
            vs, au = c.streams.video[0], c.streams.audio[0]
            assert float(vs.average_rate) == fps, f"{vs.average_rate} fps"
            assert (vs.codec_context.width, vs.codec_context.height) == (h * 16 // 9, h)
            lum, pts = [], []
            for f in c.decode(vs):
                lum.append(f.to_ndarray(format="gray")[h // 2, h * 8 // 9]), pts.append(float(f.pts * f.time_base))
            assert len(pts) == round(v.duration * fps), f"{len(pts)} frames, expected {round(v.duration * fps)}"
            near(pts, np.arange(len(pts)) / fps, 1e-3, "frame times")
            c.seek(0)
            snd = [(float(f.pts * f.time_base), f.to_ndarray()[0], f.sample_rate) for f in c.decode(au)]
            on = [t + int(np.argmax(np.abs(x) > 0.2)) / r for t, x, r in snd if (np.abs(x) > 0.2).any()]
            clicks = [t for i, t in enumerate(on) if i == 0 or t - on[i - 1] > 0.1]
            flashes = [pts[i] for i in range(1, len(lum)) if lum[i] > 128 >= lum[i - 1]]
            want = [s.start + s.beats[0].t0 + 0.5 for s in v.scenes]
            assert len(clicks) == len(flashes) == 3, f"clicks {clicks}, flashes {flashes}"
            near(clicks, want, 0.012, "sound")
            near(flashes, want, 1 / fps + 1e-3, "picture")
            near(float(c.duration) / 1e6, v.duration, 0.05, "file length")
            c.close()
        assert not any(x[1] for x in render(v, out, fps=60, height=180)["scenes"]), "nothing changed, yet it re-rendered"
        w = d.load(MOVIE.replace("0.233", "0.25"), speak=lambda text, **k: _beep(d.d, text))
        n = [x[1] > 0 for x in render(w, out, fps=60, height=180)["scenes"]]
        assert n[:2] == [False, True], f"re-rendered {n}, expected only the second (the third may gain a frame)"
        assert w.scenes[2].key == v.scenes[2].key
        c = av.open(out)
        assert c.streams.video[0].frames == round(w.duration * 60), "frame count after reusing scenes"
        c.close()


@case
def skipped_frames_in_the_encoder():
    def f(s):
        s.add(Dot())
        s.wait(1)
        s.play(FadeIn(Square()), run_time=0.5)
        s.wait(1)
    with Dir() as d:
        n, k = render_scene(build(f), os.path.join(d.d, "x.mp4"), 30, 90)
        assert n == 75 and 14 <= k <= 18, f"{n} frames, {k} drawn"


@case
def shapes_made_from_shapes_have_true_areas():
    a, b = ltk.Circle(1), ltk.Circle(1).shift(ltk.RIGHT)
    lens = 2 * math.pi / 3 - 3 ** 0.5 / 2
    near = lambda x, y, e=1e-3: abs(x - y) < e
    A = ltk.get_area
    assert near(A(a), math.pi) and near(A(ltk.Intersection(a, b)), lens) and near(A(ltk.Union(a, b)), 2 * math.pi - lens), "areas"
    assert near(A(ltk.Difference(a, b)), math.pi - lens) and near(A(ltk.Exclusion(a, b)), 2 * (math.pi - lens)) and near(A(ltk.Annulus(1, 2)), 3 * math.pi), "areas with parts missing"
    assert A(ltk.Intersection(a, ltk.Circle(1).shift(5 * ltk.RIGHT))) < 1e-9, "nothing in common"
    follow = ltk.live(lambda: ltk.Intersection(a, b))
    a.shift(0.5 * ltk.RIGHT)
    assert A(follow) > lens + 0.5, "it follows the shapes"


@case
def words_in_a_row_stand_on_one_line():
    row = Group(Text("the"), Text("bright"), Tex("x_g"), Integer(7)).arrange(RIGHT)
    ys = [m.baseline() for m in row]
    near(ys, [ys[0]] * 4, 1e-9, "arrange")
    row.scale(1.7).shift(UP)
    near([m.baseline() for m in row], [row[0].baseline()] * 4, 1e-9, "after a move")
    n = Integer(ValueTracker(3)).next_to(row[0], RIGHT)
    near(n.baseline(), row[0].baseline(), 1e-9, "a live number")
    m = Matrix([["a", "b"], ["g", "y"]]).elements
    near(m[0].baseline(), m[1].baseline(), 1e-9, "a matrix row")
    sq = Square().next_to(row[1], RIGHT)
    near(sq.get_y(), row[1].get_y(), 1e-9, "anything else is centered")
    assert Text("a\nb").baseline() is None and Tex("x").rotate(1).baseline() is None
    near(Text("up").next_to(row[1], RIGHT, aligned_edge=UP).get_top()[1], row[1].get_top()[1], 1e-9, "an edge you ask for")


@case
def a_magnifier_shows_what_is_under_it():
    def f(s):
        d = Dot(3 * LEFT, radius=0.1, color=RED)
        s.add(d)
        s.g = Magnifier(d, to=(3, 0, 0), power=10, radius=1.5)
        s.add(s.g)
        s.wait(1)
        s.play(s.g.animate.shift(UP), d.animate.shift(2 * UP))
        s.wait(1)
    sc = build(f)
    a = shot(sc, 0.5)
    at = lambda a, x, y: a[int((4 - y) / 8 * a.shape[0]), int((x + FRAME_WIDTH / 2) / FRAME_WIDTH * a.shape[1])]
    assert at(a, 3.6, 0)[0] > 200 and at(a, 3.6, 0)[2] < 120, "the dot fills the glass"
    assert at(a, 4.3, 0).max() < 40, "and ends where it should"
    b = shot(sc, 2.8)
    assert at(b, 3.6, 1)[0] > 200 and at(b, 3, 2.35).max() < 40, "it follows the dot, and moves"
    pure(sc, 6, "magnifier")


@case
def still_pictures_are_not_encoded_again():
    """The bytes h264.py writes must decode to the same film: right count, even times, nothing lost after a hold, scenes that join."""
    import av
    from ltk import render as R
    if sys.platform != "darwin" or "h264_videotoolbox" not in av.codecs_available:
        return

    def draw(s):
        d = Dot(3 * LEFT, radius=0.5)
        s.add(d)
        s.wait(3.2)                      # past a keyframe while nothing moves
        s.play(d.animate.shift(6 * RIGHT))
        s.wait(1.5)
        s.play(d.animate.shift(2 * UP), run_time=0.5)
        s.wait(0.4)
    kept, films = {k: os.environ.pop(k, None) for k in ("LTK_X264", "LTK_REPEATS")}, {}
    with tempfile.TemporaryDirectory() as tmp:
        try:
            for mode in ("1", "0"):
                os.environ["LTK_REPEATS"] = mode
                f = os.path.join(tmp, mode + ".mp4")
                n, k = R.render_scene(build(draw), f, 60, 360, 1.0)
                R.join([f, f], np.zeros(int(2 * n / 60 * 24000), np.float32), f + ".two.mp4", 60)
                with av.open(f + ".two.mp4") as c:
                    c.streams.video[0].codec_context.options = {"err_detect": "explode"}
                    films[mode] = [(x.pts * x.time_base, x.to_ndarray(format="gray").astype(float)) for x in c.decode(video=0)]
                    keys = [i for i, p in enumerate(p for p in av.open(f).demux(video=0) if p.size) if p.is_keyframe]
                assert len(films[mode]) == 2 * n, (mode, len(films[mode]), n)
                assert max(np.diff(keys)) <= 120, "a player can jump in every two seconds"
                small = sum(p.size < 40 for p in av.open(f).demux(video=0) if p.size)
                assert (small > 200) == (mode == "1"), f"{small} frames of a few bytes with repeats={mode}"
        finally:
            for k, v in kept.items():
                os.environ.pop(k, None)
                if v is not None:
                    os.environ[k] = v
    a, b = films["1"], films["0"]
    assert [t for t, _ in a] == [t for t, _ in b] and len({round(float(y[0] - x[0]), 6) for x, y in zip(a, a[1:])}) == 1
    worst = max(((x[1] - y[1]) ** 2).mean() for x, y in zip(a, b))
    assert worst < 4, f"differs from encoding every frame: {worst:.1f}"


@case
def numbers_show_the_array():
    a = np.random.default_rng(0).normal(0, 3, (40, 300))
    m = Numbers(a, rows=6, cols=5)
    assert len(m.rows) == 6 and len(m.cols) == 5
    char = lambda e: "".join(g.char for g in e).replace("\u2212", "-")
    assert float(char(m.entry(0, 0))) == round(a[0, 0], 1) and float(char(m.entry(-1, -1))) == round(a[-1, -1], 1)
    assert m.entry(20, 0) is None and len({round(e.get_x(), 6) for e in m.cols[1]}) >= 1
    near(m.entry(0, 0).baseline(), m.entry(0, 1).baseline(), 1e-9, "a row stands on one line")
    v = Numbers([0.01, -0.01, 2])
    assert char(v.entry(1)) == "+0.0" and len(v.rows) == 3 and len(v.cols) == 1
    assert len(Segments([], [])) == 0


@case
def poured_area_is_kept():
    ax = ltk.Axes((0, 6), (0, 4), width=6, height=4)
    p = ltk.pour(ax, lambda x: 2 + np.sin(x), (0, 6))
    want = 12 + 1 - math.cos(6)
    for u in (0.0, 0.3, 0.8, 1.0):
        p.u.set_value(u)
        assert abs(ltk.get_area(p) - want) < 0.01, (u, ltk.get_area(p), want)
    assert abs(p.box()[2] - want / 6) < 1e-3, "its height is the average"


@case
def a_piece_of_a_live_mob_cannot_be_left_behind():
    def f(s):
        g = live(lambda: Group(Circle(), Square()))
        s.play(FadeIn(g))
        s.play(Indicate(g[1]))
    raises(ValueError, lambda: build(f), "piece of a live() mob")


@case
def particles_drift_and_come_back():
    p = ltk.drift(lambda x, y: (1 + 0 * x, 0 * y), n=50, T=3, box=(-2, 2, -1, 1))
    assert np.abs(p(1.5)).max() <= 2.2 and abs(np.median(p.speed) - 1) < 1e-6
    tail = p.past(1.5, 0.5)
    assert tail.shape == (6, 50, 2) and np.allclose(tail[-1], p(1.5), atol=1e-5), "the tail ends at the particle"
    assert np.abs(np.diff(tail, axis=0)).max() < 0.12, "no tail crosses the box when a particle starts again"
    one = ltk.drift(lambda x, y: (-y, x), T=2 * math.pi, start=[(1, 0)], life=None)
    assert np.allclose(one(2 * math.pi), (1, 0), atol=1e-4), "once round the circle"


@case
def a_tracker_plays_numbers():
    def f(s):
        s.x = ValueTracker(0)
        s.play(s.x.follow([1, 5, 2], run_time=2))
    v = build(f).x.tr["v"]
    assert abs(v.at(1.0) - 5) < 1e-6 and abs(v.at(1.5) - 3.5) < 1e-6 and v.at(3.0) == 2, (v.at(1.0), v.at(1.5), v.at(3.0))


@case
def captions_are_monotonic():
    from ltk.cli import write_captions
    text = HEAD + '@scene\ndef a(s):\n    s.wait(56.9)\n' + "".join(
        f'    s.say("Line {i}: a long sentence, with commas, and quite a few more words than fit on one caption, really.")\n' for i in range(5))
    with Dir() as d:
        p = os.path.join(d.d, "v.vtt")
        write_captions(d.load(text + "@scene\ndef b(s):\n    s.say('Short.')\n"), p)
        ts = re.findall(r"(\d+):(\d\d):(\d\d\.\d{3}) --> (\d+):(\d\d):(\d\d\.\d{3})", open(p).read())
        assert len(ts) == open(p).read().count("-->") > 10
        x = [int(h) * 3600 + int(m) * 60 + float(s) for t in ts for h, m, s in (t[:3], t[3:])]
        assert all(float(t[2]) < 60 and float(t[5]) < 60 for t in ts), "a time with 60 seconds"
        assert all(b >= a - 1e-9 for a, b in zip(x, x[1:])), "captions overlap or go back"


@case
def stills_by_video_time():
    with Dir() as d:
        v = d.load(HEAD + "@scene\ndef a(s):\n    s.add(Square(4, fill_opacity=1)); s.wait(1)\n@scene\ndef b(s):\n    s.wait(1)\n")
        assert still(v, 0.5, W).max() == 255 and still(v, 1.5, W).max() == 0 and still(v, 99, W).shape == (H, W, 3)


def main(only):
    t0, bad, known = time.time(), 0, 0
    part, only = [a for a in only if re.fullmatch(r"\d+/\d+", a)], [a for a in only if a != "--part" and not re.fullmatch(r"\d+/\d+", a)]
    todo = [c for c in CASES if not only or any(o in c[0] for o in only)]
    if part:
        i, n = map(int, part[0].split("/"))
        todo = todo[i - 1::n]
    for name, fn, why in todo:
        t = time.time()
        try:
            fn()
            if why:
                print(f"now passes, drop its known mark: {name}")
        except Exception as e:
            tb = [f for f in traceback.extract_tb(e.__traceback__) if f.filename != __file__]
            where = f" [{os.path.basename(tb[-1].filename)}:{tb[-1].lineno}]" if tb and not isinstance(e, AssertionError) else ""
            known, bad = known + bool(why), bad + (not why)
            print(f"{'known' if why else 'FAIL'} {name}: {'' if isinstance(e, AssertionError) else type(e).__name__ + ': '}{' '.join(str(e).split())[:300]}{where}"
                  + (f" ({why})" if why else ""), flush=True)
            CLOCK.t = CLOCK.scene = CLOCK.ov = CLOCK.dep = CLOCK.ops = None
            CLOCK.live = 0
        if "-v" in sys.argv:
            print(f"  {time.time() - t:.2f} s {name}")
    print(f"{len(todo) - bad - known} of {len(todo)} pass, {bad} fail, {known} known, {time.time() - t0:.1f} s")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main([a for a in sys.argv[1:] if a != "-v"]))
