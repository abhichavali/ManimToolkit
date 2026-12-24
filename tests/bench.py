"""Render benchmark: five typical scenes, each in a fresh process.

    python tests/bench.py                 fps, CPU s per video s, average cores, peak RSS per scene
    python tests/bench.py text grid       only these scenes
    python tests/bench.py --stills DIR    save full-size stills at fixed random times (before a change)
    python tests/bench.py --diff DIR      draw them again and compare (after it)
    python tests/bench.py --load          import + load() time with warm caches

This file is also an ordinary LTK video: `ltk check tests/bench.py` works."""
import json
import os
import resource
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
_T0 = time.time()

from ltk import *  # noqa: E402,F403
import numpy as np  # noqa: E402

colors({"f": BLUE, "g": YELLOW})


@scene
def text(s):
    """Dense prose and derivations: ~700 glyphs, most of them still while a few move."""
    body = Text("The convolution of two functions slides one of them, flipped, across the other,\n"
                "and records the area under the product at every step along the way. Nothing about\n"
                "that sentence is hard, but each half of it hides a picture that is worth drawing.\n"
                "Start with two dice, count the ways, and watch the diagonals of the table line up.\n"
                "Then let the dice have more and more sides until the sums turn into integrals.", font_size=30).to_edge(UP)
    s.play(Write(body), run_time=2)
    a = Tex(R"(f * g)(t) = \int_{-\infty}^{\infty} f(\tau)\, g(t - \tau)\, d\tau").shift(0.6 * DOWN)
    b = Tex(R"(f * g)(t) = \int_{-\infty}^{\infty} g(\tau)\, f(t - \tau)\, d\tau").shift(0.6 * DOWN)
    c = Tex(R"\sum_{k=0}^{n} \binom{n}{k} x^k y^{n-k} = (x + y)^n").shift(2 * DOWN)
    s.play(Write(a))
    s.play(TransformMatchingTex(a, b), run_time=1.5)
    s.play(FadeIn(c, UP), body.animate.set_opacity(0.5))
    s.play(Indicate(c), b.animate.set_color(TEAL))
    s.wait(0.5)
    s.play(FadeOut(Group(body, b, c), UP))


@scene
def graph(s):
    """A live graph: area, tangent line, moving dot and numbers, every frame."""
    ax = Axes((-3, 3), (0, 2), width=9, height=4.5, x_label="x")
    x = ValueTracker(-2.5)
    f = lambda t: np.exp(-t ** 2) * 1.5
    g = ax.get_graph(f)
    area = live(lambda: ax.get_area(g, (-3, x())))
    d = lambda t: -2 * t * f(t)
    tan = live(lambda: Line(ax.c2p(x() - 0.7, f(x()) - 0.7 * d(x())), ax.c2p(x() + 0.7, f(x()) + 0.7 * d(x())), color=YELLOW))
    dot = GlowDot(color=YELLOW).add_updater(lambda m: m.move_to(ax.i2gp(x(), g)))
    lab = DecimalNumber(lambda: d(x()), font_size=36).add_updater(lambda m: m.next_to(dot, UR, 0.1))
    s.play(ShowCreation(ax), ShowCreation(g))
    s.play(FadeIn(area), FadeIn(tan), FadeIn(dot), FadeIn(lab))
    s.play(x.to(2.5), run_time=5, rate_func=linear)
    s.play(x.to(0), run_time=2)


@scene
def grid(s):
    """An 8 x 8 table of products, with lagged copies flying in and cells lighting up."""
    cells = Group(*[Tex(f"a_{i} b_{j}", font_size=36) for i in range(8) for j in range(8)]).arrange_in_grid(8, 8, h_buff=0.7, v_buff=0.35)
    src = Tex(R"\left(\sum a_i\right)\left(\sum b_j\right)", font_size=36).to_edge(LEFT)
    s.play(LaggedStartMap(FadeIn, cells, shift=UP, lag_ratio=0.05), run_time=2)
    s.play(cells.animate.scale(0.8).to_edge(RIGHT), FadeIn(src))
    s.play(LaggedStart(*[TransformFromCopy(src, cells[8 * k + k], path_arc=PI / 3) for k in range(8)], lag_ratio=0.15), run_time=3)
    s.play(LaggedStart(*[cells[i].animate.set_color(YELLOW) for i in range(64)], lag_ratio=0.05), run_time=2)


@scene
def epicycles(s):
    """40 rotating vectors, tip to tail, tracing a curve."""
    rng = np.random.default_rng(4)
    cs = [(k, complex(*rng.normal(size=2)) * 1.6 / (1 + abs(k)) ** 1.1) for k in [x for n in range(1, 21) for x in (n, -n)]]
    t = ValueTracker(0.0)
    tip = lambda n: sum((c * np.exp(TAU * 1j * k * t()) for k, c in cs[:n]), 0j)
    for n in range(40):
        s.add(live(lambda: Circle(radius=abs(cs[n][1]), stroke_width=1, stroke_opacity=0.5).move_to(tip(n))))
        s.add(live(lambda: Line(pt(tip(n)), pt(tip(n + 1)), stroke_width=2)))
    s.add(TracedPath(lambda: tip(40)))
    s.play(t.to(1.0, rate_func=linear), run_time=8)


@scene
def plane(s):
    """A NumberPlane bending under z^2/4 while 300 dots drift."""
    p = NumberPlane((-8, 8, 1), (-5, 5, 1))
    rng = np.random.default_rng(1)
    dots = Group(*[Dot((x, y, 0), radius=0.04, color=YELLOW) for x, y in rng.uniform((-6.5, -3.7), (6.5, 3.7), (300, 2))])
    s.add(p, dots)
    s.play(p.animate.apply_complex_function(lambda z: z * z / 6 + z / 2), run_time=3)
    s.play(LaggedStart(*[d.animate.shift(rng.normal(size=3) * [1, 1, 0]) for d in dots], lag_ratio=0.004), run_time=3)
    s.play(p.animate.apply_matrix([[1, 0.5], [0, 1]]), dots.animate.rotate(PI / 2), run_time=2)


NAMES = ["text", "graph", "grid", "epicycles", "plane"]


def _usage():
    """(peak footprint in MB as Activity Monitor counts it, instructions retired: a cost that other load doesn't change)."""
    import ctypes
    buf = (ctypes.c_uint64 * 40)()
    try:
        if ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf)) == 0:
            return buf[30] / 1e6, buf[31]  # rusage_info_v4: ri_lifetime_max_phys_footprint, ri_instructions
    except (AttributeError, OSError):
        pass
    return 0.0, 0


def _child(name, out):
    from ltk.render import render_scene
    v = load(__file__, only=[name])  # noqa: F405
    for e in v.errors:
        raise e
    sc = v.scenes[0]
    a, i0, t = resource.getrusage(resource.RUSAGE_SELF), _usage()[1], time.time()
    n, k = render_scene(sc, out)
    b, wall = resource.getrusage(resource.RUSAGE_SELF), time.time() - t
    cpu = b.ru_utime + b.ru_stime - a.ru_utime - a.ru_stime
    print(json.dumps(dict(name=name, frames=n, drawn=k, wall=wall, cpu=cpu, sec=sc.duration, rss=b.ru_maxrss / 1e6,
                          foot=_usage()[0], instr=(_usage()[1] - i0) / 1e9)))


def _times(sc, k=6):
    return sorted(np.random.default_rng(len(sc.name)).uniform(0, sc.duration, k))


def main(a):
    if a and a[0] == "--child":
        return _child(a[1], a[2])
    if a and a[0] in ("--stills", "--diff"):
        from ltk.render import frame
        os.makedirs(a[1], exist_ok=True)
        for sc in load(a[2] if len(a) > 2 else __file__).scenes:  # noqa: F405
            for i, t in enumerate(_times(sc)):
                for k in (2, 1):  # a run of frames, as in a render: unchanged leaves come from recorded pictures
                    frame(sc, t - k / 60, 1920)
                f, img = os.path.join(a[1], f"{sc.name}-{i}.npy"), frame(sc, t, 1920)
                if a[0] == "--stills":
                    np.save(f, img)
                    continue
                d = np.abs(np.load(f).astype(int) - img).max(2)
                print(f"{sc.name}@{t:.2f}: max {d.max()}, {(d > 24).sum()} px over 24")
                if (d > 24).sum() > 50:
                    from PIL import Image as I
                    I.fromarray(np.concatenate([np.load(f), img]).astype(np.uint8)).save(f[:-4] + ".png")
        return
    if a and a[0] == "--load":
        t = time.time()
        v = load(a[1] if len(a) > 1 else __file__)  # noqa: F405
        print(f"import {t - _T0:.2f} s, load {time.time() - t:.2f} s, {sum(len(s.all) for s in v.scenes)} leaves")
        return
    import tempfile
    print(f"{'scene':10} {'fps':>5} {'cpu/video s':>12} {'cores':>6} {'RSS MB':>7} {'footprint':>9} {'Ginstr/s':>8} {'drawn':>9}")
    with tempfile.TemporaryDirectory() as d:
        for n in a or NAMES:
            r = subprocess.run([sys.executable, __file__, "--child", n, os.path.join(d, n + ".mp4")], capture_output=True, text=True)
            if r.returncode:
                print(n, "FAILED\n" + r.stderr[-1500:])
                continue
            x = json.loads(r.stdout.strip().splitlines()[-1])
            print(f"{n:10} {x['frames'] / x['wall']:5.0f} {x['cpu'] / x['sec']:12.2f} {x['cpu'] / x['wall']:6.2f} {x['rss']:7.0f} "
                  f"{x['foot']:9.0f} {x['instr'] / x['sec']:8.2f} {x['drawn']:4}/{x['frames']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
