"""python tests/test_mathtex.py  (or pytest). Uses its own empty cache, so the JS engine really runs."""
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE = os.path.join(HERE, "..", "ltk", "mathtex.py")
os.environ["LTK_CACHE"] = tempfile.mkdtemp(prefix="ltk-tex-")
spec = importlib.util.spec_from_file_location("ltk_mathtex_under_test", MODULE)
M = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = M
spec.loader.exec_module(M)
T, X, F = M.typeset, M.typeset_text, M.find


def chars(layout, idx=None):
    return "".join(M._UNLIGATE.get(layout.glyphs[i].char, layout.glyphs[i].char) or "_" for i in (range(len(layout.glyphs)) if idx is None else idx))


def fails(fn, *args, kind=ValueError, **kw):
    try:
        fn(*args, **kw)
    except kind as e:
        return str(e)
    raise AssertionError(f"no {kind.__name__} from {args}")


def test_layout_basics():
    o = T(R"\frac{d}{dt} e^{i\pi} = -1")
    assert chars(o) == "d_dteiπ=−1", chars(o)
    bar = o.glyphs[1]
    assert bar.kind == "rule" and bar.char == "" and abs(bar.bbox[3] - bar.bbox[1] - .04) < 1e-6
    assert o.glyphs[0].bbox[1] > bar.bbox[3] > bar.bbox[1] > o.glyphs[2].bbox[3], "y is up; numerator, bar, denominator"
    e, i = o.glyphs[4], o.glyphs[5]
    assert i.bbox[1] > e.bbox[1] and (i.bbox[3] - i.bbox[1]) < .55
    assert 0 <= min(g.bbox[0] for g in o.glyphs) and max(g.bbox[2] for g in o.glyphs) <= o.width + .05
    for g in o.glyphs:
        assert re.fullmatch(r"(?:[MLQC][-0-9. e]+|Z)+", g.path) and g.path.startswith("M") and g.path.endswith("Z"), g.path[:80]
    assert T("$x$").glyphs == T("x").glyphs and T(R"\[x\]").glyphs == T("x").glyphs
    assert T(R"\sum_i", display=False).height < T(R"\sum_i").height
    assert T("").glyphs == [] and T(R"\phantom{x}").width > .5


def test_computer_modern_metrics():
    assert abs(T("x").width - .572) < .001 and abs(T(R"\text{AV}").width - (1.5 - .111)) < .001, "cmmi10 / cmr10 with kerning"
    assert [g.char for g in T(R"\text{efficient}").glyphs] == list("eﬃcient") == [g.char for g in X("efficient").glyphs]
    a, b = T(R"\text{waltz}"), X("waltz")
    assert abs(a.width - b.width) < .002, "prose and \\text agree"


def test_symbols_in_one_piece():
    tall = R"\begin{matrix}1\\2\\3\\4\\5\\6\end{matrix}"
    for left, right in ("()", "[]", (R"\{", R"\}"), "||", (R"\langle", R"\rangle"), (R"\lfloor", R"\rceil")):
        o = T(Rf"\left{left}{tall}\right{right}")
        assert len(o.glyphs) == 8, (left, chars(o))
        a, b = o.glyphs[0], o.glyphs[-1]
        assert a.bbox[3] - a.bbox[1] > 2.9 and abs((a.bbox[3] - a.bbox[1]) - (b.bbox[3] - b.bbox[1])) < .02
    assert chars(T(R"\left\{" + tall + R"\right.")).startswith("{")
    root = T(Rf"\sqrt{{{tall}}}")
    assert chars(root) == "√_123456"
    surd, bar = root.glyphs[:2]
    assert abs(surd.bbox[3] - bar.bbox[3]) < .012 and surd.bbox[2] >= bar.bbox[0] - .001, "the bar joins the sign"
    assert chars(T(R"\underbrace{a+b}_{n}")) == "a+b⏟n" and T(R"\underbrace{aaaaaaaa}").glyphs[-1].path.count("M") == 1
    assert chars(T(R"a \neq b \not= c \not\in d \xrightarrow{abc} e")).count("≠") == 2
    assert len(T(R"\overrightarrow{ABC}").glyphs) == 4
    line = T(R"\overline{ABC}").glyphs[-1]
    assert line.kind == "rule" and line.bbox[2] - line.bbox[0] > 2


def test_supported_tex():
    for tex in (R"\begin{aligned} a &= b \\ &= c \end{aligned}", R"\begin{cases} x & \text{if } x>0 \\ 0 & \text{else} \end{cases}",
                R"\begin{pmatrix}1&2\\3&4\end{pmatrix}\begin{bmatrix}1\\2\end{bmatrix}", R"\begin{array}{c|c} a & b \\ \hline c & d \end{array}",
                R"\mathbb{R}\mathcal{L}\mathbf{x}\boldsymbol{\alpha}\bm{v}\mathscr{F}\mathfrak{g}\mathrm{d}", R"\vec v\,\hat x\,\overline{AB}",
                R"\cancel{x}\bcancel{y}\boxed{z}", R"\color{red}{x}+\textcolor{#58C4DD}{y}", R"\begin{align*} a &= b \\ c &= d \end{align*}",
                R"\cdots\ddots\vdots\ldots", R"π r^2 → ∞ ≤ ∑ α", R"\text{é ş} \mathbb{1}", R"\operatorname{argmax}_x \cfrac{1}{1+\cfrac12}",
                R"\ce{2H2 + O2 -> 2H2O}", R"\binom nk \iint \oint \lim_{x\to0}", R"\begin{align} a &= b \tag{1} \end{align}",
                R"\begin{multline} a \\ b \end{multline}", R"\newcommand{\zz}{x} \zz"):
        o = T(tex)
        assert o.glyphs and all(g.path for g in o.glyphs) and 0 < o.width < 30, tex
    assert [g.color for g in T(R"\color{red}{x}").glyphs] == ["red"]
    assert [g.style for g in T(R"\mathbb{R}\mathbf{x}\mathcal{L}x1").glyphs] == ["double-struck", "bold", "calligraphic", "italic", "normal"]


def test_errors():
    e = fails(T, R"\frac{a}{b} + \sqrtt{x}", kind=M.TexError)
    assert R"Undefined control sequence \sqrtt" in e and R"\sqrt" in e, e
    lines = e.split("\n")
    assert lines[2].index("^") == lines[1].index(R"\sqrtt"), e
    assert "Missing close brace" in fails(T, R"\frac{a}{", kind=M.TexError)
    assert "Misplaced &" in fails(T, "a & b", kind=M.TexError)
    fails(T, "x^", kind=M.TexError)
    fails(T, R"\left( x", kind=M.TexError)
    assert "漢" in fails(T, R"\text{漢}", kind=M.TexError)
    assert "Unclosed $" in fails(X, "costs $5", kind=M.TexError)
    fails(T, R"\zz", kind=M.TexError)              # \newcommand in one formula must not leak into the next


def test_find():
    o = T(R"\frac{d}{dt} x = 2x\sin x \times x_1^2 + 12 \text{max flow} \exp(x)")
    assert [chars(o, h) for h in F(o, "x")] == ["x"] * 5
    assert [chars(o, h) for h in F(o, R"\frac{d}{dt}")] == ["d_dt"]
    assert len(F(o, "d")) == 2 and len(F(o, "2")) == 2 and [chars(o, h) for h in F(o, "12")] == ["12"]
    assert [chars(o, h) for h in F(o, R"\sin x")] == ["sinx"]
    assert [chars(o, h) for h in F(o, "x^2")] == ["x2"] and [chars(o, h) for h in F(o, "x_1")] == ["x1"]
    assert [chars(o, h) for h in F(o, R"\text{flow}")] == ["flow"]
    for sub, hint in (("y", "There is no y"), ("n", R"only appears inside \sin"), (R"\mathrm{d}", "written d"), ("max", R"\text{max}"),
                      ("2+x", "not together"), (R"\text{ma}", "whole")):
        assert hint in fails(F, o, sub), (sub, fails(F, o, sub))
    o = T(R"\left(\frac{a}{b}\right)^2 = (\tfrac ab)^2 + \sum_{n=0}^\infty e^{i\pi} + a^2 b")
    assert len(F(o, R"(\frac ab)^2")) == 2 and len(F(o, R"\frac{a}{b}")) == 2 and len(F(o, R"\left(")) == 2
    assert chars(o, F(o, R"\sum_{n=0}^\infty")[0]) == "∑n=0∞" and chars(o, F(o, "n=0")[0]) == "n=0"
    assert chars(o, F(o, R"e^{i\pi}")[0]) == "eiπ"
    fails(F, o, "2b")                              # the 2 is an exponent, so "a^2 b" does not contain 2b
    assert chars(o, F(o, R"\sum")[0]) == "∑" == chars(T(R"\sum", display=False))
    o = T(R"\begin{aligned} f(x) &= x^2+1 \\ &= y \end{aligned}")
    assert chars(o, F(o, "f(x) = x^2")[0]) == "f(x)=x2" and len(F(o, "&=")) == 2
    everything = T(R"\hat x\vec v\bar y\tilde z\dot a\sqrt{b}\int_0^1\mathbb{R}\mathcal{L}\mathbf{x}\mathrm{d}\partial f'\{c\}\|v\|\le\cdots"
                   R"\varepsilon\phi\Omega 3.14\,\text{two words}\ln n-1*2\%\in\to\cdot\underbrace{q}_{r}")
    for name, idx in M._tokens(everything):
        assert name == "(line)" or any(set(idx) <= set(h) for h in F(everything, name)), f"{name} is suggested but not found"


def test_parts():
    a, b = T(R"a {{+}} b {{= -c}} \part{sum}{\sum_{n}^2 {{x}}} \sin y^{{{2}}}"), T(R"a + b = -c \sum_{n}^2 x \sin y^2")
    assert a.width == b.width and [g.path for g in a.glyphs] == [g.path for g in b.glyphs], "grouping must not move anything"
    assert list(a.parts) == ["+", "= -c", "sum", "x", "2"] and chars(a, a.parts["sum"]) == "∑n2x" and a.parts["+"] == [1]
    assert F(a, "sum") == [a.parts["sum"]]
    assert [g.src for g in a.glyphs][:8] == [0, 1, 0, 2, 2, 2, 3, 3]
    assert T(R"\frac{{a}}{b}").parts == {} and chars(T(R"\frac{{a}}{b}")) == "a_b"


def test_prose():
    o = X("The area is $\\pi r^2$, the {{radius}} is $r$ and it's \"fine\"\nsecond line")
    assert chars(o, F(o, "area")[0]) == "area" and chars(o, F(o, "radius")[0]) == "radius" == chars(o, o.parts["radius"])
    assert [chars(o, h) for h in F(o, "$r$")] == ["r", "r"] and chars(o, F(o, R"\pi")[0]) == "π"
    assert chars(o, F(o, R"$\pi r^2$")[0]) == "πr2" and chars(o, F(o, "it's")[0]) == "it’s" and chars(o, F(o, '"fine"')[0]) == "“fine”"
    assert "'area'" in fails(F, o, "Area")
    ys = [o.glyphs[h[0]].bbox[1] for h in (F(o, "The")[0], F(o, "second")[0])]
    assert abs(ys[0]) < .03 and -1.4 < ys[1] < -1.1
    mid = [(o.glyphs[a].bbox[0] + o.glyphs[b].bbox[2]) / 2 for a, b in ((0, F(o, "second")[0][0] - 1), (F(o, "second")[0][0], -1))]
    assert abs(mid[0] - mid[1]) < .1, "lines are centered"
    assert X("a\\\\b").depth > 1 and X("bold", bold=True).width > X("bold").width
    assert X("one two three four five six", width=6).width <= 6
    assert chars(X(R"50\% -- \$5, π and Łódź")) == "50%–$5,πandŁódź"
    assert [g.style for g in X(R"a\textbf{b}\emph{c}").glyphs] == ["normal", "bold", "italic"]


def test_cache_shutdown_threads():
    tex = R"\sqrt{\frac{{{a}}}{b}} + \cancel{x}"
    first = T(tex)
    M.shutdown()
    M._memory.clear()
    again = T(tex)
    assert M._engine is None and again == first and F(again, "a") == F(first, "a")
    prose = X("some $x^2$ prose")
    M._memory.clear()
    assert X("some $x^2$ prose") == prose
    path = os.path.join(M.CACHE_DIR, sorted(os.listdir(M.CACHE_DIR))[0])
    assert not [f for f in os.listdir(M.CACHE_DIR) if f.endswith(".tmp")] and json.load(open(path))
    for f in os.listdir(M.CACHE_DIR):              # damaged entries are remade
        open(os.path.join(M.CACHE_DIR, f), "w").write("{")
    M._memory.clear()
    assert T(tex) == first
    out = []
    ts = [threading.Thread(target=lambda i=i: out.append(chars(T(f"x+{i}")))) for i in range(8)]
    [t.start() for t in ts], [t.join() for t in ts]
    assert sorted(out) == [f"x+{i}" for i in range(8)]
    assert len(M.typeset_many(["a", "b"], free=True)) == 2 and M._engine is None


def test_import_is_light():
    code = ("import time, sys, importlib.util as u; t = time.perf_counter(); s = u.spec_from_file_location('m', sys.argv[1]); "
            "m = u.module_from_spec(s); sys.modules['m'] = m; s.loader.exec_module(m); "
            "print(time.perf_counter() - t, 'py_mini_racer' in sys.modules or 'skia' in sys.modules)")
    took, heavy = subprocess.check_output([sys.executable, "-W", "error", "-c", code, MODULE], text=True).split()
    assert heavy == "False" and float(took) < .1, took


if __name__ == "__main__":
    start, bad = time.time(), 0
    for name, fn in [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]:
        try:
            fn()
            print("ok  ", name)
        except Exception as e:
            import traceback
            bad += 1
            print("FAIL", name, type(e).__name__, e)
            traceback.print_exc()
    print(f"{'FAILED ' + str(bad) if bad else 'all passed'} in {time.time() - start:.1f}s")
    sys.exit(bool(bad))
