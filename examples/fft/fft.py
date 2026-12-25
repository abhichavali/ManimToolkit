"""Multiplying by folding a circle (the FFT): one long number becomes two short ones, again and again, if the points keep pairing up.

Open with: the plain claim (a trillion products, seventeen minutes, or an eighth of a second), run once on 1321 x 1112: a circle folds, digits fall out.
Aha: opposite points on that circle land together when squared, and what's left is opposite again. The movement: eight points double their angle.
The picture: that circle. It opens the video, is back when a quarter turn is found, folds, and runs again at the end. Beside it, the school grid:
  a square a million by a million; plain weighing fills two of them, and folding keeps their width and needs 21 rows.
The wish: piles of digits split down to single digits, but squares have no partners, so we want something that makes half a turn when done twice.
The slow step: 1321 at two and at minus two is 31 and 12, both read in fours. Digits slide apart, then the same thing again as a recipe.
Their doubt: a rectangle can't be i wide. Answered by walking, and by counting quarter turns along the diagonal they were asked to keep.
Example: 1321 x 1112 = 1468952. The split works for any x (asserted below). Undoing it: they guess the pile 45 from 9 and 1, then 25 and 1, then i and -i.
Chain: the claim, run once -> so what is weighing? -> but it costs more than school -> so let 2 and -2 share it: two short numbers -> but the line
  folds once -> so work backwards to a quarter turn -> so the circle keeps folding -> but can a digit weigh i? -> but we want digits: find the hinge -> run it again.
The end: the opening run, now readable, and the school grid, half done by the time the video is.
"""
import cmath
from types import SimpleNamespace

from ltk import *

TITLE = "Multiplying by folding a circle"
colors({"x": PINK, **{f"x^{k}": PINK for k in range(2, 7)}})
LIGHT, DARK = BLUE_B, "#2E8FB0"                    # the steady pile, the flipping pile
SHADE = ["#FFB3E6", "#A98BFF", "#FF5C8A", "#D147BD"]  # one per opposite pair on the circle

# ---------- the numbers, checked
A, B, ANS = [1, 3, 2, 1], [1, 1, 1, 2], [1, 4, 6, 8, 9, 5, 2]
PROD = [[b * a for a in A] for b in B]
UNIT = [cmath.exp(2j * PI * k / 8) for k in range(8)]
val = lambda digits, x: sum(d * x ** k for k, d in enumerate(reversed(digits)))
LOOSE = np.poly([-1.5, -1, -0.5, 0, 0.5, 1])         # vanishes at the six pins
PINS = [0.5, -1, 0, -0.5, -1.5, 1, -2]
POINTS = 2 ** 21


def unfold(v):
    """Undo the folds: half the sum and half the difference (turned back) of each opposite pair."""
    n = len(v)
    if n == 1:
        return list(v)
    even = [(v[k] + v[k + n // 2]) / 2 for k in range(n // 2)]
    odd = [(v[k] - v[k + n // 2]) / 2 * cmath.exp(-2j * PI * k / n) for k in range(n // 2)]
    return unfold(even) + unfold(odd)


assert 1321 * 1112 == 1468952 and list(np.convolve(A, B)) == ANS and max(ANS) == 9
assert (sum(A), sum(B), sum(ANS)) == (7, 5, 35)
assert (val(A, 2), val(B, 2), val(ANS, 2)) == (25, 16, 400) and val(A, -2) == 1
assert val([3, 1], 4) == 13 and val([1, 2], 4) == 6 and 13 + 2 * 6 == 25 and 13 - 2 * 6 == 1      # 31 and 12, read in fours
assert all(abs(val(A, x) - val([3, 1], x * x) - x * val([1, 2], x * x)) < 1e-9 for x in (2, -3, 1j, UNIT[1]))
assert [val(ANS, x) for x in (1, -1, 0, -2)] == [35, 1, 2, -4]
assert np.allclose(LOOSE[::-1], [0, 0.375, 0.25, -1.875, -1.25, 1.5, 1])
assert val(A, 1j) == -2 + 1j and val(B, 1j) == 1 and val(ANS, 1j) == -2 + 1j and val(ANS, -1j) == -2 - 1j
assert val([4, 8, 5], -1) == 1 and val([1, 6, 9, 2], -1) == -2                  # the two piles, weighed at i squared
PAIRS = [6, 2], [1, 9], [4, 5], [0, 8]              # the answer's piles of two, and what they weigh at 1 and -1
assert [(val(d, 1), val(d, -1)) for d in PAIRS] == [(8, -4), (10, 8), (9, 1), (8, 8)]
assert np.allclose(unfold([val(ANS, w) for w in UNIT]), [2, 6, 9, 1, 5, 4, 8, 0])
assert POINTS == 2097152 and 21 * POINTS == 44040192 and 63 * POINTS == 132120576 and POINTS >= 2 * 10 ** 6 - 1
assert 10 ** 12 / 10 ** 9 == 1000 and round(1000 / 60) == 17 and round(8 * 63 * POINTS / 10 ** 9) == 1     # 17 minutes, an eighth of a second


# ---------- shared pieces
def P(x, y): return np.array([x, y, 0.0])


def big(n): return f"{n:,}".replace(",", "{,}")


def fold(r, t, s, lane=0.0):
    """Squaring as a motion: the point at distance r, turn t, goes to r^(1+s), t(1+s). At s = 1 it has been squared.
    On the circle, `lane` lets points on their second lap overtake on the outside, so only true pairs ever touch."""
    if lane and t >= 0.5:
        r = r * (1 + lane * smooth(min(1, s / 0.1)) * smooth(min(1, (1 - s) / 0.3)))
    return abs(r) ** (1 + s) * cmath.exp(2j * PI * t * (1 + s)) if not lane else r * cmath.exp(2j * PI * t * (1 + s))


def at(z, o=ORIGIN, u=1.0): return P(o[0] + u * z.real, o[1] + u * z.imag)


def bead(p, k=1.0, color=PINK, op=1.0):
    core = interpolate_color(color, WHITE, min(0.85, 0.35 * k - 0.1))
    return Group(GlowDot(p, color=color, radius=0.36 * k, opacity=0.8 * op), Dot(p, radius=0.08 * k, color=core, opacity=op))


def bloom(s, pts, color=PINK, k=1.0):
    """A soft flash where points land."""
    cols = color if isinstance(color, list) else [color] * len(pts)
    g = Group(*[GlowDot(p, color=c, radius=0.75 * k, opacity=0.9) for p, c in zip(pts, cols)])
    s.add(g)
    return FadeOut(g, run_time=0.9, rate_func=rush_from)


def gather(s, src, dst, T=0.8, copy=True, arc=0.0, show=True):
    """Pieces fall into dst and add up to it."""
    c = [m.copy() if copy else m for m in src]
    s.add(*c)
    p = dst.get_center()
    out = [m.animate(run_time=T, path_arc=arc).move_to(p) for m in c] + [FadeOut(m, time_span=(0.7 * T, T)) for m in c]
    return out + ([FadeIn(dst, scale=0.5, time_span=(0.65 * T, T + 0.15))] if show else [])


def after(b, phrase):
    """Move to a phrase, or carry on if the last move is still running when it's spoken."""
    if b.scene.t < b.time(phrase, search_from=0):
        b(phrase)


def row(items, center, gap, size, color=WHITE):
    n = len(items)
    return Group(*[Tex(str(d), font_size=size, color=color).move_to(P(center[0] + (k - (n - 1) / 2) * gap, center[1]))
                   for k, d in enumerate(items)])


# ---- the school grid seen whole: a million digits by a million digits
def school(p, side, op=0.3, n=20):
    x0, y0, d = p[0] - side / 2, p[1] - side / 2, side / n
    lines = [[(x0 + k * d, y0), (x0 + k * d, y0 + side)] for k in range(n + 1)] + [[(x0, y0 + k * d), (x0 + side, y0 + k * d)] for k in range(n + 1)]
    return Group(Rectangle(side, side, color=RED, fill_opacity=op, stroke_width=0).move_to(p), Shape(Geom.multiline(lines), color=RED, stroke_width=1, opacity=0.45))


def filled(p, side, part):
    """The rows of it that are done, from the top."""
    h = max(1e-3, part * side)
    return Group(Rectangle(side, h, color=RED, fill_opacity=0.55, stroke_width=0).move_to(P(p[0], p[1] + side / 2 - h / 2)),
                 Line(P(p[0] - side / 2, p[1] + side / 2 - h), P(p[0] + side / 2, p[1] + side / 2 - h), color=WHITE, stroke_width=3))


SQ, SIDE = P(-3.1, -0.4), 5.6                        # where that square stands when it's shown whole


def square_shot():
    """The square, the names of its sides, and the time it takes down its right edge."""
    sides = Group(Text("a million digits", font_size=40, color=BLUE).move_to(SQ + P(0, SIDE / 2 + 0.38)),
                  Text("a million digits", font_size=40, color=GREEN).rotate(PI / 2).move_to(SQ + P(-SIDE / 2 - 0.4, 0)))
    edge = lambda part, t, col=WHITE: Group(Line(SQ + P(SIDE / 2, SIDE / 2 - part * SIDE), SQ + P(SIDE / 2 + 0.3, SIDE / 2 - part * SIDE), color=col, stroke_width=2),
                                            Text(t, font_size=44, color=col).next_to(SQ + P(SIDE / 2 + 0.35, SIDE / 2 - part * SIDE), RIGHT, 0.1))
    return school(SQ, SIDE), sides, edge


# ---- the grid of products
GC = P(-2.5, -0.4)


def rect(W, H, nA=None, nB=None, thin=0.0, fill=0.0):
    """The grid with columns W wide and rows H tall, cut into nA by nB unit squares by faint lines."""
    X = GC[0] - sum(W) / 2 + np.concatenate([[0], np.cumsum(W)])
    Y = GC[1] + sum(H) / 2 - np.concatenate([[0], np.cumsum(H)])
    x0, x1, y0, y1 = X[0], X[-1], Y[-1], Y[0]
    lines = lambda xs, ys: Geom.multiline([[(x, y0), (x, y1)] for x in xs] + [[(x0, y), (x1, y)] for y in ys])
    out = [Rectangle(x1 - x0, y1 - y0, color=YELLOW, fill_opacity=max(fill, 1e-3), stroke_width=0).move_to(P((x0 + x1) / 2, (y0 + y1) / 2))]
    if thin > 0:
        xs = [a + (b - a) * k / n for a, b, n in zip(X, X[1:], nA) for k in range(1, n)]
        ys = [a + (b - a) * k / n for a, b, n in zip(Y, Y[1:], nB) for k in range(1, n)]
        out.append(Shape(lines(xs, ys), color=GREY_B, stroke_width=1, opacity=0.5 * thin))
    return Group(*out, Shape(lines(X, Y), color=WHITE, stroke_width=1.5))


def heads(W, H, gap=0.4):
    """Where the header digits of such a grid sit: above each column, left of each row."""
    X = GC[0] - sum(W) / 2 + np.cumsum(W) - np.array(W) / 2
    Y = GC[1] + sum(H) / 2 - np.cumsum(H) + np.array(H) / 2
    return [P(x, GC[1] + sum(H) / 2 + gap) for x in X], [P(GC[0] - sum(W) / 2 - gap, y) for y in Y]


def sheet():
    """The 4 x 4 grid of small products: squares, products, digits along the top and the left."""
    tp, lp = heads([1] * 4, [1] * 4)
    at_ = lambda i, j: P(tp[j][0], lp[i][1])
    sq = Group(*[Group(*[Square(1, stroke_width=1, color=WHITE).move_to(at_(i, j)) for j in range(4)]) for i in range(4)])
    pr = Group(*[Group(*[Tex(str(PROD[i][j]), font_size=44).move_to(at_(i, j)).set_backstroke(BLACK, 10) for j in range(4)]) for i in range(4)])
    top = Group(*[Tex(str(d), font_size=56, color=BLUE).move_to(p) for d, p in zip(A, tp)])
    left = Group(*[Tex(str(d), font_size=56, color=GREEN).move_to(p) for d, p in zip(B, lp)])
    return SimpleNamespace(sq=sq, pr=pr, top=top, left=left, at=at_)


def diagonal(k): return [(i, k - i) for i in range(3, -1, -1) if 0 <= k - i < 4]


def wts(labels, W_, H_, size=40):
    """Weights beside the header digits of a grid with columns W_ and rows H_."""
    t, l = heads(W_, H_, 0.98)
    up = [Tex(q, font_size=size, color=PINK).move_to(p) for q, p in zip(labels, t)]
    side = [Tex(q, font_size=size, color=PINK) for q in labels]
    for m, p in zip(side, l):
        m.move_to(P(p[0] + 0.2 - m.get_width() / 2, p[1]))
    return Group(Group(*up), Group(*side))


# ---- the line of x
def axis_line(o=ORIGIN, u=1.0, op=1.0):
    n = int(12 / u) + 1
    ticks = [[(o[0] + k * u, o[1] - 0.08), (o[0] + k * u, o[1] + 0.08)] for k in range(-n, n + 1)]
    return Shape(Geom.multiline([[(-12, o[1]), (12, o[1])]] + ticks), color=GREY_B, stroke_width=2, opacity=op)


def axis_numbers(vals, o=ORIGIN, u=1.0, size=28, color=GREY_B):
    out = Group()
    for v in vals:
        t = Tex(str(v), font_size=size, color=color).move_to(P(o[0] + v * u, o[1] - 0.42))
        out.add(t.shift(t[0].get_width() / 2 * LEFT) if v < 0 else t)
    return out


# ---- the grid of weighings: digits down, weighings across. It is two school squares wide.
RG = dict(x0=-4.3, y0=2.4, w=0.3, nc=32, nr=16)


def strip(k, color=RED, done=1.0):
    """One weighing: a column of digits, swept from the top down to `done`."""
    x, y, w, n = RG["x0"] + k * RG["w"], RG["y0"], RG["w"], RG["nr"]
    parts = [[(x, y - j * w), (x + w, y - j * w)] for j in range(n + 1)] + [[(x, y), (x, y - n * w)], [(x + w, y), (x + w, y - n * w)]]
    h = max(1e-3, done * n * w)
    return Group(Rectangle(w, h, color=color, fill_opacity=0.35, stroke_width=0).move_to(P(x + w / 2, y - h / 2)),
                 Shape(Geom.multiline(parts), color=color, stroke_width=1))


def pin_dots(): return Group(*[Dot(P(RG["x0"] + (k + 0.5) * RG["w"], 2.7), radius=0.055, color=YELLOW) for k in range(RG["nc"])])


def red_grid(): return Group(*[strip(k) for k in range(RG["nc"])])


def two_squares(p, side, lab=None):
    """Two trillion steps: two school squares side by side."""
    return Group(*[Group(Square(side, color=WHITE, stroke_width=3).move_to(P(p[0] + d * side / 2, p[1])),
                         *([Text(lab, font_size=48).move_to(P(p[0] + d * side / 2, p[1])).set_backstroke(BLACK, 12)] if lab else [])) for d in (-1, 1)])


def top_line(): return Line(P(-4.9, 2.7), P(5.9, 2.7), color=GREY_B, stroke_width=2)


# ---- bars you can lay end to end
RU = 0.3


def ruler(y, x0=-3.9, n=26, u=RU):
    ticks = [[(x0 + k * u, y - (0.12 if k % 5 == 0 else 0.06)), (x0 + k * u, y)] for k in range(n + 1)]
    return Shape(Geom.multiline([[(x0, y), (x0 + n * u, y)]] + ticks), color=GREY_B, stroke_width=1.5)


def bar(parts, start, color, turn=0.0, op=1.0, u=RU):
    """A bar made of lengths laid end to end from `start`, swung about `start` by `turn`."""
    out, x = Group(), start[0]
    for n in parts:
        out.add(Rectangle(n * u - 0.03, 0.34, color=color, opacity=op, stroke_width=0, fill_opacity=1.0).move_to(P(x + n * u / 2, start[1])))
        x += n * u
    return out.rotate(TAU * turn, about_point=start) if turn else out


# ---- digits as cards that can be dealt into piles
def cards(digits, weights, p, col, gap=1.1, size=72):
    """Digits in boxes, each with its weight above it. Returns boxes, digits, weights."""
    q = [P(p[0] + (k - (len(digits) - 1) / 2) * gap, p[1]) for k in range(len(digits))]
    col = col if isinstance(col, list) else [col] * len(digits)
    return Group(Group(*[RoundedRectangle(0.92, 1.08, 0.1, color=c, stroke_width=2).move_to(r) for r, c in zip(q, col)]),
                 Group(*[Tex(str(d), font_size=size, color=c).move_to(r) for d, r, c in zip(digits, q, col)]),
                 Group(*[Tex(str(w), font_size=52, color=PINK).move_to(r + 0.95 * UP) for w, r in zip(weights, q)]))


# ---- folds as one block: each row the same width, its piles halving in size
def fold_block(w, h, c, color, rows=21, op=0.75):
    dh, x0, y0 = h / rows, c[0] - w / 2, c[1] + h / 2
    cuts = [[(x0 + w * j / 2 ** k, y0 - k * dh), (x0 + w * j / 2 ** k, y0 - (k + 0.86) * dh)] for k in range(1, 7) for j in range(1, 2 ** k)]
    bars = Group(*[Rectangle(w, 0.86 * dh, color=color, fill_opacity=op, stroke_width=0)
                   .move_to(P(c[0], y0 - (k + 0.43) * dh)) for k in range(rows)])
    return Group(bars, Shape(Geom.multiline(cuts), color=BLACK, stroke_width=1.5))


def halves(k, w=11.0, y0=3.3, dh=0.62):
    """A million digits cut into 2^k piles: row k of a picture that goes down to dust."""
    n = 2 ** k
    gap = min(0.12, 0.35 * w / n)
    return Group(*[Rectangle(w / n - gap, 0.72 * dh, color=BLUE, fill_opacity=0.75, stroke_width=0).move_to(P(-w / 2 + (j + 0.5) * w / n, y0 - (k + 0.5) * dh))
                   for j in range(n)])


# ---- points on the circle
O, R = P(0, 0.3), 2.4                                # the circle of the opening stands here every time it's back


def spots(ts, o=O, r=R, S=0.0, k=1.0, shades=None, op=1.0, lane=0.15):
    """Points at turns ts, a fraction S of the way through squaring, each opposite pair in its shade, joined by its diameter."""
    n, out = len(ts), Group()
    p = [at(fold(1, t, S, lane if S else 0), o, r) if S else at(cmath.exp(2j * PI * t), o, r) for t in ts]
    col = shades or ([SHADE[i % (n // 2)] for i in range(n)] if n > 1 else [PINK])
    for i in range(n // 2):
        out.add(Line(p[i], p[i + n // 2], color=col[i], stroke_width=2, opacity=0.6 * op))
    return out.add(*[bead(q, k, c, op) for q, c in zip(p, col)])


def fold_round(s, n, T, k0, k1, o=O, r=R):
    """n evenly spaced points square themselves; they land two by two on n/2. Leaves the landed points on screen."""
    ts, S = [i / n for i in range(n)], ValueTracker(0.0)
    size = lambda x: k0 + (k1 - k0) * smooth(max(0, (x - 0.85) / 0.15))
    col = [SHADE[i % (n // 2)] for i in range(n)]
    tails = [TracedPath(lambda t=t: at(fold(1, t, S(), 0.15), o, r), color=c, stroke_width=4, tail=0.5) for t, c in zip(ts, col)]
    move = live(lambda: spots(ts, o, r, S(), size(S())))
    s.add(*tails, move)
    s.play(S.to(1, run_time=T))
    s.remove(move)
    m, was = n // 2, SHADE[:n // 2]
    e, now_ = ValueTracker(0.0), [SHADE[i % max(1, m // 2)] for i in range(m)]
    p = [at(cmath.exp(2j * PI * i / m), o, r) for i in range(m)]

    def landed():
        c = [interpolate_color(a, b, e()) for a, b in zip(was, now_)]
        d = [Line(p[i], p[i] + e() * (p[i + m // 2] - p[i]), color=c[i], stroke_width=2, opacity=0.6) for i in range(m // 2)] if e() > 0 else []
        return Group(*d, *[bead(q, k1, x) for q, x in zip(p, c)])
    rest = live(landed)
    s.add(rest)
    return rest, e, bloom(s, p, was, k1)


SIZES = ((8, 1.0, 1.3), (4, 1.3, 1.65), (2, 1.65, 2.2))     # the three folds: points, and how large a bead is before and after


def ring8(): return Group(Circle(R, color=PINK, stroke_width=2, opacity=0.5).move_to(O), spots([k / 8 for k in range(8)]))


def lattice(o, u, h=1.0, op=0.5):
    """The plane's grid of whole numbers: origin o, unit u, grown to height h of the frame."""
    n = m = int(12 / u) + 4
    up = [[(o[0] + i * u, o[1] - 9 * h), (o[0] + i * u, o[1] + 9 * h)] for i in range(-n, n + 1)]
    ac = [[(-12, o[1] + j * u), (12, o[1] + j * u)] for j in range(-m, m + 1) if j and abs(j) * u < 9 * h]
    return Shape(Geom.multiline(up + ac), color=BLUE_D, stroke_width=1, opacity=op)


def show(z, places=1):
    """A weighing as TeX: whole numbers plain, the rest to one decimal."""
    f = lambda v: str(round(v)) if abs(v - round(v)) < 1e-9 else f"{v:.{places}f}"
    a, b = z.real, z.imag
    if abs(b) < 1e-9:
        return f(a)
    im = ("" if abs(abs(b) - 1) < 1e-9 else f(abs(b))) + "i"
    return (f(a) if abs(a) > 1e-9 else "") + ("-" if b < 0 else "+" if abs(a) > 1e-9 else "") + im


def beside(m, k, gap=0.3):
    """Put a label outside the circle, next to point k."""
    z = UNIT[k]
    c = 1.25 if k % 2 else 1
    return m.move_to(at(z, O, R + gap + 0.1 * (k % 2)) + P(c * z.real * m.get_width() / 2, z.imag * m.get_height() / 2))


def pair_labels():
    """What each number weighs at each of the eight points."""
    return Group(*[beside(Group(*[Tex(show(val(d, UNIT[k])), font_size=40, color=c) for d, c in ((A, BLUE), (B, GREEN))])
                          .arrange(RIGHT if k in (2, 6) else DOWN, 0.4 if k in (2, 6) else 0.12), k) for k in range(8)])


def answer_labels(): return Group(*[beside(Tex(show(val(ANS, UNIT[k])), font_size=40 if k % 2 else 56, color=YELLOW), k) for k in range(8)])


def numbers_shot():
    """1321 and 1112 in the top corners, and the digits of their product below the circle."""
    return row(A, P(-5.4, 2.9), 0.5, 84, BLUE), row(B, P(5.4, 2.9), 0.5, 84, GREEN), row(ANS, P(0, -3.35), 0.8, 84, YELLOW)


def close_up(s, b, cues, out, T=1.0):
    """The circle folds three times, and the digits of the answer drop out of the last point."""
    for (n, k0, k1), cue in zip(SIZES, cues):
        after(b, cue)
        rest, e, fl = fold_round(s, n, T, k0, k1)
        if n > 2:
            s.play(fl, e.to(1), run_time=0.4)
            s.remove(rest)
    return rest, fl, [FadeInFromPoint(m, at(1, O, R), path_arc=-0.9) for m in out]


# ============================================================ 1
@scene(title="One run of the fast way")
def opening(s):
    corner, cols, rows_ = P(-5.9, 2.75), 420, 248
    haze = ValueTracker(0.0)                             # too fine to draw line by line: a wash, with every tenth line

    def mesh():
        x0, y0, h = corner[0], corner[1], haze()
        def lines(step, op):
            up = [[(x0 + k, y0), (x0 + k, y0 - rows_)] for k in range(0, cols + 1, step)]
            return Shape(Geom.multiline(up + [[(x0, y0 - k), (x0 + cols, y0 - k)] for k in range(0, rows_ + 1, step)]), color=RED, stroke_width=1.5, opacity=op)
        wash = Rectangle(cols, rows_, color=RED, fill_opacity=0.3 * h + 1e-3, stroke_width=0).move_to(P(x0 + cols / 2, y0 - rows_ / 2))
        return Group(wash, *([lines(1, 0.8 * (1 - h))] if h < 1 else []), *([lines(10, 0.45 * h)] if h else []))
    far = live(mesh)
    da, db = "3141592653589", "2718281"
    top = Group(*[Tex(c, font_size=64, color=BLUE).move_to(corner + P(k + 0.5, 0.55)) for k, c in enumerate(da)])
    left = Group(*[Tex(c, font_size=64, color=GREEN).move_to(corner + P(-0.55, -k - 0.5)) for k, c in enumerate(db)])
    prods = Group(*[Group(*[Tex(str(int(p) * int(q)), font_size=44).move_to(corner + P(j + 0.5, -i - 0.5)) for j, p in enumerate(da)]) for i, q in enumerate(db)])
    whole, sides, edge = square_shot()
    trill = Tex(big(10 ** 12), font_size=60, color=RED).move_to(P(4.1, 1.35))
    part = ValueTracker(0.0)
    fill = live(lambda: filled(SQ, SIDE, part()))
    e17, ehalf, e0 = edge(1, "17 minutes"), edge(0.5, "this video"), edge(0, R"$\frac{1}{8}$ of a second", YELLOW)
    with s.say("If you multiply two numbers with a million digits the way we learned at school, every digit of one meets every digit of the other. That's a trillion small products, and a computer doing a billion a second needs seventeen minutes, about twice the length of this video.") as b:
        s.play(LaggedStartMap(FadeIn, top, shift=0.3 * DOWN, lag_ratio=0.06), LaggedStartMap(FadeIn, left, shift=0.3 * RIGHT, lag_ratio=0.1), run_time=1.2)
        s.play(FadeIn(far), run_time=0.7)
        s.bring_to_back(far)
        after(b, "every digit")
        s.play(LaggedStart(*[LaggedStartMap(FadeIn, r, scale=0.5, lag_ratio=0.05) for r in prods], lag_ratio=0.25), run_time=1.9)
        s.play(FadeOut(Group(prods, top, left), time_span=(0.2, 1.1)), haze.to(1, time_span=(0.2, 1.6)),
               s.frame.animate.scale(30).move_to(corner + 30 * P(6.4, -3.3)), run_time=2.2)
        # the same red, in the frame's own units, shrinks to the whole square
        full = Rectangle(cols / 30, rows_ / 30, color=RED, fill_opacity=0.3, stroke_width=0).move_to(P(-6.4 + cols / 60, 3.3 - rows_ / 60))
        s.remove(far)
        s.frame.reset()
        s.add(full)
        s.play(Transform(full, whole[0]), FadeIn(whole[1], time_span=(0.4, 0.9)), FadeIn(sides, time_span=(0.6, 1.0)), run_time=1.0)
        after(b, "trillion"); s.play(FadeIn(trill, 0.3 * UP), run_time=0.6)
        after(b, "a billion"); s.add(fill); s.play(part.to(1, rate_func=linear), run_time=max(1.2, b.to("seventeen") - 0.2))
        s.play(FadeIn(e17, 0.2 * RIGHT), run_time=0.5)
        after(b, "about twice"); s.play(FadeIn(ehalf, 0.2 * RIGHT), run_time=0.6)

    a, b_, ans = numbers_shot()
    ring, dots = ring8()
    two, yel = pair_labels(), answer_labels()
    hair = Line(SQ + P(-SIDE / 2, SIDE / 2), SQ + P(SIDE / 2, SIDE / 2), color=YELLOW, stroke_width=4)
    with s.say("The same computer could finish in an eighth of a second, and here's how, on two small numbers. Weigh them both at these eight points on a circle, and multiply what you get at each.") as b:
        after(b, "an eighth"); s.play(part.to(0, run_time=0.5), ShowCreation(hair), FadeIn(e0, 0.2 * RIGHT), run_time=0.7)
        after(b, "here's how"); s.play(FadeOut(Group(full, whole[1], sides, trill, fill, e17, ehalf, e0, hair)), run_time=0.6)
        after(b, "two small"); s.play(LaggedStart(FadeIn(a, 0.3 * DOWN), FadeIn(b_, 0.3 * DOWN), lag_ratio=0.3), run_time=0.7)
        after(b, "Weigh them"); s.play(ShowCreation(ring), LaggedStart(*[FadeIn(m, scale=0.4) for m in dots], lag_ratio=0.08), run_time=1.0)
        s.play(LaggedStart(*[AnimationGroup(FadeInFromPoint(m[0], a.get_center()), FadeInFromPoint(m[1], b_.get_center())) for m in two], lag_ratio=0.12), run_time=1.6)
        after(b, "multiply what"); s.play(LaggedStart(*[ReplacementTransform(m, y) for m, y in zip(two, yel)], lag_ratio=0.12), run_time=1.5)
    with s.say("Then let the circle fold up, once, [pause 0.5] twice, [pause 0.5] three times, and out come the digits of the answer.") as b:
        s.play(FadeOut(yel, time_span=(0.4, 1.0)), run_time=1.0)
        s.remove(dots)
        rest, fl, drops = close_up(s, b, ("fold up", "twice", "three times"), ans, 0.8)
        s.play(fl, run_time=0.4)
        after(b, "out come"); s.play(LaggedStart(*drops, lag_ratio=0.25), run_time=1.7)
    s.say("I'll run this again at the end, when you'll know what each of those moves was for.", FlashAround(ans, buff=0.15))
    s.play(FadeOut(Group(rest, ring)), run_time=0.6)


# ============================================================ 2
@scene(title="Weighing a number")
def weighing(s):
    a, b_, ans0 = numbers_shot()
    s.add(a, b_, ans0)
    big_eq = Tex(R"7 \times 5 = 35", font_size=110, t2c={"7": BLUE, "5": GREEN}).move_to(P(0, 1.0))
    big_eq["35"].set_color(WHITE)
    t35 = Tex("35", font_size=84, color=YELLOW).move_to(P(0, -1.9))
    with s.say("The simplest way to weigh a number is to add up its digits. Here that gives seven and five, and seven times five is thirty-five, just what you get from the digits of the answer.") as b:
        b("add up"); s.play(*[LaggedStart(*[Indicate(m) for m in g], lag_ratio=0.15) for g in (a, b_)], run_time=1.3)
        after(b, "gives seven"); s.play(*gather(s, a, big_eq["7"], 0.8, arc=0.4))
        after(b, "and five"); s.play(*gather(s, b_, big_eq["5"][0], 0.8, arc=-0.4))
        after(b, "seven times"); s.play(FadeIn(big_eq[R"\times"]), run_time=0.4)
        after(b, "thirty-five"); s.play(Write(Group(big_eq["="], big_eq["35"])), run_time=0.6)
        after(b, "from the digits"); s.play(*gather(s, ans0, t35, 1.1))
        s.play(FlashAround(big_eq["35"], buff=0.15), FlashAround(t35, buff=0.15), run_time=1.0)

    g = sheet()
    ans = row(ANS, P(3.6, -0.4), 0.85, 64, YELLOW)
    cells = {(i, j): Group(g.sq[i][j], g.pr[i][j]) for i in range(4) for j in range(4)}
    lamp = {c: Square(1, color=YELLOW, stroke_width=2, fill_opacity=0.22).move_to(g.at(*c)) for c in cells}
    focus = lambda keep, T=0.5: [m.animate(run_time=T).set_opacity(1 if c in keep else 0.2) for c, m in cells.items()]
    W, H = ValueTracker([1, 1, 1, 1]), ValueTracker([1, 1, 1, 1])
    thin, fill, unit = ValueTracker(0.0), ValueTracker(0.0), ValueTracker([A, B])
    box = live(lambda: rect(W(), H(), [int(v) for v in unit()[0]], [int(v) for v in unit()[1]], thin(), fill()))
    Wa, Ha = [0.7 * v for v in A], [0.7 * v for v in B]
    n7, n5, b35 = [Tex(t, font_size=60, color=c) for t, c in (("7", BLUE), ("5", GREEN), ("35", WHITE))]

    def place(W_, H_, T, k=1.0):
        t, l = heads(W_, H_)
        return [m.animate(run_time=T).scale(k).move_to(p) for m, p in zip((*g.top, *g.left), (*t, *l))]
    with s.say("You can see why in this grid. Each digit of the answer is the total along one of these diagonals, and together they make up the whole thing, seven wide and five tall. If one goes past nine, you carry at the end.") as b:
        s.play(FadeOut(Group(big_eq, t35)), ReplacementTransform(a, g.top, path_arc=0.4), ReplacementTransform(b_, g.left, path_arc=0.6), ReplacementTransform(ans0, ans),
               LaggedStart(*[ShowCreation(q) for r in g.sq for q in r], lag_ratio=0.06), run_time=1.2)
        s.play(LaggedStart(*[FadeIn(q, scale=0.4) for r in g.pr for q in r], lag_ratio=0.12), run_time=1.2)
        after(b, "Each digit")
        d4 = [(3, 1), (2, 2), (1, 3)]
        lit = Group(*[lamp[c] for c in d4])
        s.play(*focus(d4), FadeIn(lit), Group(g.top, g.left).animate.set_opacity(0.4), run_time=0.5)
        after(b, "total along")
        s.play(*gather(s, [g.pr[i][j] for i, j in d4], ans[4], 0.9, arc=-0.6, show=False), Indicate(ans[4], time_span=(0.7, 1.3)))
        for k in (3, 5, 2, 6):
            if s.t > b.time("whole thing", search_from=0) - 0.5:
                break
            new = Group(*[lamp[c] for c in diagonal(k)])
            s.play(*focus(diagonal(k), 0.2), FadeOut(lit, run_time=0.2), FadeIn(new, run_time=0.2), Indicate(ans[k], run_time=0.4))
            lit = new
        after(b, "whole thing")
        s.play(FadeOut(lit), FadeOut(Group(g.pr, g.sq)), FadeIn(box), fill.to(0.16), W.to(Wa), H.to(Ha), thin.to(1), *place(Wa, Ha, 1.0),
               Group(g.top, g.left).animate.set_opacity(1), run_time=1.0)
        br7 = Brace(Group(*g.top), UP, buff=0.08).set_width(4.9, stretch=True).set_x(GC[0])
        br5 = Brace(Group(*g.left), LEFT, buff=0.08).set_height(3.5, stretch=True).set_y(GC[1])
        n7.next_to(br7, UP, 0.1), n5.next_to(br5, LEFT, 0.1), b35.scale(1.5).move_to(GC).set_backstroke(BLACK, 8)
        after(b, "seven wide"); s.play(GrowFromCenter(br7), FadeIn(n7, 0.2 * UP), run_time=0.6)
        after(b, "five tall"); s.play(GrowFromCenter(br5), FadeIn(n5, 0.2 * LEFT), FadeIn(b35, scale=0.6), run_time=0.7)
        after(b, "goes past nine"); s.play(Indicate(ans[4], scale=1.5), run_time=1.0)

    w10 = wts(["1000", "100", "10", "1"], Wa, Ha)
    W2, H2 = [0.2 * p * w for p, w in zip(A, (8, 4, 2, 1))], [0.2 * q * w for q, w in zip(B, (8, 4, 2, 1))]
    w2 = wts(["8", "4", "2", "1"], W2, H2)
    top2, lef2 = GC[1] + sum(H2) / 2, GC[0] - sum(W2) / 2
    bA = Brace(Line(P(lef2, top2 + 1.18), P(lef2 + 5, top2 + 1.18)), UP, buff=0.05)
    bB = Brace(Line(P(lef2 - 1.1, GC[1] - 1.6), P(lef2 - 1.1, GC[1] + 1.6)), LEFT, buff=0.05)
    n25, n16 = bA.get_tex("25", font_size=56, color=BLUE, buff=0.1), bB.get_tex("16", font_size=56, color=GREEN, buff=0.08)
    e400 = Tex(R"25 \times 16 = 400", font_size=64, t2c={"25": BLUE, "16": GREEN}).move_to(P(3.6, 1.6))
    wa = Group(*[Tex(str(2 ** (6 - k)), font_size=40, color=PINK).move_to(ans[k].get_center() + 0.72 * UP) for k in range(7)])
    t400 = Tex("400", font_size=64, color=YELLOW).move_to(P(3.6, -1.7))
    with s.say("Normally digits have weights, a thousand, a hundred, ten and one, but any number will do in place of ten. For example, with two, the first number weighs twenty-five, the second sixteen, and the answer four hundred, their product again.") as b:
        s.play(FadeOut(Group(b35, br7, br5, n7, n5)), thin.to(0), run_time=0.7)
        for k, cue in enumerate(("a thousand", "a hundred", "ten and one", "and one")):
            after(b, cue); s.play(FadeIn(Group(w10[0][k], w10[1][k]), scale=0.6), run_time=0.35)
        after(b, "place of ten"); s.play(Indicate(Group(w10[0][2], w10[1][2]), scale=1.5), run_time=0.9)
        after(b, "with two")
        s.play(*[FadeTransform(p, q, stretch=False) for u, v in zip(w10, w2) for p, q in zip(u, v)], W.to(W2), H.to(H2), *place(W2, H2, 1.2, 0.72), run_time=1.2)
        after(b, "twenty-five"); s.play(GrowFromCenter(bA), FadeIn(n25, 0.2 * UP), run_time=0.6)
        after(b, "sixteen"); s.play(GrowFromCenter(bB), FadeIn(n16, 0.2 * LEFT), run_time=0.6)
        unit.set_value([[p * w for p, w in zip(A, (8, 4, 2, 1))], [q * w for q, w in zip(B, (8, 4, 2, 1))]])
        after(b, "the answer"); s.play(LaggedStartMap(FadeIn, wa, shift=0.3 * DOWN, lag_ratio=0.15), run_time=0.7)
        after(b, "four hundred"); s.play(*gather(s, [*ans, *wa], t400, 0.9))
        after(b, "product again"); s.play(TransformFromCopy(n25, e400["25"]), TransformFromCopy(n16, e400["16"]), FadeIn(e400[R"\times"]), thin.to(1), run_time=0.8)
        s.play(Write(Group(e400["="], e400["400"])), run_time=0.6)
    s.wait(0.6)

    even, long = [1] * 4, diagonal(3)
    w1 = wts(["8", "4", "2", "1"], even, even)
    pair = Group(*[Tex(Rf"{2 ** (3 - j)} \cdot {2 ** (3 - i)}", font_size=40, color=PINK).move_to(g.at(i, j)) for i, j in long])
    eights = Group(*[Tex("8", font_size=52, color=PINK).move_to(g.at(i, j)) for i, j in long])
    lamps = Group(*[lamp[c] for c in long])
    wx = wts(["x^3", "x^2", "x", "1"], even, even, 44)
    wax = Group(*[Tex(q, font_size=44, color=PINK).move_to(m) for q, m in zip(["x^6", "x^5", "x^4", "x^3", "x^2", "x", "1"], wa)])
    three = Group(*[Tex("x^3", font_size=44, color=PINK).move_to(g.at(i, j)) for i, j in long])
    with s.say("What makes this work is that along a diagonal the two weights always multiply to the same thing, here eight. Call the number we picked x, and hold on to this diagonal for when x gets strange.") as b:
        s.play(FadeOut(Group(bA, bB, n25, n16, e400, t400)), W.to(even), H.to(even), thin.to(0), fill.to(0), *place(even, even, 0.9, 1 / 0.72),
               ReplacementTransform(w2, w1), run_time=0.9)
        after(b, "along a diagonal"); s.play(LaggedStartMap(FadeIn, lamps, lag_ratio=0.2), run_time=0.6)
        after(b, "two weights")
        s.play(LaggedStart(*[AnimationGroup(TransformFromCopy(w1[0][j], m[0]), TransformFromCopy(w1[1][i], m[2]), FadeIn(m[1]))
                             for (i, j), m in zip(long, pair)], lag_ratio=0.25), run_time=1.6)
        after(b, "here eight"); s.play(*[ReplacementTransform(m, e) for m, e in zip(pair, eights)], run_time=0.5)
        ring = SurroundingRectangle(Group(ans[3], wa[3]), buff=0.13)
        s.play(*gather(s, eights, wa[3], 0.8, show=False, arc=-0.4), ShowCreation(ring, time_span=(0.6, 1.1)))
        after(b, "Call the number"); s.play(ReplacementTransform(w1, wx), ReplacementTransform(wa, wax), ReplacementTransform(eights, three), run_time=1.0)
        after(b, "hold on to"); s.play(LaggedStart(*[Indicate(m, scale=1.15) for m in lamps], lag_ratio=0.2), FadeOut(ring), run_time=1.4)
    s.wait(0.4)
    s.clear(keep=[ans, wax])


# ============================================================ 3
@scene(title="Seven weighings would do")
def seven_pins(s):
    ans = row(ANS, P(3.6, -0.4), 0.85, 64, YELLOW)
    wax = Group(*[Tex(q, font_size=44, color=PINK).move_to(m.get_center() + 0.72 * UP) for q, m in zip(["x^6", "x^5", "x^4", "x^3", "x^2", "x", "1"], ans)])
    s.add(ans, wax)
    ax = Axes((-2.3, 1.3, 1), (-8, 12, 4), width=6.0, height=5.9)
    ax.shift(P(-3.4, -0.45))
    ax.x_axis.add_numbers([-2, -1, 1], font_size=30)
    ax.y_axis.add_numbers([4, 8, 12], font_size=30)
    xlab = Tex("x", font_size=48).next_to(ax.x_axis.line, RIGHT, 0.15)
    ylab = Text("the answer's weight at $x$", font_size=40).next_to(ax.y_axis.line, UP, 0.22)
    ylab["x"].set_color(PINK)
    SL = [P(3.9 + (k - 3) * 0.86, -0.4) for k in range(7)]
    slots = Group(*[RoundedRectangle(0.76, 0.95, 0.1, color=GREY, stroke_width=1.5).move_to(p) for p in SL])
    drift, last, T = ValueTracker(1.0), ValueTracker(1.0), ValueTracker(0.0)

    def number(k):
        wander = 4.5 + 3.8 * math.sin(1.7 * now() + 2.4 * k)
        mu = last() if k == 6 else drift()
        return DecimalNumber(mu * wander + (1 - mu) * (ANS[k] + T() * LOOSE[k]), 1, font_size=40, color=YELLOW).move_to(SL[k])
    loose = live(lambda: Group(*[number(k) for k in range(7)]))
    hy = [val(ANS, x) for x in PINS]
    pins = [Group(GlowDot(ax.c2p(x, y), color=YELLOW, radius=0.28), Dot(ax.c2p(x, y), radius=0.085, color=YELLOW)) for x, y in zip(PINS, hy)]
    off = Arrow(ax.c2p(1, 10.4), ax.c2p(1, 12.6), buff=0, color=YELLOW, thickness=3)
    pins[5] = Group(off, Tex("35", font_size=40, color=YELLOW).next_to(off, RIGHT, 0.12))
    drop = lambda k, T_=0.4: FadeIn(pins[k], 0.8 * DOWN if k != 5 else 0.5 * UP, run_time=T_, rate_func=rush_into)
    line = lambda m: [0, 0, 0, 0, 0, m, hy[0] - 0.5 * m]
    p3 = np.polyfit(PINS[:3], hy[:3], 2)
    C_ = ValueTracker(line(-3.0))
    curve = live(lambda: ax.get_graph(lambda x: np.polyval(C_(), x) + T() * np.polyval(LOOSE, x), color=YELLOW, n=400))
    with s.say("Each x costs one multiplication and gives you one fact about the answer. Two points pin down a line, and in the same way, seven of these facts pin down seven digits.") as b:
        s.play(ShowCreation(ax), FadeIn(Group(xlab, ylab), time_span=(0.6, 1.2)), run_time=1.2)
        after(b, "gives you"); s.play(drop(0), FadeOut(Group(ans, wax)), FadeIn(slots), FadeIn(loose, time_span=(0.4, 0.9)))
        s.play(FadeIn(curve, run_time=0.4), C_.to(line(9)), run_time=1.0)
        after(b, "Two points"); s.play(C_.to(line((hy[0] - hy[1]) / 1.5)), drop(1, 0.45), run_time=0.45)
        s.play(FlashAround(pins[1], buff=0.05), run_time=0.7)
        after(b, "in the same"); s.play(drop(2, 0.4), C_.to([0, 0, 0, 0, *p3]), last.to(0), run_time=0.5)
        s.play(LaggedStart(drop(3), drop(4), drop(5), lag_ratio=0.5), C_.to(ANS), drift.to(0), run_time=0.9)
        for t, d in ((0.6, 0.5), (-0.6, 0.6)):
            if s.t < b.time("seven of these", search_from=0):
                s.play(T.to(t), run_time=d)
        after(b, "seven of these"); s.play(drop(6, 0.3), T.to(0, run_time=0.3))
        lock = row(ANS, SL[3], 0.86, 60, YELLOW)
        s.remove(loose)
        s.add(lock)
        after(b, "seven digits"); s.play(LaggedStart(*[Indicate(m) for m in lock], lag_ratio=0.1), run_time=1.2)
    s.wait(0.3)

    tl, tx = top_line(), Tex("x", font_size=48).move_to(P(6.25, 2.7))
    dots, w = pin_dots(), RG["w"]
    sw = [ValueTracker(0.0), ValueTracker(0.0)]
    first = [live(lambda: strip(k, BLUE, sw[k]())) for k in range(2)]
    some = "31415926535897932384"
    dig = [Group(*[Tex(some[j], font_size=30, color=WHITE).move_to(P(RG["x0"] + (k + 0.5) * w, RG["y0"] - (j + 0.5) * w)) for j in range(16)])
           for k in range(2)]
    eye = lambda k: live(lambda: Square(w, color=YELLOW, stroke_width=3).move_to(P(RG["x0"] + (k + 0.5) * w, RG["y0"] - (min(15, int(16 * sw[k]())) + 0.5) * w)))
    br = Brace(Line(P(-4.4, -2.4), P(-4.4, 2.4)), LEFT, buff=0.05)
    nd = Text("a million\ndigits", font_size=40, color=BLUE).next_to(br, LEFT, 0.12)
    nw = Text("two million weighings", font_size=44, color=YELLOW).move_to(P(0.5, 3.3))
    both = two_squares(P(0.5, 0), 4.8, "a trillion")
    with s.say("But look at what the weighing costs. One weighing reads every digit, and a million digits need two million weighings. That fills two of those trillion-step squares before we've multiplied anything.") as b:
        flat = Line(ax.c2p(-2.3, 0), ax.c2p(1.3, 0), color=GREY_B, stroke_width=2)
        s.add(flat)
        s.play(FadeOut(Group(slots, lock, curve, ax.y_axis, ax.x_axis.numbers, ylab, *pins)),
               FadeOut(ax.x_axis.line, run_time=0.4), ReplacementTransform(flat, tl), ReplacementTransform(xlab, tx), run_time=0.9)
        after(b, "One weighing")
        e0 = eye(0)
        s.play(FadeIn(Group(first[0], dig[0])), run_time=0.4)
        s.add(e0)
        s.play(sw[0].to(1, rate_func=linear), FadeIn(dots[0], 0.4 * DOWN, time_span=(1.0, 1.4)), run_time=1.4)
        s.remove(e0)
        after(b, "a million digits"); s.play(FadeIn(Group(br, nd)), FadeIn(Group(first[1], dig[1])), sw[1].to(1, rate_func=linear), FadeIn(dots[1]), run_time=0.7)
        after(b, "two million")
        cols = red_grid()
        s.play(LaggedStart(*[FadeIn(Group(c, d), 0.3 * DOWN) for c, d in zip(cols[2:], dots[2:])], lag_ratio=0.12), FadeIn(nw),
               FadeOut(Group(*first, *dig), time_span=(0.4, 1.1)), FadeIn(cols[:2], time_span=(0.3, 1.0)), run_time=1.5)
        after(b, "two of those"); s.play(LaggedStart(*[FadeIn(m, scale=0.9) for m in both], lag_ratio=0.5), run_time=1.0)
    s.wait(0.6)
    s.play(FadeOut(Group(br, nd, nw, both)), run_time=0.6)


# ============================================================ 4
@scene(title="One long number, two short ones")
def two_for_one(s):
    cols, dots, tl, tx = red_grid(), pin_dots(), top_line(), Tex("x", font_size=48).move_to(P(6.25, 2.7))
    s.add(tl, tx, cols, dots)
    LO, LU = P(0, -2.8), 1.15
    line, nums = axis_line(LO, LU), axis_numbers(range(-5, 6), LO, LU, 34)
    CX = [-1.65, -0.55, 0.55, 1.65]
    q = ValueTracker(2.0)
    spot = lambda v: P(v * LU, LO[1])
    b1, b2 = bead(spot(2)), live(lambda: bead(spot(q())))
    lab1 = Tex("x = 2", font_size=56).align_to(P(-5.6, 0), LEFT).set_y(3.3)
    r1 = Group(*[Tex(str(v), font_size=60, color=PINK).move_to(P(c, 3.3)) for v, c in zip((8, 4, 2, 1), CX)])

    def weights(x):
        out = Group()
        for p, c in zip((3, 2, 1, 0), CX):
            t = Integer(round(x ** p), font_size=60, color=PINK).move_to(P(c, 2.45))
            out.add(t.shift(t[0].get_width() / 2 * LEFT) if x ** p < -0.5 else t)
        return out
    r2 = live(lambda: weights(q()))
    fixed, neg2, dot2 = weights(-2), Tex("x = -2", font_size=56).align_to(P(-5.6, 0), LEFT).set_y(2.45), bead(spot(-2))
    ties = Group(*[Line(P(CX[k], 3.02), P(CX[k], 2.74), color=WHITE, stroke_width=3) for k in (1, 3)])
    deck = cards(A, (8, 4, 2, 1), P(0, 1.3), [DARK, LIGHT, DARK, LIGHT])
    dg = Group(*[Tex(str(d), font_size=72, color=BLUE).move_to(m) for d, m in zip(A, deck[1])])
    with s.say("We do get to choose the x's, though, and I wonder if two of them could share the work. Put minus two next to two, and the eight and the two change sign, while the others stay put.") as b:
        s.play(FadeOut(dots), LaggedStart(*[c.animate.stretch(0.002, 1, about_edge=UP) for c in cols], lag_ratio=0.02), run_time=1.0)
        s.remove(cols)
        s.play(Transform(tl, Line(P(-7.3, LO[1]), P(7.3, LO[1]), color=GREY_B, stroke_width=2)), tx.animate.move_to(P(6.6, -2.3)),
               FadeIn(Group(line, nums), time_span=(0.6, 1.0)), run_time=1.0)
        s.remove(tl)
        after(b, "two of them"); s.play(FadeIn(b1, scale=0.3), FadeIn(lab1), LaggedStartMap(FadeIn, dg, shift=0.3 * UP), LaggedStartMap(FadeIn, r1, shift=0.3 * UP), run_time=0.8)
        after(b, "minus two next"); s.play(FadeIn(Group(b2, r2)), run_time=0.3)
        s.play(q.to(-2), FadeIn(neg2, time_span=(0.8, 1.3)), run_time=1.3)
        s.remove(r2, b2)
        s.add(fixed, dot2)
        after(b, "change sign"); s.play(*[Indicate(fixed[k], color=RED, scale=1.3) for k in (0, 2)], run_time=1.0)
        after(b, "the others"); s.play(*[ShowCreation(m) for m in ties], run_time=0.6)

    Y, x0 = -1.35, -3.9
    base, hinge = P(x0, Y + 0.22), P(x0 + 13 * RU, Y + 0.22)
    rl, turn = ruler(Y), ValueTracker(0.0)
    lit = bar([4, 4, 4, 1], base, LIGHT)
    drk = live(lambda: bar([8, 2, 2], hinge, DARK, turn()))
    n13 = Tex("13", font_size=60, color=LIGHT).next_to(lit, UP, 0.12)
    n12 = Tex("12", font_size=60, color=DARK).move_to(hinge + P(6 * RU, 0.55))
    hy = Dot(hinge, radius=0.07, color=WHITE)
    tip = lambda v: Tex(str(v), font_size=60, color=BLUE).move_to(P(x0 + v * RU, Y - 0.5))
    n25, n1 = tip(25), tip(1)
    mark = lambda v: Line(P(x0 + v * RU, Y + 0.5), P(x0 + v * RU, Y - 0.18), color=YELLOW, stroke_width=2)
    m25, m1 = mark(25), mark(1)
    with s.say("So these two digits are steady, and these two flip. The steady ones weigh thirteen and the flipping ones twelve, and there's our twenty-five. At minus two, the same twelve swings the other way and lands on one.") as b:
        s.play(*[dg[k].animate.set_color(LIGHT).scale(1.25) for k in (1, 3)], FadeOut(ties), run_time=0.5)
        after(b, "these two flip"); s.play(*[dg[k].animate.set_color(DARK).scale(1.25) for k in (0, 2)], *[dg[k].animate.scale(0.8) for k in (1, 3)], FadeIn(rl), run_time=0.6)
        after(b, "The steady ones"); s.play(*[dg[k].animate.scale(0.8) for k in (0, 2)], run_time=0.3)
        s.play(FadeTransform(Group(dg[1], dg[3]).copy(), lit), FadeIn(n13, time_span=(0.4, 0.8)), run_time=0.8)
        after(b, "flipping ones"); s.play(FadeTransform(Group(dg[0], dg[2]).copy(), drk), FadeIn(n12, time_span=(0.5, 0.9)), FadeIn(hy), run_time=0.9)
        after(b, "twenty-five"); s.play(ShowCreation(m25), FadeIn(n25, 0.2 * DOWN), run_time=0.6)
        ghost = bar([8, 2, 2], hinge, DARK, op=0.3)
        after(b, "twelve swings")
        s.add(ghost, drk, hy)
        s.play(turn.to(0.5), FadeOut(n12, run_time=0.2), run_time=1.6)
        after(b, "lands on"); s.play(ShowCreation(m1), FadeIn(n1, 0.2 * DOWN), run_time=0.5)
    s.wait(0.6)

    # ---- the long number comes apart
    PY, BY = 0.35, -1.0
    left, right = cards([3, 1], (4, 1), P(-4.4, PY), LIGHT, 1.0), cards([1, 2], (4, 1), P(3.1, PY), DARK, 1.0)
    w82 = cards([1, 2], (8, 2), P(3.1, PY), DARK, 1.0)[2]
    lbar = bar([4, 4, 4, 1], P(-5.35, BY), LIGHT)
    rbar = bar([8, 2, 2], P(2.15, BY), DARK)
    cut = bar([4, 4, 1, 1, 1, 1], P(2.15, BY), DARK)
    sixes = [bar([4, 1, 1], P(2.15, BY + d), DARK) for d in (0.0, -0.44)]
    lf = Text("in fours", font_size=48, color=LIGHT).next_to(left[0], RIGHT, 0.35)
    rf = Text("in fours", font_size=48, color=DARK).next_to(right[0], RIGHT, 0.35)
    two = Tex(R"2 \,\cdot", font_size=80, color=PINK).next_to(right[0], LEFT, 0.25)
    ghosts = deck.copy().shift(0.95 * UP)
    with s.say("Now slide the two kinds apart. The steady digits are three and one, with weights four and one. That's a two-digit number, three-one, written in fours instead of tens.") as b:
        s.play(FadeOut(Group(rl, lit, drk, ghost, hy, n13, n25, n1, m25, m1, lab1, neg2, fixed)), dg.animate.shift(0.95 * UP), FadeIn(ghosts[0], time_span=(0.3, 0.7)),
               *[m.animate.move_to(g) for m, g in zip(r1, ghosts[2])], run_time=0.7)
        s.remove(dg, r1)
        s.add(ghosts)
        moving = ghosts.copy()
        s.add(moving)
        to = {1: (left, 0), 3: (left, 1), 0: (right, 0), 2: (right, 1)}
        after(b, "slide the")
        s.play(ghosts.animate.set_opacity(0.22),
               *[moving[part][k].animate(path_arc=0.15).move_to((w82 if part == 2 and pile is right else pile[part])[j]) for k, (pile, j) in to.items() for part in range(3)], run_time=1.6)
        s.remove(moving)
        s.add(left, right[0], right[1], w82)
        s.play(Group(right[0], right[1], w82).animate.set_opacity(0.3), run_time=0.3)
        after(b, "three and one"); s.play(LaggedStart(*[Indicate(m, scale=1.3) for m in left[1]], lag_ratio=0.5), run_time=1.0)
        after(b, "four and one"); s.play(LaggedStart(*[Indicate(m, scale=1.4) for m in left[2]], lag_ratio=0.5), run_time=1.0)
        after(b, "a two-digit"); s.play(LaggedStart(*[FadeIn(m, 0.3 * DOWN) for m in lbar], lag_ratio=0.3), run_time=1.0)
        after(b, "in fours"); s.play(FadeIn(lf, 0.2 * RIGHT), run_time=0.6)
    with s.say("The flipping digits are one and two, with weights eight and two. Take a two out of those weights, and they're four and one again. This pile is one-two, also in fours.") as b:
        s.play(Group(right[0], right[1], w82).animate.set_opacity(1), run_time=0.4)
        after(b, "one and two"); s.play(LaggedStart(*[Indicate(m, scale=1.3) for m in right[1]], lag_ratio=0.5), run_time=0.9)
        after(b, "eight and two"); s.play(LaggedStart(*[FadeIn(m, 0.3 * DOWN) for m in rbar], lag_ratio=0.3), LaggedStart(*[Indicate(m, scale=1.4) for m in w82], lag_ratio=0.5), run_time=1.0)
        after(b, "Take a two")
        s.remove(rbar); s.add(cut)
        s.play(*[TransformFromCopy(m, two) for m in w82], *[ReplacementTransform(m, n) for m, n in zip(w82, right[2])], run_time=1.0)
        s.play(*[cut[k].animate.move_to(sixes[k % 2][k // 2]) for k in range(6)], run_time=0.8)
        after(b, "four and one"); s.play(*[Indicate(m, scale=1.4) for m in right[2]], run_time=0.8)
        after(b, "also in fours"); s.play(FadeIn(rf, 0.2 * RIGHT), run_time=0.6)
    b4 = bead(spot(4), 1.35)
    arcs = Group(CurvedArrow(spot(2) + 0.15 * UP, spot(4) + 0.15 * UP, path_arc=-1.3, color=PINK, thickness=3, buff=0.05),
                 CurvedArrow(spot(-2) + 0.15 * UP, spot(4) + 0.15 * UP, path_arc=-0.6, color=PINK, thickness=3, buff=0.05))
    with s.say("One long number became two short ones, and both want the same point, four, the square of two and of minus two.") as b:
        s.play(Indicate(ghosts, scale=1.04), run_time=0.8)
        after(b, "two short"); s.play(*[FlashAround(Group(g[0], g[2]), buff=0.12) for g in (left, right)], run_time=1.0)
        after(b, "same point"); s.play(*[TransformFromCopy(g[2][0], b4) for g in (left, right)], run_time=1.1)
        after(b, "the square of"); s.play(LaggedStart(*[FadeIn(m) for m in arcs], lag_ratio=0.6), run_time=1.3)
    s.wait(0.5)

    t13, t6 = Tex("13", font_size=60, color=LIGHT).next_to(lbar, RIGHT, 0.2), Tex("6", font_size=60, color=DARK).next_to(sixes[0], RIGHT, 0.2)
    joined = Group(bar([4, 1, 1], P(2.15, BY), DARK), bar([4, 1, 1], P(2.15 + 6 * RU, BY), DARK))
    t12 = Tex("12", font_size=60, color=DARK).next_to(joined, RIGHT, 0.2)
    eqs = [Tex(t, font_size=68).move_to(P(0, y)) for t, y in ((R"13 + 12 = 25", 3.1), (R"13 - 12 = 1", 2.25))]
    for e in eqs:
        e["13"].set_color(LIGHT), e["12"].set_color(DARK)
    eqs[1].shift((eqs[0]["="].get_center()[0] - eqs[1]["="].get_center()[0]) * RIGHT)
    with s.say("In other words, you can leave the long number alone. Weigh three-one at four and you get thirteen. Weigh one-two at four and you get six, put the two back, and that's twelve. One sum and one difference, and you have both weights.") as b:
        after(b, "leave the long"); s.play(FadeOut(ghosts, 0.4 * UP), run_time=0.8)
        after(b, "Weigh three-one"); s.play(Indicate(left[1]), run_time=0.8)
        after(b, "thirteen"); s.play(TransformFromCopy(lbar, t13), run_time=0.7)
        after(b, "Weigh one-two"); s.play(Indicate(right[1]), run_time=0.8)
        after(b, "you get six"); s.play(TransformFromCopy(sixes[0], t6), run_time=0.7)
        after(b, "put the two"); s.play(Indicate(two, scale=1.3), *[cut[2 * k + r].animate.move_to(joined[r][k]) for k in range(3) for r in range(2)], ReplacementTransform(t6, t12), run_time=1.0)
        after(b, "One sum"); s.play(TransformFromCopy(t13, eqs[0]["13"]), TransformFromCopy(t12, eqs[0]["12"]), FadeIn(eqs[0], time_span=(0.5, 1.0)), run_time=1.0)
        after(b, "one difference"); s.play(TransformFromCopy(t13, eqs[1]["13"]), TransformFromCopy(t12, eqs[1]["12"]), FadeIn(eqs[1], time_span=(0.5, 1.0)), run_time=1.0)
    s.wait(0.7)

    lack = Group(Circle(0.24, color=PINK, stroke_width=3).move_to(spot(-4)), Tex("?", font_size=72, color=PINK).move_to(spot(-4) + 0.65 * UP))
    piles = [halves(k) for k in range(8)]
    with s.say("Imagine doing this again and again. A million digits would split into two piles, then four, then eight, down to single digits, and a single digit weighs itself. But for that, the new points have to come in pairs too, and this four would need a minus four.") as b:
        s.play(FadeOut(Group(left, right, lbar, cut, lf, rf, two, t13, t12, *eqs)), run_time=0.7)
        name = Text("a million digits", font_size=36, color=WHITE).move_to(piles[0]).set_backstroke(BLUE_E, 6)
        after(b, "A million"); s.play(FadeIn(Group(piles[0], name)), run_time=0.5)
        for k, cue in ((1, "two piles"), (2, "then four"), (3, "then eight")):
            after(b, cue)
            src = Group(*[m.copy() for m in piles[k - 1] for _ in range(2)])
            s.play(*[ReplacementTransform(m, n) for m, n in zip(src, piles[k])], run_time=0.6)
        after(b, "down to"); s.play(LaggedStart(*[FadeIn(p, 0.3 * DOWN) for p in piles[4:]], lag_ratio=0.3), run_time=1.1)
        after(b, "weighs itself"); s.play(LaggedStart(*[Indicate(m, scale=1.0) for m in piles[7]], lag_ratio=0.01), run_time=0.8)
        after(b, "the new points"); s.play(Group(*piles, name).animate.set_opacity(0.3), Indicate(b4, scale=1.4), run_time=0.9)
        after(b, "a minus four"); s.play(FadeIn(lack, scale=0.6), run_time=0.7)
    s.wait(0.5)
    s.clear(keep=[line])


# ============================================================ 5
@scene(title="The line folds once")
def folds_once(s):
    o, u0, S, S2 = ValueTracker([0, -2.8]), ValueTracker(1.15), ValueTracker(0.0), ValueTracker(0.0)
    u, y = lambda: u0() ** (1 - S()) * 0.4 ** S(), 1.0
    line = live(lambda: axis_line(o(), u()))
    s.add(line)
    size = lambda v: 1 + 0.35 * smooth(max(0.0, (v - 0.85) / 0.15))
    # r > 0 sits at no turn, the negative half at half a turn: the same fold for all of them
    pts = [(r, t) for r in (1, 2, 3, 4) for t in (0.0, 0.5)]
    dots = live(lambda: Group(*[bead(at(fold(r, t, S()), o(), u()), size(S()), SHADE[r - 1]) for r, t in pts]))
    labs = live(lambda: axis_numbers([-4, -3, -2, -1, 1, 2, 3, 4], o(), u(), 44, PINK))
    sheet_ = lambda T, col=WHITE: live(lambda: Line(at(0j, o()), at(8 * cmath.exp(1j * PI * (1 + T())), o()), color=col, stroke_width=4))
    ray, ray2 = sheet_(S), sheet_(S2)
    ghosts = live(lambda: Group(*[bead(at(fold(r, t, 0), o(), u()), 1, SHADE[r - 1], 0.25) for r, t in pts]))
    left = Line(P(-7.3, y), P(0, y), color=RED, stroke_width=6)
    work = Group(*[school(P(d * 1.35, -1.75), 2.7, n=10) for d in (-1, 1)])
    with s.say("So take eight points in four pairs. Squaring folds this line at zero, each minus lands on its plus, and half the work is gone. To fold it again we'd need pairs among these four, but a square is never negative, and they've all landed on the same side.") as b:
        s.play(o.to([0, y]), u0.to(0.85), run_time=0.8)
        s.play(FadeIn(dots, scale=0.6), FadeIn(labs), run_time=0.6)
        after(b, "Squaring folds"); s.play(FadeOut(labs), FadeIn(ray), run_time=0.4)
        s.bring_to_front(dots)
        s.add(ghosts)
        s.bring_to_back(ghosts)
        tails = [TracedPath(lambda: at(fold(r, t, S()), o(), u()), color=SHADE[r - 1], stroke_width=4, tail=0.5) for r, t in pts]
        s.add(*tails)
        s.play(S.to(1), run_time=max(2.2, b.to("on its plus") - 0.2))
        s.remove(ray)
        now4 = live(lambda: Group(*[bead(at(fold(r * r, 0, S2()), o(), u()), 1.35, SHADE[r - 1]) for r in (1, 2, 3, 4)]))
        s.remove(dots)
        s.add(now4)
        sq = Group(*[Tex(str(r * r), font_size=48, color=PINK).move_to(P(0.4 * r * r, y + 0.65)) for r in (1, 2, 3, 4)])
        s.play(bloom(s, [P(0.4 * r * r, y) for r in (1, 2, 3, 4)], SHADE), LaggedStartMap(FadeIn, sq, shift=0.2 * UP), FadeOut(ghosts), FadeIn(work, run_time=0.5), run_time=0.8)
        after(b, "is gone"); s.play(work[1].animate.set_opacity(0.08), run_time=0.7)
        after(b, "pairs among"); s.play(FadeOut(work), run_time=0.3)
        s.add(ray2)
        s.bring_to_front(now4)
        s.play(S2.to(1), FadeOut(sq, run_time=0.3), run_time=1.6)
        s.play(S2.to(0), run_time=0.7)
        s.remove(ray2)
        after(b, "never negative"); s.play(FadeIn(left), run_time=0.5)
        after(b, "the same side"); s.play(FadeOut(left), FadeIn(sq), run_time=0.8)
    s.wait(0.8)
    s.play(FadeOut(sq), run_time=0.5)


# ============================================================ 6
@scene(title="Half of a half turn")
def backwards(s):
    o, u = ValueTracker([0, 1.0]), ValueTracker(0.4)
    line = live(lambda: axis_line(o(), u()))
    four = live(lambda: Group(*[bead(at(complex(r * r), o(), u()), 1.35, SHADE[r - 1]) for r in (2, 3, 4)]))
    one = live(lambda: bead(at(1 + 0j, o(), u()), 1.2))
    s.add(line, four, one)
    name = lambda z, tex, d, size=60: Tex(tex, font_size=size, color=PINK).move_to(at(z, O, R) + d)
    l1, lm = name(1, "1", P(0.36, -0.48)), name(-1, "-1", P(-0.5, -0.48))
    S = ValueTracker(1.0)
    ray = live(lambda: Line(O, at(8 * cmath.exp(1j * PI * (1 + S())), O), color=WHITE, stroke_width=4))
    minus = live(lambda: bead(at(fold(1, 0.5, S()), O, R), 1.2))
    ty = -3.0
    tline = Group(Line(P(-5.9, ty), P(5.9, ty), color=GREY, stroke_width=1.5), Line(P(0, ty - 0.1), P(0, ty + 0.1), color=GREY, stroke_width=1.5))
    tp = lambda v: P(R * v, ty)
    tb, ring = bead(tp(1), 1.0, op=0.75), Circle(0.2, color=PINK, stroke_width=3).move_to(tp(-1))
    t1, tm = Tex("1", font_size=48, color=PINK).move_to(tp(1) + P(0.42, -0.42)), Tex("-1", font_size=48, color=PINK).move_to(tp(-1) + P(-0.6, -0.42))
    ar = Group(Arrow(at(1, O, R), tp(1), buff=0.35, color=GREY_B, thickness=3), Arrow(at(-1, O, R), tp(1), buff=0.35, color=GREY_B, thickness=3))
    v = ValueTracker(1.45)
    tries = live(lambda: Group(DashedLine(P(R * v(), O[1] - 0.25), P(R * v() ** 2, ty + 0.2), color=GREY, stroke_width=1.5),
                               Circle(0.2, color=PINK, stroke_width=3).move_to(P(R * v(), O[1])),
                               Tex("?", font_size=60, color=PINK).move_to(P(R * v(), O[1] + 0.6)),
                               bead(P(R * v() ** 2, ty), 0.9, op=0.9)))
    with s.say("Let's work backwards. Suppose the last fold leaves one point, at one. Before it there were two, one and minus one. Before those we need two that square to one, and here they are, and two that square to minus one, and that's where the line lets us down.") as b:
        b("backwards"); s.play(u.to(R), o.to([O[0], O[1]]), run_time=1.6)
        s.remove(four)
        after(b, "at one"); s.play(FadeIn(l1), run_time=0.4)
        after(b, "Before it"); s.play(FadeIn(ray), run_time=0.3)
        tail = TracedPath(lambda: at(fold(1, 0.5, S()), O, R), color=PINK, stroke_width=4, tail=0.5)
        s.add(tail, minus)
        s.play(S.to(0), run_time=1.4)
        s.play(FadeOut(ray), FadeIn(lm), run_time=0.4)
        after(b, "Before those"); s.play(FadeIn(tline), FadeIn(tb), FadeIn(t1), run_time=0.7)
        after(b, "here they are"); s.play(*[GrowArrow(a) for a in ar], run_time=0.8)
        after(b, "and two that"); s.play(FadeOut(ar), FadeIn(Group(ring, tm)), run_time=0.5)
        s.play(FadeIn(tries), Group(l1, lm).animate.set_opacity(0.3), run_time=0.4)
        s.play(v.to(0.3), run_time=0.9)
        s.play(v.to(-1.4), run_time=1.5)
        s.play(v.to(-0.12), run_time=0.9)

    th = ValueTracker(0.0)
    swing = live(lambda: Group(Line(at(-2.7 * cmath.exp(2j * PI * th()), O, R), at(2.7 * cmath.exp(2j * PI * th()), O, R), color=WHITE, stroke_width=3),
                               *[bead(at(z * cmath.exp(2j * PI * th()), O, R), 1.2) for z in (1, -1)]))
    arc = live(lambda: Arc(0, max(1e-3, TAU * th()), R, O, color=YELLOW, stroke_width=3))
    times = Tex(R"\times (-1)", font_size=72, color=YELLOW).move_to(P(4.3, 2.6))
    keep_arc = Arc(0, PI, R, O, color=YELLOW, stroke_width=3)
    top = at(1j, O, R)
    tick = Line(top + 0.16 * DOWN, top + 0.16 * UP, color=YELLOW, stroke_width=3)
    minus2 = bead(at(-1, O, R), 1.2)
    ring2 = Circle(0.24, color=PINK, stroke_width=3).move_to(top)
    with s.say("Multiplying by minus one swings the whole line through half a turn, and what we want is something that makes half a turn when done twice.") as b:
        s.play(FadeOut(Group(tries, ring, tm, tline, tb, t1)), Group(l1, lm).animate.set_opacity(1), run_time=0.5)
        b("minus one"); s.play(FadeIn(swing), FadeIn(times), run_time=0.4)
        s.add(arc)
        s.play(th.to(0.5), run_time=2.2)
        s.add(keep_arc, minus2)
        s.remove(arc, minus)
        s.play(FadeOut(Group(swing, times)), run_time=0.5)
        after(b, "twice"); s.play(ShowCreation(tick), FadeIn(ring2), run_time=0.6)
    s.checkpoint("6.2", "Multiplying by -1 is half a turn. What, done twice, makes half a turn?")
    s.wait(2.2)
    e, g, F, h = ValueTracker(0.0), ValueTracker(0.0), ValueTracker(0.0), ValueTracker(0.0)
    climb = live(lambda: bead(at(cmath.exp(0.5j * PI * e()), O, R), 1.2))
    ctail = TracedPath(lambda: at(cmath.exp(0.5j * PI * e()), O, R), color=PINK, stroke_width=5, tail=0.6)
    s.add(ctail, climb)
    li, lmi = Tex("i", font_size=84, color=PINK).move_to(top + P(0.5, 0.42)), Tex("-i", font_size=72, color=PINK).move_to(at(-1j, O, R) + P(0.65, -0.35))
    plane = live(lambda: lattice(o(), u(), g()))
    down = live(lambda: bead(at(cmath.exp(-0.5j * PI * F()), O, R), 1.2))
    low = live(lambda: Arc(0, -max(1e-3, PI / 2 * F()), R, O, color=YELLOW, stroke_width=3))
    new = live(lambda: Group(*[bead(at(1j ** k * cmath.exp(0.25j * PI * h()), O, R), 1.0) for k in range(4)]))
    first, two = ring8(), pair_labels()
    with s.say("A quarter turn does that, and it takes us off the line, which is why we couldn't find it. This is i. Minus i does it too, turning the other way, and four more points fit halfway between. This is the circle we started with.") as b:
        s.play(e.to(1), run_time=1.5)
        s.play(bloom(s, [top]), FadeOut(Group(ring2, tick)), run_time=0.7)
        after(b, "off the line")
        s.add(plane)
        s.bring_to_back(plane)
        s.play(g.to(1), run_time=1.6)
        after(b, "This is i"); s.play(Write(li), run_time=0.7)
        after(b, "Minus i"); s.add(low, down); s.play(F.to(1), FadeIn(lmi, time_span=(0.7, 1.1)), run_time=1.1)
        after(b, "four more"); s.add(new); s.play(h.to(1), run_time=1.0)
        after(b, "This is the circle")
        s.play(FadeIn(first), FadeOut(Group(plane, line, keep_arc, low, one, minus2, climb, down, new, l1, lm, li, lmi)), run_time=0.9)
        s.play(LaggedStart(*[FadeIn(m, scale=0.7) for m in two], lag_ratio=0.05), run_time=0.8)
    s.wait(0.8)
    s.play(FadeOut(two), run_time=0.5)


# ============================================================ 7
@scene(title="The circle keeps folding")
def the_fold(s):
    ring, dots = ring8()
    s.add(ring, dots)
    g = ValueTracker(0.0)
    names = Group(*[Tex(t, font_size=60, color=PINK).move_to(at(z, O, R + d)) for t, z, d in (("1", 1, 0.45), ("i", 1j, 0.5), ("-1", -1, 0.6), ("-i", -1j, 0.5))])
    arc = lambda a0, a1, col: Arc(TAU * a0, TAU * max(1e-4, a1 - a0), 1.0, O, color=col, stroke_width=5)
    walker = live(lambda: Group(arc(0, min(g(), 1) / 8, YELLOW), arc(1 / 8, max(1 / 8, g() / 8), WHITE) if g() > 1 else Group(),
                                Line(O, at(cmath.exp(2j * PI * g() / 8), O, R), color=WHITE, stroke_width=3),
                                bead(at(cmath.exp(2j * PI * g() / 8), O, R), 1.15, WHITE)))
    facing = Circle(0.3, color=YELLOW, stroke_width=3).move_to(at(UNIT[5], O, R))
    with s.say("Multiplying by a point on this circle turns you by its angle, and that means squaring doubles it. For example, this point, an eighth of a turn round, goes up to i. Think about where the one opposite it goes, and then watch all eight.") as b:
        s.play(FadeIn(names), run_time=0.5)
        after(b, "turns you by"); s.add(walker); s.play(g.to(1), run_time=1.1)
        after(b, "this point"); s.play(Indicate(walker, scale=1.0), run_time=0.7)
        after(b, "goes up"); s.play(g.to(2), run_time=1.1)
        after(b, "the one opposite"); s.play(ShowCreation(facing), run_time=0.6)
        after(b, "and then watch"); s.play(FadeOut(Group(walker, names, facing)), run_time=0.6)
    s.checkpoint("7.1", "Every point doubles its turn. Where do the eight land?")
    s.wait(1.0)

    # ---- the fold: no words
    s.remove(dots)
    for (n, k0, k1), T in zip(SIZES, (3.2, 2.0, 1.4)):
        rest, e, fl = fold_round(s, n, T, k0, k1)
        s.play(fl, run_time=0.8)
        if n > 2:
            s.play(e.to(1), run_time=0.6)
            s.remove(rest)
    s.wait(2.0)

    turn, both = ValueTracker(0.0), ring8()[1]
    half = live(lambda: Arc(PI / 4, max(1e-3, PI * turn()), R + 0.28, O, color=YELLOW, stroke_width=5))
    pair = Group(*[Circle(0.3, color=YELLOW, stroke_width=3).move_to(at(UNIT[k], O, R)) for k in (1, 5)])
    with s.say("They land in pairs, because half a turn, doubled, is a whole one. And what I love is that the points left over are opposite each other again. From any power of two, that goes on until there's one point left.") as b:
        s.play(FadeOut(rest), FadeIn(both), run_time=0.5)
        after(b, "half a turn"); s.add(half); s.play(ShowCreation(pair), turn.to(1), run_time=1.0)
        after(b, "doubled"); s.play(FadeOut(Group(half, pair)), run_time=0.3)
        s.remove(both)
        rest, e, fl = fold_round(s, 8, 1.7, 1.0, 1.3)
        s.play(fl, run_time=0.6)
        after(b, "opposite each other"); s.play(e.to(1), run_time=0.8)
        after(b, "that goes on"); s.remove(rest)
        rest, e, fl = fold_round(s, 4, 1.0, 1.3, 1.65)
        s.play(fl.set_anim_args(run_time=0.3), e.to(1), run_time=0.3)
        s.remove(rest)
        rest, e, fl = fold_round(s, 2, 0.9, 1.65, 2.2)
        s.play(fl, run_time=0.6)
    s.wait(0.4)

    cols, sq2 = red_grid(), two_squares(P(0.5, 0), 4.8)
    br = Brace(Line(P(-4.4, -2.4), P(-4.4, 2.4)), LEFT, buff=0.05)
    nd = Text("a million\nrows", font_size=40, color=RED).next_to(br, LEFT, 0.12)
    blk = fold_block(9.6, 4.8, P(0.5, 0), BLUE)
    n21 = Text("21 rows", font_size=44, color=BLUE).next_to(br, LEFT, 0.12)
    wide = Text("two million points", font_size=44, color=YELLOW).move_to(P(0.5, 3.0))
    count = Tex(R"21 \times 2{,}097{,}152 = 44{,}040{,}192", font_size=60).move_to(P(0.5, -3.2))
    count["21"][0].set_color(BLUE), count[R"2{,}097{,}152"].set_color(YELLOW)
    with s.say("Remember those two squares, a million rows tall? A fold halves the points and doubles the piles, for the price of one row. After twenty-one rows, every pile is a single digit.") as b:
        s.play(FadeOut(Group(rest, ring)), FadeIn(Group(cols, sq2)), run_time=0.7)
        after(b, "a million rows"); s.play(GrowFromCenter(br), FadeIn(nd), run_time=0.6)
        after(b, "A fold halves"); s.play(FadeOut(Group(sq2, br, nd)), LaggedStart(*[c.animate.stretch(0.002, 1, about_edge=UP) for c in cols], lag_ratio=0.02), FadeIn(wide), run_time=1.0)
        s.play(FadeOut(cols, time_span=(0.2, 0.5)), FadeIn(Group(blk[0][0]), run_time=0.4))
        after(b, "one row"); s.play(FlashAround(blk[0][0], buff=0.05), run_time=0.8)
        after(b, "After twenty-one"); s.play(LaggedStart(*[FadeIn(m, 0.2 * DOWN) for m in blk[0][1:]], lag_ratio=0.2), FadeIn(blk[1], time_span=(0.4, 1.2)), GrowFromCenter(br), FadeIn(n21), run_time=1.3)
        after(b, "single digit"); s.play(FadeIn(count, 0.3 * UP), run_time=0.7)
    s.wait(0.8)
    s.clear()


# ============================================================ 8
@scene(title="Can a digit weigh i?")
def weigh_at_i(s):
    Wa, Ha = [0.7 * v for v in A], [0.7 * v for v in B]
    box = rect(Wa, Ha, A, B, 1.0, 0.16)
    t, l = heads(Wa, Ha)
    hd = Group(*[Tex(str(d), font_size=56, color=BLUE).move_to(p) for d, p in zip(A, t)], *[Tex(str(d), font_size=56, color=GREEN).move_to(p) for d, p in zip(B, l)])
    br7 = Brace(Group(*hd[:4]), UP, buff=0.08).set_width(4.9, stretch=True).set_x(GC[0])
    n7 = br7.get_tex("7", font_size=60, color=BLUE)
    Group(box, hd, br7, n7).shift(P(2.7, 0))
    ni = Tex("i", font_size=84, color=PINK).move_to(n7).shift(0.1 * UP)
    qs = Tex("?", font_size=96, color=PINK).next_to(ni, RIGHT, 0.4)

    U, C0 = 1.25, P(-1.9, -0.9)
    plane, line = lattice(C0, U), axis_line(C0, U)
    dots = Group(*[bead(at(z, C0, U)) for z in (1, 1j, -1)])
    li = Tex("i", font_size=60, color=PINK).move_to(at(1j, C0, U) + P(0.32, 0.32)).set_backstroke(BLACK, 8)
    path = [0, 1, 1 + 2j, -2 + 2j, -2 + 1j]
    arrows = [Arrow(at(complex(p), C0, U), at(complex(q), C0, U), buff=0, color=BLUE, thickness=5) for p, q in zip(path, path[1:])]
    num = Tex("1321", font_size=84, color=BLUE).move_to(P(4.7, 3.15)).set_backstroke(BLACK, 8)
    rows = Group()
    for k, (d, w, words) in enumerate(((1, "1", "no turn"), (2, "i", "one quarter"), (3, "i^2", "two quarters"), (1, "i^3", "three quarters"))):
        m = Tex(Rf"{d} \cdot {w}", font_size=60)
        m[0].set_color(BLUE)
        m[2:].set_color(PINK)
        m.align_to(P(2.7, 0), LEFT).shift((2.0 - 0.83 * k - m[0].get_center()[1]) * UP)
        rows.add(Group(m, Text(words, font_size=40, color=GREY_B).align_to(P(4.3, 0), LEFT).set_y(m[0].get_center()[1])).set_backstroke(BLACK, 8))
    endp = Group(Dot(at(-2 + 1j, C0, U), radius=0.12, color=BLUE),
                 Tex("-2 + i", font_size=60, color=BLUE).set_backstroke(BLACK, 8).next_to(at(-2 + 1j, C0, U), DOWN, 0.3))
    with s.say("But how can a digit weigh i? You can't draw a rectangle that's i wide, but you can walk.") as b:
        s.play(FadeIn(Group(box, hd)), GrowFromCenter(br7), FadeIn(n7), run_time=0.8)
        after(b, "i wide"); s.play(FadeTransform(n7, ni, stretch=False), FadeIn(qs, 0.2 * RIGHT), Group(box, hd).animate.set_opacity(0.3), run_time=0.7)
        after(b, "you can walk"); s.play(FadeOut(Group(box, hd, br7, ni, qs)), FadeIn(Group(plane, line)), FadeIn(dots), FadeIn(li), run_time=0.8)
    with s.say("In our first number, the one at the end is a step to the right. The two gets a quarter turn and goes up, the three gets two and goes left, the last one gets three and goes down, to minus two plus i.") as b:
        s.play(FadeIn(num), run_time=0.5)
        for k, cue in enumerate(("the one at", "The two gets", "the three gets", "the last one")):
            after(b, cue)
            s.play(TransformFromCopy(num[3 - k], rows[k][0][0]), FadeIn(Group(*rows[k][0][1:], rows[k][1]), time_span=(0.3, 0.7)), GrowArrow(arrows[k]), run_time=0.9)
        after(b, "minus two plus"); s.play(FadeIn(endp, scale=0.5), run_time=0.6)
    s.wait(0.6)

    # the diagonal, with its quarter turns counted
    k_ = 1.32
    g = sheet()
    grid = Group(g.sq, g.top, g.left)
    even = [1] * 4
    w = wts(["i^3", "i^2", "i", "1"], even, even, 40)
    Group(grid, w).scale(k_, about_point=GC).move_to(P(-3.0, 0))
    long = diagonal(3)
    cell = lambda i, j: g.sq[i][j].get_center()
    lamp = lambda cs, op=0.2, col=YELLOW: Group(*[Square(k_, color=col, stroke_width=2, fill_opacity=op).move_to(cell(i, j)) for i, j in cs])

    def turns(p, n, blue, r=0.42):
        """n quarter turns, the first `blue` of them from the top weight, the rest from the side."""
        return Group(*[Arc(TAU * q / 4 + 0.1, TAU / 4 - 0.2, r, p, color=BLUE if q < blue else GREEN, stroke_width=6) for q in range(n)])
    arcs = [turns(cell(i, j), 3, 3 - j) for i, j in long]
    tips = Group(*[Arrow(cell(i, j), cell(i, j) + 0.42 * DOWN, buff=0, color=PINK, thickness=4) for i, j in long])
    lampg = lamp(long)
    prods = [Tex(t, font_size=76, color=PINK) for t in (R"i^3 \cdot 1", R"i^2 \cdot i", R"i \cdot i^2", R"1 \cdot i^3")]
    for m, y in zip(prods, (3.1, 2.1, 1.1, 0.1)):
        m.move_to(P(3.4, y))
    same = Tex("= -i", font_size=90, color=PINK).move_to(P(5.7, 1.6))
    ansr = row(ANS, P(3.7, -2.3), 0.92, 72, YELLOW)
    hue = [SHADE[k % 4] for k in range(7)]
    wi = Group(*[Tex(t, font_size=48, color=PINK).move_to(m.get_center() + 0.85 * UP) for t, m in zip(["-1", "i", "1", "-i", "-1", "i", "1"], ansr)])
    with s.say("The diagonal you held on to has i cubed times one, i squared times i, and so on, always three quarter turns, however they're shared. One diagonal still has one weight, and the trick never needed more.") as b:
        s.play(FadeOut(Group(num, rows, endp, plane, line, dots, li, *arrows)), FadeIn(Group(grid, w), time_span=(0.4, 1.0)), run_time=1.0)
        s.play(LaggedStartMap(FadeIn, lampg, lag_ratio=0.2), run_time=0.7)
        for n, cue in ((0, "i cubed times"), (1, "i squared times"), (2, "and so on"), (3, "and so on")):
            after(b, cue)
            i, j = long[n]
            s.play(TransformFromCopy(w[0][j], prods[n][:-2 if n < 2 else 1]), TransformFromCopy(w[1][i], prods[n][-1:] if n < 2 else prods[n][2:]),
                   FadeIn(prods[n]), run_time=0.9 if n < 2 else 0.5)
        after(b, "always three"); s.play(*[LaggedStart(*[ShowCreation(q) for q in a], lag_ratio=0.9) for a in arcs], run_time=1.6)
        after(b, "shared"); s.play(LaggedStart(*[GrowArrow(a) for a in tips], lag_ratio=0.1), run_time=0.6)
        after(b, "One diagonal"); s.play(FadeIn(same, 0.3 * RIGHT), FadeIn(ansr[3], 0.2 * UP), TransformFromCopy(same[2:], wi[3]), run_time=0.9)
        after(b, "the trick")
        s.play(FadeOut(Group(*arcs, tips, lampg)), LaggedStart(*[AnimationGroup(FadeIn(lamp(diagonal(n), 0.35, hue[n])), FadeIn(Group(ansr[n], wi[n]))) for n in range(7)], lag_ratio=0.25), run_time=1.8)
    facts = Tex(R"(-2+i) \times 1 = -2+i", font_size=60).move_to(P(3.7, 1.2))
    facts[:6].set_color(BLUE), facts[7].set_color(GREEN), facts[9:].set_color(YELLOW)
    s.play(FadeOut(Group(*prods, same)), FadeIn(facts, 0.3 * UP), run_time=0.7)
    s.wait(1.6)
    s.clear()


# ============================================================ 9
@scene(title="Undoing a fold")
def undo(s):
    ring, dots = ring8()
    two, yel, found = pair_labels(), answer_labels(), numbers_shot()[2]
    slots = Group(*[RoundedRectangle(0.72, 0.9, 0.08, color=GREY, stroke_width=1.5, fill_color=BLACK, fill_opacity=1.0).move_to(m) for m in found])
    qm = Group(*[Tex("?", font_size=56, color=GREY).move_to(m) for m in slots])

    # two of its digits, the two weights they have left, and a ruler with only those marked. The hinge stays at the same place for longer piles.
    Y, x0, u = -1.2, -1.7, 0.78
    base, hinge = P(x0, Y + 0.22), P(x0 + 5 * u, Y + 0.22)
    rl, turn = ruler(Y, x0, 10, u), ValueTracker(0.0)
    mark = lambda v, w: Group(Line(P(x0 + v * w, Y + 0.5), P(x0 + v * w, Y - 0.18), color=YELLOW, stroke_width=3), Tex(str(v), font_size=60, color=YELLOW).move_to(P(x0 + v * w, Y - 0.5)))
    m9, m1 = mark(9, u), mark(1, u)
    pile = Group(*cards(["?", "?"], ("1", "1"), P(-3.0, 0.3), [DARK, LIGHT])[:2])

    def sum_(y, x, sign, total):
        """What the two digits come to at x, written above their cards."""
        c0, c1 = [m.get_center()[0] for m in pile[1]]
        q = [Tex("?", font_size=64, color=c).move_to(P(v, y)) for v, c in ((c0, DARK), (c1, LIGHT))]
        out = Group(Tex(x, font_size=52).align_to(P(-6.45, 0), LEFT).set_y(y), Tex("+", font_size=56).move_to(P((c0 + c1) / 2, y)), *q)
        return out.add(*([Tex("-", font_size=64, color=PINK).move_to(P(c0 - 0.38, y))] if sign else [])), Tex(total, font_size=64, color=YELLOW).align_to(P(c1 + 0.4, 0), LEFT).set_y(y)
    (e9, t9), (e1, t1) = sum_(2.25, "x = 1", 0, "= 9"), sum_(1.4, "x = -1", 1, "= 1")
    with s.say("Multiplying at every point gives the answer's weights, but we want its digits. Take a pile that's down to two. They add up to nine, and with the first one flipped they make one. What are they?") as b:
        s.play(FadeIn(Group(ring, dots)), LaggedStart(*[FadeIn(m) for m in two], lag_ratio=0.1), run_time=1.0)
        after(b, "the answer's"); s.play(LaggedStart(*[ReplacementTransform(m, n) for m, n in zip(two, yel)], lag_ratio=0.1), run_time=1.2)
        after(b, "its digits"); s.play(LaggedStartMap(FadeIn, slots, lag_ratio=0.1), LaggedStartMap(FadeIn, qm, lag_ratio=0.1), run_time=0.8)
        after(b, "Take a pile"); s.play(FadeOut(Group(ring, dots, yel)), run_time=0.5)
        s.play(*[TransformFromCopy(slots[k], pile[0][j]) for j, k in enumerate((1, 5))], *[TransformFromCopy(qm[k], pile[1][j]) for j, k in enumerate((1, 5))], run_time=0.8)
        after(b, "add up to"); s.play(FadeIn(e9), FadeIn(rl), run_time=0.5)
        after(b, "nine"); s.play(FadeIn(t9, 0.2 * RIGHT), FadeIn(m9, 0.2 * DOWN), run_time=0.5)
        after(b, "the first one"); s.play(FadeIn(e1), Indicate(e1[4], color=RED, scale=1.6), run_time=0.8)
        after(b, "make one"); s.play(FadeIn(t1, 0.2 * RIGHT), FadeIn(m1, 0.2 * DOWN), run_time=0.5)
    s.checkpoint("9.1", "Two digits add up to 9. With the first one flipped, they make 1. What are they?")
    s.wait(3.0)

    lit, ghost = bar([1] * 5, base, LIGHT, u=u), bar([1] * 4, hinge, DARK, op=0.3, u=u)
    drk = live(lambda: bar([1] * 4, hinge, DARK, turn(), u=u))
    hy = Dot(hinge, radius=0.09, color=WHITE)
    over = lambda t, v, w, c: Tex(t, font_size=72, color=c).move_to(P(x0 + v * w, Y + 0.85))
    n5, n4 = over("5", 2.5, u, LIGHT), over("4", 7, u, DARK)
    got = Group(*[Tex(t, font_size=72, color=c).move_to(m) for t, c, m in zip("45", (DARK, LIGHT), pile[1])])
    solved = [[Tex(d, font_size=64, color=c).move_to(e[2 + j]) for e in (e9, e1)] for j, (d, c) in enumerate(zip("45", (DARK, LIGHT)))]
    put = lambda j: [FadeTransform(e[2 + j], m, stretch=False) for e, m in zip((e9, e1), solved[j])]
    with s.say("The steady digit gets you to a hinge, and the flipping one swings from there, just as far both ways. So the hinge is halfway, at five, and the swing is four.") as b:
        after(b, "The steady"); s.play(LaggedStart(*[FadeIn(m, 0.3 * RIGHT) for m in lit], lag_ratio=0.25), run_time=0.9)
        after(b, "a hinge"); s.play(FadeIn(hy, scale=3), run_time=0.4)
        after(b, "the flipping"); s.play(FadeIn(drk), run_time=0.5)
        s.add(ghost, drk, hy)
        after(b, "swings"); s.play(turn.to(0.5), run_time=1.6)
        after(b, "the hinge is"); s.play(Flash(hinge, color=WHITE), run_time=0.6)
        after(b, "at five"); s.play(FadeIn(n5, 0.2 * UP), FadeTransform(pile[1][1], got[1], stretch=False), *put(1), run_time=0.7)
        after(b, "the swing"); s.play(turn.to(0), run_time=0.8)
        s.play(FadeIn(n4, 0.2 * UP), FadeTransform(pile[1][0], got[0], stretch=False), *put(0), run_time=0.6)
    s.play(*[TransformFromCopy(got[j], found[k]) for j, k in enumerate((1, 5))], *[FadeOut(qm[k]) for k in (1, 5)], run_time=0.8)
    s.wait(0.2)

    # the same picture for 1321 at 2 and at -2, on a finer ruler
    rl2, lit2, gh2 = ruler(Y, x0), bar([4, 4, 4, 1], base, LIGHT), bar([8, 2, 2], hinge, DARK, op=0.3)
    turn2 = ValueTracker(0.0)
    drk2 = live(lambda: bar([8, 2, 2], hinge, DARK, turn2()))
    m25, m1b = mark(25, RU), mark(1, RU)
    long = cards(A, (8, 4, 2, 1), P(-4.35, 1.5), [DARK, LIGHT, DARK, LIGHT])
    short = cards([1, 2], (4, 1), P(-3.8, -0.75), DARK)
    twice = Tex(R"2 \,\cdot", font_size=80, color=PINK).next_to(short[0], LEFT, 0.25)
    n13, n12 = over("13", 6.5, RU, LIGHT), over("12", 19, RU, DARK)
    cut = bar([4, 4, 1, 1, 1, 1], hinge, DARK)
    sixes = [bar([4, 1, 1], hinge + P(0, d), DARK) for d in (0.0, 0.42)]
    n6 = Tex(R"2 \cdot 6", font_size=72, color=DARK).next_to(Group(*sixes), RIGHT, 0.3)
    n6[:2].set_color(PINK)
    with s.say("With more digits, the flipping ones swing together, so twenty-five and one give back thirteen and twelve. x is two here, so take a two out of the twelve, and the short pile weighs six.") as b:
        s.play(FadeOut(Group(pile[0], got, *e9[:2], *e1[:2], e1[4], *solved[0], *solved[1], t9, t1, n5, n4, m9, m1, rl, lit, ghost, drk)), FadeIn(Group(rl2, lit2, gh2, drk2)), FadeIn(long), run_time=0.8)
        s.bring_to_front(hy)
        after(b, "swing together"); s.play(turn2.to(0.5), run_time=1.4)
        after(b, "twenty-five"); s.play(FadeIn(m25, 0.2 * DOWN), run_time=0.4)
        after(b, "one give"); s.play(FadeIn(m1b, 0.2 * DOWN), run_time=0.4)
        after(b, "thirteen"); s.play(FadeIn(n13, 0.2 * UP), *[Indicate(long[1][k], scale=1.3) for k in (1, 3)], run_time=0.8)
        after(b, "twelve"); s.play(turn2.to(0), FadeIn(n12, 0.2 * UP, time_span=(0.4, 0.8)), *[Indicate(long[1][k], scale=1.3) for k in (0, 2)], run_time=0.8)
        after(b, "take a two")
        s.remove(drk2, gh2); s.add(cut, hy)
        s.play(*[TransformFromCopy(long[p][k], short[p][j]) for j, k in enumerate((0, 2)) for p in range(3)], FadeIn(twice, time_span=(0.5, 0.9)),
               *[cut[k].animate.move_to(sixes[k % 2][k // 2]) for k in range(6)], FadeTransform(n12, n6, stretch=False), run_time=1.1)
        after(b, "the short pile"); s.play(Group(n6[:2], twice).animate.set_opacity(0.3), *[cut[k].animate.set_opacity(0.3) for k in (1, 3, 5)], Indicate(n6[2]), run_time=0.8)
    s.wait(0.3)

    # and at i and -i, where taking x out is a turn
    Q, U = P(1.1, 0.35), 1.8
    z_ = lambda z: at(complex(z), Q, U)
    plane, line, circ = lattice(Q, U, 1.0, 0.6), axis_line(Q, U), Circle(U, color=PINK, stroke_width=2, opacity=0.6).move_to(Q)
    lab = lambda t, p, c, size=60: Tex(t, font_size=size, color=c).move_to(p).set_backstroke(BLACK, 8)
    up, dn = bead(z_(-2 + 1j), 1.2, YELLOW), bead(z_(-2 - 1j), 1.2, YELLOW)
    lu, ld = lab("-2+i", z_(-2 + 1j) + 0.55 * UP, YELLOW), lab("-2-i", z_(-2 - 1j) + 0.55 * DOWN, YELLOW)
    mid, lmid = Dot(z_(-2), radius=0.11, color=WHITE), lab("-2", z_(-2) + P(-0.65, 0.4), LIGHT)
    arm, arm2 = [Arrow(z_(-2), z_(-2 + d), buff=0, color=DARK, thickness=6) for d in (1j, -1j)]
    free, back = arm.copy(), ValueTracker(0.0)
    turned = live(lambda: Arrow(z_(0), z_(1j * cmath.exp(-0.5j * PI * back())), buff=0, color=DARK, thickness=7))
    arc = live(lambda: Arc(0, max(1e-3, PI / 2 * (1 - back())), 0.7, z_(0), color=YELLOW, stroke_width=5))
    xi, l1 = lab("x = i", z_(1j) + P(0.85, 0.4), PINK), lab("1", z_(1) + P(0.35, 0.45), DARK, 72)
    with s.say("At i, the swing is this arrow, and taking x out means a quarter turn back.") as b:
        s.play(FadeOut(Group(rl2, lit2, cut, hy, m25, m1b, n13, n6, long, short, twice)), FadeIn(Group(plane, line)), ShowCreation(circ), run_time=0.8)
        s.bring_to_front(slots, *[qm[k] for k in (0, 2, 3, 4, 6)], found[1], found[5])
        s.play(LaggedStart(FadeIn(Group(up, lu), scale=0.6), FadeIn(Group(dn, ld), scale=0.6), lag_ratio=0.4), run_time=0.6)
        after(b, "the swing"); s.play(FadeIn(Group(mid, lmid)), GrowArrow(arm), GrowArrow(arm2), run_time=0.6)
        after(b, "this arrow"); s.add(free); s.play(free.animate.move_to((z_(0) + z_(1j)) / 2), run_time=0.9)
        after(b, "taking x"); s.play(FadeIn(xi), ShowCreation(arc), run_time=0.7)
        after(b, "a quarter turn")
        s.add(turned)
        s.play(back.to(1), free.animate.set_opacity(0.3), run_time=1.2)
        s.play(FadeIn(l1, scale=0.5), Flash(z_(1), color=YELLOW), run_time=0.6)
    s.wait(0.6)

    # every pair: eight weights of eight digits, four of four, two of two, one of one
    col = [3.2 * (k // 2) - 4.8 + (0.65 if k % 2 else -0.65) for k in range(8)]
    box = lambda a, b_, y, c: RoundedRectangle(col[b_] - col[a] + 1.5, 0.95, 0.12, color=c, stroke_width=2).move_to(P((col[a] + col[b_]) / 2, y))
    y1, y2, y3, y4 = 3.2, 1.85, 0.35, -1.3
    first = Group(*[Group(Line(P(col[2 * j], y1), P(col[2 * j + 1], y1), color=SHADE[j], stroke_width=2, opacity=0.6), bead(P(col[2 * j], y1), 1.1, SHADE[j]), bead(P(col[2 * j + 1], y1), 1.1, SHADE[j])) for j in range(4)])
    second = Group(*[Group(box(4 * h, 4 * h + 3, y2, c), *[bead(P(col[4 * h + j], y2), 1.1, c) for j in range(4)]) for h, c in enumerate((LIGHT, DARK))])
    third = Group(*[Group(box(2 * g, 2 * g + 1, y3, [LIGHT, DARK][g % 2]), *[Tex(str(val(d, x)), font_size=60, color=YELLOW).move_to(P(col[2 * g + j], y3)) for j, x in enumerate((1, -1))]) for g, d in enumerate(PAIRS)])
    last = Group(*[Group(*[Tex(str(d[j]), font_size=72, color=[DARK, LIGHT][j]).move_to(P(col[2 * g + j], y4)) for j in range(2)]) for g, d in enumerate(PAIRS)])
    with s.say("Every pair of points gives each pile one weight, and two rounds later the piles are single digits.") as b:
        s.play(FadeOut(Group(plane, line, circ, up, dn, lu, ld, mid, lmid, arm, arm2, free, turned, arc, xi, l1), time_span=(0, 0.6)), LaggedStart(*[FadeIn(m, scale=0.7) for m in first], lag_ratio=0.2, time_span=(0.4, 1.0)), run_time=1.0)
        after(b, "gives each")
        s.play(LaggedStart(*[TransformFromCopy(first[j][1 + h], second[h][1 + j]) for j in range(4) for h in (0, 1)], lag_ratio=0.08), FadeIn(Group(second[0][0], second[1][0])), run_time=1.3)
        after(b, "two rounds")
        s.play(*[FadeInFromPoint(third[g][1 + j], second[g // 2][1 + j + 2 * (g % 2)].get_center()) for g in range(4) for j in (0, 1)], FadeIn(Group(*[t[0] for t in third])), run_time=0.9)
        after(b, "single digits"); s.play(*[FadeInFromPoint(m, third[g][0].get_center()) for g in range(4) for m in last[g]], run_time=0.9)
    s.play(*[TransformFromCopy(last[g][j], found[k]) for g, j, k in ((0, 0, 2), (0, 1, 6), (1, 0, 0), (1, 1, 4), (3, 1, 3))], *[FadeOut(qm[k]) for k in (0, 2, 3, 4, 6)], run_time=1.1)
    s.wait(1.6)
    s.clear()


# ============================================================ 10
def open_out(s, places, r, T):
    """Folding run backwards on several circles at once: one point becomes two, four, eight."""
    here = None
    for n in (2, 4, 8):
        S, ts = ValueTracker(1.0), [i / n for i in range(n)]
        mob = live(lambda: Group(*[spots(ts, o, r, S(), 0.9, [c] * n) for o, c in places]))
        s.add(mob)
        if here is not None:
            s.remove(here)
        s.play(S.to(0), run_time=T)
        s.wait(0.12)
        here = mob
    return here


@scene(title="The same run again")
def again(s):
    a, b_, ans = numbers_shot()
    OL, OR, small = P(-4.9, -0.1), P(4.9, -0.1), 1.5
    rings = Group(*[Circle(small, color=c, stroke_width=2, opacity=0.5).move_to(o) for o, c in ((OL, BLUE), (OR, GREEN))])
    ring, dots = ring8()
    yel, ghost = answer_labels(), dots.copy()
    arc = Arc(0, PI / 2, R, O, color=YELLOW, stroke_width=5)
    with s.say("Now here's that first run again, in its best-known version, with i doing the turns. Each number starts as single digits and opens out, to two points, four, eight. We multiply, and the circle closes, with a hinge, a swing and a turn back at every landing, down to single digits.") as b:
        s.play(FadeIn(Group(a, b_), 0.3 * DOWN), ShowCreation(ring), LaggedStart(*[FadeIn(m, scale=0.4) for m in ghost], lag_ratio=0.08), run_time=1.0)
        after(b, "with i"); s.play(ShowCreation(arc), run_time=1.2)
        after(b, "Each number"); s.play(FadeOut(arc), ghost.animate.set_opacity(0), ring.animate.set_stroke(opacity=0.15), ShowCreation(rings), run_time=0.6)
        after(b, "single digits"); seeds = [bead(at(1, o, small), 0.9, c) for o, c in ((OL, BLUE), (OR, GREEN)) for _ in range(4)]
        s.play(*[FadeInFromPoint(m, g.get_center()) for m, g in zip(seeds, (*a, *b_))], run_time=0.8)
        s.remove(*seeds)
        out8 = open_out(s, ((OL, BLUE), (OR, GREEN)), small, 0.7)
        after(b, "We multiply")
        s.play(ring.animate.set_stroke(opacity=0.5), *[ReplacementTransform(spots([k / 8 for k in range(8)], o, small, 0.0, 0.9, [c] * 8), dots.copy() if o is OL else dots) for o, c in ((OL, BLUE), (OR, GREEN))],
               FadeOut(out8, run_time=0.1), FadeOut(rings), LaggedStart(*[FadeIn(m) for m in yel], lag_ratio=0.05, time_span=(0.7, 1.4)), run_time=1.4)
        after(b, "the circle closes"); s.play(FadeOut(yel), run_time=0.4)
        s.clear(run_time=0.01, keep=[a, b_, ring])
        rest, fl, drops = close_up(s, b, ("the circle closes",) * 3, ans, 1.1)
        s.play(fl, run_time=0.4)
        after(b, "down to single"); s.play(LaggedStart(*drops, lag_ratio=0.15), run_time=1.4)
    s.wait(1.2)

    blocks = Group(*[fold_block(3.9, 2.4, P(x, 0.9), c, op=o_) for x, c, o_ in ((-4.6, BLUE, 0.75), (0, YELLOW, 0.6), (4.6, GREEN, 0.75))])
    caps = Group(*[Text("21 folds", font_size=44, color=c).move_to(P(x, -0.75)) for x, c in ((-4.6, BLUE), (0, YELLOW), (4.6, GREEN))])
    steps = Tex(big(63 * POINTS) + R"\text{ steps}", font_size=80).move_to(P(0, -2.3))
    whole, sides, edge = square_shot()
    part = ValueTracker(0.0)
    fill = live(lambda: filled(SQ, SIDE, part()))
    e17, ehalf, e0 = edge(1, "17 minutes"), edge(0.5, "this video"), edge(0, R"$\frac{1}{8}$ of a second", YELLOW)
    few = Tex(big(63 * POINTS) + R"\text{ steps}", font_size=52, color=YELLOW).align_to(e0[1], LEFT).set_y(e0[1].get_center()[1] - 0.75)
    trill = Tex(big(10 ** 12) + R"\text{ steps}", font_size=52, color=RED).align_to(e17[1], LEFT).set_y(e17[1].get_center()[1] + 0.75)
    hair = Line(SQ + P(-SIDE / 2, SIDE / 2), SQ + P(SIDE / 2, SIDE / 2), color=YELLOW, stroke_width=4)
    with s.say("A million digits take twenty-one folds, three times over, about a hundred and thirty million steps. And if our computer had started on the school grid when this video began, it would be about halfway down by now.") as b:
        s.play(FadeOut(Group(rest, ring, a, b_, ans)), LaggedStart(*[FadeIn(m, 0.3 * UP) for m in blocks], lag_ratio=0.2), run_time=1.0)
        after(b, "twenty-one"); s.play(LaggedStart(*[FadeIn(m) for m in caps], lag_ratio=0.2), run_time=0.8)
        after(b, "a hundred and"); s.play(FadeIn(steps, 0.3 * UP), run_time=0.7)
        after(b, "And if our"); s.play(FadeOut(Group(blocks, caps)), Transform(steps, few), FadeIn(Group(whole, sides)), run_time=0.8)
        s.play(ShowCreation(hair), FadeIn(e0), FadeIn(Group(e17, trill)), run_time=0.7)
        after(b, "when this video"); s.add(fill)
        s.play(part.to(0.5, rate_func=linear), run_time=max(1.5, b.to("halfway down") - 0.1))
        s.play(FadeIn(ehalf, 0.2 * RIGHT), run_time=0.6)
    s.wait(3.0)
    s.clear(run_time=1.0)
