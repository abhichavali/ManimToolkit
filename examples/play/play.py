"""Four second looks, one short scene each, at light, a double pendulum, a medical test and a sorting program. Each picture is a simulation,
a recording or an area, and the words are one person working it out: they open, turn and end in four different ways."""
from ltk import *

TITLE = "Four second looks"
EVEN = dict(rate_func=linear)


# ---------------------------------------------------------------- 1. a strange object, and a problem to take away
A, HALF, N = 5.6, 1.3, 1.5                             # lamp this far to the left; the left half of the lens is HALF thick
RIM = (A + HALF * (N - 1)) ** 2 - A ** 2               # the rim's height, squared


def right_half(b):
    """How thick the right half must be to send light on to a point b away, if it shares the left half's rim."""
    return (np.sqrt(b * b + RIM) - b) / (N - 1)


def tie(b=A):
    """The time every road takes: |road in air| + N |road in glass|."""
    return A + b + (N - 1) * (HALF + right_half(b))


def tie_lens(b=A):
    """The lens for which every road from the lamp to a point b on the right takes the same time."""
    def edge(d, h):                                       # one face, center first; the lamp (or the point) is d away
        x = h * np.cos(np.linspace(0, PI / 2, 200))
        return np.stack([x, np.sqrt(np.maximum((d - h + N * (h - x)) ** 2 - (d - x) ** 2, 0))], 1)
    left, right = edge(A, HALF), edge(b, right_half(b))
    return Polygon(np.concatenate([left * [-1, 1], right[::-1], right * [1, -1], left[::-1] * [-1, -1]]), color=BLUE, stroke_width=2, fill_opacity=0.22)


@scene(title="Why a lens is thick in the middle")
def lens(s):
    lamp, spread = A * LEFT, 0.43
    glass, t, b = tie_lens(), ValueTracker(0), ValueTracker(A)
    TIE = tie()
    lit = Rays(fan(lamp, -spread, spread, 11), {glass: N}, t=t, reach=TIE)
    for d in (A, 3.2, 6.3):                               # they do all arrive, at the same moment, wherever the point is
        ends = [q[-1] for q, _ in Rays(fan(lamp, -spread, spread, 11), {tie_lens(d): N}, reach=tie(d)).paths()]
        assert max(np.hypot(*(p - [d, 0])) for p in ends) < 0.01, ends
    bulb, spot = GlowDot(lamp, radius=0.45), live(lambda: GlowDot((b(), 0, 0), radius=0.45))
    s.say("This piece of glass has an odd talent. Light leaves the lamp in all these directions, and every ray that hits the glass ends up at the same point.",
          FadeIn(glass, DOWN), {"Light": FadeIn(bulb), "leaves -> same point": [FadeIn(lit, run_time=0.1), t.to(TIE, **EVEN)], "point": FadeIn(spot, scale=3)})
    s.say("People say glass bends light, which is true but doesn't tell me why it's this shape, so let's time each trip.")
    tm, te = ValueTracker(0), ValueTracker(0)
    mid, edge = [Rays(np.array([[-A, 0, a]]), {glass: N}, color=c, width=5, reach=TIE, opacity=1, t=clock) for a, c, clock in ((0, WHITE, tm), (spread, ORANGE, te))]
    s.say("The road through the middle is straight, and that makes it the shortest there is, while the road near the edge has to climb to the rim and back.",
          lit.animate.set_opacity(0.25), FadeIn(mid, run_time=0.1), FadeIn(edge, run_time=0.1),
          {"middle -> shortest": tm.to(TIE), "near -> $": te.to(TIE)})
    s.say("Suppose they all set off at the same moment. Which one would you expect at the far point first?", {"^": [t.to(0), FadeOut(mid), FadeOut(edge)]}, hold=2.5)
    heads = live(lambda: Group(*[GlowDot(lit.end(k, t()), radius=0.22, color=ORANGE if k in (0, 10) else WHITE if k == 5 else YELLOW) for k in range(11)]))
    front = live(lambda: Polyline([lit.end(k, t()) for k in range(11)], color=WHITE, stroke_width=2, opacity=0.6))
    s.add(front, heads)
    s.say("The middle one reaches the glass first, but light in glass drops to two thirds of its speed, and the middle has the most glass to cross, and here you can see the others overtake it.",
          lit.animate(run_time=0.3).set_opacity(0.45), {"^ -> first": t.to(A - HALF, **EVEN), "but -> $": t.to(A - HALF + 2 * N * HALF, **EVEN)})
    s.play(t.to(TIE, run_time=2.2, **EVEN))
    s.play(Flash(spot, flash_radius=0.8), run_time=0.7)
    s.wait(0.8)
    bent = live(lambda: Rays(fan(lamp, -spread, spread, 11), {tie_lens(b()): N}, reach=tie(b()), opacity=0.6))
    shape = live(lambda: tie_lens(b()))
    s.say("They all arrive together. That could be an accident of where these two points are, so imagine dragging this far one along.",
          {"accident": [FadeOut(heads), FadeOut(front), FadeOut(lit), FadeIn(bent)], "dragging -> $": b.to(3.2)}, hold=0.6)
    s.remove(glass)
    s.add(shape)
    s.bring_to_back(shape)
    core = live(lambda: Line((-HALF, 0, 0), (right_half(b()), 0, 0), color=WHITE, stroke_width=9))
    s.say("Wherever I put it, the straight road is the shortest. That's the one that has to be held back the most, and the glass has to be thickest there.",
          {"Wherever -> held": b.to(6.3), "thickest": ShowCreation(core)}, hold=0.6)
    s.say("And why would light care about a tie? It's a wave, and waves that arrive in step add up.")
    sea, what = Rectangle(14.4, 8.2, color=BLUE_E, fill_opacity=0.35, stroke_width=0), Text("?", font_size=160, color=WHITE)
    s.say("Here's one to take away. Light goes faster in air than in water. What shape would a pocket of air under water need, to do the same job?",
          {"take away": [FadeOut(bent), FadeOut(shape), FadeOut(core)], "under water": FadeIn(sea), "what shape": FadeIn(what)}, hold=3)
    s.clear()


# ---------------------------------------------------------------- 2. a plain claim, the catch in it, and the same thing in the weather
ERR = [0.1, 0.01, 0.001, 0.0001, 0.00001]              # degrees
HUES = [RED, ORANGE, YELLOW, GREEN, BLUE]


@scene(title="Ten times better")
def pendulums(s):
    many = pendulum([[2.4 + e * DEG, 2.4] for e in ERR + [0.0]], T=12, tol=1e-10)
    pair = pendulum([[2.4 + ERR[0] * DEG, 2.4], [2.4, 2.4]], T=12, tol=1e-10)
    ts = np.linspace(0, 12, 4801)
    tips = np.stack([many.joints(x)[:, -1] for x in ts])
    gap = np.hypot(*(tips[:, :-1] - tips[:, -1:]).transpose(2, 0, 1))
    part = ts[(gap > 0.5).argmax(0)]                     # when each one is half a meter off
    assert np.all(np.diff(part) > 0.9) and np.all(np.diff(part) < 1.6) and 1.15 < np.diff(part).mean() < 1.35, part
    where = dict(origin=(-3.7, 0.4, 0), scale=1.65, radius=0.15, width=4)
    t, q = ValueTracker(0), ValueTracker(0)
    two = Swing(pair, q, color=[RED, WHITE], **{**where, "origin": (0, 0.4, 0)})
    s.say("If I told you exactly how this starts, you could work out everything it'll ever do. There's no friction here and no chance. The catch is in the word exactly.",
          FadeIn(two), {"work out -> chance": q.to(2.7, **EVEN)})
    s.say("There are really two of them, a red one and a white one, and I'm letting them go a tenth of a degree apart.", {"^ -> white": q.to(0)}, hold=0.3)
    trail = [two.trail(k, tail=1.2, width=3.5) for k in (0, 1)]
    s.add(*trail)
    s.bring_to_front(two)
    s.play(q.to(5.2, run_time=5, **EVEN))
    X, k = 1.1, 0.54
    ys = [1.7 - 1.0 * i for i in range(5)]
    head = Text("starting error", font_size=40, color=GREY_B).move_to((X, 3.3, 0), LEFT)
    names = [Tex(f"{e:.{i + 1}f}^\\circ", font_size=44, color=c).move_to((X, y + 0.42, 0), LEFT) for i, (e, c, y) in enumerate(zip(ERR, HUES, ys))]
    bars = live(lambda: Group(*[Rectangle(max(k * min(t(), p), 0.01), 0.24, color=c, fill_opacity=1, stroke_width=0).move_to((X, y, 0), LEFT) for p, c, y in zip(part, HUES, ys)]))
    secs = [live(lambda: DecimalNumber(min(t(), p), 1, font_size=44, unit=R"\,\text{s}").move_to((X + k * min(t(), p) + 0.2, y, 0), LEFT)) for p, y in zip(part, ys)]
    crowd = Swing(many, t, color=HUES + [WHITE], **where)
    s.say("They agreed for about three seconds. So here are five tries, each starting ten times closer to the white one than the one before.",
          {"^ -> three seconds": q.to(7.6, **EVEN), "So here": [FadeOut(Group(two, *trail), 3.7 * LEFT), FadeIn(crowd, 3.7 * LEFT)], "five": FadeIn(head),
           "each -> $": LaggedStart(*[FadeIn(n, RIGHT) for n in names], lag_ratio=0.4)})
    s.say("How much longer would you expect the careful ones to last?", hold=2.5)
    s.play(FadeIn(bars), *[FadeIn(x) for x in secs], run_time=0.4)
    s.say("Red goes at three seconds, as before, and the others follow, each a bit over a second after the last.", {"^ -> $": t.to(9.2, **EVEN)}, hold=0.8)
    ax = Axes((0, 9, 1), (0, 7, 1), width=5.2, height=5.2).move_to((4.0, 0.1, 0))
    ylab = [Text(w, font_size=36, color=GREY_B).next_to(ax.c2p(0, y), LEFT, 0.2) for w, y in (("1 m", 7), ("1 mm", 4), ("1 \u00b5m", 1))]
    xlab = Text("seconds", font_size=36, color=GREY_B).next_to(ax.c2p(9, 0), DOWN, 0.2).align_to(ax, RIGHT)
    over = Text("gap to the white one", font_size=40, color=GREY_B).next_to(ax, UP, 0.25)
    logs = np.log10(gap) + 7                             # 0 is a tenth of a micron, 7 is a meter

    def climb(i):
        x = ts[ts <= min(t(), part[i])]
        return Polyline(ax.c2p(x, logs[:len(x), i]), color=HUES[i], stroke_width=4) if len(x) > 1 else Dot(ax.c2p(0, logs[0, i]), radius=0.04, color=HUES[i])
    climbs = live(lambda: Group(*[climb(i) for i in range(5)]))
    s.say("Ten times the care, then, buys about one more second, which seemed stingy to me until I plotted each one's gap to the white one.",
          {"one more second": LaggedStart(*[Indicate(x, color=WHITE, scale_factor=1.15) for x in secs], lag_ratio=0.2),
           "until": [FadeOut(Group(head, *names)), FadeOut(bars), *[FadeOut(x) for x in secs], t.to(0)], "plotted": [FadeIn(ax), FadeIn(Group(*ylab, xlab)), FadeIn(over)]})
    s.add(climbs)
    s.say("While a gap is small it grows by multiplying, roughly ten times in every one and a quarter seconds, and on this scale that means it climbs, with some wobble, along a straight line.",
          {"While -> $": t.to(9, **EVEN)})
    s.say("Starting ten times closer only puts you one step lower on the same climb.", hold=1.2)
    stair = Group(*[Rectangle(1.15, 0.8 * (i + 1), color=TEAL, fill_opacity=0.8, stroke_width=0).move_to((1.6 + 1.3 * i, -2.0, 0), DOWN) for i in range(4)])
    more = [Text(f"+{i + 1}", font_size=48).next_to(m, UP, 0.15) for i, m in enumerate(stair)]
    years = [Text(str(10 * (i + 1)), font_size=40, color=GREY_B).next_to(m, DOWN, 0.2) for i, m in enumerate(stair)]
    over2 = Text("days further ahead", font_size=40, color=TEAL).move_to((3.55, 2.9, 0))
    under = Text("years of better forecasts", font_size=40, color=GREY_B).move_to((3.55, -3.1, 0))
    s.say("A small mistake in today's weather grows by multiplying too, which is part of why forty years of satellites and faster computers have let forecasts reach only about one day further every ten years.",
          {"weather": [FadeOut(Group(ax, *ylab, xlab, over)), FadeOut(climbs)], "forty -> ten years": LaggedStart(*[AnimationGroup(FadeIn(m, UP), FadeIn(w, UP), FadeIn(y)) for m, w, y in zip(stair, more, years)], lag_ratio=0.8),
           "which is": [FadeIn(under), FadeIn(over2)]}, hold=2)
    s.clear()


# ---------------------------------------------------------------- 3. a true story, and the assumption I leaned on
@scene(title="One positive test")
def test(s):
    P, HIT, FALSE = 0.01, 0.9, 0.09
    odds = P / (1 - P)
    chance = []
    for _ in range(3):
        odds *= HIT / FALSE
        chance.append(odds / (1 + odds))
    assert [round(100 * c) for c in chance] == [9, 50, 91] and abs(HIT / FALSE - 10) < 1e-9
    assert round(100 * 0.001 / (0.001 + 0.999 * 0.05)) == 2        # the 1978 question: 1 in 1000 ill, 5% false alarms (Casscells et al., NEJM 299)
    said, right = Text("95%", font_size=150, color=ORANGE).move_to((-3.2, -0.9, 0)), Text("2%", font_size=150, color=YELLOW).move_to((3.2, -0.9, 0))
    l1, l2 = Text("27 of the 60 said this", font_size=42, color=ORANGE).next_to(said, DOWN, 0.4), Text("right answer", font_size=42, color=YELLOW).next_to(right, DOWN, 0.4)
    crowd = Group(*[Dot((0.62 * (i % 15 - 7), 3.0 - 0.62 * (i // 15), 0), radius=0.19, color=GREY_B) for i in range(60)])
    s.say("In 1978, sixty doctors and students at Harvard's hospitals were asked how likely a patient is to be ill after one positive test. The most common answer was ninety-five percent, and the right one was about two.",
          {"^ -> doctors": LaggedStart(*[FadeIn(d, scale=0.5) for d in crowd], lag_ratio=0.03), "most common": LaggedStart(*[d.animate.set_color(ORANGE) for d in crowd[:27]], lag_ratio=0.05),
           "ninety-five": [FadeIn(said, scale=1.2), FadeIn(l1)], "about two": [FadeIn(right, scale=1.2), FadeIn(l2)]}, hold=0.6)
    look = dict(size=5.6, buff=0.02, names=["ill", "well"], colors=(YELLOW_D, BLUE_E), font_size=48)
    at = 3.5 * LEFT + 0.35 * DOWN

    def square(p):
        m = Split(p, [1, 1], **look).move_to(at)
        m.names[1].set_color(BLUE_B)
        return m
    sq = square(P)
    s.say("I'd like to see why with areas and rounder numbers. This square is a city, and this thin strip is the one person in a hundred who's ill.",
          FadeOut(Group(said, right, l1, l2, crowd)), FadeIn(sq[1]), FadeIn(sq.names[1]), {"thin": [FadeIn(sq[0]), FadeIn(sq.names[0])]})
    s.add(sq)
    a = Text("9 in 10 of the ill\ntest positive", font_size=48, color=YELLOW_D, align="left").move_to((0.5, 1.6, 0), LEFT)
    b = Text("9 in 100 of the well\ntest positive too", font_size=48, color=BLUE_B, align="left").move_to((0.5, -0.7, 0), LEFT)
    s.say("A test catches nine in ten of the ill, and also goes off for nine in a hundred of the well.",
          {"nine in ten": [FadeIn(a), sq.animate.set(given=[HIT, 1])], "nine in a hundred": [FadeIn(b), sq.animate.set(given=[HIT, FALSE])]})
    s.say("Suppose it goes off for you. How likely is it that you're ill?", hold=2.6)
    # the table on the right: one row per positive
    rows = [2.3, 0.9, -0.5, -1.9]
    title = Tex(R"\text{ill} : \text{well}", font_size=44, color=GREY_B).move_to((3.55, 3.25, 0))
    word = [Text(w, font_size=40, color=GREY_A).move_to((0.2, y, 0), LEFT) for w, y in zip(("before", "one positive", "two", "three"), rows)]
    ratio = [Tex(Rf"{10 ** i} : 99", font_size=60).move_to((3.55, y, 0)) for i, y in enumerate(rows)]
    pct = [Tex(Rf"{100 * c:.0f}\%", font_size=84, color=YELLOW_D).move_to((6.7, y, 0), RIGHT) for c, y in zip([P] + chance, rows)]
    times = [Group(Tex(R"\times 10", font_size=40, color=ORANGE), Arrow(0.22 * UP, 0.22 * DOWN, buff=0, color=ORANGE, stroke_width=3)).arrange(LEFT, buff=0.2).move_to((3.55, (u + v) / 2, 0)) for u, v in zip(rows, rows[1:])]
    s.say("Drop everyone who tested negative, since you aren't one of them, and let everybody in your position fill the square.",
          {"Drop": sq.animate.keep(0), "since": [FadeOut(a), FadeOut(b)], "one of them": [FadeIn(title), FadeIn(word[0]), FadeIn(ratio[0]), FadeIn(pct[0])], "let": sq.animate(run_time=1.8).given(0)})
    ill, well = round(10000 * P * HIT), round(10000 * (1 - P) * FALSE)
    assert (ill, well) == (90, 891) and round(100 * ill / (ill + well)) == 9
    spots = np.array([(0.28 + 0.14 * (i // 21), -0.45 - 0.14 * (i % 21), 0) for i in range(ill + well)])       # everyone who tested positive, one dot each
    sick, fine = DotCloud(spots[:ill], radius=0.05, color=YELLOW_D), DotCloud(spots[ill:], radius=0.05, color=BLUE)
    n_ill = Text(f"{ill} ill", font_size=44, color=YELLOW_D).move_to((0.2, 0.05, 0), LEFT)
    n_well = Text(f"{well} well", font_size=44, color=BLUE_B).move_to((2.4, 0.05, 0), LEFT)
    s.say("It's nine percent. Out of ten thousand people only a hundred are ill, and these ninety real positives are mixed in with eight hundred and ninety-one false ones.",
          {"nine percent": [FadeIn(word[1]), FadeIn(pct[1], scale=1.4)], "ninety real": [FadeIn(sick), FadeIn(n_ill)], "eight hundred": [FadeIn(fine), FadeIn(n_well)]}, hold=1)
    two = square(chance[0])
    s.add(two)
    s.remove(sq)
    s.say("A second test cuts the new square the same way. The top keeps nine tenths of the ill and nine hundredths of the well, and that way each positive makes the ratio of ill to well ten times larger.",
          {"^": FadeOut(Group(sick, fine, n_ill, n_well)), "cuts": two.animate.set(given=[HIT, FALSE]), "top keeps": two.animate.keep(0), "ten times": FadeIn(times[0])})
    three = square(chance[1])
    s.say("One to ninety-nine became ten to ninety-nine, and then a hundred, which is about a coin flip, and a third positive would make it a thousand.",
          {"ten to": FadeIn(ratio[1]), "then a hundred": [FadeIn(word[2]), FadeIn(times[1]), FadeIn(ratio[2]), two.animate(run_time=1.5).given(0)], "coin": FadeIn(pct[2], scale=1.4),
           "third": [FadeIn(word[3]), FadeIn(times[2]), FadeIn(three, run_time=0.1), FadeOut(two, run_time=0.1)],
           "positive -> $": Succession(three.animate.set(given=[HIT, FALSE]), three.animate.keep(0), three.animate.given(0)), "thousand": [FadeIn(ratio[3]), FadeIn(pct[3], scale=1.4)]}, hold=1.5)
    same = [Tex(R"\times 1", font_size=40, color=RED).move_to(x[0]) for x in times[1:]]
    s.say("All of this needs the two tests to make their mistakes independently. For example, if something in your blood fools this test, it'll fool it again tomorrow, and the second positive tells you almost nothing.",
          {"fools this": three.animate(run_time=1.5).set(prior=P), "again": [*[FadeOut(x[0]) for x in times[1:]], *[FadeIn(x) for x in same]],
           "second positive": [Group(ratio[2], ratio[3], pct[2], pct[3]).animate.set_opacity(0.25)]}, hold=2)
    s.clear()


# ---------------------------------------------------------------- 4. a puzzle stated in full, and a fix that's only nearly satisfying
def sort(a, lo=0, hi=None, pick=None):
    hi = len(a) - 1 if hi is None else hi
    if lo >= hi:
        return
    if pick:
        k = int(pick.integers(lo, hi + 1))
        a[k], a[hi] = a[hi], a[k]
    last, i = a[hi], lo
    for j in range(lo, hi):
        if a[j] < last:
            a[i], a[j] = a[j], a[i]
            i += 1
    a[i], a[hi] = a[hi], a[i]
    sort(a, lo, i - 1, pick)
    sort(a, i + 1, hi, pick)


@scene(title="Already sorted")
def sorting(s):
    n = 28
    mixed = Run(sort, np.random.default_rng(3).permutation(n) + 1, watch="lo hi")
    done = Run(sort, range(1, n + 1), watch="lo hi")
    luck = Run(sort, range(1, n + 1), 0, None, np.random.default_rng(1), watch="lo hi")
    M, D, K = (r.compares(r.T) for r in (mixed, done, luck))
    assert M == 119 and D == sum(range(n)) == 378 and K < D / 3 and M + 6 < D / 3, (M, D, K)
    c, c2 = ValueTracker(0), ValueTracker(0)
    at = lambda r: lambda: r.when((c2 if r is luck else c)())
    look = dict(width=8.4, height=2.3, span="lo hi", color=(BLUE_E, TEAL))
    top, low = mixed.bars(at(mixed), origin=(-1.9, 0.95, 0), **look), done.bars(at(done), origin=(-1.9, -3.2, 0), **look)
    num = lambda r, y: live(lambda: Integer(r.compares(at(r)()), font_size=96).move_to((3.3, y, 0), LEFT))
    n1, n2 = num(mixed, 2.35), num(done, -1.8)
    k1, k2 = (Text("comparisons", font_size=40, color=GREY_B).next_to(m, DOWN, 0.2).set_x(3.3, LEFT) for m in (n1, n2))
    s.say("Here are the same twenty-eight bars twice, once shuffled and once already in order, and I'm giving both to quicksort, a very common way to sort.",
          FadeIn(top), {"already": FadeIn(low)})
    s.say("The strange thing is that the list with no work to do takes about three times as long, if I count how often it compares two bars.",
          {"takes": [FadeIn(n1), FadeIn(n2), FadeIn(k1), FadeIn(k2)], "count -> $": c.to(45, **EVEN)})
    s.play(c.to(M, run_time=4.5, **EVEN))
    s.say("The shuffled one finishes after a hundred and nineteen, when the other isn't a third of the way there.", {"^ -> $": c.to(M + 6, **EVEN)})
    last = Rectangle(0.3, 2.45, color=YELLOW, stroke_width=3).move_to((2.15, 2.1, 0))
    s.say("To see where the time goes, let's start again and follow one step. It takes the last bar and sends everything smaller to its left, and then it treats each side as a new list.",
          {"start again": c.to(0, run_time=1.2), "last": ShowCreation(last), "sends": FadeOut(last), "smaller -> side": c.to(n - 1, **EVEN)})
    s.say("In a shuffled list the last bar usually belongs somewhere inside, and one big job turns into two smaller ones.", {"shuffled -> $": c.to(2.2 * n, **EVEN)})
    s.say("In a sorted list it's always the tallest, and everything lands on this one side, and after twenty-seven comparisons the job is only one bar shorter.",
          {"sorted -> $": c.to(4 * n, **EVEN)})
    total = Tex(R"27 + 26 + 25 + \cdots + 1 = 378", font_size=48).move_to((-1.9, 0.0, 0))
    s.say("Twenty-seven, then twenty-six, then twenty-five, all the way down, adds up to three hundred and seventy-eight.", {"^ -> $": c.to(D + 4, **EVEN), "adds": FadeIn(total)}, hold=1)
    half = Rectangle(0.3, 2.45, color=YELLOW, stroke_width=3).move_to((-1.9 + 8.4 * (13.5 / n - 0.5), -2.05, 0))       # bar 14 of 28
    s.say("You might say, start from the middle bar instead, and that would rescue this list. But any fixed place has some list that makes it this slow.",
          {"middle bar": ShowCreation(half), "rescue": FadeOut(half)})
    s.say("What careful versions do is lovely: they pick a bar at random. No list can be sure to cause a slow run then, and for a long one it's so unlikely that I'd stop worrying.",
          {"random": [FadeOut(low), FadeOut(n2), FadeOut(total), FadeIn(luck.bars(at(luck), origin=(-1.9, -3.2, 0), **look)), FadeIn(num(luck, -1.8))], "No list -> unlikely": c2.to(K + 4, **EVEN)}, hold=2)
    s.clear()
