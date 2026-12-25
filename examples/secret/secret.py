"""How to split a secret among five people (Shamir's secret sharing), for someone who knows high-school algebra.
Open with: the puzzle stated in full and left open. A safe and five people; any three light up and it opens, any two and it doesn't.
Aha: two shares plus ANY guess are three points, so every guess has exactly one curve. Movement: clamp two people's dials and the safe still turns to all 11 numbers; clamp a third and it jams.
Picture: a safe and five people in a row. A curve hangs over their heads, then the heights roll up into dials. Sound off: 1 trios light up, code cut in pieces;
  2 a curve held at two people leans through every height; 3 a row of guesses with one survivor; 4 hops make a star on 11, a triangle on 12; 5 six dials, two clamped, the rest turn; 6 rows of dials added.
Wish: pieces where two leave the code loose and a third pins it. Second wish: numbers where everything is a multiple of 8.
Slow step: "every guess has exactly one curve": as a leaning curve (2), failing in whole numbers (3), repaired on the dial (4, 5).
Their doubt: "the shares are whole numbers, so most of those curves are impossible." Right, and fatal: scene 3.
Example: s=5, a=-4, b=1, shares 2 1 2 5 10, dial of 11. Not special: any pair p, q gives a step pq(q-p), never a multiple of 11.
Chain: cutting the code leaks, SO we want something two points leave loose: a curve. BUT with whole numbers persons 2 and 4 get 8b = s+3 and open the safe,
  SO we need numbers where all is a multiple of 8: a dial with a prime number of stops. SO two dials held leave the safe free. BUT is it only for storing? Add two of them.
Not in the well-known videos: whole-number shares hand the secret to two people, and the prime is what repairs that.
Unlike the last two: there are no earlier LTK videos here."""
from ltk import *

TITLE = "A secret that takes three"
SEC, CA, CB, SH = YELLOW, TEAL, PINK, BLUE
colors({"s": SEC, "a": CA, "b": CB})

# ---- facts
P, S0, A0, B0 = 11, 5, -4, 1
f0 = lambda x: S0 + A0 * x + B0 * x * x
SHARES = [f0(k) for k in range(6)]
assert SHARES == [5, 2, 1, 2, 5, 10]
FIT = {}                                                              # guess -> (a, b), given the shares of persons 2 and 4
for g_ in range(P):
    hits = [(a, b) for a in range(P) for b in range(P) if (g_ + 2*a + 4*b - 1) % P == 0 and (g_ + 4*a + 16*b - 5) % P == 0]
    assert len(hits) == 1
    FIT[g_] = hits[0]
assert FIT[0] == (8, 10) and FIT[1][1] == 6 and FIT[2][1] == 2 and FIT[5] == (7, 1)
assert [g for g in range(P) if (g + 3) % 8 == 0] == [5]
assert [8 * k % P for k in range(12)] == [0, 8, 5, 2, 10, 7, 4, 1, 9, 6, 3, 0]
TURN = {0: 1, 1: -1, 2: 0, 3: 4, 4: 0, 5: -1}                         # how far each dial turns when the safe turns by one
for g_ in range(P):
    a, b = FIT[g_]
    assert all((g_ + a*k + b*k*k) % P == (SHARES[k] + TURN[k] * (g_ - 5)) % P for k in range(6))
PRIME = 2**127 - 1
assert len(str(PRIME)) == 39
def whole_pairs():
    n = 0
    for p in range(1, 6):
        for q in range(p + 1, 6):
            ok = [g for g in range(P) if any(g + a*p + b*p*p == f0(p) and g + a*q + b*q*q == f0(q) for a in range(-60, 61) for b in range(-60, 61))]
            n += ok == [5]
    return n
assert whole_pairs() == 6

# ---- builders
def spot(c, r, v, n=P):                                               # where number v sits on a dial
    return np.array([c[0] + r * np.sin(TAU * v / n), c[1] + r * np.cos(TAU * v / n), 0])

def ticks(c, r, n=P, color=GREY_C):
    return Group(*[Line(spot(c, r * .9, k, n), spot(c, r, k, n), color=color, stroke_width=1.5) for k in range(n)])

def dial(c, r, v, color=SH, size=48, rim=GREY_B, show=None):
    """A dial of eleven: a dot on the rim, the number in the middle. v may be between numbers."""
    word = str(int(round(v)) % P) if show is None else show
    parts = [Circle(r, color=rim, stroke_width=2).move_to(c), ticks(c, r)]
    if show is None:
        parts.append(Dot(spot(c, r, v), radius=.1, color=color))
    return Group(*parts, Tex(word, font_size=size, color=color).move_to(c))

def numerals(c, r, n=P, size=32, color=GREY_B, lit=lambda k: False, first=None):
    return Group(*[Tex(str(first if (k == 0 and first) else k), font_size=size, color=YELLOW if lit(k) else color).move_to(spot(c, r, k, n)) for k in range(n)])

def door(c, h, color=GREY_B, opened=False):
    """The safe without its dial: hinges on the left, three bolts on the right that slide in when it opens."""
    c = np.array([c[0], c[1], 0.])
    col = GREEN if opened else color
    box = RoundedRectangle(width=h, height=h, corner_radius=.03 * h, color=col, stroke_width=3, fill_color=GREY_E, fill_opacity=.55).move_to(c)
    hinge = Group(*[Rectangle(width=.05 * h, height=.18 * h, color=col, stroke_width=2).move_to(c + np.array([-.525 * h, y * h, 0])) for y in (.28, -.28)])
    slide = -.09 * h if opened else 0
    bolts = Group(*[Rectangle(width=.09 * h, height=.07 * h, color=col, fill_color=col, fill_opacity=.8, stroke_width=1).move_to(c + np.array([.545 * h + slide, y * h, 0])) for y in (.27, 0, -.27)])
    inner = Rectangle(width=.88 * h, height=.88 * h, color=col, stroke_width=1.5).move_to(c)
    feet = Group(*[Rectangle(width=.16 * h, height=.06 * h, color=col, stroke_width=2).move_to(c + np.array([x * h, -.53 * h, 0])) for x in (-.33, .33)])
    return Group(bolts, hinge, feet, box, inner)

def folk(where, h, color=GREY_A):
    return Group(*[Thing("person", height=h, color=color).move_to(p) for p in where])

X = lambda x: -5 + 2.1 * x                                            # the row: safe at 0, people at 1..5
Y0, U = -1.9, .45
pt = lambda x, y: np.array([X(x), Y0 + U * y, 0])
BIG, BIGH = (-4.3, 0.2), 4.0
CROWD = [(0.1 + 1.45 * k, 0.2, 0) for k in range(5)]
ROWP = [(X(k), -2.6, 0) for k in range(1, 6)]

def small_safe():
    c = (X(0), -2.6)
    return Group(door(c, 1.0), Group(Circle(.3, color=GREY_B, stroke_width=2).move_to((*c, 0)), ticks(c, .3)))

def ids():
    return Group(*[Tex(str(k), font_size=34, color=GREY_B).move_to((X(k), -3.38, 0)) for k in range(6)])

def post():
    return Group(Line(pt(0, 0), pt(0, 11), color=GREY_B, stroke_width=2),
                 *[Line(pt(0, k) + .07 * LEFT, pt(0, k) + .07 * RIGHT, color=GREY_B, stroke_width=2) for k in range(11)],
                 *[Tex(str(k), font_size=30, color=GREY_B).move_to(pt(0, k) + .38 * LEFT) for k in range(0, 11)])

def lean(h):                                                          # the curve through (2, 1), (4, 5) and (0, h)
    b = (h + 3) / 8
    a = (1 - h - 4 * b) / 2
    return lambda x: h + a * x + b * x * x

def draw(fn, color=SH, width=3, x1=5, **kw):
    return Polyline([pt(x, fn(x)) for x in np.linspace(0, x1, 70)], color=color, stroke_width=width, **kw)

def share(k, d=UP, buff=.24):
    dot = Dot(pt(k, SHARES[k]), radius=.09, color=SH)
    return Group(dot, Tex(str(SHARES[k]), font_size=44, color=SH).next_to(dot, d, buff).set_backstroke(BLACK, 5))

SIDE = {1: UP, 2: UP, 3: UP, 4: UL, 5: UL}
RULE = R"s + a x + b x^2"

# ---- scenes
@scene(title="A safe for five people")
def puzzle(s):
    safe = door(BIG, BIGH)
    knob = Group(Circle(1.45, color=GREY_B, stroke_width=2).move_to((*BIG, 0)), ticks(BIG, 1.45))
    people = folk(CROWD, 1.7)
    opened = door(BIG, BIGH, opened=True)
    trios = [(0, 1, 2), (0, 2, 4), (1, 3, 4)]
    with s.say("Here's a safe, and here are five people who are going to share it. They'd like any three of them to be able to open it together, whichever three turn up.",
               FadeIn(Group(safe, knob))) as b:
        b("five people")
        s.play(LaggedStart(*[FadeIn(p, UP) for p in people], lag_ratio=.2), run_time=1.3)
        b("any three")
        for i, t in enumerate(trios):
            s.play(*[people[j].animate.set_color(GREEN if j in t else GREY_C) for j in range(5)], run_time=.45)
            s.wait(.55)
        s.play(Transform(safe, opened), run_time=.6)
    s.say("But if only two get together, they should learn nothing at all, and I mean that even with every computer on earth, they'd be exactly where they started.",
          {"only two": [Transform(safe, door(BIG, BIGH)), *[people[j].animate.set_color(RED if j in (1, 3) else GREY_D) for j in range(5)]], "exactly where": [WiggleOutThenIn(people[1]), WiggleOutThenIn(people[3])]})
    code = Group(*[Tex(c, font_size=72, color=SEC) for c in "407183"]).arrange(RIGHT, .28).move_to((3, 2.7, 0))
    held = [Group(code[2 * i].copy(), code[2 * i + 1].copy()).arrange(RIGHT, .1).scale(.8).move_to((CROWD[2 * i][0], 1.75, 0)) for i in range(3)]
    left = Tex(R"1{,}000{,}000", font_size=60).move_to((3, -2.2, 0))
    word = Text("codes left to try", font_size=36, color=GREY_A).next_to(left, DOWN, .25)
    left2 = Tex("100", font_size=60, color=RED).move_to(left)
    s.say("The obvious thing is to cut the code up, say six digits into two digits each for three people. Then two of them can put four together, and of a million codes only a hundred are left to try.",
          {"cut the code up": [*[p.animate.set_color(GREY_A) for p in people], FadeIn(code, DOWN)],
           "two digits each": [*[ReplacementTransform(Group(code[2 * i], code[2 * i + 1]), held[i]) for i in range(3)], *[people[j].animate.set_opacity(.25) for j in (1, 3)]],
           "two of them": [held[2].animate.set_opacity(.2), people[4].animate.set_opacity(.25), people[0].animate.set_color(RED), people[2].animate.set_color(RED)],
           "a million": [FadeIn(left), FadeIn(word)],
           "a hundred": ReplacementTransform(left, left2)})
    s.say("What would really help is a different sort of piece, where any two leave the code completely loose, and a third one suddenly pins it down.",
          {"^": [FadeOut(Group(*held)), FadeOut(Group(left2, word)), *[p.animate.set_opacity(1).set_color(GREY_A) for p in people]],
           "any two": [*[people[j].animate.set_color(SH) for j in (1, 3)], Rotate(knob, TAU / 3, about_point=(*BIG, 0), rate_func=there_and_back, run_time=2)],
           "a third one": people[4].animate.set_color(SH)})
    nums = numerals(BIG, 1.14)
    mark = Dot(spot(BIG, 1.45, 0), radius=.12, color=SEC)
    five = Tex("5", font_size=90, color=SEC).move_to((*BIG, 0))
    s.say("To check things by hand, imagine the smallest safe there is: one dial, with the numbers zero to ten, and the secret is five. That makes eleven numbers, an odd choice for a dial, and I'll come back to it.",
          {"^": [p.animate.set_color(GREY_A) for p in people], "one dial": FadeIn(mark), "zero to ten": LaggedStart(*[FadeIn(n) for n in nums], lag_ratio=.08),
           "secret is five": [Rotate(mark, -5 * TAU / 11, about_point=(*BIG, 0)), FadeIn(five)],
           "eleven numbers": LaggedStart(*[Indicate(n) for n in nums], lag_ratio=.06)})

@scene(title="A curve over their heads")
def curve(s):
    big, knob = door(BIG, BIGH), Group(Circle(1.45, color=GREY_B, stroke_width=2).move_to((*BIG, 0)), ticks(BIG, 1.45))
    extra = Group(numerals(BIG, 1.14), Dot(spot(BIG, 1.45, 5), radius=.12, color=SEC))
    five = Tex("5", font_size=90, color=SEC).move_to((*BIG, 0))
    people = folk(CROWD, 1.7)
    s.add(big, knob, extra, five, people)
    row, tiny, names, pole = folk(ROWP, .9), small_safe(), ids(), post()
    h = ValueTracker(5)
    tip = live(lambda: Dot(pt(0, h()), radius=.12, color=SEC))
    s.say("Let's stand everyone in a row, with the safe at zero and the people at one to five, and think of the secret as a height above the safe.",
          {"in a row": [FadeOut(extra), ReplacementTransform(Group(big, knob), tiny), *[ReplacementTransform(p, q) for p, q in zip(people, row)], five.animate.move_to(pt(0, 5)).scale(.4)],
           "safe at zero": LaggedStart(*[FadeIn(n) for n in names], lag_ratio=.35, run_time=2.6),
           "think of the secret": [ShowCreation(pole[0]), FadeIn(pole[1:]), FadeOut(five), FadeIn(tip)]})
    wire = live(lambda: draw(lean(h())))
    eq = Tex(RULE, font_size=60).move_to((0, 3.1, 0))
    s.say("Through it we draw a parabola, whose height at position x is s plus a x plus b x squared. The s is our secret, while a and b are picked at random and never written down.",
          {"a parabola": ShowCreation(wire, run_time=1.6), "s plus a": Write(eq),
           "our secret": [Indicate(tip, scale=1.8), Indicate(eq["s"][0])], "a and b": [Indicate(eq["a"][0]), Indicate(eq["b"][0])]})
    shares = {k: share(k, SIDE[k]) for k in range(1, 6)}
    rise = {k: DashedLine(ROWP[k - 1] + np.array([0, .5, 0]), pt(k, SHARES[k]), color=GREY_C, stroke_width=1.5) for k in range(1, 6)}
    with s.say("Each person is told one thing, privately: how high the curve is above their own head. Those are the five shares: two, one, two, five, and ten.") as b:
        b("how high")
        s.play(LaggedStart(*[ShowCreation(rise[k]) for k in rise], lag_ratio=.15), run_time=1.6)
        b("two, one")
        s.play(LaggedStart(*[FadeIn(shares[k], UP) for k in shares], lag_ratio=.55), run_time=3)
    others = [1, 3, 5]
    rings = Group(*[Circle(.2, color=WHITE, stroke_width=2).move_to(pt(k, SHARES[k])) for k in (2, 4)])
    s.say("Now suppose persons two and four get together. They know the curve passes through these two points, and that's all. Before I move it, have a guess: which heights over the safe are still possible?",
          {"persons two": [*[FadeOut(shares[k]) for k in others], *[FadeOut(rise[k]) for k in others], *[row[k - 1].animate.set_opacity(.25) for k in others], *[row[k - 1].animate.set_color(SH) for k in (2, 4)]],
           "these two points": FadeIn(rings), "which heights": Indicate(pole)}, hold=2.5)
    s.say("You can have any height you like, and the curve just leans over to meet it.", {"^ -> $": h.follow([5, 7.5, 10, 7.5, 5, 2.5, 0, 1.5, 3], run_time=6)})
    fan = Group(*[draw(lean(k), color=SH, width=1.5).set_opacity(.45) for k in range(11)])
    rival = draw(lean(9), color=ORANGE)
    s.say("The way to see why is that a guess is a point as well. Two shares and a guess make three points, and through three points like these there's exactly one such curve. If there were two, their difference would be a quadratic with three roots, which is one too many.",
          {"a guess is": Indicate(tip, scale=1.8), "Two shares": [Indicate(m, scale=1.5) for m in rings], "and a guess make": Indicate(tip, scale=1.8), "exactly one": LaggedStart(*[ShowCreation(c) for c in fan], lag_ratio=.1, run_time=1.6),
           "If there were": [FadeOut(fan), FadeIn(rival)], "three roots": [Flash(pt(2, 1)), Flash(pt(4, 5))]})
    third = Group(share(5, UL), Circle(.2, color=WHITE, stroke_width=2).move_to(pt(5, 10)))
    s.say("That same fact opens the safe. When person five turns up with a ten, that's three points without any guessing, and the curve has nowhere left to go.",
          {"That same": FadeOut(rival), "person five": row[4].animate.set_opacity(1).set_color(SH), "a ten": FadeIn(third), "three points without -> guessing": h.to(5),
           "nowhere left": [Indicate(tip, scale=1.8), *[Indicate(m, scale=1.4) for m in rings], Indicate(third[1], scale=1.4)]}, hold=1.5)

@scene(title="Two people open the safe")
def leak(s):
    row, tiny, names, pole = folk(ROWP, .9), small_safe(), ids(), post()
    for k in (1, 3, 5):
        row[k - 1].set_opacity(.25)
    row[1].set_color(SH), row[3].set_color(SH)
    h = ValueTracker(5)
    tip, wire = live(lambda: Dot(pt(0, h()), radius=.12, color=SEC)), live(lambda: draw(lean(h())))
    eq = Tex(RULE, font_size=60).move_to((0, 3.1, 0))
    rings = Group(*[Circle(.2, color=WHITE, stroke_width=2).move_to(pt(k, SHARES[k])) for k in (2, 4)])
    s2, s4 = share(2, UP), share(4, UL)
    s.add(row, tiny, names, pole, wire, tip, eq, rings, s2, s4)
    bad = Tex(R"b = \tfrac{3}{8}", font_size=60).move_to((0, 1.9, 0))
    s.say("You might object to this, though. Every number we picked was whole, so most of the curves I swept through, like this one, where b is three eighths, could never have been the real one.",
          {"most of": h.to(0, run_time=1.8), "three eighths": FadeIn(bad)})
    two, four = [Thing("person", height=1.15, color=SH).move_to((-6, y, 0)) for y in (2.75, 1.25)]
    tags = Group(*[Tex(n, font_size=34).move_to(m.get_center() + .33 * DOWN) for n, m in (("2", two), ("4", four))])
    e2 = Tex("s + 2a + 4b = 1", font_size=60).next_to(two, RIGHT, .5)
    e4 = Tex("s + 4a + 16b = 5", font_size=60).next_to(four, RIGHT, .5)
    SAFE = (4.7, 1.75)
    box, face = door(SAFE, 2.7), Group(Circle(1.0, color=GREY_B, stroke_width=2).move_to((*SAFE, 0)), ticks(SAFE, 1.0))
    s.say("That's a good objection, and a fatal one. Person two, at x equals two, knows that s plus two a plus four b is one. Person four has s plus four a plus sixteen b, which is five.",
          {"fatal": [FadeOut(Group(eq, bad, rings, pole, names, row[0], row[2], row[4])), FadeOut(wire), FadeOut(tip), ReplacementTransform(row[1], two), ReplacementTransform(row[3], four),
                     s2.animate.move_to(e2["1"][0]).set_opacity(0), s4.animate.move_to(e4["5"][0]).set_opacity(0), ReplacementTransform(tiny, Group(box, face))],
           "Person two": FadeIn(tags[0]), "s plus two": Write(e2), "Person four": FadeIn(tags[1]), "s plus four": Write(e4)})
    d2 = Tex("2s + 4a + 8b = 2", font_size=60).move_to(e2, LEFT)
    diff = Tex("8b = s + 3", font_size=72).move_to((-3, -.35, 0))
    s.say("Double the first, take the second away, and a drops out. What's left is eight b equals s plus three, and they can test every guess against that.",
          {"Double": TransformMatchingTex(e2, d2), "a drops": [d2["4a"].animate.set_opacity(.2), e4["4a"].animate.set_opacity(.2)], "eight b": FadeIn(diff, DOWN)})
    at = lambda i, y: np.array([-4.2 + .98 * i, y, 0])
    top = Group(*[Tex(str(i), font_size=48, color=SEC).move_to(at(i, -1.75)) for i in range(11)])
    low = Group(*[Tex(str(i + 3), font_size=48).move_to(at(i, -2.85)) for i in range(11)])
    lt, ll = Tex("s", font_size=48).move_to((-5.9, -1.75, 0)), Tex("s + 3", font_size=48).move_to((-5.9, -2.85, 0))
    frame = RoundedRectangle(width=.85, height=1.85, corner_radius=.15, color=YELLOW, stroke_width=3).move_to(at(5, -2.3))
    mark = Dot(spot(SAFE, 1.0, 0), radius=.1, color=SEC)
    with s.say("If b is whole, s plus three has to be a multiple of eight. For the guesses zero to ten, it runs from three up to thirteen, and only one of those will do.",
               {"^": [FadeIn(mark)]}) as b:
        b("s plus three")
        s.play(Indicate(diff["s + 3"]))
        b("For the guesses")
        s.play(FadeIn(lt), FadeIn(ll), LaggedStart(*[FadeIn(Group(u, v)) for u, v in zip(top, low)], lag_ratio=.08), run_time=1.8)
        b("only one")
        s.play(LaggedStart(*[Group(top[i], low[i]).animate.set_opacity(.2) for i in range(11) if i != 5], lag_ratio=.06), FadeIn(frame), run_time=1.2)
    five = Tex("5", font_size=80, color=SEC).move_to((*SAFE, 0))
    s.say("So the secret is five, and two people have just opened the safe.",
          {"is five": [Rotate(mark, -5 * TAU / 11, about_point=(*SAFE, 0)), TransformFromCopy(top[5], five)], "opened the safe": Transform(box, door(SAFE, 2.7, opened=True))}, hold=.5)
    s.say("What gives them away is that multiples of eight are so rare. What I'd love to have is a kind of number where everything is a multiple of eight.",
          {"so rare": Indicate(low[5]), "everything is": [FadeOut(frame), LaggedStart(*[Group(u, v).animate.set_opacity(1) for u, v in zip(top, low)], lag_ratio=.06, run_time=1.4)]})

@scene(title="Why eleven")
def eleven(s):
    C1, C2, R = (-3.4, 0), (3.5, 0), 2.45
    j = ValueTracker(0)
    seen = lambda k: any(8 * i % P == k for i in range(int(j() + 1e-6) + 1))
    ring = Group(Circle(R, color=GREY_B, stroke_width=2).move_to((*C1, 0)), ticks(C1, R))
    nums = live(lambda: numerals(C1, R + .42, size=42, lit=lambda k: j() > 0 and seen(k)))
    hop = lambda c, u, v, n, r=R, col=CB: Arrow(spot(c, r, u, n), spot(c, r, v, n), buff=.05, color=col, stroke_width=3)
    star = Group(*[hop(C1, 8 * k, 8 * (k + 1), P) for k in range(11)])
    calc = live(lambda: Tex(Rf"8 \cdot {int(j() + 1e-6)} = {8 * int(j() + 1e-6)}", font_size=64).move_to((3.5, .7, 0)))
    lands = live(lambda: Group(Text("on the dial:", font_size=40, color=GREY_A), Tex(str(8 * int(j() + 1e-6) % P), font_size=72, color=YELLOW)).arrange(RIGHT, .3).move_to((3.5, -.6, 0)))
    with s.say("This is where the dial comes in. One step after ten you're back at zero, so let's start from zero and keep hopping by eight.",
               FadeIn(ring), FadeIn(nums)) as b:
        b("after ten")
        run = Dot(spot(C1, R, 10), radius=.13, color=YELLOW)
        s.play(FadeIn(run), run_time=.4)
        s.play(Rotate(run, -TAU / 11, about_point=(*C1, 0)), run_time=.7)
        b("hopping by")
        s.play(FadeOut(run), ShowCreation(star[0]), run_time=.6)
        s.play(j.to(1), FadeIn(calc), FadeIn(lands), run_time=.3)
    with s.say("Another eight makes sixteen, which on this dial is five. Then two, ten, seven, four, one, nine, six, three, and with the eleventh hop we're home, after stopping at every number exactly once.") as b:
        for k, w in enumerate(["Another eight", "Then two", "ten", "seven", "four", "one", "nine", "six", "three", "eleventh hop"], start=1):
            b.then(w)
            s.play(ShowCreation(star[k]), j.to(k + 1, rate_func=lambda u: 0 if u < .9 else 1), run_time=.4)
    s.say("So here, every number is eight times something. Three, for example, was the tenth hop, so it's eight times ten.",
          {"Three, for": [j.to(10, run_time=.1), star.animate.set_opacity(.25)], "tenth hop": [star[9].animate.set_opacity(1), Flash(spot(C1, R, 3))]}, hold=.6)
    ring2 = Group(Circle(R, color=GREY_B, stroke_width=2).move_to((*C2, 0)), ticks(C2, R, 12))
    jj = ValueTracker(0)
    nums2 = live(lambda: numerals(C2, R + .42, 12, size=42, first=12, lit=lambda k: k in [0, 8, 4][:int(jj() + 1e-6)]))
    tri = Group(*[hop(C2, u, v, 12) for u, v in ((0, 8), (8, 4), (4, 0))])
    s.say("On an ordinary clock, hops of eight take you from twelve to eight, to four, and straight back to twelve, so nine of the twelve hours are never reached.",
          {"^": [star.animate.set_opacity(1), FadeOut(calc), FadeOut(lands)], "ordinary clock": [FadeIn(ring2), FadeIn(nums2)],
           "from twelve": jj.to(1, run_time=.2), "to eight": [ShowCreation(tri[0]), jj.to(2)], "to four": [ShowCreation(tri[1]), jj.to(3)], "straight back": ShowCreation(tri[2])})
    why = Tex(R"8 \times \text{hops} = 11 \times \text{turns}", font_size=54).move_to((3.5, .9, 0))
    note = Text("11 is prime, so it divides\n8 or it divides the hops", font_size=40, color=GREY_A).move_to((3.5, -.7, 0))
    s.say("The difference is that eleven is prime. To get home, eight times the number of hops has to be a multiple of eleven, and since eleven doesn't divide eight, it has to divide the hops.",
          {"eleven is prime": FadeOut(Group(ring2, tri)), "is prime": FadeOut(nums2), "eight times the": Write(why), "since eleven": FadeIn(note)})
    webs = {q: Group(*[hop(C1, q * k, q * (k + 1), P, col=c) for k in range(11)]) for q, c in ((2, TEAL), (5, ORANGE))}
    s.say("Hops of two or hops of five do the same, so another pair of people, with another number in place of eight, is no better off.",
          {"Hops of two": [FadeOut(star), LaggedStart(*[ShowCreation(m) for m in webs[2]], lag_ratio=.3, run_time=1.2)],
           "hops of five": [FadeOut(webs[2]), LaggedStart(*[ShowCreation(m) for m in webs[5]], lag_ratio=.3, run_time=1.4)]})

DS, DH, DK = (-5.0, .35), 3.1, 1.2
DX = [None, -2.0, 0., 1.95, 3.9, 5.85]
DR = .78

def clamp(k):
    return Thing("lock", height=.55, color=WHITE).move_to((DX[k], .35 + DR + .42, 0))

def bench(people_y=-1.75):
    return folk([(DX[k], people_y, 0) for k in range(1, 6)], 1.3), Group(*[Tex(str(k), font_size=36, color=GREY_B).move_to((DX[k], people_y - 1.0, 0)) for k in range(1, 6)])

@scene(title="Two dials held, then three")
def dials(s):
    people, names = bench()
    g = ValueTracker(5)
    lit = ValueTracker(0)
    val = lambda k: SHARES[k] + TURN[k] * (g() - 5)
    box = door(DS, DH)
    face = live(lambda: Group(dial(DS, DK, g(), SEC, 80), numerals(DS, .92, size=30, lit=lambda k: lit() > 0 and g() + .5 >= k)))
    faces = {k: live(lambda k=k: dial((DX[k], .35), DR, val(k))) for k in range(1, 6)}
    s.say("So let's do everything on the dial, where a number that goes past ten wraps around. Our five shares were all below eleven, so nobody's number even changes.",
          FadeIn(Group(box, people, names)), FadeIn(face), {"wraps around": LaggedStart(*[FadeIn(faces[k]) for k in faces], lag_ratio=.15), "nobody's number": LaggedStart(*[Indicate(p) for p in people], lag_ratio=.1)})
    def rule():
        k = int(round(g())) % P
        a, b = FIT[k]
        n = [Tex(str(k), font_size=64, color=SEC), Tex("+", font_size=64), Tex(str(a), font_size=64, color=CA), Tex("x", font_size=64), Tex("+", font_size=64), Tex(str(b), font_size=64, color=CB), Tex("x^2", font_size=64)]
        for m, x in zip(n, (-1.9, -1.2, -.45, .1, .75, 1.5, 2.15)):
            m.shift(x * RIGHT)
        return Group(*n).level().shift(2 * RIGHT + 2.95 * UP)
    line = live(rule)
    locks = {k: clamp(k) for k in (2, 4, 5)}
    test = Tex("8b = s + 3", font_size=54).move_to((DS[0], 2.95, 0))
    s.say("Clamp persons two and four at one and five, and turn the safe to some guess, like zero. Then eight b is three, three was the tenth hop, so b is ten, and either share gives you a.",
          {"persons two": [*[people[k - 1].animate.set_opacity(.25) for k in (1, 3, 5)], *[people[k - 1].animate.set_color(SH) for k in (2, 4)]],
           "one and five": [FadeIn(locks[2], DOWN), FadeIn(locks[4], DOWN)], "turn the safe": g.to(0, run_time=1.6), "eight b": FadeIn(test), "b is ten": FadeIn(line)}, hold=.4)
    s.say("At one, b is six. At two, b is two. Each guess has exactly one curve behind it, and only the dials they can't see are moving.",
          {"At one": [lit.to(1, run_time=.1), g.to(1, run_time=.5)], "At two": g.to(2, run_time=.5), "exactly one": [Indicate(locks[2]), Indicate(locks[4])], "only the dials -> $": g.to(4)})
    s.say("So the safe can go all the way round, and nothing they're holding objects. And with a and b picked at random, no guess is likelier than another. They walked in knowing it was one of eleven numbers, and that's still everything they know.",
          {"all the way -> than another": g.to(10, rate_func=linear)}, hold=3)
    ten = Circle(DR + .12, color=YELLOW, stroke_width=3).move_to((DX[5], .35, 0))
    s.say("Now let person five walk in with a ten. As we turn the safe once more, five's dial goes round too, and it reads ten at a single place, right here.",
          {"person five": [people[4].animate.set_opacity(1).set_color(SH), FadeOut(line), FadeOut(test)], "turn the safe": lit.to(0, run_time=.1), "turn the safe -> single place": g.to(16, run_time=5, rate_func=linear), "right here": FadeIn(ten)})
    s.say("Clamp that one too, and the safe can't turn any more.",
          {"Clamp": [FadeIn(locks[5], DOWN), FadeOut(ten)], "can't turn": [g.follow([16, 16.12, 15.88, 16.08, 16], run_time=.9), Transform(box, door(DS, DH, opened=True))]}, hold=3)
    s.say("What I enjoy is that person four has been holding a five all along. That's the secret, and there was no way for them to know.",
          {"person four": [Dim(people[4], faces[5], locks[5]), Dim(people[1], faces[2], locks[2]), Dim(faces[1], faces[3])], "a five": Indicate(faces[4], scale=1.2), "the secret": Indicate(face, scale=1.05),
           "no way": [Undim(people[4], faces[5], people[1], faces[2], faces[1], faces[3]), FadeOut(Group(*locks.values())), *[p.animate.set_opacity(1).set_color(GREY_A) for p in people]]})

@scene(title="Something to try")
def add(s):
    people, names = bench()
    box = door(DS, DH, opened=True)
    face, nums = dial(DS, DK, 5, SEC, 80), numerals(DS, .92, size=30)
    first = {k: dial((DX[k], .35), DR, SHARES[k]) for k in range(1, 6)}
    s.add(box, face, nums, people, names, *first.values())
    digits = str(PRIME)
    big = Tex(R"{,}".join([digits[:3]] + [digits[i:i + 3] for i in range(3, 39, 3)]), font_size=44, color=GREY_A).move_to((0, 3.0, 0))
    s.say("This is Adi Shamir's idea, from 1979. A real dial has more like this many numbers, a prime of thirty-nine digits, and the argument doesn't change.",
          {"like this many": [FadeIn(big, DOWN), FadeOut(nums)]})
    ys, r = (2.55, .75, -1.35), .66
    t, u = [9, 3, 3, 9, 10, 6], None
    assert [(9 + 2*k + 3*k*k) % P for k in range(6)] == t
    u = [(p + q) % P for p, q in zip(SHARES, t)]
    xs = [DS[0]] + DX[1:]
    rows = [[dial((xs[k], y), r, v[k], SEC if k == 0 else SH, 44, show=("?" if (y == ys[2] and k == 0) else None)) for k in range(6)] for y, v in zip(ys, (SHARES, t, u))]
    small, low = folk([(xs[k], -2.95, 0) for k in range(1, 6)], 1.0), door((xs[0], -2.95), .95)
    bar = Line((-6.7, -.3, 0), (6.7, -.3, 0), color=GREY_B, stroke_width=2)
    plus = Tex("+", font_size=60).move_to((-6.2, .75, 0))
    s.say("Here's one to try on your own. Suppose a second safe is shared in the same way among the same five people, and each of them adds up their two numbers, on the dial.",
          {"^": [FadeOut(big), FadeOut(names), ReplacementTransform(box, low), ReplacementTransform(face, rows[0][0]), *[ReplacementTransform(first[k], rows[0][k]) for k in first], *[ReplacementTransform(p, q) for p, q in zip(people, small)]],
           "a second safe": LaggedStart(*[FadeIn(m) for m in rows[1]], lag_ratio=.12), "adds up": [FadeIn(plus), ShowCreation(bar), LaggedStart(*[FadeIn(m, DOWN) for m in rows[2][1:]], lag_ratio=.15)]})
    s.say("If three of them open a safe with those sums, what number do they find? As a hint, think about what you get when you add two parabolas.",
          {"three of them": [Indicate(rows[2][k]) for k in (1, 3, 4)], "what number": FadeIn(rows[2][0]), "add two": [Indicate(m) for m in rows[0] + rows[1]]}, hold=2)
