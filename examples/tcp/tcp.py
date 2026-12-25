"""Where two laptops end up when each follows one small rule on a line they share. (TCP congestion control, for someone who has never studied networking.)

Open with: a puzzle stated in full and left open. Two laptops, 28 packets against 4, the rule, what each can see. Where do the piles settle? It isn't said until scene four.
Aha: the climb carries the extra piece (what they have more than you) without touching it, and every cut takes half of it. Movement: the yellow piece rides up unchanged, then halves.
The picture: one house, all the way through. Two laptops, each with a pile of what it has out there; a router with a queue; one line; receipts coming back. Every packet of a pile
  is somewhere on that line. To the right of the piles, at the same height, what they did so far.
The wish: both piles jump up and down, and nothing can be read off them; if only there were something that one of the two moves leaves alone. The exercise at the end asks for it again.
The slow step: one round with the extra piece, on 28 and 4; then said again with a gentler rule and with a dozen laptops. No letters: the crate already says it for any numbers.
Their doubt: "only one packet falls off, so only one of you gets cut." They bet on whose, with all 32 laid out; then eight cases side by side: seven times fourteen off, once two on.
Example: 4 and 28 of 32: 24 apart, then 12, 6, 3. Every pile here is in packets out there, which isn't speed: the ending needs the difference.
Chain: where do they settle? | but why would anyone push a line until it breaks? | so one round, and it can't be read | so the extra piece | so other rules can be judged by it
  | but only one packet falls off: whose? | and if you climb faster, the extra piece is no use: what is?
Unlike moth, kalman and poles: nothing is taken back at the end, and the last scene hands over a problem with a hint, and an answer to check yourself against.
"""
from ltk import *

TITLE = "How two computers share a line without ever talking"
YOU, MATE, OFF, LOST = BLUE, ORANGE, YELLOW, RED

# ---- the numbers
ROOM, BARE = 32, 16                                                        # out there when the next packet gets thrown away; out there when nobody waits at the router
half = lambda n: n / 2


def run(you, mate, cuts, cut=half, climb=(1, 1), who=None):
    """[(round trips, you, roommate), ..]: full, cut, full, cut, .. It takes one round trip to react to a loss. who[i] is 0 (only you get cut), 1 (only they do) or None."""
    t, P = 0, [(0, you, mate)]
    for i in range(cuts):
        w = who[i] if who else None
        you, mate = you if w == 1 else cut(you), mate if w == 0 else cut(mate)
        P.append((t + 1, you, mate))
        dt = (ROOM - you - mate) / sum(climb)
        t, you, mate = t + 1 + dt, you + dt * climb[0], mate + dt * climb[1]
        P.append((t, you, mate))
    return P


EVEN, GENTLE = run(4, 28, 5), run(4, 28, 8, cut=lambda n: n - 3)
assert EVEN[1:5] == [(1, 2, 14), (9, 10, 22), (10, 5, 11), (18, 13, 19)] and [p[2] - p[1] for p in EVEN[::2]] == [24, 12, 6, 3, 1.5, .75]
assert all(p[1:] == (4, 28) for p in GENTLE[::2])
assert EVEN[-1][0] == 45 and 1.3 < 45 * .030 and 45 * .045 < 2.1            # "a couple of seconds": 30 ms a round trip, 45 with a half-full queue
assert 32000 / 40 == 800 and 40 / 8 == 5                                   # Jacobson & Karels 1988: LBL to UC Berkeley, 400 yards, 32 kbit/s to 40 bit/s, October 1986
YOURS, THEIRS = run(4, 28, 1, who=[0]), run(4, 28, 1, who=[1])
assert YOURS[-1][1:] == (3, 29) and THEIRS[-1][1:] == (11, 21)             # still 26 apart, once, or 10 apart, seven times
for y in range(ROOM + 1):                                                  # for any split, the average over whose packet falls off is what you get when both are cut
    gap = lambda who: (lambda p: p[2] - p[1])(run(y, ROOM - y, 1, who=[who])[-1])
    assert abs(y / ROOM * gap(0) + (ROOM - y) / ROOM * gap(1) - (ROOM - 2 * y) / 2) < 1e-9
FASTER = run(16, 16, 12, climb=(2, 1))
assert all(abs((b[1] - 2 * b[2]) - (a[1] - 2 * a[2]) / 2) < 1e-9 for a, b in zip(FASTER[::2], FASTER[2::2])) and abs(FASTER[-1][1] / FASTER[-1][2] - 2) < .01   # twice the packets,
assert (2 / .5) / (1 / 1) == 4                                             # and packets per round trip, with half the round trip: four times the speed


def stagger(cuts, seed):
    """A real line: whose packet falls off is a matter of chance, and only they get cut."""
    rng, who, P = np.random.default_rng(seed), [], [(0, 4, 28)]
    for i in range(cuts):
        who.append(int(rng.random() < P[-1][2] / ROOM))
        P = run(4, 28, i + 1, who=who)
    return P


# ---- the house
FL, U, PW = -1.7, .155, 1.3                                                # the piles: floor, height of a packet, width
X = {YOU: -5.9, MATE: -4.1}
NY, TR, SLOT, FAR = -2.35, .3, .175, 5.65                                  # the line: height, right end of the queue, room for one packet, far end
TL = TR - 16 * SLOT
H = lambda n: FL + n * U
TURN = [int(f"{k:05b}"[::-1], 2) / 32 for k in range(32)]                  # which packet is whose: any 32 in a row hold exactly the right number of each


def slab(x, y0, y1, color, opacity=.95, w=PW):
    return Polygon((x - w / 2, y0, 0), (x + w / 2, y0, 0), (x + w / 2, y1, 0), (x - w / 2, y1, 0), stroke_width=0, fill_color=color, fill_opacity=opacity)


def bricks(x, y0, n, color, opacity=.95, from_top=False, w=PW):
    """n packets, drawn as a slab with seams; n needn't be whole."""
    if n < .02: return Group()
    first = n % 1 if from_top else 0
    ys = [y0 + (first + j) * U for j in range(int(n) + 1) if .1 < first + j < n - .1]
    g = Group(slab(x, y0, y0 + n * U, color, opacity, w))
    if ys: g.add(Segments([(x - w / 2, y, 0) for y in ys], [(x + w / 2, y, 0) for y in ys], color=BLACK, stroke_width=2))
    return g


def along(pts, u):
    p = np.array(pts, float)
    d = np.r_[0, np.cumsum(np.abs(np.diff(p, axis=0)).sum(axis=1))]
    return np.array([np.interp(u * d[-1], d, p[:, 0]), np.interp(u * d[-1], d, p[:, 1]), 0])


def laptop(color, name):
    m = Thing("laptop", color=color, fill=BLACK, height=1.0).move_to((X[color], FL - .55, 0))
    return Group(m, Text(name, font_size=36, color=color).move_to((X[color], FL - .45, 0)))


class House:
    """One clock, self.t, in round trips, moves everything: the piles, the line, and the record of the piles. P is what run() gives."""

    def __init__(self, P, t=0, k=.19, crate=0, near=False, others=False):
        P = np.array(P, float)
        self.t, self.crate, self.shade, self.fresh = [ValueTracker(v) for v in (t, crate, 0, 1)]      # fresh: how much of what's on the line is new
        self.xt = lambda t: -2.15 + k * (t - P[0, 0])
        push = [0.]                                                        # how far the packets on the line have moved by then: a cut empties the queue
        for j, (a, b) in enumerate(zip(P, P[1:])): push.append(push[-1] + (a[1:].sum() - b[1:].sum() if j % 2 == 0 else (4 if j < 4 else 1) * (b[0] - a[0])))

        def now_():
            t = self.t()
            j = int(np.clip(np.searchsorted(P[:, 0], t, side="right") - 1, 0, max(len(P) - 2, 0)))
            if len(P) == 1: return 0, 0, P[0, 1], P[0, 2]
            f = float(np.clip((t - P[j, 0]) / (P[j + 1, 0] - P[j, 0]), 0, 1))
            return j, f, *(P[j, 1:] + f * (P[j + 1, 1:] - P[j, 1:]))
        self.at = now_

        def piles():
            j, f, y, m = now_()
            g, low = Group(), min(y, m)
            for i, (c, v) in enumerate(((YOU, y), (MATE, m))):
                parts = [(low, 0, 0), (v - low, 0, 1)]
                if j % 2 == 0 and len(P) > 1:                              # a cut: the part that stays, and the part that is going
                    b0, b1 = P[j, 1:].min(), P[j + 1, 1:].min()
                    c0, c1 = P[j, 1 + i] - b0, P[j + 1, 1 + i] - b1
                    if self.crate() < .01: parts = [(P[j + 1, 1 + i], 0, 0), ((P[j, 1 + i] - P[j + 1, 1 + i]) * (1 - f), 1, 0)]
                    elif c1 <= c0: parts = [(b1, 0, 0), ((b0 - b1) * (1 - f), 1, 0), (c1, 0, 1), ((c0 - c1) * (1 - f), 1, 1)]
                h = FL
                for n, going, top in parts:
                    col = interpolate_color(c, OFF, self.crate()) if top else c
                    g.add(bricks(X[c], h, n, col, .95 * (1 - .72 * self.shade() * going), from_top=not top))
                    h += n * U
            return g

        def tops():
            _, _, y, m = now_()
            return Group(*[Tex(str(round(v)), font_size=48, color=c).move_to((X[c], H(v) + .28, 0)) for c, v in ((YOU, y), (MATE, m)) if v > 0])

        def size():
            _, _, y, m = now_()
            if abs(m - y) < 1.9: return Group()
            x = X[MATE] if m >= y else X[YOU]
            return Tex(str(round(abs(m - y))), font_size=56, color=OFF).move_to((x + PW / 2 + .42, (H(y) + H(m)) / 2, 0)).set_backstroke(BLACK, 6)

        def flow():
            j, f, y, m = now_()
            n = ROOM if others else y + m
            q, D = max(n - BARE, 0), max(n, BARE)
            phi = 5 * now() + push[j] + f * (push[min(j + 1, len(push) - 1)] - push[j])
            yours = n * 2 * y / (2 * y + m) if near else y
            g = Group()
            for k in range(int(np.floor(phi - 14)) + 1, int(np.floor(phi + q + 2)) + 1):
                s, v = k - phi, TURN[k % 32]
                c = YOU if v < yours / D else MATE if v < (y + m) / D - 1e-9 else GREY_C if others else None
                if c is None: continue
                end = 2.75 if near and c == YOU else FAR
                back = -s - (2 if near and c == YOU else 4)
                if s <= 0 and back <= 0: p = (TR + (end - TR) * -s / (2 if near and c == YOU else 4), NY)
                elif 0 < s <= q: p = (TR - (s - .5) * SLOT, NY)
                elif others: continue
                elif s > q: p = along([(X[c], FL - 1.05), (X[c], -3.15), (TL - .35, -3.15), (TL - .35, NY), (TR - q * SLOT, NY)], (q + 2 - s) / 2)[:2]
                else:
                    u = back / (5 if near and c == YOU else 10)
                    if u < 1: g.add(Dot(along([(end + .5, NY - .5), (end + .5, -3.6), (X[c] - .3, -3.6), (X[c] - .3, FL - 1.05)], u), radius=.075, color=c))
                    continue
                again = (k * .618034) % 1 > self.fresh()
                g.add(Rectangle(width=.12, height=.56, stroke_width=0, fill_color=GREY_C if again else c, fill_opacity=.95).move_to((*p, 0)))
            return g

        def record():
            j, _, y, m = now_()
            t, g = self.t(), Group()
            if t - P[0, 0] < .02: return g
            past = [p for p in P if p[0] < t] + [(t, y, m)]
            line = lambda i: [(self.xt(p[0]), H(p[i]), 0) for p in past]
            if self.crate() > .01: g.add(Polygon(*line(1), *line(2)[::-1], stroke_width=0, fill_color=OFF, fill_opacity=.22 * self.crate()))
            g.add(Polyline(line(1), color=YOU, stroke_width=3), Polyline(line(2), color=MATE, stroke_width=3))
            return g

        def marks():
            g = Group()
            for t, y, m in P[::2]:
                if t > self.t() + 1e-6 or self.crate() < .5 or abs(m - y) < 1.9: continue
                g.add(Line((self.xt(t), H(y), 0), (self.xt(t), H(m), 0), color=OFF, stroke_width=6))
                g.add(Tex(str(round(abs(m - y))), font_size=48, color=OFF).move_to((self.xt(t), H(max(y, m)) + .3, 0)))
            return g
        self.piles, self.tops, self.size, self.flow, self.record, self.marks = [live(f) for f in (piles, tops, size, flow, record, marks)]
        self.flow.set_z_index(-1)                                          # packets pass behind the router and the server
        rail = lambda y, a, b, c=GREY_B: Line((a, y, 0), (b, y, 0), color=c, stroke_width=2)
        self.pipe = Group(*[rail(NY + d, TL, FAR) for d in (-.38, .38)])
        self.cables = Group(*[Polyline([(X[c], FL - 1.05, 0), (X[c], -3.15, 0), (TL - .35, -3.15, 0), (TL - .35, NY, 0), (TL, NY, 0)], color=GREY_D, stroke_width=1.5) for c in X],
                            *[Polyline([(FAR + .5, NY - .5, 0), (FAR + .5, -3.6, 0), (X[c] - .3, -3.6, 0), (X[c] - .3, FL - 1.05, 0)], color=GREY_E, stroke_width=1.5) for c in X]).set_z_index(-2)
        self.router = Thing("router", color=WHITE, fill=BLACK, height=1.0).move_to((TR + .62, NY + .17, 0))
        self.server = Thing("server", color=GREY_A, fill=BLACK, height=1.25).move_to((FAR + .5, NY, 0))
        self.you, self.mate = laptop(YOU, "you"), laptop(MATE, "them")
        self.net = Group(self.pipe, self.cables, self.flow, self.router, self.server, self.you, self.mate)
        self.floor = Line((X[YOU] - .75, FL, 0), (6.8, FL, 0), color=GREY_D, stroke_width=1.5)
        self.all = Group(self.net, self.floor, self.piles, self.tops)

    def lost(self, color, dx=0):
        """One packet arrives, finds the queue full, and falls."""
        p = Rectangle(width=.2, height=.62, stroke_width=5, color=LOST, fill_color=color, fill_opacity=1).move_to((TL - .22 + dx, NY, 0)).set_z_index(1)
        return Succession(FadeIn(p, .5 * RIGHT, run_time=.3), p.animate(run_time=.25, rate_func=there_and_back).shift(.12 * LEFT),
                          p.animate(run_time=1.1, rate_func=rush_into).shift(.12 * LEFT + 2.1 * DOWN).rotate(.9), FadeOut(p, run_time=.1))


def veil(x0, x1):
    """Darkness over one laptop and its pile."""
    return Rectangle(width=x1 - x0, height=6.35, stroke_width=0, fill_color=BLACK, fill_opacity=.86).move_to(((x0 + x1) / 2, .225, 0))


@scene(title="Two laptops, one line")
def two_laptops(s):
    A = House(EVEN)
    s.frame.scale(.5).move_to((-4.6, -2.2, 0))
    s.say("These two laptops share one home connection. The orange one is your roommate's, which has been uploading a video for the past hour, and the blue one is yours, "
          "just starting to send some photos.",
          FadeIn(Group(A.pipe, A.cables, A.flow, A.router, A.server)), FadeIn(Group(A.you, A.mate)),
          {"orange": Indicate(A.mate, color=MATE), "blue": Indicate(A.you, color=YOU)})
    s.say("What they send is cut into packets, which go through this router and down this one line, and for every packet that gets to the far end, a receipt comes back. That's one round trip.",
          {"go through -> far end": s.frame.animate.move_to((3.6, -2.2, 0)), "receipt comes -> round trip": s.frame.animate.scale(2).move_to((0, -1.6, 0))})
    total = Tex("28 + 4 = 32", font_size=72).move_to((2.4, 1.0, 0))
    total["28"].set_color(MATE); total["4"].set_color(YOU)
    s.say("The pile on each laptop is everything it has out there now, sent but with no receipt yet, twenty-eight packets for your roommate and four for you, "
          "and thirty-two is all there's room for.",
          {"^": s.frame.animate.reset(), "pile": [FadeIn(A.piles, UP), FadeIn(A.floor)], "twenty-eight": FadeIn(A.tops), "thirty-two": Write(total)})
    d = ValueTracker(5)
    hd = lambda: 5 + min(d() - 5, 3) if d() <= 8 else 8 - 4 * min(d() - 8, 1) if d() <= 9 else 4 + d() - 9
    demo = live(lambda: bricks(-.7, FL, hd(), GREY_A, from_top=d() <= 8))
    rule = Group(Text("one more every round trip", font_size=48), Text("half when one goes missing", font_size=48)).arrange(DOWN, buff=.7, aligned_edge=LEFT).move_to((.5, .55, 0), aligned_edge=LEFT)
    s.say("Both laptops follow the same small rule. Every round trip, have one more packet out there than last time, and when one goes missing, cut your pile in half.",
          FadeOut(total), {"small rule": FadeIn(demo), "one more packet": FadeIn(rule[0]), "Every -> last time": d.to(8, rate_func=linear), "goes missing": FadeIn(rule[1]), "cut -> half": d.to(9)})
    s.say("Neither of them knows that the other one exists, and this router, which sees them both, isn't keeping score.",
          {"Neither": FadeIn(v1 := veil(-5.0, -3.3)), "other one": [FadeOut(v1), FadeIn(v2 := veil(-6.8, -5.05))], "router": [FadeOut(v2), Indicate(A.router, color=OFF, scale=1.25)]})
    way = lambda c, *ys: DashedLine((-2.9, H(ys[0]), 0), (6.6, H(ys[0]), 0), color=c, stroke_width=4) if len(ys) == 1 else \
        DashedVMobject(ParametricCurve(lambda u: (-2.9 + 9.5 * u, H(ys[0] + (ys[1] - ys[0]) * smooth(min(u * 1.25, 1))), 0), (0, 1), color=c, stroke_width=4))
    keep, squeeze, split = [Group(way(MATE, *a), way(YOU, *b)) for a, b in (((28,), (4,)), ((28, 32), (4, 0)), ((28, 21), (4, 11)))]
    ask = Tex("?", font_size=170).move_to((2.3, H(16), 0))
    s.say("So where do these two piles end up? Your roommate might keep that lead for good, or squeeze you out completely, "
          "or it might drift toward some other split, and I'd like you to pick one before we go on.",
          FadeOut(Group(demo, rule)), {"end up": FadeIn(ask), "keep that lead": [FadeOut(ask), ShowCreation(keep)], "squeeze": [keep.animate.set_opacity(.3), ShowCreation(squeeze)],
           "drift": [squeeze.animate.set_opacity(.3), ShowCreation(split)], "pick one": [Group(keep, squeeze).animate.set_opacity(1), FadeIn(ask)]})
    s.checkpoint("1.1", "Leave the two laptops alone. Does your roommate keep the lead, squeeze you out, or do the piles settle at some other split?")
    s.wait(3.5)
    s.play(FadeOut(Group(keep, squeeze, split, ask)), run_time=.7)


@scene(title="Pushing until something breaks")
def until_it_breaks(s):
    old = House(EVEN)
    A = House([(-1, 4, 0), (0, 4, 0), (28, 32, 0), (29, 16, 0), (45, 32, 0)])
    dark = Rectangle(width=12.2, height=8.4, stroke_width=0, fill_color=BLACK, fill_opacity=1).move_to((-5.0 + 6.1, 0, 0))
    s.add(old.net, old.floor, old.piles, A.tops, their := Tex("28", font_size=48, color=MATE).move_to((X[MATE], H(28) + .28, 0)))
    ask = Tex("?", font_size=170).move_to((-2.7, -.5, 0))
    s.say("It's an odd rule, to keep pushing a line until something breaks. But imagine being your laptop, all on your own, when the only thing you ever see is receipts, "
          "and you've no idea how much the line can hold.",
          {"imagine being": [FadeOut(Group(old.mate, their)), FadeIn(dark), s.frame.animate(run_time=2).scale(.6).move_to((-3.6, -1.7, 0))], "no idea": FadeIn(ask)})
    A.t.set_value(0)
    s.remove(old.net, old.floor, old.piles, dark, ask); s.add(A.net, A.floor, A.piles, dark, ask)
    queue = Text("queue", font_size=44).move_to(((TL + TR) / 2, FL + .32, 0))
    s.say("The only way to find out is to keep adding. The extra packets wait at the router, in this queue, and once that's full, the next one gets thrown away, "
          "and its receipt never comes.",
          {"only way -> next one": A.t.to(28, rate_func=linear), "The extra": [FadeOut(dark), FadeOut(ask), s.frame.animate(run_time=1.5).reset()], "this queue": FadeIn(queue), "gets thrown": A.lost(YOU), "never comes": FadeOut(queue)})
    houses = Group(*[Thing("building", color=GREY_A, height=1.5).move_to((x, 2.35, 0)) for x in (-1.0, 5.6)])
    apart = DoubleArrow(houses[0], houses[1], buff=.25, color=GREY_B)
    yards = Text("400 yards", font_size=44, color=GREY_A).next_to(apart, UP, .15)
    v = ValueTracker(np.log10(32000))
    speed = live(lambda: Tex(f"{int(round(10 ** v() / 10)) * 10:,}".replace(",", "{,}"), font_size=100, color=YOU).move_to((2.3, .75, 0)))
    unit = Text("bits per second", font_size=44, color=YOU).move_to((2.3, -.1, 0))
    typed = Text("anyone still there", font_size=60).move_to((2.3, -.95, 0))
    n = len("anyonestillthere")
    s.say("In 1986, a computer that lost a packet would mostly just send it again at full speed. That October, with the lines full of repeats, a connection across four hundred yards of Berkeley "
          "fell from thirty-two thousand bits a second to forty.",
          {"send it -> repeats": A.fresh.to(0, rate_func=linear), "connection": FadeIn(houses), "four hundred": [GrowFromCenter(apart), FadeIn(yards)], "thirty-two": [FadeIn(speed), FadeIn(unit)],
           "second to": v.to(np.log10(40), run_time=1.5)})
    s.say("That's five letters a second, which is slower than I'm talking now.", {"five letters": ShowIncreasingSubsets(typed, run_time=n / 5, rate_func=linear)})
    s.say("What got us out of it is this rule, part of something called TCP, and your own devices are running some descendant of it.",
          FadeOut(Group(houses, apart, yards, speed, unit, typed)), {"this rule": [A.fresh.to(1), A.t.to(29, run_time=1.2)], "something -> descendant": A.t.to(43, rate_func=linear)})
    s.play(FadeOut(Group(A.piles, A.tops)), run_time=.6)


@scene(title="One round")
def one_round(s):
    A = House(EVEN)
    s.add(A.net, A.floor)
    s.say("Let's run it with both of you. The line is full, and say you each lose a packet. Both piles get cut in half, to fourteen and two, "
          "and your roommate still has seven times as much as you.",
          FadeIn(Group(A.piles, A.tops)), {"you each": [A.lost(MATE), A.lost(YOU, -.3)], "cut in half": A.shade.to(1, run_time=.5), "to fourteen": A.t.to(1, run_time=1.2)})
    s.add(A.record)
    A.shade.set_value(0)
    time = Text("time", font_size=40, color=GREY_B)
    time = Group(time, Arrow((0, 0, 0), (1.1, 0, 0), buff=0, color=GREY_B, stroke_width=3).next_to(time, RIGHT, .2)).move_to((5.8, FL + .3, 0))
    s.say("That leaves room for sixteen more, and you both climb, one packet each per round trip, until the line is full again, at twenty-two and ten.",
          {"both climb -> full": A.t.to(9, rate_func=linear), "round trip": FadeIn(time), "twenty-two": Indicate(A.tops, color=WHITE)})
    s.say("You're closer than you were, but it's hard to say where this is heading, with both piles falling and rising all the time. What would really help is something in this picture "
          "that one of these two moves leaves alone, and then we'd only have to watch the other one. See if you can spot it.",
          {"hard to say -> heading": A.t.to(0), "falling": A.t.to(1), "rising -> time": A.t.to(9, rate_func=linear), "leaves alone": A.t.to(0)})
    s.checkpoint("3.1", "A cut, then a climb. What in this picture does one of the two moves leave completely alone?")
    s.play(A.t.to(1, run_time=1)); s.play(A.t.to(9, run_time=2, rate_func=linear)); s.wait(.5)
    s.play(FadeOut(time), run_time=.4)


@scene(title="The extra piece")
def extra_piece(s):
    A = House(EVEN, t=9)
    level = live(lambda: DashedLine((X[YOU] + PW / 2, H(min(A.at()[2:])), 0), (X[MATE] - PW / 2, H(min(A.at()[2:])), 0), color=WHITE, stroke_width=2))
    s.add(A.all, A.record)
    say = Group(Text("the same as you", font_size=48, color=MATE).move_to((X[MATE] + .95, H(2), 0), aligned_edge=LEFT), Text("the extra piece", font_size=48, color=OFF).move_to((-2.2, H(16), 0), aligned_edge=LEFT))
    s.say("Go back to the start, and look at your roommate's pile like this. They have the same as you, and then this extra piece on top, twenty-four packets of it.",
          {"^": A.t.to(0), "the same": [FadeIn(level), FadeIn(say[0]), FadeOut(A.tops)], "extra piece": [A.crate.to(1), FadeIn(say[1])], "twenty-four": FadeIn(A.size)})
    s.add(A.marks)
    s.say("First comes the cut. Half of their pile is half of what you both have, plus half of the extra piece, and when it all comes down, there are twelve left on top.",
          FadeOut(say), {"Half of -> piece": A.shade.to(1), "comes down": A.t.to(1, run_time=1.3), "twelve": Indicate(A.size, color=OFF)})
    A.shade.set_value(0)
    s.say("Then you both climb, and this extra piece goes up like a crate in a lift, exactly as big at the top as it was at the bottom.",
          {"climb -> lift": A.t.to(9, rate_func=linear), "as big": Indicate(A.size, color=OFF)})
    s.say("Cut again, and there are six.", {"Cut": A.shade.to(1, run_time=.4), "again -> $": A.t.to(10)})
    A.shade.set_value(0)
    s.say("The climb carries the extra piece without touching it, and every cut takes half of it away.",
          {"climb -> touching it": A.t.to(18, rate_func=linear), "every cut -> away": A.t.to(19)}, hold=3.5)
    even = DashedLine((-6.6, H(16), 0), (6.8, H(16), 0), color=WHITE, stroke_width=2)
    s.say("In other words, it can shrink, but it has no way to grow back. After a few more rounds, there's the answer to the puzzle, sixteen each, and on a real line, "
          "that hour of head start is gone in a couple of seconds.",
          {"After -> puzzle": A.t.to(45, rate_func=linear), "sixteen each": [FadeOut(Group(A.size, level)), A.crate.to(0), FadeIn(A.tops), FadeIn(even)]})
    piece = lambda j, i: Line((A.xt(EVEN[j][0]), H(EVEN[j][i]), 0), (A.xt(EVEN[j + 1][0]), H(EVEN[j + 1][i]), 0), color=WHITE, stroke_width=6)
    ups, downs = [Group(*[piece(j, i) for j in js for i in (1, 2)]) for js in (range(1, 10, 2), range(0, 10, 2))]
    s.say("What I love about this is that nobody put any fairness in. One move adds the same to everybody, the other takes the same fraction from everybody, "
          "and out comes an even split.",
          {"adds -> everybody": ShowPassingFlash(ups), "takes -> fraction": ShowPassingFlash(downs), "even split": Indicate(A.tops, color=WHITE)}, hold=1)


CROWD = np.array([7, 21, 3, 5, 14, 9, 17, 11, 24, 6, 12, 15.])
ME, THEM = 3, 8


def crowd(t):
    """Everybody halves, then everybody climbs by the same amount until the line is full again; t counts cuts."""
    h = CROWD.copy()
    while t > 0:
        low = h / 2
        h = h + (low - h) * min(t / .3, 1) + (CROWD - CROWD / 2).mean() * np.clip((t - .3) / .7, 0, 1)
        t -= 1
    return h


assert abs(crowd(3).sum() - CROWD.sum()) < 1e-9 and np.ptp(crowd(5)) < 1


@scene(title="Judging other rules")
def other_rules(s):
    G = House(GENTLE, crate=1, k=.27)
    s.add(G.net, G.floor)
    minus = Group(*[Tex("-3", font_size=60, color=c).move_to((x, H(v), 0)) for c, x, v in ((YOU, X[YOU], 7), (MATE, X[MATE], 30.5))])
    s.say("Now you can judge other rules by this extra piece. Suppose everybody backed off more gently, by three packets instead of half. What happens to it?",
          FadeIn(Group(G.piles, G.size)), {"three packets": FadeIn(minus, DOWN)})
    s.checkpoint("5.1", "Everybody gives up three packets instead of half. What happens to the extra piece?")
    s.wait(3)
    s.add(G.record, G.marks)
    s.say("The piece rides down with the piles, and rides back up, still twenty-four packets, and whoever started with four has four for good. "
          "It takes a cut by some fraction to wear it down.",
          {"^": FadeOut(minus, DOWN), "rides down -> piles": G.t.to(1), "rides back -> up": G.t.to(4, rate_func=linear), "still -> for good": G.t.to(32, rate_func=linear)}, hold=.4)
    t, base = ValueTracker(0), -1.0
    N = House([(0, 2, 7)], others=True)
    xs = [-6.2 + 1.127 * i for i in range(12)]
    col = lambda i: {ME: YOU, THEM: MATE}.get(i, GREY_B)
    small = Group(*[Thing("laptop", color=col(i), fill=BLACK, height=.55).move_to((x, base - .32, 0)) for i, x in enumerate(xs)])

    def everyone():
        h, g = crowd(t()), Group()
        for i, (x, n) in enumerate(zip(xs, h)):
            low = h[ME] if i == THEM else n
            g.add(bricks(x, base, low, col(i), .95 if i in (ME, THEM) else .6, from_top=True, w=.78))
            if i == THEM: g.add(bricks(x, base + low * U, n - low, OFF, w=.78), DashedLine((xs[ME] + .39, base + low * U, 0), (x - .39, base + low * U, 0), color=OFF, stroke_width=2))
        return g
    folk = live(everyone)
    s.say("And it needn't be only two of you. Put a dozen laptops on one line, and there's an extra piece between any two you pick, "
          "being carried up and cut in half, until everybody is level.",
          {"^": [FadeOut(Group(G.piles, G.size, G.record, G.marks, G.floor, G.cables, G.you, G.mate, G.flow))], "dozen": [LaggedStartMap(FadeIn, small, lag_ratio=.05), FadeIn(folk), FadeIn(N.flow)],
           "carried -> $": t.to(5, rate_func=linear)}, hold=1.5)
    s.clear(keep=[G.pipe, G.router, G.server])


assert THEIRS[1][1:] == (4, 14) and YOURS[1][1:] == (2, 28) and 28 / ROOM == 7 / 8           # the extra piece loses 14, seven times out of eight, or gains 2; -12 on average, as before
STAGGER = stagger(16, 32)
assert 3 < STAGGER[-1][0] * .045 < 6 and min(p[1] - p[2] for p in STAGGER[2:]) < -5 and max(p[1] - p[2] for p in STAGGER) > 5       # "a few seconds", each ahead for a while
LEAD = STAGGER[8]                                                          # the furthest you get ahead; the next three cuts are yours
assert LEAD[1] == max(p[1] for p in STAGGER) and all(b[1] < a[1] and b[2] == a[2] for a, b in zip(STAGGER[8:14:2], STAGGER[9:14:2]))


@scene(title="Whose packet falls off")
def whose_packet(s):
    again = 24.5                                                           # the same start a second time, 64 packets further on: jumping there doesn't show on the line
    A = House(THEIRS + [(19, 4, 28)] + [(again + p[0], *p[1:]) for p in YOURS], crate=1)
    s.add(A.pipe, A.router, A.server)
    s.say("All this time, though, I've been cutting everybody at the same moment. On a real line, it's usually a single packet that finds the queue full, and only its owner gets cut.",
          FadeIn(Group(A.cables, A.flow, A.router, A.server, A.you, A.mate, A.floor, A.piles, A.size)),
          {"cutting everybody": [A.lost(MATE), A.lost(YOU, -.3)], "finds": A.lost(GREY_B)})
    # the 32 packets, eight to a row: seven of theirs, one of yours
    bx, by = [-1.75 + 1.1 * i for i in range(8)], [3.3, 2.0, .7, -.6]
    cell = lambda k: (bx[k % 8], by[k // 8], 0)
    packs = [Rectangle(width=.34, height=.72, stroke_width=0, fill_color=YOU if k % 8 == 7 else MATE, fill_opacity=.95).move_to(cell(k)) for k in range(32)]
    out_of = [(X[YOU], H(k // 8 + .5), 0) if k % 8 == 7 else (X[MATE], H(27.5 - k + k // 8), 0) for k in range(32)]
    HOPS = [12, 25, 6, 19, 1, 30, 15, 20, 9, 27, 4, 18, 29, 0, 22, 11, 24, 5, 16, 10, 28, 3, 23]     # where the red frame goes: about one in eight is yours, as it should be
    THIS, THAT = 19, 22                                                    # it stops on one of theirs; later on one of yours
    assert HOPS[THIS] % 8 < 7 and HOPS[THAT] % 8 == 7
    hop = ValueTracker(0)
    frame = live(lambda: Rectangle(width=.62, height=1.0, color=LOST, stroke_width=6).move_to(cell(HOPS[int(hop() + 1e-6)])))
    s.say("Here's the start again, with all thirty-two packets laid out, and any one of them could be the one that gets thrown away. "
          "Whose would you bet on, and what would that do to the extra piece?",
          {"thirty-two -> laid out": LaggedStart(*[FadeInFromPoint(p, q) for p, q in zip(packs, out_of)], lag_ratio=.04), "any one": FadeIn(frame), "could be -> $": hop.to(14, rate_func=linear)})
    s.checkpoint("6.1", "One of these thirty-two packets gets thrown away, and only its owner is cut. Whose is it likely to be, and what does that do to the extra piece?")
    s.play(hop.to(THIS, run_time=3, rate_func=linear))
    row = SurroundingRectangle(Group(*packs[:8]), buff=.2, color=WHITE, stroke_width=2)
    s.say("Seven out of every eight are your roommate's, so it's probably one of theirs. Their pile gets cut in half, yours doesn't, and fourteen packets come off the extra piece.",
          {"Seven": FadeIn(row), "probably": [FadeOut(row), A.lost(MATE), packs[HOPS[THIS]].animate.set_opacity(.25)], "cut in half": A.shade.to(1, run_time=.5), "fourteen -> $": A.t.to(1)}, hold=.4)
    A.shade.set_value(0)
    with s.say("If it's one of yours instead, half of your pile is only two packets, and the extra piece grows by those two.") as b:
        s.play(A.t.to(0), packs[HOPS[THIS]].animate.set_opacity(.95), run_time=.6)
        A.t.set_value(again)
        b.then("yours"); s.play(hop.to(THAT, rate_func=linear), run_time=.5)
        s.play(A.lost(YOU), packs[HOPS[THAT]].animate(run_time=.5).set_opacity(.25), Succession(Wait(.5), A.shade.to(1, run_time=.5)))
        b.then("grows"); s.play(A.t.to(again + 1), run_time=1.2)
    A.shade.set_value(0)
    # each column of eight becomes one case: what happens to the extra piece of 24
    line = DashedLine((bx[0] - .5, H(24), 0), (6.8, H(24), 0), color=WHITE, stroke_width=2)
    stay = Group(*[bricks(x, FL, 10 if i < 7 else 24, OFF, w=.86) for i, x in enumerate(bx)])
    off = Group(*[bricks(x, H(10), 14, OFF, w=.86) for x in bx[:7]])
    more = bricks(bx[7], H(24), 2, OFF, w=.86)
    minus = Group(*[Tex("-14", font_size=48, color=OFF).move_to((x, H(17), 0)) for x in bx[:7]])
    plus = Tex("+2", font_size=48, color=OFF).move_to((bx[7], H(26) + .27, 0))
    s.say("So seven times out of eight it loses fourteen, and one time in eight it gains two. Whoever is ahead gets cut more often, and loses more each time, which still wears the extra piece down.",
          {"^": [A.t.to(again), FadeOut(Group(frame, *packs[8:]), run_time=.5), Succession(Wait(.4), FadeIn(Group(stay, off, line), run_time=.7))],
           "loses fourteen": [off.animate.set_opacity(.25), FadeIn(minus, DOWN)], "gains two": [FadeIn(more, DOWN), FadeIn(plus, DOWN)],
           "more often": [Indicate(p, color=MATE) for p in packs[:7]], "loses more": [Indicate(m, color=WHITE) for m in minus]}, hold=1)
    R = House(STAGGER, k=8.7 / STAGGER[-1][0], crate=1)
    s.play(FadeOut(Group(*packs[:8], stay, off, more, minus, plus, line, A.piles, A.size)), FadeIn(Group(R.piles, R.size)), run_time=.8)
    s.remove(A.net); s.add(R.net, R.record)
    even = DashedLine((-2.15, H(16), 0), (6.8, H(16), 0), color=WHITE, stroke_width=2)
    s.say("Let it run, and before long it's you who's ahead. Now most of the packets out there are yours, so it's probably you who gets cut, and the two of you stagger around an even split, "
          "without this router ever finding out who's winning.",
          {"^ -> ahead": R.t.to(LEAD[0], rate_func=linear), "probably you -> gets cut": R.t.to(STAGGER[14][0], rate_func=linear), "and the two -> $": R.t.to(STAGGER[-1][0], rate_func=linear),
           "even split": FadeIn(even)}, hold=1)
    s.clear(keep=[A.pipe, A.router, A.server])


@scene(title="One to take away")
def take_away(s):
    A = House(FASTER, crate=1, near=True, k=.36)
    s.add(A.pipe, A.router, A.server)
    near = Thing("server", color=YOU, fill=BLACK, height=1.05).move_to((3.25, NY, 0))
    # cut one at a time, by chance, they would settle near 1.45 to 1 and not 2 to 1 (simulated), hence "cut together again"
    s.say("Here's one to take with you, and for this one, you both get cut together again. Suppose your photos go to a server nearby, and your receipts come back in half the time that your roommate's take. "
          "Now you climb two packets for every one of theirs.",
          FadeIn(Group(A.cables, A.flow, A.router, A.server, A.you, A.mate, A.floor, A.piles, A.tops)), {"nearby": FadeIn(near, DOWN)})
    plus = live(lambda: Group(*[Tex(t, font_size=60, color=c).move_to((X[c], H(h) + .85, 0)) for t, c, h in (("+2", YOU, A.at()[2]), ("+1", MATE, A.at()[3]))]))
    s.add(A.record)
    s.say("Even if you start out level, that climb makes an extra piece where there wasn't one, so it's no longer the thing to watch.",
          {"start out level": A.t.to(1), "that climb": FadeIn(plus), "that climb -> wasn't one": A.t.to(FASTER[2][0], rate_func=linear)})
    s.say("But something else in this picture is left alone by the new climb, and still gets halved by every cut. To find it, think about what you'd have to do to your roommate's pile "
          "to make it climb as fast as yours.",
          {"left alone": Indicate(plus, color=WHITE), "halved -> cut": A.t.to(FASTER[3][0]), "what you'd -> $": A.t.to(FASTER[4][0], rate_func=linear)}, hold=.5)
    ask = Tex("?", font_size=170).move_to((4.9, H(16), 0))
    speed = Tex(R"\text{speed} = \frac{\text{packets out there}}{\text{round trip}}", font_size=46).move_to((3.75, 2.55, 0))
    four = Group(Tex(R"4\times", font_size=130, color=OFF), Text("as fast", font_size=52, color=OFF)).arrange(DOWN, buff=.3).move_to((4.9, H(14), 0))
    s.say("Once you've found it, you'll know where the piles settle. And since speed is packets per round trip, and your round trip is half as long, you should find that you're sending "
          "four times as fast as your roommate, and not twice.",
          FadeOut(plus), {"where the piles": FadeIn(ask), "speed": FadeIn(speed), "half as long": Indicate(speed[R"\text{round trip}"], color=YOU), "four times": FadeTransform(ask, four)}, hold=3.5)
