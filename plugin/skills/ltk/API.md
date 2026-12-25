# LTK API

If you know ManimGL (3Blue1Brown's Manim), you know the vocabulary: `Tex`, `Axes`, `FadeIn`, `.animate`, `next_to`, `LaggedStart`,
`TransformFromCopy`... all mean what you expect. This page is what's different, then what exists.

```python
from ltk import *

TITLE = "Why sliding is multiplying"
colors({"f": BLUE, "g": YELLOW, R"\omega": TEAL})       # one color per quantity, applied to every Tex in the file

@scene(title="Two lists")                                # chapter name; scenes play in file order
def two_lists(s):
    a = Tex("f = [1, 2, 3]").shift(UP)
    b = Tex("g = [4, 5, 6]").next_to(a, DOWN, 0.6)
    s.say("Take two lists of numbers, and flip the second one around.",
          Write(a),                                      # starts with the line
          {"second": FadeIn(b, UP),                      # starts when the word is spoken
           "flip": b["[4, 5, 6]"].animate.rotate(PI)})
    s.say("Now slide it across, one step at a time.",
          {"slide -> time": b.animate.shift(3 * RIGHT)}) # lasts from the first phrase to the end of the second
    s.clear()
```
Mobs belong to one scene. To carry a picture across a cut, build it in a function that both scenes call: the first animates it in, the next starts
with `s.add(...)` of the same state, so the cut is invisible.

## Narration drives time
- `s.say(text, *steps, hold=0)` speaks `text` (Phonon 13M, on this computer) and pins steps to it. A step is an animation, a list of animations,
  or a dict `{phrase: animation(s)}`. The phrase must appear in the text, word for word (if it comes twice, the first one after the cue before is meant); `"^"` is the start, `"$"` the end, a number is seconds in.
  `"a -> b"` stretches the animation from phrase a to the end of phrase b (`"^ -> $"`: the whole line; a bare step lasts its own ~1 s). Never compute run times from the narration by hand.
  The next line waits until the words and every animation are done; for motion that runs on under several lines, use `now()` or put them all in one `with` block.
- Positions like `x.next_to(y)` are computed when the line is written, i.e. before the line's animations. If a step needs the state at its
  cue, make it a lambda: `{"there": lambda: FadeIn(lab.next_to(box))}`.
- For loops and long choreography use the line as a block. The cursor starts at the line's beginning; `b("phrase")` moves it to a word
  (`b.then("phrase")` only forward, when the step before may run over it);
  `b.to("phrase")` is the seconds left until that phrase ends (default: the line's end):
  ```python
  with s.say("The first pair, the second pair, the third, and so on.") as b:
      for word, line in zip(["first", "second", "third"], lines):
          b(word); s.play(ShowCreation(line), run_time=0.5)
  ```
- `s.play(*anims, run_time=, lag_ratio=)` (an animation with its own `run_time` keeps it), `s.wait(sec)`: silence is allowed, and right after a reveal it is good.
- In the text: write symbols as spoken ("x squared", "e to the i t"). `[pause 0.6]` inserts silence. `[Cooley](Kooley)` says a word as if spelled that way (no phonemes); use it only where a word would be misread.
- Things to hear: `Sound(440)`, `Sound([262, 330, 392])`, `Sound(tracker)` or `Sound(lambda: 200 + 50 * x())` (the pitch follows the picture), `Sound(lambda t: np.sin(TAU*440*t))` (the wave
  itself), `Clicks(times, clock=tracker)` (collisions, counts). They are steps: `{"listen -> $": Sound([440, 444])}`; `volume=.5`, `run_time=2`. Only where hearing it explains something.
- `s.checkpoint("1.2", "prompt")` marks where the study site pauses for the viewer to work something out.

## Anything that changes: trackers and live
- `x = ValueTracker(0)`; read it with `x()`; move it with `x.to(3)` (an animation, `x.to(3, run_time=4)`), or `x.set_value(3)` instantly.
  It may hold a complex number or a point: `z.to(1j, path_arc=PI/2)` swings there. `x.follow(values, run_time=4)` plays numbers you computed (a solution, data).
- `live(lambda: ax.get_graph(lambda t: np.sin(x() * t)))` is rebuilt whenever something it reads changes. It reads trackers, any mob's position,
  and `now()` (scene time, for endless motion). Loop variables are captured at creation. Use it for anything driven; it's cheap.
  Like any mob it shows only once it's animated in or added. Animate it whole: a piece (`g[1]`) that needs its own animation gets its own `live`.
- `label.always.next_to(dot, UP)` or `label.add_updater(lambda m: m.move_to(...))` for followers. Updaters must be pure functions of the
  current state: no `dt`, no accumulating. For motion over time use `now()`: `live(lambda: Vector(...).rotate(now()))`.
- `DecimalNumber(x)`, `DecimalNumber(lambda: x() ** 2, num_decimal_places=1)`, `Integer(...)` stay live when given a tracker or function; `unit="%"` or `unit=R"\times"`.
  They grow rightward from where they were placed; to pin the right side: `live(lambda: Integer(x()).to_corner(UR))`.
- `TracedPath(dot)` or `TracedPath(lambda: plane.n2p(z()))` draws where a point has been since it was made; `tail=2` keeps the last 2 s, tapering.

## Text and math (no LaTeX needed)
- `Tex(R"\frac{d}{dt} e^{st}", font_size=48, t2c={"s": RED})`. `eq["s"]` = every occurrence as a Group, `eq["s"][0]` the first; works for any
  sub-expression. A missing part raises an error listing what's there. `Tex` is centered at the origin when made.
- `Text("words with $x^2$ math", font_size=36, wrap=6)` Computer Modern prose; `t["words"]` works too. `Title("...")`.
- Sizes: 72 hero formula, 48 default, 40 labels, 36 long formulas, 30 axis numbers and asides, nothing smaller.
- `.set_backstroke(BLACK, 5)` on any label that sits on top of graphics.

## Objects
Shapes: `Line DashedLine Arrow(a, b, buff, path_arc) Vector DoubleArrow Circle Dot GlowDot Ellipse Arc Sector Annulus Square Rectangle
RoundedRectangle Polygon Angle(A, vertex, C) RightAngle(A, vertex, C, length=.25) RegularPolygon Triangle Polyline(pts, smooth=False) ParametricCurve(f, (t0, t1)) SurroundingRectangle(m, buff=.1)
BackgroundRectangle Underline Cross(m) Checkmark Exmark Brace(m, DOWN) (+ .get_tex("n") .get_text("...")) DotCloud(points, radius=.03, color=) DashedVMobject(shape) ArcBetweenPoints(a, b, angle) LabeledDot("v_1") SpeechBubble("But why?", DL) Group(...)`.
Overlaps: `Union Intersection Difference Exclusion(a, b)`; `live(lambda: Intersection(a, b))` follows moving shapes and `get_area(m)` is exact.
`Magnifier(at, to=(4, 2, 0), power=10, radius=1.6)`: a round window that shows the neighborhood of a point (or mob, or function) enlarged, live; `power` may be a tracker. `Segments(A, B)`: hundreds of lines as one object.
Options: `color stroke_width fill_opacity fill_color opacity`. A `stroke_width` tuple tapers: `(0, 3, 0)`. Lines and arrows accept mobs as ends.
`Matrix([[..]])` (`.elements .rows .cols .brackets`), `Numbers(array, rows=8, cols=6)` (decimals colored by value, dots for what's skipped; in `live` to watch weights change), `BarChart(values, labels=, y_max=)` (`.bars .labels`, `chart.bars[2].set_color(RED)`, `.animate.set_values([...])`; its box is always `y_max` tall),
`Square(1).get_grid(8, 8, height=6, group_by_rows=True)`, `VectorField(f)`, `StreamLines(f, axes)` (`s.play(lines.draw())`), `Image(array or path)`, `Heatmap(f(X, Y), axes)`,
`Shader(sksl_body, x_range, y_range, height=8, uniforms=dict(t=now, k=tracker, sx=dot.get_x), helpers="float3 hsv(...) {...}")` for per-pixel pictures (return straight rgba, not premultiplied)
(fractals, domain coloring, waves): the body gets `float2 p` in range units and returns `half4`; uniforms may be trackers or functions.

Coordinates: `Axes((0, 5), (-1, 1), width=6, height=3, x_label="t")`, `NumberPlane()`, `ComplexPlane((-3, 3), (-2, 2))` (a quiet background; when the grid itself warps, use
`line_color=BLUE, line_width=2, faded_line_ratio=3, faded_opacity=.45`), `NumberLine((0, 10), width=8)`.
`ax.c2p(x, y)` (arrays too), `.p2c(p)`, `plane.n2p(z)`, `line.n2p(x)`, `.add_coordinate_labels()`, `.x_axis.add_numbers({PI: R"\pi"})`.
Graphs: `ax.get_graph(f, x_range=, color=)`, `.get_parametric_curve`, `.get_area(g, (a, b), color=, opacity=)`, `.get_riemann_rectangles(g, dx=)`,
`.i2gp(x, g)`, `.get_v_line(p)`, `.get_h_line(p)`, `.get_v_line_to_graph(x, g)`, `.get_tangent_line(x, g)`, `.get_graph_label(g, "f(x)")`, `.slope(x, g)`.
Axes keep working after being moved, scaled or animated, and inside `live`.

Algorithms: `Cells([5, 2, 8], index=True, color=BLUE)` a row of boxed values (`c[i]`, `.boxes`, `.values`, `s.play(*c.swap(0, 2))`, `color=` may be a list or a
function of the value); `Code("""def f(n): ...""", t2c={"lo": BLUE})` (`.line(3)`, `code["lo + hi"]`, `bar = code.bar(3)` then `bar.animate.move_to(code.bar(4))`).

## Things (give a number a body before you give it a graph)
- `Crowd(300, width=9, look="person"|"dot", color=)`: people you can follow. Its methods are animations: `crowd.recolor(who, YELLOW)`, `crowd.sort(labels, order=[..], color={"ill": RED}, at=[points])` (blocks of
  equal height, so widths compare), `crowd.stack(values, axes=ax)` (a histogram of people), `crowd.scatter(points)`, `crowd.line_up()`. `crowd.at(i)`; `crowd.block("ill")` is a rectangle around a group, to label or frame.
- `Coins(x, per=10, room=100)`: an amount as stacks of coins, growing and shrinking with a tracker. `Scales(a, b)` leans to the heavier side; `sc.hold(0, boxes)` stands things on a pan, where they ride along.
- `Tank(level)` (0 to 1, `.surface()`), `Dial(x, 0, 100, label="km/h", hot=80)`, `Clock(hours)`, `Bulb(on)`; `Coin Die Card Spinner` are in play.md. All take a number, a tracker or a function.
- `WorldMap("mercator"|"equal_area"|"mollweide"|"equirectangular"|"polar", to=, t=)`: real coastlines, sliding from one projection to another with a tracker. `m.place(lat, lon)`, `m.route((40.7, -74), (48.9, 2.4))` the shortest way,
  `straight=True` the ruler's; `km(a, b)`. On a globe: `earth = sp.earth(2)` (space.md).
- `Gear(12, turn)`, a toothed wheel turned by a tracker in radians; `g.mate(18, angle=0)` another one that meshes with it on that side and is driven by it.
- `k = Keyboard("C4", 2)` (octaves): `s.play(k.press("C4", "E4"))`, `k.release()`, `k["A4"]`, `k.freq("A4")` for `Sound`.
- `g = Logic("sum = a ^ b; carry = a & b")`: a circuit drawn from its formulas (`& | ^ ~`, `nand nor xnor`; a name on the left can be used in later lines). `s.play(g.run(a=1, b=1))` sends the signal through,
  `g.set(a=0)` at once, `g.value("carry")` is 0 or 1, `g.point("carry")` where it is.
- Colors with a meaning: `wavelength(550)` light of that many nanometres, `kelvin(3000)` something glowing that hot.
- `Thing("phone", color=, fill=, height=1.5)`: line drawings: person house building phone laptop server router envelope lock key bulb battery car boat rocket satellite antenna tree leaf fish cloud sun moon drop
  flame heart eye ear flask magnet book camera globe gear bell bag box virus cell bacterium antibody pill syringe atom thermometer hourglass mountain factory plane train bicycle
  robot chip database document microphone speaker shield planet. `SVG("M0 0 L...")` takes your own path or file.

## 3D
`sp = Space(theta=-30*DEG, phi=70*DEG)` is one object on the stage (move it, shrink it, put 2D text beside it) that holds 3D ones and its own camera:
```python
sp = Space()
ax, hill = sp.axes((-3, 3), (-3, 3), (0, 2)), sp.graph(lambda x, y: 2 * np.exp(-x*x - y*y), (-3, 3), (-3, 3), color=BLUE)
s.play(FadeIn(ax), ShowCreation(hill))
s.play(sp.animate.orient(theta=20*DEG, phi=55*DEG)); sp.spin(2)          # then a slow drift, degrees per second
```
Makers: `graph surface(f(u, v)) plane floor sphere(r, center) torus cylinder cone box polygon curve(f, (t0, t1)) line dashed arrow(a, b) dot glow points(P) label(tex, at) group`, and
(calls in `space.md`: read it when 3D carries the argument) `slice shadow contours revolve tube columns solid net field stream balls cubes panel wrap`,
`sp.flat(plane, eq)` lays 2D mobs on the floor. Options: `color` (a list colors by height), `color_fn=lambda x, y, z:` (a complex value becomes a hue), `opacity` (0 leaves the mesh), `mesh`, `z_clip=(lo, hi)`, `cut=(normal, at)`.
Camera: `.orient(theta, phi, zoom) .look_at(p) .zoom_to(k) .flat_view()` (straight down: start flat, then tilt), `sp.project(p)` is the 2D position of a 3D point.
Functions take whole arrays and may read trackers directly, no `live` needed. A 3D object shows only once it's animated in or added.

## Placing
Frame: 14.2 wide, 8 high, origin at the center. Fill it: an empty half for more than a few seconds is a composition to rethink.
`next_to(m, DOWN, buff=.25, aligned_edge=LEFT)`, `move_to`, `shift`, `to_edge(UP)`, `to_corner(UL)`,
`align_to`, `arrange(DOWN, buff=.5, aligned_edge=LEFT)` (words side by side share a baseline; `group.level()` does that for labels placed one by one), `arrange_in_grid`, `set_width/height`, `fit(w, h)` (shrink only), `scale`, `rotate`, `set_x/set_y`,
`match_x/match_y`, `get_center/get_top/get_corner(UR)`, `replace`, `surround`, `shift_onto_screen`. All chain. All work after `.animate`.
Camera: `s.play(s.frame.animate.scale(0.5).move_to(m))`; back with `s.frame.animate.reset()`. Strokes keep their screen width; dots, arrows
and text scale with the picture. For a deep zoom, `dot.fix_size()` and `label.fix_size(dot)` keep
their size on screen (the label stays attached to the dot); `run_time=4` for a factor of 30 or more. `m.fix_in_frame()` ignores the camera.

## Animations
Several things moving in one `play` aim at where the others were before it, so `a.animate.move_to(b), b.animate.move_to(a)` trades places (or `Swap(a, b)`). To aim at where one ends up, wrap it: `s.play(a.animate.shift(UP), lambda: b.animate.next_to(a))`.
A formula can arrive in pieces: bring in some `eq["part"]`s, then `Write(eq)` or `FadeIn(eq)` adds whatever isn't on screen yet (fraction bars too).
In and out: `FadeIn(m, UP) FadeOut(m, DOWN) Write ShowCreation Uncreate GrowArrow GrowFromCenter GrowFromPoint FadeInFromPoint(m, p) ShowIncreasingSubsets`.
Change: `m.animate.shift(UP).set_color(RED).scale(2)`, options `m.animate(run_time=2, lag_ratio=.1, path_arc=PI/2).shift(UP)`, `Rotate(m, PI, about_point=)`,
`MoveAlongPath`, `m.save_state()` + `Restore(m)`, `m.target = m.copy()...` + `MoveToTarget(m)`.
Become: `ReplacementTransform(a, b)` (b is on screen after), `Transform(a, b)` (a is, looking like b), `TransformFromCopy(a, b)` (a stays; the signature move: show
where a term came from; a shape can turn into text), `TransformMatchingTex(eq1, eq2, key_map={"x": "y"}, path_arc=PI/3)` (equal symbols glide), `FadeTransform(a, b)` (unlike things).
Point: `Indicate(m, scale=1.1, color=)` (a Group grows about its own centre: for things that should stay in place, `*[Indicate(m) for m in g]`) `FlashAround FlashUnder ShowPassingFlash(curve) CircleIndicate Flash(point) Dim(*things) Undim(*things) WiggleOutThenIn`.
Combine: `LaggedStart(*anims, lag_ratio=.2)`, `LaggedStartMap(FadeIn, group, shift=UP)`, `AnimationGroup`, `Succession`. Any animation takes
`run_time rate_func lag_ratio path_arc time_span=(a, b)`. Rate functions: `smooth linear there_and_back rush_into rush_from overshoot`.
A bare mob as a step fades in. `s.clear()` fades out everything; `s.clear(keep=[ax])`. `s.add`/`s.remove` are instant. Later things draw on top; `label.set_z_index(1)` keeps a label above
whatever comes in after it.

## Style
Black background, Computer Modern, thin strokes: curves 3, outlines and boxes 2, guides 1. Yellow is "look here". 2-4 colors in a scene.
Palette: `BLUE TEAL GREEN YELLOW GOLD RED MAROON PURPLE PINK ORANGE GREY WHITE`, each with `_A` (light) to `_E` (dark); `interpolate_color(BLUE, RED, 0.3)`. Order: `s.bring_to_front(m)`, `s.bring_to_back(m)`, `m.set_z_index(1)`.

## The loop
```bash
ltk check video.py              # seconds: lints as text + one storyboard image per scene (paths are printed)
ltk check video.py -s one,two   # only these scenes. New narration is recorded in the background (--no-voice: don't)
ltk still video.py 'scene@phrase' 'scene@12.4'     # stills at a spoken phrase or a time, in one image; 'scene@12..15' is a strip of 6.
                                  # shot 0.8 s after the phrase (--after 1.5); -o a.jpg to keep several
ltk script video.py             # just the words, each line with its start in the scene
ltk recipe [word or name ..]    # tested patterns: all the names, or what each one that mentions a word does (crowd, wave, matrix), or the source of the ones you name. Look here before inventing choreography
ltk voice video.py              # records what's new and waits for it; after this, lengths are exact (one recording runs at a time)
ltk render video.py             # voices what's new, renders out/video.mp4 (1080p60) + captions + chapters; unchanged scenes are reused
                                  # (a scene that didn't change between two checks is already being rendered in the background, at low priority; it makes way for your own render: never wait for it)
ltk render video.py --draft     # 720p30 now, without waiting for the voice
```
Write the whole file first, then check. Look at each board once and fix. From then on `check` puts every picture you haven't seen yet on one sheet, `new.jpg`: look at that instead of the boards.
