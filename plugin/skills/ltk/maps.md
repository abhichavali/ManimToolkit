# Maps of the plane, fractals, epicycles, curves, cuts

Read this when space itself bends, a picture comes from repeating a rule, or a shape is drawn, cut or tiled. It all comes with `from ltk import *`.
**One map, many views.** A map is a function of complex numbers, `f = lambda z: z**2` (`z.real`, `z.imag` are x and y; write it with numpy: `np.exp(z)`). Give the same `f` to a
`Warp`, a `DomainColoring`, an `Orbit` and a dot at `plane.n2p(f(z()))`. Any function here may read trackers. `plane=` says whose coordinates are meant; without it, stage units.

```python
plane = ComplexPlane((-7, 7), (-4, 4), color=GREY_D, faded_line_ratio=0)                     # stays, dim, for reference
w = Warp(Group(Grid((0, 2.6), (-2, 2), 0.5), Text("bend"), Dot(plane.n2p(1.5 - 1j), color=RED)), lambda z: z**2, plane=plane)
tag = live(lambda: Tex("z").next_to(w.at(1.5 - 1j), UR, 0.1))                                # w.at(z): where z is by now
s.say("Squaring doubles every angle, so the half plane opens up.", {"doubles -> $": w.t.to(1)})
```
**Warp**`(mob, f)`: `f` is a function of z, a path of maps `f(z, t)`, a 2x2 matrix `[[1, 1], [0, 1]]`, or a list done in order (`w.t.to(2)` finishes the second). Lines bend and break at poles;
dots and arrows move unbent. `Warp(loop, f, plane=a, to=b)` draws the image on a second plane, for inputs on the left and outputs on the right; `loop` may be `live`.
`Grid(x_range, y_range, step, polar=False)`: `.h .v`, or `.rings .rays` with `Grid((0, 3), step=(0.5, 24), polar=True)`. Straight blending between z and f(z) can fold on the way: give `f(z, t)` if so.
`DomainColoring(f, plane)`: hue is the angle of f(z), each ring doubles its size, all colors meet at a zero or a pole. `style="grid"` pulls back a square grid.
**Repeating a rule.** `m = Mandelbrot(center, span, width=, height=)`, `Julia(c)` with c a tracker or `lambda: m.p2n(dot)`; `f=lambda z, c: z**3 + c` for another rule. `m.n2p(z)` is where z is,
`m.span` the width now. `m.animate.zoom_to(z, 1e-10)` dives evenly (Mandelbrot to 1e-12, others 1e-4); aim at a point on the boundary, or it ends in plain black or plain color.
`m.orbit(c, n=30)` is the path of 0 under c. `Newton([1, root, -1j])` colors each start by the root it reaches: `.root(i)`, `.orbit(z0)`. `Orbit(f, z0, n)` is any other path. `n` may be a tracker.
Shallow fractals are cheap. A deep one costs 0.1-0.3 s a frame, so ten seconds of diving take 1-3 minutes to render at 1080p60: check it with `ltk still` first.
**Epicycles**: `e = Epicycles(path, n=50)`, where path is a mob (`Tex(R"\pi")`), `SVG(...)`, points, or f on [0, 1]; `s.play(e.t.to(1, run_time=8, rate_func=linear))` goes round once. `n` may be a tracker.
`e.circles .arms .trace .dot`, `e.tip()`, `e.ghost()` (the true path). `freqs, coefs = fourier(path, n)` gives the numbers.
**Curves from equations** take x and y: `Implicit(lambda x, y: x**2 + y**2 - r()**2, plane)`, `Region(f, plane)` fills f < 0 (`np.maximum(f, g)` is where both hold, `np.minimum` either),
`Contours(f, plane, levels=12)`. They split and join as trackers move. `Osculating(f, x, plane)` is the circle that fits the graph of f at x.
**Line to picture**: `LSystem("hilbert"|"peano"|"gosper"|"dragon"|"koch"|"snowflake"|"sierpinski"|"levy"|"square", order=4, height=6)`, or your own `rules=, angle=`. `color_along(curve, colors)` colors by
distance along it; `ShowCreation(c, lag_ratio=1, rate_func=linear)` then draws it end to end. `SVG("file.svg" or path data, height=5)` is a normal mob.
**Cut and tile**: `here, there = dissect(A, B)` cuts polygon A into pieces that make B (same area, or it says so); `Rearrange(here, there, lag_ratio=0.3)` moves them without stretching. Triangle to square
takes 5 pieces, a pentagon 18: keep shapes simple, and don't call the count the fewest possible. `cut(shape, a, b)` splits along a line.
`p = pour(ax, f, (a, b))`, `s.play(p.go())`: the area under f levels out into a box without losing any, so its height is the average; with `height=h` the width is area / h. `p.box()` has the numbers.
`Penrose(order=5)`: `.thin .thick`.
`Apollonian((-1, 2, 2, 3))`: `.circles .labels .bends`, largest first; `labels=` is the smallest radius that gets a number.

**Keep it true.** Black means "has not escaped yet". A picture suggests, it doesn't prove: say which one you're doing. Name what the viewer should follow (one dot, one loop, one piece) before everything
moves, and keep labels off a full-screen fractal or give them `.add_background_rectangle()`. Patterns: `ltk recipe warp_anything`, `loop_and_image`, `julia_and_orbit`, `pour_into_a_box`. Example: `examples/maps/maps.py`.
