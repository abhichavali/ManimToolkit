# Motion, light, chance, algorithms

Read this when something swings, collides, orbits, refracts, is rolled, sorted, searched or trained. It all comes with `from ltk import *`.
**One clock, as in fields.md.** The thing is solved or recorded once; a `ValueTracker` t is its time (seconds, samples, or steps); every view given that t agrees. `run.T`, `p.T` is the end.
```python
t = ValueTracker(0); p = pendulum([2.4, 2.4], T=12)                 # double pendulum; angles from straight down
sw = Swing(p, t, origin=2 * UP, scale=1.5)
s.say("Let it go.", FadeIn(sw), FadeIn(sw.trail(tail=2)), {"go -> $": t.to(12, rate_func=linear)})
```
**Mechanics.** Solvers: `ode(f, y0, T)` for y' = f(y) or f(y, t): write f with `y[..., 0]`; y0 of shape (n, d) runs n starts. `pendulum(angles, lengths, masses, T, damping=)`: one, two or 30 links (a rope); a list of lists is many pendulums.
`gravity(masses, x, v, T)`. `slide(curve, T)`: a bead on any mob or f(u), `.arrival` its time. `collide([1, 100], v=[0, -1], x=[3, 6])`: exact collisions with a wall at 0, `.hits` (times), `.count(t)`, `.v[k]`.
All are functions: `p(t)` is the state, `p.joints(t)`, `p.energy(t)`, `m.rate(t)`; use them in graphs.
Views: `Swing(p, t)`, `Blocks(c, t, origin=)`, `Body(f, t, look=mob, axes=, turn=)` puts any mob at f(t) (several if f gives (n, 2)), `Trail(f, t, axes=ax, tail=)` draws paths (phase portraits: f = an ode).
Each view has `.at(k)` (a point on screen), `.trail(k, tail=)`, `.velocity(k, scale=, label="v")`, `.acceleration(k)`, `.force((0, -1), label="mg")`. Trails follow t both ways; `TracedPath` follows scene time.
Parts for `live`: `Spring(a, b)`, `Rope(a, b, length)`, `Wheel(r)` (rolls with `turn=lambda t: -x(t) / r`).
**Light.** `Rays(beam(a, b, 9), {lens: 1.5}, t=t, fronts=.4)`: true refraction through any closed mobs, moving ones too; `mirrors=[..] walls=[..] spread=.03` (colors), `inside=1` (raindrop), `reach=`.
t is how far light has gone (slower in glass); leave it out for whole rays. Sources: `beam(a, b, n)` (heads to the right of a to b), `fan(p, a0, a1, n)`, rows of (x, y, angle), or a function of trackers. `.end(k, t())` is a ray's tip.
`Lens(focal, height)`, `Shadow(source, mob)`. Glass pieces must not overlap; brightness and partial reflection aren't modeled.
**Chance.** `Pile(samples, t)`: samples fall into a histogram that settles; t counts them, so go slowly to 20, then `rate_func=lambda u: u**4` to thousands. `.curve(pdf or probabilities)`, `.landed()`, `.x(v)`; options `bins= width= height= origin= color= labels= drops=0 dots=True`. `Galton(rows, n, t)`, `.odds`.
`sq = Split(.01, [.9, .09], names=["ill", "well"], parts=["+", "-"])`: a square cut by P(A), then P(B|A). `sq.animate.set(prior=, given=)`, `.keep(0)` (only outcome 0), `.given(0)` (stretch it to a whole: Bayes), `.posterior(0)`, `sq[i, j]`.
`Bars(lambda: p(x()), labels=, numbers="%")`, `Die(5)`, `Coin("H").toss("T")`, `Card("Qh")`, `sp = Spinner([.5, .3, .2], labels=)` with `sp.spin(k)`; `Die(lambda: rolls[int(t())])` stays live.
**Algorithms.** `run = Run(f, [5, 2, 8], *args, watch="lo hi mid")` calls your own in-place function and records each comparison and write. `run.cells(t, span="lo hi")` (boxes, variables as pointers), `run.bars(t)`, `.compares(t)`, `.moves(t)`, `.result`.
To race two runs by comparisons, not steps: `r.bars(lambda: r.when(c()))`. For a hand-made row: `Cells`, `lo = Pointer(cells, "lo", 0)`, `lo.to(3)`. `st = Stack()`, `st.push("A")`, `st.pop()`, `st.pop(0)` are animations.
`f = search(maze(31, 15) or rows of text, "bfs"|"dfs"|"dijkstra"|"astar"|"greedy")`, `Board(f, t)`, `.path .cost .count(t) .found`. `Board(frames, t, colors=[..])` shows any (steps, rows, cols) of small integers, row 0 on top: `life(start, n)`,
`rule(30, n)`, `evolve(step, start, n)`, `bits("hi", digest="sha256").reshape(16, 16)`. `.cell(r, c)`, `.box(r, c)`.
`m = Machine({("even", "1"): "odd", ..}, accept="even")`, `m.read("1101", t)`, `m.accepts(word)`. `MatProduct(A, B, t)`: one entry per unit of t.
`net = train(X, y, hidden=(4,), steps=1200)`; t is training steps: `Field(net, t, axes=ax, n=100, vmin=0, vmax=1)`, `Neurons(net, t, x=[1, 0])`, `net.loss(t)`, `net(x, y, t)`.

**Keep it true.** Seeds are fixed: look at the run you got before writing the line about it, and assert the numbers you say. Slow down by giving t more run_time, never by changing g. A chaotic motion is right about its character, not its far future.
One run is an anecdote: say so, or show the pile. Recipes: `ltk recipe` lists `blocks_count_pi why_light_bends race_down swing_and_phase samples_settle bayes_square watch_your_code flood_or_aim network_learns row_times_column`. Examples: `examples/play/play.py`.
