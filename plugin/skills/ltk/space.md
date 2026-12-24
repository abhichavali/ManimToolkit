# 3D beyond the basics

Read this when the third dimension is the reason the answer becomes visible: a cut, a shadow, a solid swept out of a curve, a flat thing that is one view of a deeper one.
The basics are in API.md. Everything here is a method of `sp = Space()`, takes trackers or functions of them anywhere, and comes in with `FadeIn`, `ShowCreation` or `s.add`.

```python
sp, x = Space(theta=-35*DEG, phi=66*DEG, center=(0, 0, 0)).shift(3*LEFT), ValueTracker(2.6)  # shift the whole Space to make room for 2D: it stays there as the camera turns
ring = sp.torus(1.7, .75, mesh=False)
cut = sp.slice(ring, normal=(-1, -1, 0), at=x, cut=True)       # opens the solid there; .fill .outline .area()
pic = sp.lift(cut, to=(3.6, .6), scale=1.3)                    # its true shape, flat, live: a 2D mob
s.play(FadeIn(sp.floor(6, z=-1.2)), FadeIn(ring), FadeIn(cut)); s.play(pic.go()); s.play(x.to(0), run_time=5)
```
**A plane is always `normal=, at=`**: a direction, and a distance along it or a point on it. The same pair works for `slice`, `shadow`, `panel`, and `cut=(normal, at)` on any surface or curve.
**Grow a solid**: `revolve(f, (a, b), axis="x"|"y"|"z")` (ShowCreation sweeps it round), `tube(f, (t0, t1), r=.08)` (r may be a function), `Rise(hill)` lifts a graph or columns off the floor.
**From one to the other**: `surf.animate.become_surface(f2)` with the same (u, v) ranges: globe to map, sheet to tube. `solid("cube"|"dodecahedron"..)`, `net(name, fold=tracker)` (1 is closed),
`polyhedron(V)` (hull of the points).
**On a surface**: `surf.at(u, v)`, `.along(u, v)` (the two tangents), `.normal(u, v)`, `.slope(x, y)`, `.tangent_plane(u, v)`. They follow the surface while it morphs.
`contours(surf, 10, color=[..], drop=tracker)`: drop 0 is on the surface, 1 on the floor. `by=lambda x, y, z:` draws the level lines of anything else on it (`[0.0]` is where it vanishes).
`wrap(surf, *mobs)` paints 2D mobs on it, (u, v) being their x and y; `texture=` takes an image or f(u, v). `panel(*mobs, at=, normal=)` stands a 2D drawing up in space. At most 4 of these at once.
**The Earth**: `earth = sp.earth(2)`, with real coastlines: `earth.place(lat, lon, up=0)`, `earth.route(a, b, up=.3)` (great circle), `sp.animate.orient(**earth.facing(48.9, 2.4))`,
`earth.unroll("mercator", width=9)` together with `sp.animate.face(RIGHT, zoom=.95)` opens it into a flat map, and places and routes go along. `sp.earth(2, tilt=23.4*DEG, turn=tracker)` leans
and spins; `.axis`, `.parallel(52)`, `.night(sun_direction)` the dark half (recipe `long_summer_days`). `paint=[mobs]` draws more on it, in radians of (lon, lat).
**Light**: `shadow(*objs, normal=OUT, at=0)` straight down, `light=(x, y, z)` from a lamp. `glow(p)`, `glow=True` on curves, `sp.set_fog(k)`.
**Many things**: `balls(P, r, colors=)` (a number each, or a list of colors), `cubes(P, size)`, `lattice(n, gap)` for P, `columns(f, xr, yr, n=tracker)`. One object, thousands of pieces.
**Fields**: `field(F, xr, yr, zr, step)` arrows, `stream(F, seeds, time, flow=.1)` paths with pulses running along. `frame_at(f, t)` gives (point, tangent, normal, binormal, curvature).
**See-through**: `opacity=.3, rim=1` is a glass bubble, `opacity=0` leaves only the mesh or grid, `fade=r` dissolves a surface at distance r. `label(tex, at, hide=True)` goes when its point is behind something.
**Camera**: `sp.animate.face(normal, at=)` ends looking straight at a plane, without perspective: 3D becomes a true 2D picture, and you can go on in 2D. `sp.tour((0.3, dict(theta=..)), dict(zoom=2), run_time=8)`,
`sp.follow(obj)`, `sp.steer(lambda: dict(center=.., theta=..))` and `sp.steer(None)` to let go. Two Spaces side by side are a split screen.

**Make it readable**
- One idea per view. Pick the angle where the thing that changes is not foreshortened, and move the camera only when the new angle shows something.
- 3D on one side, its flat truth (lift, graph, number) on the other, on the same tracker. Text stays 2D, 40 or larger.
- One solid color, one bright accent for the curve that matters, everything else grey or glass. A `floor` tells the eye which way is down.
- Give solids `mesh=False` or a sparse mesh. Surfaces whose edge isn't part of the story get `fade=`.
- Glass over glass costs the most time. `ltk check` tells you what was never shown and what runs off the frame.

Patterns: `ltk recipe slice_and_lift`, `spin_a_curve`, `contour_map`, `columns_to_volume`, `lamp_shadow`, `globe_to_map`, `planes_fly_straight`, `ride_a_knot`, `flow_in_space`. Scenes: `examples/space/space.py`.
