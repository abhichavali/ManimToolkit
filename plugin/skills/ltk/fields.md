# Simulations, molecules, membranes, networks

Read this when the video needs a field, a crowd that moves, a reaction, a cell, or a network. (People you count or sort: `Crowd` in API.md.) It all comes with `from ltk import *`.
**One clock, many views.** A simulation is solved once, when it is made. A `ValueTracker` is its time: `t.to(8, rate_func=linear)` plays it, going back rewinds it,
stopping it lets you talk. Give the same `t` to the field, the particles, a graph (`live(lambda: ax.get_graph(lambda x: u(x, 0, t())))`) and a number.

```python
t = ValueTracker(0)
u = heat(lambda x, y: np.exp(-x**2 - y**2), D=0.5, T=8)          # full frame unless x_range=, y_range=; u(x, y, t) reads it
s.say("It spreads out, and nothing is lost.", FadeIn(Field(u, t)), {"spreads -> $": t.to(8, rate_func=linear)})
```
**Solvers** (stability is checked; errors say what to change): `heat(u0, D, T, bc="neumann"|"dirichlet"|"periodic")`, `wave(u0, c, T, damping=)`,
`wave(c=, T=, source=(x, y) or [..], freq=, wall=mobs)` (slits, lenses), `react(f, u0, D=(1, .5), T=, dt=)`, `gray_scott(feed, kill, T=5000)` (spots, stripes),
`flow(mob, speed=2, Re=150, T=10)` past any shape: `.vorticity .speed .u .v`, `f(x, y, t)`. A new flow takes up to a minute, then it is on disk. Keep Re under 200.
With `y_range=None`, heat, wave and react are 1D: `u(x, t)`, and `Field(u, t, axes=ax)` is the x-t diagram filling in.
**Drawing**: `Field(u, t, cmap="heat"|"signed"|"viridis"|[colors], vmin=, vmax=, relief=1, contours=8)`; relief lights it like water. The color range is fixed for the
whole run, so set `vmax` to suit the moment that matters. A field added behind things already on screen needs `.set_z_index(-1)`.
`inside=mob` shows it only within an outline (an animal's skin, a pipe, a lake): the pattern doesn't feel that edge, so say so if it matters.
Your own slow computation: `a = kept(("name", everything, it, depends, on), lambda: array)` does it once and keeps it on disk.
`Particles(p, t, color=, radius=.035, tail=0)`: `p = walk(n, D, T, box=)`, `gas(n, T, box=, radius=)` with `color="speed"`, `f.tracers(9000, rake=[y, ..])` for smoke lines,
`drift(lambda x, y: (y, -np.sin(x)), n=1200, T=8)` with `tail=.4, color="speed"` for the flow of any vector field or ODE,
any `f(t) -> (n, 2)`, or your own loop as `Traj(ts, positions)`. `color` can be numbers, (n,) or (nt, n): infected, reacted.

**The thing itself**: `Wire(curve, f, t, thickness=.25, cmap="heat", vmin=0, vmax=1)` colors any curve by f(x, t) along it, or by a 1D simulation: a rod by its heat, a nerve by its voltage.
`[(trunk, (0, 4)), (left, (4, 7)), (right, (4, 7))]` for branches.

**Networks**: `net = Network([("A", "B"), ("B", "C", 7)], layout="spring"|"tree"|"layers"|"circle"|"grid"|{name: (x, y)}, directed=False)`. `net["A"]`, `net.edge("A", "B")`,
`net.path("A", "C")` (shortest), `net.hops("A")` (names by distance), `net.levels`; `net.animate.set_layout("tree")`, `net["A"].animate.set_color(YELLOW)`.
`net.send("A", "C", n=3, label="SYN", drop=0.6)` is an animation. `tr = net.traffic([("A", "C")], t, rate=4, service={"B": 5}, capacity=6)`: random arrivals, a queue at B, losses;
`tr.waiting("B")`, `tr.lost()`, `tr.arrived()`, `tr.idle("B")` in `live`, or `tr.waiting("B", x)` for a graph.
`Tree(5, lambda n: [n-1, n-2] if n > 1 else [], label=lambda n: f"F_{n}")` is a recursion tree; `tree[1]` is every node with value 1.
**Molecules**: `Molecule("CC(=O)O")` from SMILES, `style="ball"` for every atom; `mol["O"]`, `mol.atoms[i]`, `mol.bond(i, j)`, `mol.parts`. Reactions:
`a = Molecule("O=O.C.O=O", style="ball")`, `b = Molecule("O.O=C=O.O", style="ball", like=a)`, `TransformMatchingAtoms(a, b, run_time=6)`. It refuses an unbalanced equation. It keeps
as many bonds as it can; if the real mechanism differs, number the atoms on both sides (`[OH:1]`).
**Cells**: `m = Membrane(pores=[-3, 3])`, `m.channels[0].animate.set_open(1)`, `w = m.walkers(200, 20, T=40, open=(5, INF))` (above, below) for `Particles(w, t)`, one call per kind of ion:
`through=[0]` lets it use only pore 0, `pull=-2` is the voltage pushing it down inside a pore; `w.above(t())`, `w.down(t())`, `w.up(t())`.
`d = Strand("ATGCCG")`: `.animate.set_twist(1)`, `.animate.set_open(.5)`, `d["ATG"]`; `pair=False` for RNA.

**Keep it true.** Say what was simplified, once (flat, slowed, sparse, charge ignored). Molecules don't aim: show the misses. Equal rates, not equal amounts, is equilibrium. Smoke lines are
not streamlines when the flow changes. A crowd or field needs a number or curve on the same clock, and a question it answers. Patterns: `ltk recipe wake_of_anything`, `waves_through_slits`,
`stripes_from_noise`, `gas_finds_its_curve`, `atoms_change_partners`, `gates_let_them_through`, `line_at_the_router`, `spike_down_a_nerve`, `follow_the_flow`, `epidemic_in_a_crowd`,
`the_crowd_moves` (selection), `cloud_of_chances` (an orbital), `charges_go_round` (a circuit), `shared_secret_in_paint` (two people and an eavesdropper). Scenes: `examples/fields/fields.py`.
