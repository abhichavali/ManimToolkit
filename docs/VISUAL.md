# VISUAL.md: what the toolkit must be able to do

STATUS: refined (replaces the first cut). Changes since then: every file:line checked, some corrected; idioms renumbered; "prepare a target" moved to the API notes; warp, matrix product and black box added; pacing numbers corrected.

Corpus: 62 files, 1,065 scenes, 5,942 `play` calls, 3,877 `wait` calls from github.com/3b1b/videos (2022-2026).
Counts are call sites found by parsing the code, not seconds on screen. "n / f" = call sites / files (of 62). "% of plays" = share of `play` calls that contain it.
Reference paths are relative to the videos repo. That repo is CC BY-NC-SA: study it, do not copy its code or assets.
Units: the frame is 14.22 x 8 units. Stroke width 1 = 0.01 unit (1.35 px at 1080p). At font size 48 a digit "0" is 0.33 unit tall.

## 0. Findings that should shape the API

1. The most common verb is "change this object in place" (`.animate`: 2,821 uses, 33% of plays). Position, colour, opacity, scale and value must all tween from one call.
2. In 11% of plays a COPY of something already on screen moves into a new role. This is the signature move. Every object needs `from=`, including a piece of a formula or one die in a grid.
3. 12% of plays move the camera, in 52 of 62 files, usually together with other animation.
4. Formula pieces are addressed by TeX substring: 982 uses of `tex["..."]`. Idioms 4, 8, 11, 15 and 16 all depend on it.
5. 25% of plays are staggered. Stagger by default when a group animates.
6. 149 value trackers carry the longest shots. One number drives graph, area, label, dot and second panel together for 4-20 s.
7. Parts of one `play` need their own clocks: `time_span=(start, end)` in seconds appears 437 times.
8. Most scenes are short (median 2 plays, 90th percentile 12), but hero scenes pass 50. Support both a one-liner and one long persistent scene.
9. Authors lay out the end state in full, then tween to it (MoveToTarget 265, Restore 169, `save_state` 253). Offer "here is the new layout, go there".

## 1. Visual idioms, ranked

### Tier A: in almost every scene

1. **Shifted fade.** Fades in or out while drifting a short way. For: arrivals with a direction (from below = next line). FadeIn 1698/53, FadeOut 1601/56; 11% of plays shift. Shift 0.25-1, mostly 0.5; 1 s; lag 0.1 over glyphs or items, 0.01 in big groups. `_2022/convolutions/discrete.py:429`
2. **Tween in place.** Moves, turns, recolours or rescales an existing object. For: continuity, "same thing, new state". 1-2 s, smooth. `_2025/laplace/exponentials.py:776`
3. **Write.** Outline draws, then fill arrives, glyph by glyph. For: symbols and short phrases. Write 777/52. 1 s under 15 glyphs, else 2 s; outline 2; lag min(4/(n+1), 0.2). `_2025/laplace/exponentials.py:724`
4. **Copy into a new role.** A copy leaves the picture and lands as a symbol; the original stays. For: showing where a term came from. TransformFromCopy 656/46; 672 plays with variants. 1-2 s; path arc 30-90 degrees; lag 0.01-0.1. `_2022/convolutions/discrete.py:1971`
5. **Draw a curve or outline.** ShowCreation 660/53. For: a shape with an order to it. 2-3 s; linear when the axis is time; lag 0 draws many at once. `_2025/laplace/integration.py:152`
6. **Staggered group.** LaggedStart 586/48, LaggedStartMap 526/47. For: "many of these", in reading order. Lag 0.5 for 2-5 key items, 0.1-0.25 for rows, 0.01-0.05 for grids; 2 s, or 3-5 s for a big reveal. `_2022/convolutions/discrete.py:1968`
7. **Camera reframe.** Pan or zoom while something else plays. For: making room, or narrowing to one part. 705 plays. 2-3 s; 5-20 s as a drift under narration. `_2025/laplace/exponentials.py:692`
8. **Box a term.** Thin outline round a piece. For: "this part". SurroundingRectangle 487/47. Yellow, stroke 2, no fill; buff 0.05-0.1 on formula parts, 0.25 on panels. `_2025/laplace/exponentials.py:750`
9. **Dim everything else.** The focus stays at opacity 1. For: attention without adding ink. 276 plays. Others go to 0.2-0.25 in grids, 0.35-0.5 for text; 1 s. `_2022/convolutions/discrete.py:1985`
10. **Line swap.** Old line leaves upward as the new one rises into its place. For: a specific case replaced by a general one, or the next claim. 394 plays contain both fades. Shift 0.5, 1 s. `_2025/laplace/exponentials.py:708`

### Tier B: in most videos

11. **Formula to formula.** Shared glyphs slide, the rest dissolves. For: algebra as motion. TransformMatching* 213. 1-1.5 s, arc 30-45 degrees, optional map (0 to 1, t to s). `_2025/laplace/integration.py:479`
12. **Driven parameter.** A dot or slider moves and everything that depends on it follows. For: letting the viewer feel a dependence. ValueTracker 130/31, ComplexValueTracker 19/9; 379 plays. 3-10 s; visit an extreme, return to a normal value. `_2025/laplace/integration.py:165`
13. **Cross-fade morph.** Two unlike things trade places (word to symbol, sum to number). FadeTransform 266/38, by pieces 57/18. 1 s. `_2022/convolutions/discrete.py:895`
14. **Arrow grows from its tail.** GrowArrow 213/46. Thickness 5 (4-6), buff 0-0.25, 1 s. `_2025/laplace/integration.py:685`
15. **Travelling box.** One outline slides from term to term, or from a formula to the dot it describes. For: linking two views. `.surround` 107/24. 1 s, sometimes on an arc. `_2025/laplace/integration.py:827`
16. **Live number.** Digits inside a formula or label follow a value. `make_number_changeable` 93/28, DecimalNumber 76/30, Integer 97/26. 1-3 decimals. `_2025/laplace/integration.py:347`
17. **Brace with label.** Names a span, then slides to the next span. Brace 141/38, GrowFromCenter 114/38. Buff 0.1, label 24-48. `_2025/laplace/exponentials.py:828`
18. **Glow dot.** Soft point on a curve or plane, often over a small hard dot. GlowDot 108/30, TrueDot 44/14. Radius 0.2, glow 2; for data points radius 0.07-0.1, glow 0.8. `_2025/laplace/exponentials.py:925`
19. **Flash around.** A bright streak runs once round an object and is gone. For: a nod, lighter than a box. FlashAround 92/28. Yellow, stroke 4, time_width 1.5, 2 s. `_2022/convolutions/discrete.py:1958`
20. **Flat to 3D.** A flat plane tilts and height appears. For: a second output that 2D had no room for. ThreeDAxes 49/17. Tilt 45-80 degrees in 3-4 s, then drift 1-3 degrees per second. `_2025/laplace/main_equations.py:1059`
21. **Grid of cells.** Headers on top and left, products inside. For: all pairs. `get_grid` 94/29. White stroke 1-2, fill #222222. `_2022/convolutions/discrete.py:1862`
22. **Split screen.** A vertical line, one idea on each side, moving in step. For: two views or two methods. 45 dividers in 26 files; paired planes also count. Line grey or white, stroke 2. `_2022/convolutions/discrete.py:1741`
23. **Ghosts.** Faint copies of past states stay behind. For: comparing now with before. 21 files. Opacity 0.25-0.5. `_2025/laplace/integration.py:655`

### Tier C: rarer, but they carry the key moments

24. **Light a diagonal.** One anti-diagonal at a time, or in a rounded capsule. For: grouping by i + j. Capsule stroke 2, radius 0.3; past ones fall to 0.25. `_2022/convolutions/discrete.py:973`
25. **Flip and slide.** One row turns 180 degrees, then steps past the other; aligned pairs are boxed and multiplied. 1 s per step, then 0.25-0.5 s. `_2022/convolutions/discrete.py:858`
26. **Tip-to-tail sum.** Arrows leave their places and stack end to end. For: a sum you can see. Lag 0.05, 2 s. `_2025/laplace/integration.py:561`
27. **Slosh to the average.** Area under a curve sloshes and settles as a rectangle. For: mean = level water. 3 s, damped. `_2025/laplace/integration.py:382`
28. **Trace over time.** A moving point leaves a path or fading tail. TracedPath 15/9, TracingTail 13/9. Tail 2-3 s, stroke 0 to 3-4; linear time. `_2025/laplace/exponentials.py:1331`
29. **Position and velocity arrows.** One from the origin, one at its tip, both live. Blue and yellow, thickness 3. `_2025/laplace/exponentials.py:1036`
30. **Warp the picture.** Stretch, bend or map the whole diagram at once. For: turning a hard shape into an easy one. 2-4 s; add points to lines first. `_2025/colliding_blocks_v2/blocks.py:570`
31. **Live area.** Fill under a graph follows its limits. Blue at 0.5. `_2025/laplace/integration.py:176`
32. **Bars.** Distribution as bars growing from a baseline. White stroke 1, two-colour gradient. `_2022/convolutions/discrete.py:50`
33. **Steps on a circle.** A power or arrow hops round the unit circle on an arc. `_2022/convolutions/discrete.py:2520`
34. **Coloured surface.** Height = size, hue = angle, faint white mesh, opacity 0.7. ParametricSurface 12/10, SurfaceMesh 22/10. `_2025/laplace/integration.py:10`
35. **Placeholder, then reveal.** "???" (32/23) or a grey cover holds the answer's place; the cover shrinks to one edge (23/13). For: making the viewer commit first. `_2025/grover/runtime.py:98`
36. **Cross out.** Red X, tapered at the ends (stroke 0, 10, 10, 10, 0). For: a rejected idea. Cross 16/15. `_2022/convolutions/discrete.py:2676`
37. **One by one with a count.** Items appear in turn while a number climbs. ShowIncreasingSubsets 50/22, CountInFrom 17/9. 2-5 s, linear. `_2022/convolutions/discrete.py:407`
38. **There and back.** Try a change, then undo it. 82/29. 3-8 s; the paused form holds for the middle third. `_2025/laplace/integration.py:643`
39. **Row times column.** Boxes step along a matrix row and a vector together as the output number builds. Matrix classes appear in 13 files. Yellow boxes, stroke 2, linear. `_2024/transformers/helpers.py:97`
40. **Black box.** Input goes into a grey box, output comes out. For: stating the job before the mechanism. Box fill #444444; pieces converge on the inlet at lag 0.025. `_2025/laplace/main_equations.py:514`

Also seen: streak along a curve (VShowPassingFlash 28/18, `_2023/convolutions2/continuous.py:914`), vector fields (11/3, `_2024/holograms/diffraction.py:430`), text cut into coloured token boxes (25/7, `_2024/transformers/attention.py:2088`).

## 2. House style numbers

**Palette** (background pure black `#000000`)

| Name | Hex | Uses | Typical role |
|---|---|---|---|
| YELLOW | #FFFF00 | 819 | what we are talking about now; also `s`, the output |
| WHITE | #FFFFFF | 579 | text, axes, neutral outlines |
| BLUE | #58C4DD | 549 | first quantity, `x` or `t`, default curve or area |
| RED | #FC6255 | 495 | second quantity, error, rejection |
| TEAL | #5CD0B3 | 364 | third quantity, or a result |
| PINK | #D147BD | 195 | fourth quantity (often omega) |
| GREEN | #83C167 | 174 | product, velocity, correct |
| GREY_A / B / C / D / E | #DDDDDD / #BBBBBB / #888888 / #444444 / #222222 | 400 total | secondary lines, axes, panels, cell fill |
| BLUE_D / BLUE_E / BLUE_B | #29ABCA / #1C758A / #9CDCEB | 156 | grid lines, solid fills, tints |

A colour belongs to a quantity and follows it through formula, graph and label (442 colour maps passed to text). Two to four colours per scene.

**Strokes.** Curves 2-3; boxes 2; grid lines and thin guides 1; emphasis 5; surface mesh 0.5-1 at 0.15-0.5 opacity. Measured widths: 2 (450), 1 (311), 3 (203), 5 (50).
**Fills.** Solid 1, translucent 0.5, faint 0.2-0.25. Panels #222222 or black.
**Backstroke.** Black outline behind text that sits on a picture: width 5 (52 uses) or 3 (44); 184 calls in 40 files. Make it automatic for labels over graphics.
**Font sizes.** 72 title or main formula; 60 secondary formula; 36 labels and long formulas; 24-30 captions; 16 axis numbers; 90-120 a formula alone on screen. Default 48.
**Type.** Formulas in Computer Modern through LaTeX; words in CMU Serif, centred. Monospace for code only.
**Spacing.** Named steps 0.1 / 0.25 / 0.5 / 1.0. Label to object 0.1; lines of maths 0.5; blocks 1.0; screen edge 0.25-0.5.
**Run times.** Default 1 s. When set by hand: median 2 s; 2 (695), 3 (421), 1 (246), 5 (171), 4 (149); 24% are 5 s or longer and 8% are 10 s or longer.
**Waits.** Plain `wait()` = 1 s and makes up 76% of waits. When set by hand: median 3 s. 62% of waits follow a single `play`, 21% follow two: one idea, then a breath.
**Easing.** `smooth` = t^3 (10(1-t)^2 + 5(1-t)t + t^2): zero speed and acceleration at both ends. Linear for time passing (98 uses); there-and-back for trials (69).
**Lag.** 0.1 (447), 0.5 (193), 0.01 (187), 0.25 (163), 0.2 (110), 0.05 (102).
**Axes.** #BBBBBB, stroke 2, tick half-length 0.1 (often 0.025-0.05), no tips. Numbers at 16-24. Name each axis at its end.
**Plane.** Major lines blue, stroke 1; minor lines at 0.25 opacity, 1-5 per unit; axes white, 1-2.
**Arrows.** Filled shapes. Shaft width = thickness x 0.015 unit, at most 10% of length. Tip 5x the shaft width, 60 degree point, at most half the length.
**Glow.** alpha = (1 - r)^glow across a disc of the given radius.
**Camera.** Angles (turn, tilt, roll), centre, height. 3D tilt 45-80 degrees, usually about 70. Default field of view 45 degrees; 1-20 degrees for a flatter look. Overlays stay fixed to the screen (200 uses, 30 files).
**Layout.** `to_edge`: top 283, left 134, right 93, bottom 92. Corners: upper left 83, upper right 51. Common frames: formula on top and picture below; two planes side by side; plane left with stacked panels right; split screen.
**Titles.** Rare. Plain text at the top, sometimes over a grey underline that tapers at both ends (stroke 0, 3, 3, 3, 0). Bulleted lists: 7 calls in 1,065 scenes.

## 3. Coverage checklist (about 95% of these scenes)

Objects
- [ ] LaTeX: substring selection, colour map, changeable numbers, per-glyph access
- [ ] Serif text, mixed text and TeX, code, live decimal and integer
- [ ] Line, dashed line, arrow, vector, curved arrow, brace, elbow, arc
- [ ] Rectangle, square, circle, polygon, rounded box, box around an object, backdrop, underline, cross, check mark
- [ ] Glow dot, hard dot, dot cloud (thousands of points)
- [ ] Number line, axes, number plane, complex plane, 3D axes, coordinate labels
- [ ] Function graph, parametric curve, area under a graph, Riemann rectangles, bars
- [ ] Grid of cells, matrix with brackets and ellipses, dice, token boxes, black box, slider
- [ ] Surface with mesh and colour function, sphere, cube, textured surface, image, SVG
- [ ] Vector field, stream lines, traced path, fading tail

Animations
- [ ] Fade with shift, scale and lag; write; draw; grow arrow; grow from centre
- [ ] Tween any property; tween to a prepared layout; save and restore
- [ ] Copy-transform, match-by-TeX transform, cross-fade morph, each with a path arc
- [ ] Lagged groups; a time span and an easing for each part
- [ ] Flash around, streak along a path, box that travels, dim all but one, cover that shrinks away
- [ ] Trackers with dependent objects, live numbers, running clock
- [ ] Rotate, move along a path, count up, reveal one at a time, warp by a function

Camera
- [ ] Pan, zoom, tilt, turn, slow drift; overlays fixed to the screen; adjustable perspective

Layout
- [ ] Next to, arrange, grid, align edges, to edge or corner, match size or position, replace, surround
- [ ] Draw order, automatic backstroke, full-screen dimmer
