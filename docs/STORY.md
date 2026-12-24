# STORY.md: how the videos think

Use this before you write a script. It describes decisions, not a template: the six videos in part 2 share no common order.
What they do share: each step exists because the step before it left something unexplained.

Basis: scene order, comments and on-screen words in github.com/3b1b/videos, plus general knowledge of the published videos. The final edit may reorder some scenes.
His own advice [1][2][3][4], paraphrased: do not open with definitions. Put the key exercise at the start. Give examples before the general rule. Teaching order is not logical order. A picture should raise a question that the story then answers. A hook needs substance behind it. Move nothing on screen without a reason.

## 1. The decisions

**Opening question**
- Pick a question that a viewer can understand without the topic's name. "How many times do these blocks collide?" passes. "What is a phase space?" fails.
- Show the odd thing happening, with numbers, before you explain. Mass ratios 1, 100, 10,000 give 3, 31, 314 collisions.
- Choose the kind that fits: a result too odd to ignore (blocks), a gap in something familiar (two ways to combine lists, is there a third?), a bug (a model plane that jerks at one heading, hairy ball), or a quiz most people fail (Grover).
- If the viewer came because of a scary formula, show it at once. Mark the exact part that makes no sense, and say when you will return to it.

**Making the viewer predict**
- Give everything needed for the prediction, ask, then hold the frame still for 2-5 s. In the moving average scene one list is five equal fifths and the other is blocky. The viewer can work out the smoothing before the bars appear.
- Do two or three cases slowly, then stop just before the pattern is obvious.
- Ask about a change, not a fact: "what happens to the area as s goes to 0?"
- Make the wrong answer tempting, then say why it tempts.

**Planting a mystery and paying it off**
- Plant an object, not a sentence: two spikes on a surface, a sign flip that changes no probability, a pi with no circle in sight.
- Say aloud that it is unexplained. Pay it off later with the same object, in the same colour and place.
- Keep at most two mysteries open. Write down where each is planted and where it is paid.

**One evolving picture**
- Choose the one diagram that can carry the whole argument. Then add, stretch or dim. Do not replace it.
- Blocks: one plane goes from point to trail to ellipse to circle to bouncing line to arcs. No new diagram is needed.
- Give each algebra step a visible partner. Substituting x = sqrt(m) v IS stretching the ellipse into a circle.

**Two views of one object**
- Run the same small calculation twice with different geometry. Then move the pieces of one view into the other so the viewer sees they are the same.
- Say what each view is for. The dice grid shows why pairs group. Flip-and-slide shows how to compute.
- When you can, drive both views with one number so they move together.

**The wrong or slow attempt**
- Let the natural attempt run until it breaks, and point to the exact place it breaks.
- The break must name what is needed next. Sampling two polynomials is no faster than direct multiplication, so we need sample points that reuse work.
- Voice the viewer's best objection in full before you answer it.

**From a small example to the general case**
- Use the smallest case that still has the structure: 6-sided dice, (1,2,3)*(4,5,6), one unit of time, a 3-number state that stands for a million.
- Force the general rule by breaking a convenience. Loaded dice make counting fail, so you must multiply and add.
- Swap numbers for letters in place. Keep the layout.

**Earning a symbol**
- Usual order: picture, count by hand, words, letters, formula, name. The word "convolution" arrives after all eleven dice sums are built.
- Every symbol needs a parent on screen. Send a copy from the parent to the symbol.
- If the formula must come first, dim it all except one part. In Laplace the integral sign stays faint until averaging gives it a meaning.

**Transitions**
- Join scenes with a reason: "it works but it is slow", "same answer, so why?", "that used symmetry, so break it".
- If the only link you can write is "next", the order is arbitrary. Reorder or cut.
- Carry one object across the cut.

**Where to slow down**
- Slow down where a new idea enters, and speed up on repeats. Laplace adds arrows 1-5 step by step, the next fifteen at one per second, then shows the whole sum.
- After the key reveal, add nothing for 5-20 s except a slow drift or a slider.
- Move quickly through routine algebra. Stop only at the line that the picture explains.

**Ending**
- Go back to the opening picture, which now reads differently.
- Then open one larger question: how could you have found this, where else does this shape appear, what breaks if we change one condition?
- Do not list what was covered.

## 2. Six videos, rebuilt as arguments

### A. Convolution and the FFT (`_2022/convolutions/discrete.py`)
1. Two lists can be added or multiplied term by term. A third combination appears, with "????" in its box.
2. Two dice: a 6x6 grid, and each total is a diagonal. Then a second method: flip one row and slide it past the other.
3. Load the dice. Counting fails, so each pair is multiplied and the pairs are added. Numbers become letters, and only now the operation gets its name.
4. The terms fly out of the sums into the grid and light up diagonal by diagonal. The two methods are one.
5. Do (1,2,3)*(4,5,6) by hand by sliding, then as a grid, then as a product of two polynomials.
6. Change what the lists mean: equal weights smooth data, a bell-shaped grid blurs an image, a signed grid finds edges.
7. New problem: 100 terms by 100 terms is 10,000 products. Can it be faster?
8. A polynomial is also fixed by enough sample points, and samples multiply one by one. Objection: taking the samples costs as much as before.
9. Choose roots of unity as inputs. The powers repeat, so work is shared. The outline closes: transform, multiply, transform back.
- **Aha:** hard convolution of coefficients is easy multiplication of samples. **Visual:** pairs of dots on two graphs merge into one dot on a third graph, then an arrow runs from that graph to the box marked "???" (line 2574 on).

### B. Laplace, part 1: what e^(st) means (`_2025/laplace/exponentials.py`, `shm.py`)
1. e^(i pi) = -1 is famous, and the usual explanations do not satisfy.
2. Restart from one property: e^t is its own rate of change. So e^(st) has velocity s times its position.
3. For s = 2i, turn the position arrow 90 degrees and stretch it by 2. That is the velocity, so the point must circle.
4. Move s around a plane. Left decays, right grows, up and down rotates. Each s is a motion.
5. A spring: guess e^(st). It looks like a cheap trick, but calculus turns into algebra, and s comes out imaginary.
6. Objection: springs are real. Two opposite rotating arrows add up to a motion on a line, which is a cosine.
- **Aha:** multiplying by i means "move at a right angle to where you are", so circles are forced. **Visual:** a copy of the position arrow turns, shifts to the tip, stretches, and lands on the velocity arrow (line 776).

### C. Laplace, part 2: what the transform does (`_2025/laplace/main_equations.py`, `integration.py`)
1. State the job first: many functions are sums of e^(st) pieces, and we want a machine that shows which ones.
2. Show the formula early with "???" on it. Feed in cos(t), and a surface with two sharp spikes appears, unexplained.
3. Dim the integral. Look only inside: cos(t) e^(-st) contains e^((i - s)t).
4. Drag s. The path spirals, until s = i, where it stops and stays at 1. Now s looks like a tuning dial.
5. Bring back the integral for a real exponential: the area is 1, and squeezing by s makes it 1/s.
6. Read a unit-wide area as an average, by letting it slosh level. The integral is then a sum of averages.
7. That reading survives in the complex plane. Each unit of time gives one average arrow, and the arrows stack tip to tail and land on 1/s.
8. Plot the size of the result above the s-plane. Cosine gives spikes at i and -i, the same two spikes as in step 2.
- **Aha:** a pole marks an exponential hidden in the function. When s matches it, every arrow points the same way and the sum runs away. **Visual:** the stacked arrows on the right and the surface on the left, both driven by one yellow dot (`integration.py:579` on).

### D. Why pi is in the bell curve (`_2023/gauss_int/`)
1. A sceptic hears that population statistics involve pi. What explanation would satisfy that person?
2. A three-part plan stays partly covered: find the area, explain the function, link it to the central limit theorem.
3. Try the standard method for the area. No ordinary antiderivative exists.
4. Go up a dimension: spin the curve into a hill. The viewer asks why. The honest answer is to try a similar problem and watch.
5. Slice the hill into rings. The 2 pi r from each ring is what makes the integral solvable, and the volume is pi.
6. Slice the same hill straight. Every slice is the same bell curve, only shorter, so the volume is also C times C.
7. Objection: this is a trick, so how could you have found it? Start from two demands (depends only on distance, and x and y independent), and the function is forced.
- **Aha:** one volume measured two ways gives C^2 = pi. **Visual:** a slice slides along the hill while its label reads "number x C", then three panels line up: C, C^2, pi (`supplements.py:598`).

### E. Colliding blocks (`_2025/colliding_blocks_v2/blocks.py`)
1. Run the experiment. The collision counts spell the digits of pi.
2. Write what is known: energy and momentum. The equations look unhelpful.
3. Plot the two velocities as one point beside the running blocks. Its trail falls on a curve.
4. Ask how to plot the energy equation. It is an ellipse. Rescale the axes and it is a circle: the first sign of pi.
5. A collision moves the point along a line of fixed slope, and a wall hit flips it across an axis. A wedge marks "no more collisions".
6. Join the hits. The arcs between them look equal. Lift them off, line them up, and they match.
7. Each arc is 2 theta by the inscribed angle. The count is how many fit round the circle, and theta is nearly the square root of (small mass / large mass).
- **Aha:** counting collisions is counting equal steps round a circle. **Visual:** the arcs leave the circle, stack in a row to show equal length, and return (line 1792).

### F. Grover's algorithm (`_2025/grover/`)
1. A quiz: how fast can a quantum computer search N items? In all three groups polled, "constant time" is the most common pick (54% in the first group). The answer is about sqrt(N).
2. Name the misconception: trying everything at once. Show that a measurement returns one result only.
3. Build the state arrow. Probabilities are squares, so flipping a sign changes nothing you can measure. This is planted as a curiosity.
4. The key check flips exactly one sign. The useless fact becomes the tool.
5. In a million dimensions, only a flat slice matters: the key direction and the balanced direction.
6. Flip across one line, then the other. The arrow has turned by 2 theta. Repeat until it points at the key.
- **Aha:** two reflections make a rotation, so progress is steady rather than instant. That explains sqrt(N) and the pi/4. **Visual:** the arrow flips twice, leaving ghosts, and arcs of 2 theta climb the quarter circle (`state_vectors.py:2613` on).

## 3. Tells of a formulaic AI explainer, and what to do instead

1. **Opens with a definition.** Before: "An eigenvector is a nonzero vector that only gets scaled." After: Shear a grid that carries twelve arrows. "Ten of these arrows turned. Two did not. Could you have picked those two in advance?"
2. **Asks and answers in one breath.** Before: "But what is a derivative? It is the rate of change." After: Show a photo of a moving car. "Nothing moves in a photo. So what does 'its speed at this instant' mean?" Hold for 3 s, then show a second photo from 0.1 s later.
3. **Praise in place of evidence.** Before: "This elegant pattern reveals the beauty of numbers." After: "1, then 1+3, then 1+3+5: 1, 4, 9. All squares. Where is the square?" Each odd number wraps the last square as an L.
4. **Cards and bullets.** Before: a slide with three properties of variance and three icons. After: One row of dots with a live variance. Slide the dots and it does not change. Double the spacing and it becomes four times as large. "Why four, and not two?"
5. **The picture only decorates.** Before: a glowing brain while the voice reads Bayes' rule. After: 1,000 dots, 10 of them ill. The test flags 9 of those and 89 healthy ones. "You were flagged. Which group are you probably in?"
6. **Every step gets equal time.** Before: four entries of a matrix product at 4 s each. After: The first entry takes 8 s with row and column boxed. The second stops before its value. The last two take 1 s each.
7. **The perfect first attempt.** Before: "To find a circle's area, cut it into wedges." After: Try squares of side r. Three are too few and four are too many. "Squares never fit the edge. Which pieces would?" Then wedges, which line up as a near rectangle, r by pi r.
8. **Transition by table of contents.** Before: "Now that we understand bisection, let's look at Newton's method." After: "Bisection used only the sign of f. It ignored how steep f was. What could we do with the slope?"
9. **A list of applications at the end.** Before: "Fourier analysis is used in audio, imaging and more." After: Return to the noisy recording from the opening, remove one spike, and play it back without the hum.
10. **Ends with a recap.** Before: "In summary, we learned that odd numbers sum to squares." After: "Now build cubes: 1, 8, 27. The layers have 1, 7 and 19 blocks. What shape is a layer?"

Quick test: replace the topic's name with another topic's. If the script still reads well, it says nothing specific. Rewrite it.

## 4. Answer these before you write a script

1. What does the viewer see in the first 20 seconds that they cannot explain?
2. What will most viewers wrongly expect, and when do I let them commit to it?
3. What is the aha in one sentence, and which single movement on screen delivers it?
4. Which one picture carries the argument, and what changes in it at each step?
5. What is the natural first attempt? Exactly where does it break, and what does the break tell us to look for?
6. What is the smallest example that still has the full structure? Which convenience will I break to force the general rule?
7. For each symbol: what on screen is its parent, and has the viewer already used the idea without the symbol?
8. What is the second view of the same object, and how do I show that both are the same?
9. Between each pair of scenes, can I write "but" or "so" instead of "next"?
10. What mystery is planted, where, and which later frame pays it off?
11. Where do I stop adding things and let the picture run?
12. What does the opening picture mean at the end that it did not mean at the start?

Sources, read as summaries: [1] [3Blue1Brown FAQ, advice for creators](https://www.3blue1brown.com/faq/). [2] [Dropbox profile](https://blog.dropbox.com/topics/work-culture/grant-sanderson-channels-his-passion-for-math-into-marvelously-i). [3] [David Perell podcast page](https://perell.com/podcast/grant-sanderson-math-for-the-masses). [4] [SoME1 results post](https://www.3blue1brown.com/blog/some1-results).
