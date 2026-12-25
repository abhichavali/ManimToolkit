# LTK

LTK makes narrated explainer videos in the style of 3Blue1Brown. It is built for coding agents: you ask Claude Code for
a video, and it writes one Python file, checks it, and renders it.

```bash
./install.sh        # a private Python, the `ltk` command, and the Claude Code skill
```

It needs macOS on Apple silicon and nothing else: no LaTeX, no ffmpeg, no Homebrew. The narration voice is a gated
download, so once per computer you accept its terms and log in (see [Voice](#voice)).

Then, in Claude Code: `/ltk why the harmonic series diverges --minutes 5`

![Frames from the examples and recipes](docs/gallery.jpg)

## What a video looks like

```python
from ltk import *
colors({"f": BLUE, "g": YELLOW})

@scene
def flipping(s):
    a = Tex("f * g")
    s.say("Take the list, and flip it around.",
          Write(a),                              # starts with the narration
          {"flip": a.animate.rotate(PI)})        # starts when the word "flip" is spoken
    s.play(FadeOut(a, UP))
```

Animations are pinned to spoken words, so nobody computes run times, and nothing has to be retimed when a line changes.
The vocabulary is Manim's (`Tex`, `Axes`, `FadeIn`, `.animate`, `next_to`), because agents already know it. The engine
underneath is new.

## What it can draw

| | |
|---|---|
| Math | formulas that rewrite themselves, graphs, areas, vectors, linear maps, complex maps, epicycles, curves given by equations, overlaps with their true area, areas that pour into boxes, vector fields and flows, cutting and tiling, fractals down to a trillionth |
| Things | crowds whose people sort and stack themselves, coins, scales, tanks, dials, clocks, and line drawings of 38 everyday objects |
| The Earth | real coastlines on a globe or in five projections that slide into one another, places, shortest routes |
| 3D | surfaces, solids, cuts that lift off flat, shadows, level curves, fields, a camera that can fly, or land as a flat picture |
| Physics | pendulums, orbits, collisions, ropes, light rays and wavefronts; heat, waves, reactions and flow past any shape, really solved |
| Chemistry and biology | molecules from SMILES, reactions atom by atom, electron clouds, membranes with a door for each ion, nerves that light up, DNA, gases, epidemics, selection |
| Computing and chance | logic circuits drawn from their formulas, networks with traffic and queues, secrets shared in public, filters sliding over a picture, searches, sorting, your own code as it runs, small neural nets, dice, cards, samples |
| Sound | tones that follow the picture, clicks for collisions and counts |

`ltk recipe` lists 108 tested patterns, each a scene to copy and change.

## The loop

| Command | What it does |
|---|---|
| `ltk check video.py` | Builds the video, lists problems (overlaps, text off screen, long silences), and draws one storyboard per scene. A few seconds for a 5-minute video. New narration is recorded in the background. |
| `ltk still video.py 'scene@phrase'` | Full-size frames at a spoken phrase or a time. `'scene@12..15'` is a strip of six. |
| `ltk watch video.py` | Live preview in the browser. It reloads when the file changes. |
| `ltk render video.py` | 1080p60 mp4 with captions, chapters and a poster, in `out/`. Unchanged scenes are reused. `--draft` is a quick 720p30 look that doesn't wait for the voice. |
| `ltk recipe [name]` | Tested animation patterns to adapt. |
| `ltk site`, `ltk serve`, `ltk guide` | A study page for finished videos: chapters, transcript, checkpoints, quizzes, a study guide, six dark themes. |

## Why it is fast

- **Any frame is a lookup.** Every property of every object is a function of time, so a still at minute four doesn't
  play the first four minutes, and `check` draws only the frames it needs.
- **The GPU does the drawing and the encoding.** Skia draws, a shader converts the colors, and the Mac's hardware
  encoder writes the video. Frames that don't change are neither drawn nor encoded again.
- **It stays out of your way.** One process at low priority.

## Measured

All on a MacBook with an M2 and 8 GB, in use at the time.

**Making a video.** Two fresh agents got the same brief ("Why a bet in your favor can still ruin you", 5-6 minutes) at the same moment, one with LTK and one
with the old ManimToolkit:

| | LTK | ManimToolkit |
|---|---|---|
| Brief to finished video | 12.7 min | 22.0 min (about 4 of them lost to a hung command of its own) |
| Tokens, tool calls | 163K, 37 | 180K, 53 |
| Full renders | 1 | 3 |
| CPU time for one render | 37 s | 283 s |
| Result | 5:54, 1080p60 | 5:11, 1080p30 |

After fixing what that showed, two more fresh agents: the same brief again took 12.1 minutes (162K tokens), and "How many different necklaces can you make?"
took 10.2 minutes (148K tokens) for a video of 6:59. Neither got an error from LTK. These are single runs, not averages.

Two more, both running at once on a Mac that was short of memory: "How can you split a secret among five people?" took 19 minutes (151K tokens) and "How does a
zebra get its stripes?" 34 minutes (164K). About six minutes of each were a pause that had nothing to do with LTK. The second also waited for background
renders it could have ignored, and rebuilt a slow outline at every check; the guide and `check` now speak up about both. Tokens haven't come down since the
first runs: most of them are the agent's own thinking.

**Rendering.** That 5:54 video renders in 71 s using 205 MB. While LTK renders, an app that draws 60 frames a second drops between 0 and 0.3% of them
(`tests/late_frames.py`). Four scenes ported one to one from Manim (an equation morphing, a live graph, a large grid, epicycles), 10 s each, LaTeX cached for both:

| All four scenes | Manim Community 0.22, 1080p30 | LTK, 1080p30 | LTK, 1080p60 |
|---|---|---|---|
| CPU time | 59-67 s | 5.6 s | 5.7 s |
| Elapsed | 38-45 s | 12.5-13.1 s | 14 s |
| Peak memory | 604-905 MB | 152-174 MB | 158-173 MB |

## Voice

Narration is [Phonon 13M](https://huggingface.co/gradium/phonon-13.3m-en) by Gradium, a small model (39 MB) that runs on your
computer. To set it up once: accept the terms on that page, create a read token at https://huggingface.co/settings/tokens, and
run `.venv/bin/hf auth login`. The next recording downloads it, and after that nothing goes over the network. Without it,
everything except the final render works, with estimated timing.

`LTK_VOICE_NAME=Hugh` picks another voice. There are 42, from the
[catalogue](https://huggingface.co/gradium/phonon-voices), where you can hear each one. If LTK warns that words may be repeated
or missing in a line, listen to it: rewording usually helps.

**The model's licence, CC BY-NC 4.0, doesn't allow commercial use.** Gradium also asks that you tell listeners the voice is
synthetic where that matters to them.

## In this folder

| Path | What |
|---|---|
| `ltk/` | The engine. `docs/INTERNALS.md` explains it. |
| `plugin/skills/ltk/` | What the agent reads: `SKILL.md` (workflow), `craft.md` (how to tell the story), `API.md` (the basics on one page), and a page each for simulations, mechanics and algorithms, maps, and 3D, read only when needed |
| `examples/` | Seven full videos (`fft`, `moth`, `poles`, `kalman`, `tcp`, and `zebra` and `secret`, made by fresh agents from one-line briefs) and four sets of short scenes (`fields`, `play`, `maps`, `space`) |
| `tools/align/` | How the network that finds the words in the narration was trained |
| `tests/` | Plain scripts: `.venv/bin/python tests/test_core.py`. `tests/bench.py` measures rendering. |

LTK replaces ManimToolkit, whose code is in this repository's history.
