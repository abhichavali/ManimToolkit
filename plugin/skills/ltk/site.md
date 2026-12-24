# Around the video: study page, checkpoints, guide, quiz

Only when asked for. Everything here runs in the project folder after `ltk render`.

**Page.** `ltk site --title "..." --blurb "..."` writes `web/index.html`: player, chapters, captions, clickable transcript, resume, and for a series a list where each video is a strip of its own frames, to scale, that plays from wherever it is clicked. Settings holds six themes, all dark (`assets/site/themes.css`; T goes to the next).
`ltk serve` opens it locally, with a chat box when an Anthropic API key is available (never print or copy the key). The command also
prints the file batches to publish as an artifact, if the user wants a link. `ltk youtube name=url` plays an upload instead of the local file.
A series: render every part into the same `out/`, then `ltk site part1 part2 ...`.

**Checkpoints.** Watching feels like understanding; producing the step is what tests it. One every 3-4 minutes, right before the video reveals
a result: a line that invites the attempt, `s.checkpoint("1.2", "Compute the next value from 1.5")`, then the line that works it on screen and
names the tempting wrong answer. Each has one task, uses only what's been shown, and ends in something checkable. Vary them: predict, compute,
finish a derivation, spot the error, explain why in a sentence. The prompt is one plain line under 60 characters. The page pauses there.

**Guide.** `ltk guide` writes a `guide.md` template, then turns the filled one into `web/guide.html` (prints to PDF from the browser).
`## Checkpoint 1.2: Title`, the statement (stands alone, same notation as the video), `Hint:` (points at the idea, never does the step),
`Solution:` (why this approach, the work, a check). Then 3-5 problems for after the video: one that changes the worked example, a few with one real
"aha" step, one stretch. No plug-and-chug. Assert every answer in Python, then have a fresh agent solve the statements cold, without hints.

**Quiz.** `quiz.json` next to the video file: `{"title", "minutes", "questions": [{"id", "ch", "topic", "q", "choices", "answer": index, "why", "ep": video name}],
"exams": [{"title", "ids"}]}`. `$math$` is typeset in `q`, `choices` and `why`. Wrong choices come from real misconceptions, `why` says what goes wrong with the tempting one, and `exams` makes timed sets.
