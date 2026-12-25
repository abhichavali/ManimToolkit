# Training the word aligner

`ltk/align.py` finds the words in Phonon's speech with a small network, `ltk/assets/align.npz`. These scripts made it. Another voice
model needs a new network, and this is the way to one.

They are working scripts, kept as they were used except for their paths, and haven't been run since those were changed. Making them
fit another model means changing `rep.py` and `mimi.py`, which copy Phonon's own network in NumPy to read its attention.

Needs PyTorch, which LTK itself doesn't use. `PHONON` names a folder with `model/` (the files of `gradium/phonon-13.3m-en`) and
`voices/` (those of `gradium/phonon-voices`).

1. `corpus.py` collects sentences from LTK's narration cache into `sents.json`.
2. `gen.py 0 5000` speaks them and about 1,700 sentences from Python docstrings in 30 voices, and keeps the sound's spectrum and the attention in
   `train/`.
3. `train.py EPOCHS out.pt` trains with CTC. For the first 70% of the epochs each letter must stay near where the model's attention was; after that it is free.
4. Save the weights as arrays in `align.npz`, then measure against word starts you read off spectrograms yourself (`docs/INTERNALS.md`, "Word times").
