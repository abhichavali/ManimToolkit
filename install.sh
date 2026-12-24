#!/bin/bash
# Install LTK: a private Python in .venv, `ltk` on your PATH, and the skill for Claude Code.
# Needs nothing preinstalled: no LaTeX, no ffmpeg, no Homebrew. Safe to re-run. --no-skill skips the last step.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
UV=$(command -v uv || echo ~/.local/bin/uv)
[ -x "$UV" ] || { curl -LsSf https://astral.sh/uv/install.sh | UV_NO_MODIFY_PATH=1 sh; UV=~/.local/bin/uv; }
[ -x .venv/bin/python ] || "$UV" venv -q -p 3.12 .venv
"$UV" pip install -q -p .venv/bin/python -e .
mkdir -p ~/.local/bin && ln -sf "$ROOT/.venv/bin/ltk" ~/.local/bin/ltk
if [ "${1:-}" != "--no-skill" ]; then
  mkdir -p ~/.claude/skills/ltk && rsync -a --delete plugin/skills/ltk/ ~/.claude/skills/ltk/
  echo "skill  -> ~/.claude/skills/ltk"
fi
.venv/bin/python - <<'PY'
from ltk import voice
try:
    voice.synth("LTK is ready.")
    print("voice  -> NeuTTS Mini 1,", voice.VOICE)
except voice.NoVoice as e:
    print(e)
PY
echo "ltk  -> ~/.local/bin/ltk"
case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) echo "note: add ~/.local/bin to your PATH";; esac
