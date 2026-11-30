#!/usr/bin/env bash
# Push-to-talk dictation into the active tmux / dmux pane.
#   ptt-dictate.sh            → record from the mic until silence, transcribe, inject
#   ptt-dictate.sh FILE.wav   → use FILE.wav instead of the mic (for testing)
# Transcribes locally via the voice-stack STT service (Parakeet for English) and
# types the text into the active tmux pane WITHOUT pressing Enter — you review & send.
set -uo pipefail
SCRIPT_ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
VOICE_STACK_DIR="${VOICE_STACK_DIR:-$SCRIPT_ROOT}"
STT="${VOICE_STT_URL:-http://127.0.0.1:8990/transcribe}"
SOX="${VOICE_SOX_BIN:-/opt/homebrew/bin/sox}"
VENV_PY="${VOICE_STACK_PYTHON:-$VOICE_STACK_DIR/.venv/bin/python}"

if [ -n "${1:-}" ] && [ -f "${1:-}" ]; then
  WAV="$1"; CLEANUP=0
else
  WAV="${TMPDIR:-/tmp}/ptt-$$.wav"; CLEANUP=1
  # default mic; auto-start on sound, auto-stop after ~1.5s of silence, 60s cap
  "$SOX" -d -q -r 16000 -c 1 -b 16 "$WAV" silence 1 0.1 2% 1 1.5 2% trim 0 60 2>/dev/null || true
fi

TEXT="$(curl -s -X POST "$STT" -F "audio=@${WAV}" \
        | "$VENV_PY" -c 'import sys,json;print(json.load(sys.stdin).get("text","").strip())')"
[ "$CLEANUP" = 1 ] && rm -f "$WAV"
[ -z "${TEXT:-}" ] && exit 0

# active pane = the active pane of the active window, across sessions
PANE="$(tmux list-panes -a -F '#{?pane_active,#{?window_active,1,0},0} #{pane_id}' 2>/dev/null | awk '/^1 /{print $2; exit}')"
[ -z "${PANE:-}" ] && PANE="$(tmux display-message -p '#{pane_id}' 2>/dev/null || true)"
if [ -n "${PANE:-}" ]; then
  tmux send-keys -t "$PANE" "$TEXT"
else
  printf '%s\n' "$TEXT"
fi
