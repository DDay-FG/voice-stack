#!/usr/bin/env bash
# Hold-to-talk dictation. Raw-PCM capture (killing mid-record leaves valid samples).
#   ptt-hold.sh start [pane|type]   → begin recording
#   ptt-hold.sh stop  [pane|type]   → stop, transcribe, deliver
# channel "pane": inject the transcript into the active tmux/dmux pane.
# channel "type": print the transcript to stdout (Hammerspoon pastes it).
export PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"   # Hammerspoon's env is minimal
set -uo pipefail
SCRIPT_ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
VOICE_STACK_DIR="${VOICE_STACK_DIR:-$SCRIPT_ROOT}"
CH="${2:-pane}"
RAW="${TMPDIR:-/tmp}/voice-hold-$CH.raw"
WAV="${TMPDIR:-/tmp}/voice-hold-$CH.wav"
PIDF="${TMPDIR:-/tmp}/voice-hold-$CH.pid"
LOG="${VOICE_STT_LOG:-$VOICE_STACK_DIR/logs/ptt.log}"
STT="${VOICE_STT_URL:-http://127.0.0.1:8990/transcribe}"
SOX="${VOICE_SOX_BIN:-/opt/homebrew/bin/sox}"
VENV_PY="${VOICE_STACK_PYTHON:-$VOICE_STACK_DIR/.venv/bin/python}"
AUDIO_SWITCH="${VOICE_AUDIO_SWITCH_BIN:-/opt/homebrew/bin/SwitchAudioSource}"
INPUT_DEVICE="${VOICE_STT_INPUT_DEVICE:-}"
MAX_SECONDS="${VOICE_STT_MAX_CAPTURE_SECONDS:-120}"
case "$MAX_SECONDS" in ''|*[!0-9]*) MAX_SECONDS=120 ;; esac
log(){ mkdir -p "$(dirname "$LOG")" 2>/dev/null || true; printf '%s [%s] %s\n' "$(date '+%H:%M:%S')" "$CH" "$*" >> "$LOG" 2>/dev/null; }

ensure_input_device(){
  if [ -z "$INPUT_DEVICE" ]; then
    return 0
  fi
  if [ ! -x "$AUDIO_SWITCH" ]; then
    log "input selector missing; sox will use the current system default"
    return 0
  fi
  if "$AUDIO_SWITCH" -a -t input 2>/dev/null | grep -Fqx "$INPUT_DEVICE"; then
    "$AUDIO_SWITCH" -t input -s "$INPUT_DEVICE" >/dev/null 2>>"$LOG" \
      || log "input select failed requested=$INPUT_DEVICE"
  else
    log "input unavailable requested=$INPUT_DEVICE; using current default"
  fi
  CURRENT_INPUT="$($AUDIO_SWITCH -c -t input 2>/dev/null || printf 'UNKNOWN')"
  log "input requested=$INPUT_DEVICE active=$CURRENT_INPUT"
}

case "${1:-}" in
  start)
    [ -f "$PIDF" ] && { kill "$(cat "$PIDF")" 2>/dev/null; rm -f "$PIDF"; }
    rm -f "$RAW"
    ensure_input_device
    nohup "$SOX" -d -q -r 16000 -c 1 -b 16 -t raw "$RAW" trim 0 "$MAX_SECONDS" >/dev/null 2>&1 &
    echo $! > "$PIDF"
    log "start pid=$(cat "$PIDF") max_seconds=$MAX_SECONDS sox=$(command -v sox || echo MISSING)"
    ;;
  stop)
    [ -f "$PIDF" ] || { log "stop: no pidfile"; exit 0; }
    kill -INT "$(cat "$PIDF")" 2>/dev/null || true
    rm -f "$PIDF"; sleep 0.2
    RB=$( [ -f "$RAW" ] && wc -c < "$RAW" | tr -d ' ' || echo 0 )
    log "stop: raw_bytes=$RB"
    [ -s "$RAW" ] || { log "EMPTY recording (mic muted/not captured)"; exit 0; }
    AUDIO_STATS="$(RAW_PATH="$RAW" "$VENV_PY" -c 'import math,os,numpy as np; a=np.fromfile(os.environ["RAW_PATH"],dtype="<i2").astype(np.float32)/32768.0; rms=float(np.sqrt(np.mean(a*a))); peak=float(np.max(np.abs(a))); db=lambda v: 20*math.log10(max(v,1e-9)); print(f"rms_dbfs={db(rms):.1f} peak_dbfs={db(peak):.1f}")' 2>>"$LOG")"
    log "$AUDIO_STATS"
    RAW_PATH="$RAW" WAV_PATH="$WAV" "$VENV_PY" -c 'import os,numpy as np,soundfile as sf; a=np.fromfile(os.environ["RAW_PATH"],dtype="<i2"); sf.write(os.environ["WAV_PATH"],a,16000,subtype="PCM_16")' 2>>"$LOG" || { log "wrap failed"; exit 0; }
    if ! RESPONSE="$(curl --silent --show-error --fail-with-body \
      --retry 12 --retry-delay 1 --retry-max-time 30 --retry-all-errors \
      --max-time 180 -X POST "$STT" -F "audio=@${WAV}" 2>>"$LOG")"; then
      rm -f "$RAW" "$WAV"
      log "transcribe request failed after bounded busy retries"
      exit 1
    fi
    if ! TEXT="$(printf '%s' "$RESPONSE" | "$VENV_PY" -c 'import sys,json;print(json.load(sys.stdin).get("text","").strip())' 2>>"$LOG")"; then
      rm -f "$RAW" "$WAV"
      log "transcribe response parse failed"
      exit 1
    fi
    rm -f "$RAW" "$WAV"
    log "transcript_chars=${#TEXT}"
    [ -z "${TEXT:-}" ] && { log "empty transcript"; exit 0; }
    if [[ "$CH" = "type" || "$CH" = "mouse-type" ]]; then
      printf '%s' "$TEXT"; log "printed ${#TEXT} chars for paste"
    else
      PANE="$(tmux list-panes -a -F '#{?pane_active,#{?window_active,1,0},0} #{pane_id}' 2>>"$LOG" | awk '/^1 /{print $2; exit}')"
      [ -z "${PANE:-}" ] && PANE="$(tmux display-message -p '#{pane_id}' 2>>"$LOG" || true)"
      log "tmux=$(command -v tmux || echo MISSING) pane=${PANE:-NONE}"
      if [ -n "${PANE:-}" ]; then tmux send-keys -t "$PANE" "$TEXT" && log "send-keys -> $PANE OK"; else printf '%s\n' "$TEXT"; log "no pane -> stdout"; fi
    fi
    ;;
  *) echo "usage: ptt-hold.sh start|stop [pane|type]" >&2; exit 2 ;;
esac
