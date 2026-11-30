#!/usr/bin/env bash
# Mouse-button hold-to-talk: start recording on button down, paste transcript on release.
export PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
set -uo pipefail

SCRIPT_ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
VOICE_STACK_DIR="${VOICE_STACK_DIR:-$SCRIPT_ROOT}"
HOLD="$VOICE_STACK_DIR/ptt-hold.sh"
LOG="${VOICE_STT_LOG:-$VOICE_STACK_DIR/logs/ptt.log}"
CH="mouse-type"

log(){ printf '%s [%s] %s\n' "$(date '+%H:%M:%S')" "$CH" "$*" >> "$LOG" 2>/dev/null; }

paste_with_hammerspoon() {
  local text_file="$1"
  VOICE_MOUSE_TEXT_FILE="$text_file" /opt/homebrew/bin/hs -c '
    local path = os.getenv("VOICE_MOUSE_TEXT_FILE")
    local f = path and io.open(path, "r") or nil
    local text = f and f:read("*a") or ""
    if f then f:close() end
    text = text:gsub("^%s+", ""):gsub("%s+$", "")
    if text == "" then return end
    local prev = hs.pasteboard.getContents()
    hs.pasteboard.setContents(text)
    hs.eventtap.keyStroke({ "cmd" }, "v")
    hs.timer.doAfter(0.4, function()
      if prev ~= nil then hs.pasteboard.setContents(prev) end
    end)
  ' >>"$LOG" 2>&1
}

paste_with_osascript() {
  local text_file="$1"
  local prev
  prev="$(/usr/bin/pbpaste 2>/dev/null || true)"
  /bin/cat "$text_file" | /usr/bin/pbcopy
  /usr/bin/osascript -e 'tell application "System Events" to keystroke "v" using command down' >>"$LOG" 2>&1 || true
  (
    sleep 0.4
    printf '%s' "$prev" | /usr/bin/pbcopy
  ) >/dev/null 2>&1 &
}

case "${1:-}" in
  start)
    exec "$HOLD" start "$CH"
    ;;
  stop)
    TMP_TEXT="${TMPDIR:-/tmp}/voice-mouse-type-text.$$"
    "$HOLD" stop "$CH" > "$TMP_TEXT" || { rm -f "$TMP_TEXT"; exit 0; }
    if [ ! -s "$TMP_TEXT" ]; then
      rm -f "$TMP_TEXT"
      log "empty transcript for mouse paste"
      exit 0
    fi
    if command -v hs >/dev/null 2>&1 && pgrep -x Hammerspoon >/dev/null 2>&1; then
      paste_with_hammerspoon "$TMP_TEXT" || paste_with_osascript "$TMP_TEXT"
    else
      paste_with_osascript "$TMP_TEXT"
    fi
    log "pasted $(wc -c < "$TMP_TEXT" | tr -d ' ') chars from mouse hold"
    rm -f "$TMP_TEXT"
    ;;
  *)
    echo "usage: ptt-mouse-type.sh start|stop" >&2
    exit 2
    ;;
esac
