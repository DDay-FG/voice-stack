#!/usr/bin/env bash
# Toggle dmux voice-out instantly. Presence of the flag file = OFF.
# The Stop-hook checks this flag on every turn, so toggling is immediate (no restart).
# Prints the new state ("on"/"off") for the caller (Hammerspoon) to display.
SCRIPT_ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
FLAG="${VOICE_OUT_OFF_FLAG:-$SCRIPT_ROOT/.voiceout_off}"
if [ -f "$FLAG" ]; then
  rm -f "$FLAG"
  afplay /System/Library/Sounds/Tink.aiff >/dev/null 2>&1 &
  echo "on"
else
  : > "$FLAG"
  afplay /System/Library/Sounds/Bottle.aiff >/dev/null 2>&1 &
  echo "off"
fi
