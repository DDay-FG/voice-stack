#!/usr/bin/env python3
"""
dmux-voice-stop-hook.py — Claude Code "Stop" hook.

Speaks the agent's final answer through the local voice-stack TTS (POST /speak),
which applies the speakable filter + single-slot playback queue (one pane at a time).

Gated: only fires when running inside tmux (i.e. a dmux pane), so it never hijacks
a plain Ghostty Claude Code session. Coexists with dmux's own Stop hook (Claude Code
merges all Stop hooks). Stdlib-only so it runs anywhere.
"""
import sys, os, json, urllib.request

TTS_SPEAK = os.environ.get("VOICE_SPEAK_URL", "http://127.0.0.1:8991/speak")


def last_assistant_text(path: str):
    try:
        with open(path) as f:
            lines = f.readlines()
    except OSError:
        return None
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("type") != "assistant":
            continue
        for block in reversed(rec.get("message", {}).get("content", [])):
            if block.get("type") == "text":
                return (block.get("text") or "").strip()
    return None


def main():
    if not os.environ.get("TMUX"):           # only speak inside tmux / dmux panes
        sys.exit(0)
    # runtime on/off switch — presence of the flag file disables voice-out
    default_flag = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".voiceout_off")
    flag_path = os.environ.get("VOICE_OUT_OFF_FLAG", default_flag)
    if os.path.exists(flag_path):
        sys.exit(0)
    raw = sys.stdin.read()
    try:
        hook = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        sys.exit(0)
    if hook.get("stop_hook_active"):         # never re-fire on a forced continuation
        sys.exit(0)
    tp = hook.get("transcript_path")
    if not tp:
        sys.exit(0)
    text = last_assistant_text(tp)
    if not text:
        sys.exit(0)
    try:
        req = urllib.request.Request(
            TTS_SPEAK,
            data=json.dumps({"text": text}).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=3)
    except Exception:
        pass
    sys.exit(0)


if __name__ == "__main__":
    main()
