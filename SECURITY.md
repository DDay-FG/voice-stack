# Security Policy

## Trust Boundaries

`voiceStack` runs local speech-to-text and text-to-speech HTTP services on loopback (`127.0.0.1`) with no external network requests during inference after model weights are cached locally.

### Loopback Binding

Bind both `stt_service.py` (port `8990`) and `tts_service.py` (port `8991`) to `127.0.0.1`. Neither service enforces API authentication, because both expect local clients on the same host. Place an authenticated reverse proxy in front of either service before exposing it on any non-loopback interface.

### Temporary Audio Handling and Logging

`stt_service.py` writes uploaded audio to a temporary file during inference and deletes that file in a `finally` block. `tts_service.py` writes temporary WAV files only for local `afplay` playback on `/speak` and deletes each file immediately after playback finishes.

Service logs and push-to-talk logs record durations, byte counts, memory counters, and transcript character counts. Transcript content is omitted from logs.

### Local Shell Hooks and Input Automation

`ptt-hold.sh`, `ptt-dictate.sh`, and `ptt-mouse-type.sh` capture microphone audio through `sox` and inject transcripts into the active `tmux` pane or clipboard. `dmux-voice-stop-hook.py` reads the Claude Code transcript JSONL file passed on standard input and forwards the final assistant message to `VOICE_SPEAK_URL` only when `$TMUX` is set and the voice-out off flag is absent.

## Reporting a Vulnerability

Report security issues privately through GitHub Security Advisories on this repository. Include reproduction steps, macOS and Python versions, and the relevant request or log output.
