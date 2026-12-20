# voiceStack

`voiceStack` is a local Apple Silicon voice server built on MLX. Two loopback FastAPI services handle speech-to-text on port `8990` and text-to-speech on port `8991`, paired with a prose filter for agent output, push-to-talk shell wrappers, and an offline high-accuracy transcription pipeline with speaker alignment. Everything runs locally with zero cloud API keys after initial Hugging Face model downloads.

## Architecture

```mermaid
flowchart LR
  Mic["Microphone or Audio File"] --> STT["stt_service.py (:8990)"]
  STT --> Runtime["STTRuntime (bounded chunks, 429 busy gate, MLX cache clear)"]
  Runtime -->|"English"| Parakeet["Parakeet TDT v3 (MLX)"]
  Runtime -->|"Multilingual"| Whisper["Whisper large-v3-turbo (MLX, lazy)"]
  File["Long Recording"] --> Quality["transcribeQuality.py (Nemotron 3.5 + Diarization)"]
  Quality --> Align["speechAlignment.py (chronological CTC + overlap match)"]
  Agent["Agent Reply or OpenAI TTS Client"] --> Filter["speakable.py"]
  Filter --> TTS["tts_service.py (:8991, Kokoro-82M)"]
  TTS -->|"POST /v1/audio/speech"| WAV["audio/wav response"]
  TTS -->|"POST /speak"| Queue["Single-slot afplay queue"]
```

## Components

| File | Role |
| --- | --- |
| `stt_service.py` | FastAPI service on `:8990` exposing `/transcribe`, `/v1/audio/transcriptions`, and `/health`. Routes English to Parakeet TDT v3 and other languages to lazy-loaded Whisper large-v3-turbo. |
| `stt_runtime.py` | Model-independent runtime controlling bounded 30-second Parakeet chunks with 5-second overlap, non-queueing busy rejection (`HTTP 429`), post-request `mx.clear_cache()`, and a memory circuit breaker. |
| `tts_service.py` | FastAPI service on `:8991` exposing OpenAI-compatible `/v1/audio/speech` and local `/speak` with sentence-level Kokoro-82M synthesis and a single-slot `afplay` queue. |
| `ttsStreamService.py` | Zero-framework stdlib HTTP streaming TTS server on `:8991` that synthesizes and plays Kokoro-82M clauses concurrently (`POST /speak`, `POST /stop`, `GET /health`) with loopback `Origin`/`Host` guards. |
| `speakable.py` | Filter that strips `<think>` blocks, fenced code, markdown tables, status lines, URLs, file paths, and emoji before synthesis. |
| `speechAlignment.py` | Chronological CTC word alignment decoupled from drifted model speaker tags, followed by maximum-overlap speaker turn assignment. |
| `transcribeQuality.py` | Offline file transcription CLI using pinned NVIDIA Nemotron 3.5 Transcribe and Nemotron 3 Diarization revisions with quiet-boundary chunking. |
| `dmux-voice-stop-hook.py` | Standard-library Claude Code Stop hook that posts the final assistant text to `/speak` when running inside `$TMUX`. |
| `ptt-hold.sh`, `ptt-dictate.sh`, `ptt-mouse-type.sh` | macOS push-to-talk capture scripts using `sox`, optional `SwitchAudioSource` input pinning, bounded busy retries, and `tmux` or pasteboard delivery. |
| `stt-transcribe`, `stt-transcribe-quality`, `voiceout-toggle.sh` | Command wrappers for high-accuracy file transcription, `--fast` warm STT calls, and toggling local voice-out. |

## Quickstart

Requires Apple Silicon macOS with Python 3.11+ for MLX inference. Unit tests for `stt_runtime.py`, `speakable.py`, `speechAlignment.py`, and service contracts run on any Python 3.11+ host with no GPU dependencies.

Create the warm STT/TTS environment from the pinned lockfile:

```sh
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python requirements.lock
cp .env.example .env
```

Start the STT and TTS services on loopback:

```sh
.venv/bin/uvicorn stt_service:app --host 127.0.0.1 --port 8990
.venv/bin/uvicorn tts_service:app --host 127.0.0.1 --port 8991
```

For lower time-to-first-audio on longer replies, run the streaming Kokoro TTS service from its pinned environment (`requirementsTts.lock`):

```sh
uv venv --python 3.12 .venv-tts
uv pip sync --python .venv-tts/bin/python requirementsTts.lock
.venv-tts/bin/python ttsStreamService.py
```

`ttsStreamService.py` cuts a long opening sentence at its first clause boundary (`FIRST_PIECE_MAX_CHARS = 60`), starts playback immediately, and synthesizes later sentences while earlier ones play. It logs only text lengths and timings, rejects cross-site browser requests, and accepts `POST /stop` to interrupt queued playback.

Check service health:

```sh
curl -s http://127.0.0.1:8990/health
curl -s http://127.0.0.1:8991/health
```

Run the unit tests without loading models:

```sh
python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -v
```

## STT Memory Safety and Health

Keeping MLX models warm across long dictation sessions risks unbounded Metal allocator growth. `STTRuntime` enforces four controls:

1. English Parakeet inference runs in bounded chunks (`VOICE_STT_CHUNK_SECONDS=30`, `VOICE_STT_OVERLAP_SECONDS=5`).
2. `mx.clear_cache()` executes in a `finally` block after every accepted request, including failed inference, with a 512 MiB free-cache limit (`VOICE_STT_CACHE_LIMIT_BYTES=536870912`).
3. Concurrent requests receive `HTTP 429` with `Retry-After: 1` immediately to prevent silent in-process queueing. Local wrappers (`ptt-hold.sh` and `stt-transcribe`) retry busy responses for up to 30 seconds.
4. `GET /health` reports `active_bytes`, `cache_bytes`, `peak_bytes`, the calibrated `restart_threshold_bytes`, request counts including `rejected_busy`, and timing metrics for the last request. If post-cleanup memory crosses `restart_threshold_bytes` (baseline active memory plus `VOICE_STT_RESTART_HEADROOM_BYTES`, default 4 GiB), the service finishes the response and sends `SIGTERM` to itself so a supervisor such as `launchd` starts a fresh process.

Verify live memory stability against a running STT server by supplying a local speech WAV file:

```sh
VOICE_STT_SAMPLE_WAV=/path/to/sample.wav .venv/bin/python tests/live_memory_regression.py
```

## High-Accuracy Offline Transcription

`transcribeQuality.py` runs in an isolated `.venv-quality` environment pinned by `requirementsQuality.lock` so large offline checkpoints stay separate from the warm dictation server:

```sh
uv venv --python 3.12 .venv-quality
uv pip sync --python .venv-quality/bin/python requirementsQuality.lock
./stt-transcribe-quality recording.m4a --output recording.json --speculative
./stt-transcribe recording.m4a --language en
./stt-transcribe recording.m4a --fast
```

`transcribeQuality.py` normalizes input through `ffmpeg` to 16 kHz mono WAV and splits long files into 10-minute chunks by default, shifting each cut to the quietest 250 ms window within 5 seconds of the target boundary. For JSON output, `align_chronologically()` aligns words in a single active stream to prevent token reordering when model speaker tags drift, then `assign_speakers()` matches each word to the Nemotron 3 Diarization turn with the largest temporal overlap. Speaker IDs reset per chunk, and the diarizer handles up to 8 speakers per chunk.

Full-precision `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` needs roughly 68.5 GB for model parameters on unified memory. Pass `--quality-model nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4` for roughly 24.4 GB parameter memory.

## Configuration

All tunable environment variables are documented in [.env.example](.env.example):

| Variable | Default | Purpose |
| --- | --- | --- |
| `VOICE_STT_PARAKEET` | `mlx-community/parakeet-tdt-0.6b-v3` | MLX Parakeet model for English STT. |
| `VOICE_STT_WHISPER` | `mlx-community/whisper-large-v3-turbo` | Lazy-loaded MLX Whisper model for non-English STT. |
| `VOICE_STT_CHUNK_SECONDS` | `30` | Parakeet chunk length in seconds. |
| `VOICE_STT_OVERLAP_SECONDS` | `5` | Parakeet chunk overlap in seconds. |
| `VOICE_STT_CACHE_LIMIT_BYTES` | `536870912` | MLX Metal cache limit in bytes (512 MiB). |
| `VOICE_STT_RESTART_HEADROOM_BYTES` | `4294967296` | Post-cleanup memory headroom above warm baseline before self-restart (4 GiB). |
| `VOICE_TTS_MODEL` | `prince-canuma/Kokoro-82M` | MLX Kokoro TTS model ID. |
| `VOICE_TTS_VOICE` | `bf_emma` | Kokoro voice preset. |
| `VOICE_TTS_LANG` | `b` | Kokoro language code. |
| `VOICE_TTS_SPEED` | `1.0` | Synthesis speed multiplier. |
| `VOICE_STT_INPUT_DEVICE` | empty | Optional macOS input device name pinned via `SwitchAudioSource` before recording. |
| `VOICE_STT_MAX_CAPTURE_SECONDS` | `120` | Hard capture cap for `ptt-hold.sh`. |

## License

MIT. See [LICENSE](LICENSE).
