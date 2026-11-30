#!/usr/bin/env python3
"""
tts_service.py — warm local Kokoro TTS + speakable filter (FastAPI, port 8991).

Endpoints
  POST /v1/audio/speech   OpenAI-compatible {input, voice?, speed?} → audio/wav.
                          Hermes points tts.openai.base_url here (Discord + CLI).
  POST /speak             {text} → filter → synth → play locally (afplay) via a
                          single-slot queue (no overlapping audio across dmux panes) → 202.
  GET  /health
Every path runs text through speakable.to_speech() first (requirement #2).
"""
import io, os, queue, re, subprocess, tempfile, threading
import numpy as np
import soundfile as sf
from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from mlx_audio.tts.utils import load_model
import speakable

MODEL_ID = os.environ.get("VOICE_TTS_MODEL", "prince-canuma/Kokoro-82M")
VOICE    = os.environ.get("VOICE_TTS_VOICE", "bf_emma")
LANG     = os.environ.get("VOICE_TTS_LANG", "b")          # 'b' = British English
SPEED    = float(os.environ.get("VOICE_TTS_SPEED", "1.0"))
SR_DEFAULT = 24000                                        # Kokoro native sample rate

print(f"[tts] loading {MODEL_ID} (voice={VOICE}, lang={LANG}) …", flush=True)
_model = load_model(MODEL_ID)
_lock = threading.Lock()                                  # mlx model is not thread-safe


def _seg_audio(seg):
    audio = getattr(seg, "audio", None)
    if audio is None and isinstance(seg, (list, tuple)):
        audio = seg[0]
    try:
        return np.asarray(audio, dtype=np.float32).reshape(-1)
    except Exception:
        import mlx.core as mx
        return np.array(mx.array(audio), dtype=np.float32).reshape(-1)


_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+')


def synth(text: str, voice: str = VOICE, speed: float = SPEED, lang: str = LANG):
    # Synthesize sentence-by-sentence: short inputs avoid mlx-audio's multi-segment
    # broadcast bug, and one bad sentence is skipped instead of killing the whole reply.
    sentences = [s for s in _SENT_SPLIT.split(text.strip()) if s.strip()] or [text]
    chunks, sr = [], SR_DEFAULT
    with _lock:
        for sent in sentences:
            try:
                for seg in _model.generate(text=sent, voice=voice, speed=speed, lang_code=lang):
                    chunks.append(_seg_audio(seg))
                    sr = int(getattr(seg, "sample_rate", sr) or sr)
            except Exception as e:
                print(f"[synth] skipped sentence ({type(e).__name__}: {e}): {sent[:60]!r}", flush=True)
    if not chunks:
        return np.zeros(0, np.float32), sr
    return np.concatenate(chunks), sr


def to_wav_bytes(audio, sr) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


try:
    synth("Ready.")
    print("[tts] warm and ready.", flush=True)
except Exception as e:
    print("[tts] warm-up failed:", e, flush=True)

app = FastAPI()


class SpeechReq(BaseModel):
    model: str | None = None
    input: str = ""
    voice: str | None = None
    speed: float | None = None
    response_format: str | None = "wav"


class SpeakReq(BaseModel):
    text: str = ""
    voice: str | None = None


@app.get("/health")
def health():
    return {"ok": True, "voice": VOICE, "lang": LANG, "model": MODEL_ID}


@app.post("/v1/audio/speech")
def speech(req: SpeechReq):
    spoken = speakable.to_speech(req.input)
    if not spoken:
        silent = to_wav_bytes(np.zeros(int(SR_DEFAULT * 0.05), np.float32), SR_DEFAULT)
        return Response(content=silent, media_type="audio/wav")
    audio, sr = synth(spoken, voice=req.voice or VOICE, speed=req.speed or SPEED)
    return Response(content=to_wav_bytes(audio, sr), media_type="audio/wav")


# ── local playback queue for the dmux Stop-hook: one utterance at a time ──
_play_q: "queue.Queue[str]" = queue.Queue()


def _player():
    while True:
        text = _play_q.get()
        try:
            audio, sr = synth(text)
            if audio.size:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    sf.write(f.name, audio, sr, format="WAV", subtype="PCM_16")
                    path = f.name
                subprocess.run(["afplay", path], check=False)
                os.unlink(path)
        except Exception as e:
            print("[speak] error:", e, flush=True)
        finally:
            _play_q.task_done()


threading.Thread(target=_player, daemon=True).start()


@app.post("/speak")
def speak(req: SpeakReq):
    spoken = speakable.to_speech(req.text)
    if not spoken:
        return JSONResponse({"spoken": False, "reason": "nothing dialectical"}, status_code=200)
    _play_q.put(spoken)
    return JSONResponse({"spoken": True, "text": spoken, "queued": _play_q.qsize()}, status_code=202)
