#!/usr/bin/env python3
"""
stt_service.py — warm local STT with language routing (FastAPI, port 8990).

Routing: English → Parakeet TDT v3 (fast). Chinese / other / explicit language →
Whisper large-v3-turbo (multilingual, lazy-loaded on first non-English request).

Endpoints
  POST /transcribe                 multipart 'audio' (or 'file'); form 'language' → {"text": ...}
                                   Used by the push-to-talk script + Hermes STT wrapper.
  POST /v1/audio/transcriptions    OpenAI-compatible (multipart 'file', form 'language'/'model')
                                   Used by TypeWhisper's "OpenAI Compatible" add-on.
  GET  /health
"""
import logging
import os
import signal
import tempfile
import threading
import time
from typing import Optional
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
import soundfile
from starlette.concurrency import run_in_threadpool

from stt_runtime import RuntimeConfig, STTBusyError, STTRuntime

PARAKEET_ID = os.environ.get(
    "VOICE_STT_PARAKEET", "mlx-community/parakeet-tdt-0.6b-v3"
)
WHISPER_ID = os.environ.get(
    "VOICE_STT_WHISPER", "mlx-community/whisper-large-v3-turbo"
)
LOGGER = logging.getLogger("uvicorn.error.voice_stt")


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))

print(f"[stt] loading parakeet {PARAKEET_ID} …", flush=True)
from parakeet_mlx import from_pretrained
import mlx.core as mx
from mlx.utils import tree_flatten

_parakeet = from_pretrained(PARAKEET_ID)
mx.eval(*[value for _, value in tree_flatten(_parakeet.parameters())])
_inference_stream = mx.new_thread_local_stream(mx.gpu)
import mlx_whisper  # whisper-turbo weights load on first use

print("[stt] parakeet ready (whisper-turbo lazy).", flush=True)


def _whisper_transcribe(path: str, language: Optional[str]):
    kwargs = {} if language in (None, "auto") else {"language": language}
    return mlx_whisper.transcribe(path, path_or_hf_repo=WHISPER_ID, **kwargs)


def _audio_duration(path: str) -> float:
    return float(soundfile.info(path).duration)


def _schedule_restart(reason: str) -> None:
    LOGGER.error("restart_scheduled reason=%s delay_seconds=0.5", reason)

    def terminate() -> None:
        os.kill(os.getpid(), signal.SIGTERM)

    timer = threading.Timer(0.5, terminate)
    timer.daemon = True
    timer.start()


_runtime = STTRuntime(
    parakeet=_parakeet,
    whisper_transcribe=_whisper_transcribe,
    mlx=mx,
    duration_reader=_audio_duration,
    restart_callback=_schedule_restart,
    config=RuntimeConfig(
        chunk_seconds=_env_float("VOICE_STT_CHUNK_SECONDS", 30.0),
        overlap_seconds=_env_float("VOICE_STT_OVERLAP_SECONDS", 5.0),
        cache_limit_bytes=_env_int("VOICE_STT_CACHE_LIMIT_BYTES", 536870912),
        restart_headroom_bytes=_env_int(
            "VOICE_STT_RESTART_HEADROOM_BYTES", 4294967296
        ),
    ),
    logger=LOGGER,
)


def transcribe(path: str, language: Optional[str]) -> str:
    with mx.stream(_inference_stream):
        return _runtime.transcribe(path, language)


app = FastAPI()


@app.get("/health")
def health():
    return {
        **_runtime.health(),
        "parakeet": PARAKEET_ID,
        "whisper": WHISPER_ID,
    }


@app.exception_handler(STTBusyError)
async def busy_handler(_request, exc: STTBusyError):
    from fastapi.responses import JSONResponse

    return JSONResponse(
        status_code=429,
        content={"detail": str(exc)},
        headers={"Retry-After": "1"},
    )


async def _save(upload: Optional[UploadFile]) -> str:
    if upload is None:
        raise HTTPException(status_code=422, detail="audio or file is required")
    suffix = os.path.splitext(upload.filename or "a.wav")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(await upload.read())
        return f.name


@app.post("/transcribe")
async def transcribe_ep(audio: UploadFile = File(None),
                        file: UploadFile = File(None),
                        language: str = Form(None)):
    up = audio or file
    path = await _save(up)
    try:
        t0 = time.time()
        text = await run_in_threadpool(transcribe, path, language)
        return {
            "text": text,
            "language": language or "en",
            "seconds": round(time.time() - t0, 3),
        }
    finally:
        os.unlink(path)


@app.post("/v1/audio/transcriptions")
async def openai_ep(file: UploadFile = File(...),
                    language: str = Form(None),
                    model: str = Form(None),
                    response_format: str = Form("json")):
    path = await _save(file)
    try:
        text = await run_in_threadpool(transcribe, path, language)
        if (response_format or "json").lower() in ("text", "srt", "vtt"):
            return PlainTextResponse(text)
        return {"text": text}
    finally:
        os.unlink(path)
