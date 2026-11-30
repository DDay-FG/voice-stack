#!/usr/bin/env python3
"""Exercise the live LaunchAgent and assert post-request MLX memory plateaus."""

from __future__ import annotations

import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf


BASE_URL = os.environ.get("VOICE_STT_BASE_URL", "http://127.0.0.1:8990")
SHORT_AUDIO_ENV = os.environ.get("VOICE_STT_SAMPLE_WAV", "")
MAX_GROWTH_BYTES = int(
    os.environ.get("VOICE_STT_TEST_MAX_GROWTH_BYTES", str(256 * 1024 * 1024))
)


def resolve_sample_audio() -> Path:
    if not SHORT_AUDIO_ENV:
        raise SystemExit(
            "Set VOICE_STT_SAMPLE_WAV to a local speech WAV file before running this check."
        )
    sample = Path(SHORT_AUDIO_ENV).expanduser().resolve()
    if not sample.is_file():
        raise SystemExit(f"Sample WAV file not found: {sample}")
    return sample


def health(client: httpx.Client) -> dict:
    response = client.get(f"{BASE_URL}/health")
    response.raise_for_status()
    payload = response.json()
    if not payload.get("ok"):
        raise AssertionError(f"service reported unhealthy: {payload}")
    return payload


def transcribe(client: httpx.Client, path: Path) -> dict:
    with path.open("rb") as audio:
        response = client.post(
            f"{BASE_URL}/transcribe",
            files={"audio": (path.name, audio, "audio/wav")},
        )
    response.raise_for_status()
    return response.json()


def verify_busy_contract(client: httpx.Client, short_audio: Path, long_audio: Path) -> None:
    def run_long_request() -> dict:
        with httpx.Client(timeout=180.0) as worker_client:
            return transcribe(worker_client, long_audio)

    with ThreadPoolExecutor(max_workers=1) as executor:
        active_request = executor.submit(run_long_request)
        for _ in range(100):
            if health(client)["busy"]:
                break
            time.sleep(0.02)
        else:
            raise AssertionError("long request never entered busy state")

        with short_audio.open("rb") as audio:
            response = client.post(
                f"{BASE_URL}/transcribe",
                files={"audio": (short_audio.name, audio, "audio/wav")},
            )
        if response.status_code != 429:
            raise AssertionError(
                f"overlapping request returned {response.status_code}, expected 429"
            )
        if response.headers.get("Retry-After") != "1":
            raise AssertionError("busy response did not include Retry-After: 1")
        active_request.result(timeout=180)


def make_long_audio(short_audio: Path, destination: Path) -> None:
    audio, sample_rate = sf.read(short_audio, dtype="float32", always_2d=True)
    target_frames = sample_rate * 120
    repeats = int(np.ceil(target_frames / len(audio)))
    long_audio = np.tile(audio, (repeats, 1))[:target_frames]
    sf.write(destination, long_audio, sample_rate, subtype="PCM_16")


def main() -> None:
    short_audio = resolve_sample_audio()
    with tempfile.TemporaryDirectory(prefix="voice-stt-memory-") as temp_dir:
        long_audio = Path(temp_dir) / "repeated-voice-120s.wav"
        make_long_audio(short_audio, long_audio)

        with httpx.Client(timeout=180.0) as client:
            initial = health(client)
            if initial["config"] != {
                "chunk_seconds": 30.0,
                "overlap_seconds": 5.0,
            }:
                raise AssertionError(f"unexpected chunk config: {initial['config']}")

            warm = transcribe(client, short_audio)
            if not warm.get("text"):
                raise AssertionError("warm-up transcription returned no text")

            samples = []
            sequence = [short_audio, long_audio] * 3
            for index, path in enumerate(sequence, start=1):
                result = transcribe(client, path)
                snapshot = health(client)
                memory = snapshot["memory"]
                if memory["cache_bytes"] != 0:
                    raise AssertionError(
                        f"request {index} retained cache: {memory['cache_bytes']} bytes"
                    )
                if snapshot["circuit_breaker"]["restart_scheduled"]:
                    raise AssertionError(f"request {index} scheduled a restart")
                samples.append(memory["total_bytes"])
                print(
                    json.dumps(
                        {
                            "request": index,
                            "audio_seconds": snapshot["last_request"]["audio_seconds"],
                            "inference_seconds": snapshot["last_request"][
                                "inference_seconds"
                            ],
                            "text_chars": len(result.get("text", "")),
                            "active_bytes": memory["active_bytes"],
                            "cache_bytes": memory["cache_bytes"],
                            "peak_bytes": memory["peak_bytes"],
                        },
                        sort_keys=True,
                    )
                )

            growth = max(samples) - min(samples)
            if growth > MAX_GROWTH_BYTES:
                raise AssertionError(
                    f"post-request memory varied by {growth} bytes; "
                    f"limit is {MAX_GROWTH_BYTES}"
                )

            verify_busy_contract(client, short_audio, long_audio)
            final = health(client)
            if final["requests"]["rejected_busy"] < 1:
                raise AssertionError("busy rejection was not recorded in health")
            print(
                json.dumps(
                    {
                        "result": "pass",
                        "requests_checked": len(samples),
                        "memory_variation_bytes": growth,
                        "memory_limit_bytes": MAX_GROWTH_BYTES,
                        "requests": final["requests"],
                        "restart_threshold_bytes": final["memory"][
                            "restart_threshold_bytes"
                        ],
                    },
                    sort_keys=True,
                )
            )


if __name__ == "__main__":
    main()
