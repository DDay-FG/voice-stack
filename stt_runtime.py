"""Model-independent runtime controls for the always-on local STT service."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional


LOGGER = logging.getLogger("voice_stt.runtime")


class STTBusyError(RuntimeError):
    """Raised when an inference is already active."""


def is_english(language: Optional[str]) -> bool:
    return (not language) or language.lower() in (
        "en",
        "en-us",
        "en-gb",
        "english",
        "auto",
    )


@dataclass(frozen=True)
class RuntimeConfig:
    chunk_seconds: float = 30.0
    overlap_seconds: float = 5.0
    cache_limit_bytes: int = 512 * 1024 * 1024
    restart_headroom_bytes: int = 4 * 1024 * 1024 * 1024

    def __post_init__(self) -> None:
        if self.chunk_seconds <= 0:
            raise ValueError("chunk_seconds must be positive")
        if self.overlap_seconds < 0:
            raise ValueError("overlap_seconds cannot be negative")
        if self.overlap_seconds >= self.chunk_seconds:
            raise ValueError("overlap_seconds must be smaller than chunk_seconds")
        if self.cache_limit_bytes < 0:
            raise ValueError("cache_limit_bytes cannot be negative")
        if self.restart_headroom_bytes <= 0:
            raise ValueError("restart_headroom_bytes must be positive")


class STTRuntime:
    """Serializes MLX inference without silently queueing callers."""

    def __init__(
        self,
        *,
        parakeet: Any,
        whisper_transcribe: Callable[[str, Optional[str]], Any],
        mlx: Any,
        duration_reader: Callable[[str], float],
        restart_callback: Callable[[str], None],
        config: RuntimeConfig = RuntimeConfig(),
        clock: Callable[[], float] = time.monotonic,
        logger: logging.Logger = LOGGER,
    ) -> None:
        self._parakeet = parakeet
        self._whisper_transcribe = whisper_transcribe
        self._mlx = mlx
        self._duration_reader = duration_reader
        self._restart_callback = restart_callback
        self._config = config
        self._clock = clock
        self._logger = logger
        self._inference_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._busy = False
        self._restart_scheduled = False
        self._requests_total = 0
        self._requests_succeeded = 0
        self._requests_failed = 0
        self._requests_rejected_busy = 0
        self._last_request: Optional[dict[str, Any]] = None

        self._mlx.clear_cache()
        self._mlx.set_cache_limit(self._config.cache_limit_bytes)
        self._baseline_active_bytes = int(self._mlx.get_active_memory())
        self._restart_threshold_bytes = (
            self._baseline_active_bytes + self._config.restart_headroom_bytes
        )
        self._baseline_calibrated = False

        reset_peak = getattr(self._mlx, "reset_peak_memory", None)
        if callable(reset_peak):
            reset_peak()

        self._logger.info(
            "runtime_ready baseline_active_bytes=%d cache_limit_bytes=%d "
            "restart_threshold_bytes=%d chunk_seconds=%.3f overlap_seconds=%.3f",
            self._baseline_active_bytes,
            self._config.cache_limit_bytes,
            self._restart_threshold_bytes,
            self._config.chunk_seconds,
            self._config.overlap_seconds,
        )

    def _read_duration(self, path: str) -> float:
        try:
            return round(float(self._duration_reader(path)), 3)
        except Exception:
            self._logger.exception("audio_duration_read_failed path=%r", path)
            return 0.0

    def _memory(self) -> dict[str, int]:
        active = int(self._mlx.get_active_memory())
        cache = int(self._mlx.get_cache_memory())
        peak = int(self._mlx.get_peak_memory())
        return {
            "active_bytes": active,
            "cache_bytes": cache,
            "peak_bytes": peak,
            "total_bytes": active + cache,
            "baseline_active_bytes": self._baseline_active_bytes,
            "restart_threshold_bytes": self._restart_threshold_bytes,
            "cache_limit_bytes": self._config.cache_limit_bytes,
        }

    def _record(self, status: str, metrics: dict[str, Any]) -> None:
        with self._stats_lock:
            self._requests_total += 1
            if status == "succeeded":
                self._requests_succeeded += 1
            elif status == "failed":
                self._requests_failed += 1
            elif status == "rejected_busy":
                self._requests_rejected_busy += 1
            self._last_request = {"status": status, **metrics}

    def _check_circuit_breaker(
        self, memory: dict[str, int], *, successful: bool
    ) -> None:
        if memory["total_bytes"] > self._restart_threshold_bytes:
            with self._stats_lock:
                if self._restart_scheduled:
                    return
                self._restart_scheduled = True
            self._logger.error(
                "memory_threshold_exceeded total_bytes=%d threshold_bytes=%d",
                memory["total_bytes"],
                self._restart_threshold_bytes,
            )
            self._restart_callback("memory_threshold_exceeded")
            return

        if successful and not self._baseline_calibrated:
            with self._stats_lock:
                if not self._baseline_calibrated:
                    self._baseline_active_bytes = max(
                        self._baseline_active_bytes, memory["active_bytes"]
                    )
                    self._restart_threshold_bytes = (
                        self._baseline_active_bytes
                        + self._config.restart_headroom_bytes
                    )
                    self._baseline_calibrated = True
            self._logger.info(
                "warm_baseline_calibrated active_bytes=%d restart_threshold_bytes=%d",
                self._baseline_active_bytes,
                self._restart_threshold_bytes,
            )

    def transcribe(self, path: str, language: Optional[str]) -> str:
        request_started = self._clock()
        audio_seconds = self._read_duration(path)
        queue_started = self._clock()
        acquired = self._inference_lock.acquire(blocking=False)
        queue_seconds = round(self._clock() - queue_started, 6)

        if not acquired:
            metrics = {
                "audio_seconds": audio_seconds,
                "queue_seconds": queue_seconds,
                "inference_seconds": 0.0,
                "total_seconds": round(self._clock() - request_started, 6),
                "text_chars": 0,
            }
            self._record("rejected_busy", metrics)
            self._logger.warning(
                "request_rejected_busy audio_seconds=%.3f queue_seconds=%.6f",
                audio_seconds,
                queue_seconds,
            )
            raise STTBusyError("STT inference is busy; retry shortly")

        with self._stats_lock:
            self._busy = True

        status = "failed"
        text = ""
        inference_started = self._clock()
        try:
            if is_english(language):
                result = self._parakeet.transcribe(
                    path,
                    chunk_duration=self._config.chunk_seconds,
                    overlap_duration=self._config.overlap_seconds,
                )
                text = (getattr(result, "text", "") or "").strip()
            else:
                result = self._whisper_transcribe(path, language)
                if isinstance(result, dict):
                    text = (result.get("text", "") or "").strip()
                else:
                    text = (getattr(result, "text", "") or "").strip()
            status = "succeeded"
            return text
        finally:
            inference_seconds = round(self._clock() - inference_started, 6)
            try:
                self._mlx.clear_cache()
            except Exception:
                self._logger.exception("mlx_cache_clear_failed")
            memory = self._memory()
            metrics = {
                "audio_seconds": audio_seconds,
                "queue_seconds": queue_seconds,
                "inference_seconds": inference_seconds,
                "total_seconds": round(self._clock() - request_started, 6),
                "text_chars": len(text),
                "memory": memory,
            }
            with self._stats_lock:
                self._busy = False
            self._inference_lock.release()
            self._record(status, metrics)
            self._logger.info(
                "request_complete status=%s audio_seconds=%.3f queue_seconds=%.6f "
                "inference_seconds=%.6f total_seconds=%.6f text_chars=%d "
                "active_bytes=%d cache_bytes=%d peak_bytes=%d",
                status,
                audio_seconds,
                queue_seconds,
                inference_seconds,
                metrics["total_seconds"],
                len(text),
                memory["active_bytes"],
                memory["cache_bytes"],
                memory["peak_bytes"],
            )
            self._check_circuit_breaker(memory, successful=status == "succeeded")

    def health(self) -> dict[str, Any]:
        memory = self._memory()
        with self._stats_lock:
            return {
                "ok": not self._restart_scheduled,
                "busy": self._busy,
                "config": {
                    "chunk_seconds": self._config.chunk_seconds,
                    "overlap_seconds": self._config.overlap_seconds,
                },
                "memory": memory,
                "requests": {
                    "total": self._requests_total,
                    "succeeded": self._requests_succeeded,
                    "failed": self._requests_failed,
                    "rejected_busy": self._requests_rejected_busy,
                },
                "last_request": self._last_request,
                "circuit_breaker": {
                    "baseline_calibrated": self._baseline_calibrated,
                    "restart_scheduled": self._restart_scheduled,
                    "restart_threshold_bytes": self._restart_threshold_bytes,
                },
            }
