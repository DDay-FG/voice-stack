import threading
import unittest

from stt_runtime import RuntimeConfig, STTBusyError, STTRuntime, is_english


MIB = 1024 * 1024
GIB = 1024 * MIB


class Result:
    def __init__(self, text):
        self.text = text


class FakeMLX:
    def __init__(self, active=2 * GIB, cache=64 * MIB, peak=3 * GIB):
        self.active = active
        self.cache = cache
        self.peak = peak
        self.clear_calls = 0
        self.cache_limits = []

    def clear_cache(self):
        self.clear_calls += 1
        self.cache = 0

    def set_cache_limit(self, value):
        self.cache_limits.append(value)
        return 0

    def get_active_memory(self):
        return self.active

    def get_cache_memory(self):
        return self.cache

    def get_peak_memory(self):
        return self.peak


class FakeModel:
    def __init__(self, mlx=None):
        self.calls = []
        self.mlx = mlx

    def transcribe(self, path, *, chunk_duration, overlap_duration):
        self.calls.append((path, chunk_duration, overlap_duration))
        if self.mlx is not None:
            self.mlx.active += 32 * MIB
            self.mlx.peak = max(self.mlx.peak, self.mlx.active)
        return Result(" bounded transcript ")


class FailingModel(FakeModel):
    def transcribe(self, path, *, chunk_duration, overlap_duration):
        raise RuntimeError("inference failed")


def make_runtime(*, model=None, mlx=None, durations=None, restarts=None, config=None):
    mlx = mlx or FakeMLX()
    model = model or FakeModel()
    durations = durations or {"short.wav": 7.775, "long.wav": 120.0}
    restarts = restarts if restarts is not None else []
    runtime = STTRuntime(
        parakeet=model,
        whisper_transcribe=lambda path, language: {"text": f"whisper {language}"},
        mlx=mlx,
        duration_reader=lambda path: durations[path],
        restart_callback=restarts.append,
        config=config or RuntimeConfig(),
    )
    return runtime, model, mlx, restarts


class RuntimeTests(unittest.TestCase):
    def test_language_routing(self):
        self.assertTrue(is_english(None))
        self.assertTrue(is_english("EN-us"))
        self.assertFalse(is_english("zh"))

    def test_initialization_sets_cache_limit_and_measured_threshold(self):
        runtime, _, mlx, _ = make_runtime()

        health = runtime.health()

        self.assertEqual(mlx.cache_limits, [512 * MIB])
        self.assertEqual(health["memory"]["baseline_active_bytes"], 2 * GIB)
        self.assertEqual(health["memory"]["restart_threshold_bytes"], 6 * GIB)
        self.assertEqual(mlx.clear_calls, 1)

    def test_english_uses_bounded_chunks_and_clears_cache(self):
        runtime, model, mlx, _ = make_runtime()

        text = runtime.transcribe("long.wav", "en")

        self.assertEqual(text, "bounded transcript")
        self.assertEqual(model.calls, [("long.wav", 30.0, 5.0)])
        self.assertEqual(mlx.clear_calls, 2)
        health = runtime.health()
        self.assertEqual(health["memory"]["cache_bytes"], 0)
        self.assertEqual(health["requests"]["succeeded"], 1)
        self.assertEqual(health["last_request"]["audio_seconds"], 120.0)
        self.assertIn("queue_seconds", health["last_request"])
        self.assertIn("inference_seconds", health["last_request"])

    def test_non_english_routes_to_whisper(self):
        runtime, model, _, _ = make_runtime()

        text = runtime.transcribe("short.wav", "zh")

        self.assertEqual(text, "whisper zh")
        self.assertEqual(model.calls, [])

    def test_cache_is_cleared_when_inference_raises(self):
        runtime, _, mlx, _ = make_runtime(model=FailingModel())

        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            runtime.transcribe("short.wav", "en")

        self.assertEqual(mlx.clear_calls, 2)
        self.assertEqual(runtime.health()["requests"]["failed"], 1)

    def test_overlapping_request_is_rejected_instead_of_queued(self):
        started = threading.Event()
        release = threading.Event()

        class BlockingModel(FakeModel):
            def transcribe(self, path, *, chunk_duration, overlap_duration):
                started.set()
                release.wait(timeout=3)
                return Result("first")

        runtime, _, _, _ = make_runtime(model=BlockingModel())
        errors = []

        def first_request():
            try:
                runtime.transcribe("long.wav", "en")
            except Exception as exc:  # pragma: no cover - diagnostic capture
                errors.append(exc)

        worker = threading.Thread(target=first_request)
        worker.start()
        self.assertTrue(started.wait(timeout=1))
        try:
            with self.assertRaises(STTBusyError):
                runtime.transcribe("short.wav", "en")
        finally:
            release.set()
            worker.join(timeout=3)

        self.assertEqual(errors, [])
        self.assertEqual(runtime.health()["requests"]["rejected_busy"], 1)

    def test_circuit_breaker_schedules_one_restart_after_cache_clear(self):
        mlx = FakeMLX(active=100 * MIB, cache=0, peak=100 * MIB)

        class LeakingModel(FakeModel):
            def transcribe(self, path, *, chunk_duration, overlap_duration):
                mlx.active = 400 * MIB
                mlx.peak = 400 * MIB
                return Result("text")

        config = RuntimeConfig(restart_headroom_bytes=128 * MIB)
        runtime, _, _, restarts = make_runtime(
            model=LeakingModel(), mlx=mlx, config=config
        )

        runtime.transcribe("short.wav", "en")
        runtime.transcribe("short.wav", "en")

        self.assertEqual(restarts, ["memory_threshold_exceeded"])
        self.assertTrue(runtime.health()["circuit_breaker"]["restart_scheduled"])

    def test_repeated_short_and_long_requests_remain_flat_after_cleanup(self):
        mlx = FakeMLX(active=2 * GIB, cache=0, peak=2 * GIB)

        class ReclaimingMLX(FakeMLX):
            def clear_cache(self):
                super().clear_cache()
                self.active = 2 * GIB

        mlx = ReclaimingMLX(active=2 * GIB, cache=0, peak=2 * GIB)
        runtime, _, _, _ = make_runtime(model=FakeModel(mlx), mlx=mlx)
        samples = []

        for path in ("short.wav", "long.wav") * 3:
            runtime.transcribe(path, "en")
            memory = runtime.health()["memory"]
            samples.append(memory["active_bytes"] + memory["cache_bytes"])

        self.assertLessEqual(max(samples) - min(samples), 64 * MIB)


if __name__ == "__main__":
    unittest.main()
