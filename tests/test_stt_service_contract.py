import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ENV_EXAMPLE = ROOT / ".env.example"


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


class ServiceContractTests(unittest.TestCase):
    def test_service_uses_hardened_runtime_and_busy_http_contract(self):
        source = (ROOT / "stt_service.py").read_text()

        self.assertIn("STTRuntime", source)
        self.assertIn("STTBusyError", source)
        self.assertIn("status_code=429", source)
        self.assertIn('"Retry-After": "1"', source)
        self.assertIn("soundfile.info", source)
        self.assertIn("signal.SIGTERM", source)
        self.assertIn("run_in_threadpool", source)
        self.assertGreaterEqual(source.count("await run_in_threadpool"), 2)
        self.assertIn("new_thread_local_stream", source)
        self.assertIn("with mx.stream(_inference_stream)", source)
        self.assertIn("_parakeet.parameters()", source)

    def test_env_example_pins_runtime_safety_defaults(self):
        env = _parse_env_file(ENV_EXAMPLE)

        self.assertEqual(env["VOICE_STT_CHUNK_SECONDS"], "30")
        self.assertEqual(env["VOICE_STT_OVERLAP_SECONDS"], "5")
        self.assertEqual(env["VOICE_STT_CACHE_LIMIT_BYTES"], "536870912")
        self.assertEqual(env["VOICE_STT_RESTART_HEADROOM_BYTES"], "4294967296")

    def test_local_clients_retry_busy_responses_but_fail_on_other_http_errors(self):
        for name in ("ptt-hold.sh", "stt-transcribe"):
            source = (ROOT / name).read_text()
            with self.subTest(name=name):
                self.assertIn("--retry", source)
                self.assertIn("--retry-all-errors", source)
                self.assertIn("--fail-with-body", source)

    def test_push_to_talk_supports_input_pinning_and_level_telemetry(self):
        source = (ROOT / "ptt-hold.sh").read_text()
        self.assertIn("VOICE_STT_INPUT_DEVICE", source)
        self.assertIn("SwitchAudioSource", source)
        self.assertIn('-t input -s "$INPUT_DEVICE"', source)
        self.assertIn("-c -t input", source)
        self.assertIn("rms_dbfs=", source)
        self.assertIn("peak_dbfs=", source)

    def test_readme_documents_health_and_tuning(self):
        source = (ROOT / "README.md").read_text()
        self.assertIn("VOICE_STT_CHUNK_SECONDS", source)
        self.assertIn("restart_threshold_bytes", source)
        self.assertIn("rejected_busy", source)


if __name__ == "__main__":
    unittest.main()
