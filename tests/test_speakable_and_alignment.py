from dataclasses import dataclass
import unittest

import speakable
from speechAlignment import assign_speakers


@dataclass(frozen=True)
class Turn:
    start: float
    end: float
    speaker: str


class SpeakableTests(unittest.TestCase):
    def test_strips_code_tables_status_lines_and_emoji(self):
        raw = (
            "<think>internal reasoning</think>\n"
            "## Summary\n\n"
            "| Metric | Value |\n"
            "| --- | --- |\n"
            "| Latency | 120ms |\n\n"
            "PASS tests/test_stt_runtime.py\n"
            "```bash\nbrew install sox\n```\n"
            "The server restarted cleanly ✅. Check [docs](https://example.com) for flags.\n"
        )
        spoken = speakable.to_speech(raw)
        self.assertIn("The server restarted cleanly", spoken)
        self.assertIn("Check docs for flags.", spoken)
        self.assertNotIn("internal reasoning", spoken)
        self.assertNotIn("brew install", spoken)
        self.assertNotIn("PASS", spoken)
        self.assertNotIn("Metric", spoken)
        self.assertNotIn("✅", spoken)

    def test_drops_path_and_url_sentences_and_caps_sentence_count(self):
        text = (
            "First sentence here. "
            "See /usr/local/bin/script.py for details. "
            "Visit https://example.com/status now. "
            "Second sentence here. "
            "Third sentence here."
        )
        spoken = speakable.to_speech(text, max_sentences=2)
        self.assertEqual(spoken, "First sentence here. Second sentence here.")

    def test_empty_input_returns_empty_string(self):
        self.assertEqual(speakable.to_speech(""), "")


class SpeechAlignmentTests(unittest.TestCase):
    def test_assign_speakers_picks_greatest_overlap_and_handles_points(self):
        turns = [
            Turn(start=0.0, end=1.0, speaker="SPEAKER_00"),
            Turn(start=1.0, end=2.5, speaker="SPEAKER_01"),
        ]
        words = [
            {"word": "hello", "start": 0.1, "end": 0.6},
            {"word": "boundary", "start": 0.8, "end": 1.6},
            {"word": "instant", "start": 2.0, "end": 2.0},
            {"word": "outside", "start": 3.0, "end": 3.5},
        ]
        assigned = assign_speakers(words, turns)
        self.assertEqual(
            [item["speaker"] for item in assigned],
            ["SPEAKER_00", "SPEAKER_01", "SPEAKER_01", None],
        )


if __name__ == "__main__":
    unittest.main()
