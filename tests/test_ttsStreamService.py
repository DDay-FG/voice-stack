"""Tests for ttsStreamService: how text is cut into pieces, and the HTTP contract.

These run without the voice model and without audio output:
    .venv-tts/bin/python -m unittest tests.test_ttsStreamService -v
"""
import json
import threading
import unittest
import urllib.error
import urllib.request

import ttsStreamService as svc


class SplitForSpeech(unittest.TestCase):
    def test_empty_text_gives_no_pieces(self):
        self.assertEqual(svc.split_for_speech(""), [])
        self.assertEqual(svc.split_for_speech("  \n\t "), [])

    def test_one_short_sentence_stays_whole(self):
        self.assertEqual(svc.split_for_speech("Done."), ["Done."])

    def test_each_sentence_is_one_piece_in_order(self):
        text = "Done. The legend is now below the chart. Do you want gridlines?"
        self.assertEqual(
            svc.split_for_speech(text),
            ["Done.", "The legend is now below the chart.", "Do you want gridlines?"],
        )

    def test_line_breaks_and_extra_spaces_are_flattened(self):
        self.assertEqual(svc.split_for_speech("Done.\n\n  Saved   it."), ["Done.", "Saved it."])

    def test_long_first_sentence_is_cut_at_its_first_clause_mark(self):
        text = ("I moved the legend below the chart, switched it to a bar chart, "
                "and matched the colours to the title slide.")
        self.assertGreater(len(text), svc.FIRST_PIECE_MAX_CHARS)
        pieces = svc.split_for_speech(text)
        self.assertEqual(pieces[0], "I moved the legend below the chart,")
        self.assertEqual(" ".join(pieces), text)

    def test_long_first_sentence_without_a_clause_mark_stays_whole(self):
        text = ("I moved the legend below the chart and switched it to a bar chart "
                "and matched the colours to the title slide.")
        self.assertEqual(svc.split_for_speech(text), [text])

    def test_commas_and_colons_inside_numbers_are_not_cut_points(self):
        text = ("I moved 1,000 files at 3:30 this afternoon into the archive folder "
                "and left the rest in place.")
        self.assertGreater(len(text), svc.FIRST_PIECE_MAX_CHARS)
        self.assertEqual(svc.split_for_speech(text), [text])

    def test_only_the_first_sentence_is_ever_cut_at_a_clause_mark(self):
        second = ("I moved the legend below the chart, switched it to a bar chart, "
                  "and matched the colours to the title slide.")
        self.assertEqual(svc.split_for_speech("Done. " + second), ["Done.", second])

    def test_no_words_are_lost(self):
        text = ("First, the long opening sentence that runs past the limit for one piece, with marks. "
                "Second sentence! Third one? Fourth.")
        self.assertEqual(" ".join(svc.split_for_speech(text)), text)


class HttpContract(unittest.TestCase):
    def setUp(self):
        self.spoken = []
        self.stops = []
        self.server = svc.make_server(
            port=0,
            on_speak=self.spoken.append,
            on_stop=lambda: self.stops.append(True),
            health=lambda: {"ok": True},
        )
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def call(self, method, path, body=None, headers=None):
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=body, method=method, headers=headers or {})
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            with error:
                return error.code, json.loads(error.read())

    def test_plain_text_body_is_spoken_exactly(self):
        status, reply = self.call("POST", "/speak", "It's \"done\" – $5 `ok`".encode(),
                                  {"Content-Type": "text/plain; charset=utf-8"})
        self.assertEqual(status, 202)
        self.assertEqual(self.spoken, ["It's \"done\" – $5 `ok`"])
        self.assertEqual(reply, {"accepted": True})

    def test_json_body_with_text_field_is_spoken(self):
        status, _ = self.call("POST", "/speak", json.dumps({"text": "Hello there."}).encode(),
                              {"Content-Type": "application/json"})
        self.assertEqual(status, 202)
        self.assertEqual(self.spoken, ["Hello there."])

    def test_blank_text_is_refused(self):
        status, _ = self.call("POST", "/speak", b"   \n", {"Content-Type": "text/plain"})
        self.assertEqual(status, 400)
        self.assertEqual(self.spoken, [])

    def test_malformed_json_is_refused(self):
        for body in (b"{not json", b'{"words": "no text field"}', b'{"text": 5}'):
            status, _ = self.call("POST", "/speak", body, {"Content-Type": "application/json"})
            self.assertEqual(status, 400)
        self.assertEqual(self.spoken, [])

    def test_stop_calls_the_stop_action(self):
        status, _ = self.call("POST", "/stop", b"")
        self.assertEqual(status, 200)
        self.assertEqual(self.stops, [True])

    def test_health_reports_state(self):
        self.assertEqual(self.call("GET", "/health"), (200, {"ok": True}))

    def test_unknown_path_is_not_found(self):
        self.assertEqual(self.call("POST", "/elsewhere", b"x")[0], 404)

    def test_requests_sent_by_a_web_page_are_refused(self):
        for header in ({"Origin": "https://example.com"}, {"Sec-Fetch-Site": "cross-site"}):
            status, _ = self.call("POST", "/speak", b"Open the terminal.",
                                  {"Content-Type": "text/plain", **header})
            self.assertEqual(status, 403)
        self.assertEqual(self.spoken, [])

    def test_requests_addressed_to_another_host_name_are_refused(self):
        status, _ = self.call("POST", "/speak", b"Hello.",
                              {"Content-Type": "text/plain", "Host": "evil.example:8991"})
        self.assertEqual(status, 403)
        self.assertEqual(self.spoken, [])


if __name__ == "__main__":
    unittest.main()
