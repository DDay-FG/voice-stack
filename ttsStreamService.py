#!/usr/bin/env python3
"""ttsStreamService.py: warm local Kokoro voice on 127.0.0.1:8991 that plays while it synthesizes.

Run with the pinned environment:  .venv-tts/bin/python ttsStreamService.py

  POST /speak   body is the words to say, as text/plain or as JSON {"text": "..."}.
                Returns 202 at once. Requests are spoken in the order they arrive.
  POST /stop    stops the current speech and drops everything still waiting.
  GET  /health  settings, plus the timing of the last thing spoken.

The text is spoken as given. The first piece is kept short so sound starts early,
and each later sentence is synthesized while the earlier ones play.
The log records lengths and timings only. It never records the words.
"""
import collections
import json
import os
import queue
import re
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = "127.0.0.1"
PORT = int(os.environ.get("VOICE_TTS_PORT", "8991"))
MODEL_ID = os.environ.get("VOICE_TTS_MODEL", "prince-canuma/Kokoro-82M")
VOICE = os.environ.get("VOICE_TTS_VOICE", "bf_emma")
LANG = os.environ.get("VOICE_TTS_LANG", "b")              # 'b' = British English
SPEED = float(os.environ.get("VOICE_TTS_SPEED", "1.0"))
SAMPLE_RATE = 24000                                       # Kokoro's output rate
FIRST_PIECE_MAX_CHARS = 60      # a longer first sentence is cut at its first clause mark
CLOSE_DEVICE_AFTER_SECONDS = 2.0  # the output device is released this long after speech ends

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_END = re.compile(r"(?<=[,;:])\s+")


def split_for_speech(text: str) -> list[str]:
    """Cut text into the pieces that are synthesized one after another.

    Each sentence is one piece. Synthesis time grows with length, so a first
    sentence longer than FIRST_PIECE_MAX_CHARS is cut once, at its first comma,
    semicolon, or colon, and sound starts after the shorter piece.
    """
    sentences = [s for s in _SENTENCE_END.split(" ".join(text.split())) if s]
    if sentences and len(sentences[0]) > FIRST_PIECE_MAX_CHARS:
        sentences[:1] = _CLAUSE_END.split(sentences[0], maxsplit=1)
    return sentences


# ── HTTP ──────────────────────────────────────────────────────────────────────

def make_server(port, on_speak, on_stop, health):
    """Build the loopback HTTP server around three actions: speak(text), stop(), and health()."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):      # request lines stay out of the log
            pass

        def _reply(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _from_local_tool(self):
            # Speech can reach a microphone that an agent listens to, so a web page must
            # never be able to choose the words. Browsers mark their requests with these
            # headers, and a page that rebinds its host name to 127.0.0.1 fails the Host check.
            if self.headers.get("Origin") or self.headers.get("Sec-Fetch-Site"):
                return False
            own_port = self.server.server_address[1]
            return self.headers.get("Host") in (f"127.0.0.1:{own_port}", f"localhost:{own_port}")

        def do_GET(self):
            if not self._from_local_tool():
                return self._reply(403, {"error": "local tools only"})
            if self.path == "/health":
                return self._reply(200, health())
            self._reply(404, {"error": "unknown path"})

        def do_POST(self):
            if not self._from_local_tool():
                return self._reply(403, {"error": "local tools only"})
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.path == "/stop":
                on_stop()
                return self._reply(200, {"stopped": True})
            if self.path != "/speak":
                return self._reply(404, {"error": "unknown path"})
            try:
                text = body.decode("utf-8")
                if self.headers.get_content_type() == "application/json":
                    text = json.loads(text)["text"]
            except (ValueError, KeyError, TypeError):
                return self._reply(400, {"error": "body must be UTF-8 text or JSON with a text field"})
            if not isinstance(text, str) or not text.strip():
                return self._reply(400, {"error": "no text"})
            on_speak(text)
            self._reply(202, {"accepted": True})

    return ThreadingHTTPServer((HOST, port), Handler)


# ── audio output ──────────────────────────────────────────────────────────────

class Player:
    """Plays float32 sample blocks through the current default output device.

    The device is opened when speech starts and released shortly after it ends,
    so each reply goes to whatever output is the default at that moment.
    """

    def __init__(self):
        import sounddevice
        self._sd = sounddevice
        self._lock = threading.Lock()
        self._blocks = collections.deque()   # (samples, callable to run when the block starts playing)
        self._offset = 0                     # samples of the first block already played
        self._stream = None
        self._speaking = False               # a reply is being synthesized; keep the device open
        self._last_sound = 0.0
        self.device = None
        self.output_latency_ms = None
        self.underflows = 0                  # times the device ran out of samples mid-speech

    def begin(self):
        """Open the default output device if it is not open."""
        with self._lock:
            self._speaking = True
            if self._stream is None:
                # PortAudio reads the device list once at start-up. Starting it again
                # makes it see the output device that is the default right now.
                self._sd._terminate()
                self._sd._initialize()
                self._stream = self._sd.OutputStream(
                    samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                    latency="low", callback=self._fill)
                self._stream.start()
                self.device = self._sd.query_devices(self._stream.device)["name"]
                self.output_latency_ms = round(self._stream.latency * 1000, 1)

    def play(self, samples, on_start=None):
        with self._lock:
            self._blocks.append((samples, on_start))

    def end(self):
        with self._lock:
            self._speaking = False

    def clear(self):
        with self._lock:
            self._blocks.clear()
            self._offset = 0

    def state(self):
        with self._lock:
            return {"playing": bool(self._blocks), "device_open": self._stream is not None}

    def close_if_idle(self):
        with self._lock:
            idle = time.monotonic() - self._last_sound > CLOSE_DEVICE_AFTER_SECONDS
            if self._stream is not None and not self._speaking and not self._blocks and idle:
                self._stream.stop()
                self._stream.close()
                self._stream = None

    def _fill(self, outdata, frames, time_info, status):
        out = outdata[:, 0]
        filled = 0
        with self._lock:
            if status.output_underflow and self._blocks:
                self.underflows += 1
            while filled < frames and self._blocks:
                samples, on_start = self._blocks[0]
                if self._offset == 0 and on_start is not None:
                    on_start()
                count = min(frames - filled, len(samples) - self._offset)
                out[filled:filled + count] = samples[self._offset:self._offset + count]
                filled += count
                self._offset += count
                if self._offset == len(samples):
                    self._blocks.popleft()
                    self._offset = 0
            if filled:
                self._last_sound = time.monotonic()
        out[filled:] = 0


# ── synthesis ─────────────────────────────────────────────────────────────────

class Voice:
    """Keeps the model loaded and turns queued text into sound, one request at a time.

    One thread loads the model and does all synthesis, because MLX ties its work to a thread.
    """

    def __init__(self):
        self._player = Player()
        self._requests = queue.Queue()
        self._generation = 0                     # raised by stop(); older work is dropped
        self._spoken = 0
        self._last = None
        self._unlogged = None
        self._ready = threading.Event()
        threading.Thread(target=self._work, daemon=True).start()
        threading.Thread(target=self._watch, daemon=True).start()
        self._ready.wait()

    def speak(self, text):
        self._requests.put((self._generation, text, time.monotonic()))

    def stop(self):
        self._generation += 1
        self._player.clear()

    def health(self):
        return {"ok": True, "model": MODEL_ID, "voice": VOICE, "lang": LANG, "speed": SPEED,
                "spoken": self._spoken, "underflows": self._player.underflows,
                **self._player.state(), "last": self._last}

    def _load(self):
        import numpy
        from mlx_audio.tts.utils import load_model
        self._np = numpy
        started = time.monotonic()
        self._model = load_model(MODEL_ID)
        for _ in self._synthesize("Ready."):     # loads the voice and warms the model; not played
            pass
        print(f"[tts] {MODEL_ID} voice={VOICE} ready in {time.monotonic() - started:.1f}s", flush=True)

    def _synthesize(self, piece):
        for segment in self._model.generate(text=piece, voice=VOICE, speed=SPEED, lang_code=LANG):
            if segment.sample_rate != SAMPLE_RATE:
                raise RuntimeError(f"{MODEL_ID} produced {segment.sample_rate} Hz, expected {SAMPLE_RATE}")
            yield self._np.asarray(segment.audio, dtype=self._np.float32).reshape(-1)

    def _work(self):
        try:
            self._load()
            self._ready.set()
            while True:
                generation, text, received = self._requests.get()
                if generation == self._generation:
                    self._say(generation, text, received)
        except Exception:
            # A dead worker would leave a service that accepts text and stays silent.
            # Exit instead, so launchd starts a fresh one and the log shows the cause.
            traceback.print_exc()
            os._exit(1)

    def _say(self, generation, text, received):
        pieces = split_for_speech(text)
        record = {"chars": len(text), "pieces": len(pieces), "audio_s": 0.0,
                  "synth_first_ms": None, "first_audio_ms": None}

        def started_playing():
            record["first_audio_ms"] = round((time.monotonic() - received) * 1000)

        opening = threading.Thread(target=self._player.begin)   # the device opens while the first piece synthesizes
        opening.start()
        try:
            for piece in pieces:
                for samples in self._synthesize(piece):
                    if generation != self._generation:
                        return
                    record["audio_s"] = round(record["audio_s"] + len(samples) / SAMPLE_RATE, 2)
                    if record["synth_first_ms"] is None:
                        record["synth_first_ms"] = round((time.monotonic() - received) * 1000)
                        opening.join()
                        self._player.play(samples, started_playing)
                    else:
                        self._player.play(samples)
        finally:
            opening.join()
            self._player.end()
        record["device"] = self._player.device
        record["output_latency_ms"] = self._player.output_latency_ms
        self._spoken += 1
        self._last = self._unlogged = record

    def _watch(self):
        while True:
            time.sleep(0.25)
            self._player.close_if_idle()
            record = self._unlogged
            if record is not None and record["first_audio_ms"] is not None:
                self._unlogged = None
                print(f"[speak] chars={record['chars']} pieces={record['pieces']} audio_s={record['audio_s']} "
                      f"synth_first_ms={record['synth_first_ms']} first_audio_ms={record['first_audio_ms']} "
                      f"underflows_total={self._player.underflows} device={record['device']!r}", flush=True)


def main():
    voice = Voice()
    server = make_server(PORT, voice.speak, voice.stop, voice.health)
    print(f"[tts] listening on http://{HOST}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
