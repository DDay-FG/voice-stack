#!/usr/bin/env python3
"""Live latency check for the running voice service. It plays real speech through the default output.

    .venv-tts/bin/python tests/liveTtsLatency.py            # five replies of different lengths
    .venv-tts/bin/python tests/liveTtsLatency.py --rounds 3

For each reply it reports:
  command_ms      how long the `voiceout` command took to hand the text over and return
  synth_first_ms  service received the text -> first piece synthesized
  first_audio_ms  service received the text -> first samples handed to the output device
The device's own delay (output_latency_ms, plus Bluetooth transport for wireless) comes after that.
"""
import argparse
import json
import pathlib
import statistics
import subprocess
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
HEALTH = "http://127.0.0.1:8991/health"
REPLIES = [
    "Done.",
    "Which folder should I save the copy in?",
    "Done. The legend is now below the chart.",
    "I moved the legend below the chart and switched it to a bar chart, as you asked.",
    "I moved the legend below the chart, switched it to a bar chart, and matched the colours "
    "to the title slide. Tell me if you want the gridlines removed.",
]


def health():
    with urllib.request.urlopen(HEALTH, timeout=3) as response:
        return json.loads(response.read())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=1)
    rounds = parser.parse_args().rounds
    before = health()
    rows = []
    for _ in range(rounds):
        for text in REPLIES:
            spoken = health()["spoken"]
            started = time.perf_counter()
            subprocess.run([str(ROOT / "voiceout"), text], check=True)
            command_ms = (time.perf_counter() - started) * 1000
            while (state := health())["spoken"] == spoken or state["last"]["first_audio_ms"] is None:
                time.sleep(0.02)
            last = state["last"]
            rows.append((len(text), last["pieces"], command_ms, last["synth_first_ms"], last["first_audio_ms"]))
            print(f"chars={len(text):3d} pieces={last['pieces']} command_ms={command_ms:5.1f} "
                  f"synth_first_ms={last['synth_first_ms']:4d} first_audio_ms={last['first_audio_ms']:4d}")
            time.sleep(last["audio_s"] + 2.5)      # let it finish and let the device close
    after = health()
    print(f"\nreplies={len(rows)} device={after['last']['device']!r} "
          f"output_latency_ms={after['last']['output_latency_ms']} "
          f"underflows={after['underflows'] - before['underflows']}")
    for name, column in (("command_ms", 2), ("synth_first_ms", 3), ("first_audio_ms", 4)):
        values = [row[column] for row in rows]
        print(f"{name:15s} median={statistics.median(values):5.0f} min={min(values):5.0f} max={max(values):5.0f}")


if __name__ == "__main__":
    main()
