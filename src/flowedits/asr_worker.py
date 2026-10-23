"""Speech-to-text worker, run as a separate process by audio.transcribe.

Kept out of the server process on purpose: faster-whisper imports PyAV, which bundles its own
FFmpeg libraries that clash with OpenCV's copies when both load into one macOS process.
Input is a 16 kHz mono 16-bit WAV (decoded here with the standard library, so PyAV's decoder is
never used). Output is JSON lines on stdout: first {"language", "probability"}, then one
{"start", "end", "text"} per segment, so the parent can report progress while it runs.

    python -m flowedits.asr_worker <wav> <model> [language]
"""

from __future__ import annotations

import json
import sys
import wave

import numpy as np


def main(argv: list[str]) -> int:
    wav_path, model = argv[0], argv[1]
    language = argv[2] if len(argv) > 2 and argv[2] else None
    with wave.open(wav_path, "rb") as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise SystemExit("expected 16 kHz mono 16-bit WAV")
        audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0

    from faster_whisper import WhisperModel

    whisper = WhisperModel(model, device="cpu", compute_type="int8")
    segments, info = whisper.transcribe(audio, language=language, vad_filter=True, beam_size=5)
    print(json.dumps({"language": info.language, "probability": info.language_probability}), flush=True)
    for seg in segments:  # a generator: transcription happens while iterating
        print(json.dumps({"start": seg.start, "end": seg.end, "text": seg.text.strip()}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
