"""Extract the audio/voice track of a video and turn speech into text the model can read.

Most LLMs (Claude included) can't listen to audio through MCP, so the useful hand-off is a
transcript: speech-to-text runs locally with faster-whisper (no API key; the model is downloaded
once into the Hugging Face cache on first use). The audio file itself is also written, and can be
attached to the reply for clients whose models accept audio.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from . import media
from .paths import clean_path, resolve_media_path, unique_beside
from .workspace import ProjectError, parse_time

MODELS = ("tiny", "base", "small", "medium", "large-v3", "turbo")
MAX_INLINE_SEGMENTS = 400
MAX_INLINE_AUDIO_BYTES = 10_000_000

def _srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def transcribe(wav_path: Path, model: str, language: str | None, offset: float, duration: float, job=None,
               lo: float = 0.3, hi: float = 1.0, *, word_timestamps: bool = False, initial_prompt: str | None = None,
               vad_filter: bool = True) -> dict:
    """Run the whisper worker process on a 16 kHz mono WAV; segment (and word) times are shifted by `offset`.

    Progress is reported in [lo, hi] of the job. With word_timestamps each segment carries
    "words": [{"w", "start", "end", "p"}].
    """
    if job:
        job.update(lo, f"transcribing with whisper-{model} (first use downloads the model)")
    options = {"word_timestamps": word_timestamps, "initial_prompt": initial_prompt, "vad_filter": vad_filter}
    cmd = [sys.executable, "-m", "flowedits.asr_worker", str(wav_path), model, language or "", json.dumps(options)]
    meta, out = {}, []
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err, text=True)
        try:
            for line in proc.stdout:
                item = json.loads(line)
                if "text" not in item:
                    meta = item
                    continue
                seg = {"start": round(offset + item["start"], 2), "end": round(offset + item["end"], 2),
                       "text": item["text"]}
                if "words" in item:
                    seg["words"] = [{"w": w["w"], "start": round(offset + w["start"], 3),
                                     "end": round(offset + w["end"], 3), "p": round(w["p"], 3)} for w in item["words"]]
                out.append(seg)
                if job and duration > 0:
                    job.update(lo + (hi - lo) * min(1.0, item["end"] / duration),
                               f"transcribing: {item['end']:.0f}/{duration:.0f}s")
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        if proc.wait() != 0:
            err.seek(0)
            raise ProjectError(f"speech-to-text failed: {err.read().decode(errors='replace')[-1500:]}")
    return {"language": meta.get("language"), "language_probability": round(meta.get("probability") or 0, 3),
            "segments": out}


def extract_audio(media_path: str, start_time=None, end_time=None, voice_only: bool = True,
                  audio_format: str = "mp3", transcribe_speech: bool = True, model: str = "base",
                  language: str | None = None, output_path: str | None = None, include_audio: bool = False,
                  job=None) -> tuple[dict, bytes | None]:
    ext = "." + audio_format.lower().lstrip(".")
    if ext not in media.AUDIO_CODECS:
        raise ProjectError(f"audio_format must be one of {', '.join(e[1:] for e in media.AUDIO_CODECS)}")
    if model not in MODELS:
        raise ProjectError(f"model must be one of {', '.join(MODELS)}")
    src = resolve_media_path(media_path, "media")
    info = media.probe_audio(src)
    if not info["has_audio"]:
        raise ProjectError(f"{src.name} has no audio track")
    start, end = parse_time(start_time), parse_time(end_time)
    if end is not None and end <= (start or 0):
        raise ProjectError("end_time must be after start_time")
    end = min(end, info["duration"]) if end is not None else None
    span = (end if end is not None else info["duration"]) - (start or 0)
    if span <= 0:
        raise ProjectError(f"start_time is past the end ({info['duration']}s)")

    out = Path(clean_path(output_path)).expanduser().resolve() if output_path else \
        unique_beside(src, "_voice" if voice_only else "_audio", ext)
    if output_path and out.suffix.lower() != ext:
        out = out.with_suffix(ext)
    lo = 0.3 if transcribe_speech else 1.0
    media.run_ffmpeg_progress(media.audio_args(str(src), out, start=start, end=end, voice_only=voice_only),
                              span, (lambda f: job.update(lo * f, "extracting audio")) if job else None)

    result: dict = {
        "source": str(src),
        "audio_path": str(out),
        "start": start or 0.0,
        "end": round(end if end is not None else info["duration"], 3),
        "duration": round(span, 3),
        "voice_enhanced": voice_only,
    }
    if transcribe_speech:
        with tempfile.TemporaryDirectory(prefix="flowedits-asr-") as tmp:
            wav = Path(tmp) / "speech.wav"
            # Whisper wants 16 kHz mono; feed it the unfiltered track (it handles noise better than filters).
            media.run_ffmpeg(media.audio_args(str(src), wav, start=start, end=end, voice_only=False, mono_16k=True))
            text = transcribe(wav, model, language, start or 0.0, span, job=job, lo=lo)
        segments = text["segments"]
        transcript = " ".join(s["text"] for s in segments).strip()
        txt = out.with_name(out.stem + "_transcript.txt")
        srt = out.with_name(out.stem + ".srt")
        txt.write_text(transcript + "\n")
        srt.write_text("".join(f"{n}\n{_srt_time(s['start'])} --> {_srt_time(s['end'])}\n{s['text']}\n\n"
                               for n, s in enumerate(segments, 1)))
        result.update(
            language=text["language"],
            language_probability=text["language_probability"],
            transcript=transcript or "(no speech detected)",
            segments=segments[:MAX_INLINE_SEGMENTS],
            transcript_path=str(txt),
            subtitles_path=str(srt),
            model=f"whisper-{model}",
        )
        if len(segments) > MAX_INLINE_SEGMENTS:
            result["segments_truncated"] = f"{len(segments)} segments; all of them are in {srt.name}"
    else:
        result["note"] = "Not transcribed. Pass transcribe=true to get the speech as text."

    audio_bytes = None
    if include_audio:
        size = out.stat().st_size
        if size <= MAX_INLINE_AUDIO_BYTES:
            audio_bytes = out.read_bytes()
        else:
            result["audio_not_attached"] = f"{size / 1e6:.1f} MB is too large to attach; use the file at audio_path"
    return result, audio_bytes
