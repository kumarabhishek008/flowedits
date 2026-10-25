"""ffmpeg wrappers: probe a video, stream its frames, encode frames back into a video.

Nothing is extracted to disk: decoding and encoding run as ffmpeg pipes of raw BGR frames, so a
10-minute 30 fps video (18,000 frames) costs no more disk than the output file.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


class FFmpegError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def ffmpeg_exe() -> str:
    """System ffmpeg if available, otherwise the static build bundled with imageio-ffmpeg."""
    exe = os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - depends on environment
        raise FFmpegError("ffmpeg not found: install ffmpeg or the imageio-ffmpeg package") from exc


def run_ffmpeg(args: list[str]) -> None:
    cmd = [ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise FFmpegError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.strip()[-2000:]}")


def probe(path: str | Path) -> dict:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FFmpegError(f"video not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FFmpegError(f"could not open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    # `ffmpeg -i` with no output exits non-zero but prints stream info to stderr.
    info = subprocess.run(
        [ffmpeg_exe(), "-nostdin", "-hide_banner", "-i", str(path)], capture_output=True, text=True
    ).stderr
    duration = None
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", info)
    if m:
        duration = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    if not fps:
        m = re.search(r"(\d+(?:\.\d+)?)\s*fps", info)
        fps = float(m.group(1)) if m else 25.0
    if duration is None and fps:
        duration = frame_count / fps

    # Decode one frame for the real (rotation-applied) size; container metadata can disagree.
    first = read_frame_at(path, 0.0)
    if first is None:
        raise FFmpegError(f"could not decode any frame from {path}")
    return {
        "path": str(path),
        "width": int(first.shape[1]),
        "height": int(first.shape[0]),
        "fps": round(fps, 4),
        "frame_count": frame_count,
        "duration": round(duration or 0.0, 3),
        "has_audio": bool(re.search(r"Stream #\S+.*Audio:", info)),
    }


def run_ffmpeg_progress(args: list[str], duration: float, on_progress=None) -> None:
    """run_ffmpeg, reporting the fraction of `duration` encoded so far (for long clip/audio jobs)."""
    cmd = [ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-progress", "pipe:1",
           "-nostats", *args]
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, text=True)
        try:
            for line in proc.stdout:
                if on_progress and line.startswith("out_time_us=") and duration > 0:
                    try:
                        on_progress(min(1.0, int(line.split("=", 1)[1]) / 1e6 / duration))
                    except ValueError:  # "N/A" before the first packet
                        pass
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        if proc.wait() != 0:
            err.seek(0)
            raise FFmpegError(f"ffmpeg failed ({proc.returncode}): {err.read().decode(errors='replace')[-2000:]}")


def probe_audio(path: str | Path) -> dict:
    """Duration and audio presence of any media file (works for audio-only files too)."""
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FFmpegError(f"file not found: {path}")
    info = subprocess.run([ffmpeg_exe(), "-nostdin", "-hide_banner", "-i", str(path)],
                          capture_output=True, text=True).stderr
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", info)
    duration = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0
    audio = re.search(r"Stream #\S+.*Audio:\s*([^\n]*)", info)
    return {
        "path": str(path),
        "duration": round(duration, 3),
        "has_audio": audio is not None,
        "has_video": bool(re.search(r"Stream #\S+.*Video:", info)),
        "audio_stream": audio.group(1).strip()[:120] if audio else None,
    }


def clip_args(src: str, out: Path, start: float, end: float, *, exact: bool, crf: int, preset: str,
              with_audio: bool) -> list[str]:
    """ffmpeg arguments that cut [start, end) of src into out."""
    args = ["-ss", f"{start:.6f}", "-i", src, "-t", f"{end - start:.6f}"]
    if not exact:
        # Stream copy: instant and lossless, but cuts land on the nearest keyframes.
        return args + ["-map", "0:v:0?", "-map", "0:a?", "-c", "copy", "-avoid_negative_ts", "make_zero",
                       str(out)]
    args += ["-map", "0:v:0"] + (["-map", "0:a:0?"] if with_audio else ["-an"])
    return args + _output_args(out.suffix.lower(), crf, preset, with_audio) + [str(out)]


AUDIO_CODECS = {".mp3": ["-c:a", "libmp3lame", "-q:a", "2"], ".m4a": ["-c:a", "aac", "-b:a", "192k"],
                ".wav": ["-c:a", "pcm_s16le"], ".flac": ["-c:a", "flac"], ".ogg": ["-c:a", "libopus", "-b:a", "96k"],
                ".opus": ["-c:a", "libopus", "-b:a", "96k"]}
# Speech band only: removes rumble and hiss. Used to measure loudness and pauses. (No denoiser here:
# afftdn raises the floor of true silence by tens of dB, which hides pauses.)
SPEECH_BAND = "highpass=f=80,lowpass=f=8000"
# Speech band + denoise + loudness normalisation: clearer voice for listening.
VOICE_FILTER = SPEECH_BAND + ",afftdn=nf=-25,loudnorm=I=-16:TP=-1.5:LRA=11"
# Video encode presets shared by every tool that re-encodes (render_video, split_video, apply_cuts).
QUALITY = {"draft": ("veryfast", 23), "standard": ("fast", 18), "high": ("medium", 16)}
KEEP_CONTAINERS = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}


def audio_args(src: str, out: Path, *, start: float | None, end: float | None, voice_only: bool,
               mono_16k: bool = False) -> list[str]:
    args = []
    if start:
        args += ["-ss", f"{start:.6f}"]
    args += ["-i", src]
    if end is not None:
        args += ["-t", f"{end - (start or 0):.6f}"]
    args += ["-vn", "-sn", "-map", "0:a:0"]
    if voice_only:
        args += ["-af", VOICE_FILTER]
    if mono_16k or voice_only:
        args += ["-ac", "1"]
    if mono_16k:
        args += ["-ar", "16000"]
    return args + AUDIO_CODECS[out.suffix.lower()] + [str(out)]


def _audio_window(src: str, start: float | None, end: float | None) -> list[str]:
    args = ["-ss", f"{start:.6f}"] if start else []
    args += ["-i", src]
    if end is not None:
        args += ["-t", f"{end - (start or 0):.6f}"]
    return args + ["-vn", "-sn", "-map", "0:a:0"]


def measure_volume(src: str, *, start: float | None = None, end: float | None = None,
                   audio_filter: str | None = SPEECH_BAND) -> dict:
    """Loudness of the audio after `audio_filter` (default: the speech band).

    integrated_lufs is EBU R128 gated loudness: silence doesn't drag it down, so it describes how
    loud the *speech* is however many pauses there are. mean_db / max_db come from volumedetect.
    """
    chain = "volumedetect,ebur128=framelog=quiet"
    af = f"{audio_filter},{chain}" if audio_filter else chain
    proc = subprocess.run([ffmpeg_exe(), "-nostdin", "-hide_banner", *_audio_window(src, start, end), "-af", af,
                           "-f", "null", "-"], capture_output=True, text=True)
    mean = re.search(r"mean_volume:\s*(-?[\d.]+|-inf) dB", proc.stderr)
    peak = re.search(r"max_volume:\s*(-?[\d.]+|-inf) dB", proc.stderr)
    integrated = re.findall(r"I:\s*(-?[\d.]+|-inf) LUFS", proc.stderr)
    if proc.returncode != 0 or not mean:
        raise FFmpegError(f"could not measure loudness: {proc.stderr.strip()[-500:]}")
    num = lambda v: -120.0 if v == "-inf" else float(v)
    return {"mean_db": num(mean.group(1)), "max_db": num(peak.group(1)) if peak else 0.0,
            "integrated_lufs": num(integrated[-1]) if integrated else num(mean.group(1))}


def detect_silences(src: str, *, noise_db: float, min_duration: float, start: float | None = None,
                    end: float | None = None, audio_filter: str | None = SPEECH_BAND) -> list[tuple[float, float]]:
    """Silent stretches (source timeline seconds) quieter than noise_db for at least min_duration."""
    af = f"silencedetect=noise={noise_db:.1f}dB:d={min_duration:.3f}"
    if audio_filter:
        af = f"{audio_filter},{af}"
    proc = subprocess.run([ffmpeg_exe(), "-nostdin", "-hide_banner", *_audio_window(src, start, end), "-af", af,
                           "-f", "null", "-"], capture_output=True, text=True)
    if proc.returncode != 0:
        raise FFmpegError(f"silence detection failed: {proc.stderr.strip()[-500:]}")
    offset = start or 0.0
    window_end = (end - offset) if end is not None else float("inf")
    silences, open_at = [], None
    for m in re.finditer(r"silence_(start|end):\s*(-?[\d.]+)", proc.stderr):
        t = max(0.0, float(m.group(2)))
        if m.group(1) == "start":
            open_at = t
        elif open_at is not None:
            silences.append((offset + open_at, offset + t))
            open_at = None
    if open_at is not None:  # silent until the end of the analysed window
        total = window_end if window_end != float("inf") else probe_audio(src)["duration"] - offset
        silences.append((offset + open_at, offset + total))
    return silences


def probe_streams(path: str | Path) -> dict:
    """Codec details needed to re-encode without changing the look/sound: codec, pixel format, colour
    metadata, rotation, frame rate, audio sample rate and channels."""
    info = subprocess.run([ffmpeg_exe(), "-nostdin", "-hide_banner", "-i", str(path)],
                          capture_output=True, text=True).stderr
    out: dict = {"video_codec": None, "pix_fmt": None, "color_range": None, "color_space": None,
                 "color_primaries": None, "color_trc": None, "rotation": 0, "sample_rate": None, "channels": None,
                 "audio_codec": None}
    v = re.search(r"Stream #\S+.*?Video:\s*(\w+)[^,]*,\s*(\w+)(?:\(([^)]*)\))?", info)
    if v:
        out["video_codec"], out["pix_fmt"] = v.group(1), v.group(2)
        parts = [p.strip() for p in (v.group(3) or "").split(",")]
        for p in parts:
            if p in ("tv", "pc"):
                out["color_range"] = p
            elif "/" in p:  # colorspace/primaries/transfer
                cs = [c if c != "unknown" else None for c in p.split("/")]
                out["color_space"], out["color_primaries"], out["color_trc"] = (cs + [None, None])[:3]
            elif p and p not in ("progressive", "top first", "bottom first"):
                out["color_space"] = out["color_space"] or p
    r = re.search(r"rotation of (-?[\d.]+) degrees", info)
    if r:
        out["rotation"] = float(r.group(1))
    a = re.search(r"Stream #\S+.*?Audio:\s*(\w+)[^,]*,\s*(\d+) Hz,\s*([^,]+)", info)
    if a:
        out["audio_codec"], out["sample_rate"] = a.group(1), int(a.group(2))
        layout = a.group(3).strip()
        out["channels"] = {"mono": 1, "stereo": 2, "5.1": 6, "5.1(side)": 6, "7.1": 8}.get(layout) or \
            (int(re.match(r"(\d+)", layout).group(1)) if re.match(r"\d+", layout) else 2)
    return out


def max_frame_gap(path: str | Path) -> float:
    """Longest gap (seconds) between consecutive video frames, read from packet timestamps (no decoding).
    Screen recordings and some VFR footage have multi-second gaps where the picture didn't change."""
    proc = subprocess.run([ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(path),
                           "-map", "0:v:0", "-c", "copy", "-f", "framecrc", "-"], capture_output=True, text=True)
    tb = re.search(r"#tb 0:\s*(\d+)/(\d+)", proc.stdout)
    if not tb:
        return 0.0
    scale = int(tb.group(1)) / int(tb.group(2))
    pts = sorted(int(line.split(",")[2]) for line in proc.stdout.splitlines()
                 if line and not line.startswith("#") and line.count(",") >= 5)
    return max((b - a) * scale for a, b in zip(pts, pts[1:])) if len(pts) > 1 else 0.0


def exact_fps(fps: float):
    """The exact frame rate as a Fraction: 29.97 -> 30000/1001 (NTSC rates), 25 -> 25/1, otherwise the closest
    small fraction. Probes report rounded rates; long videos need the exact one to keep frame times aligned."""
    from fractions import Fraction

    for base in (24, 30, 48, 60, 120, 240):
        ntsc = Fraction(base * 1000, 1001)
        if abs(fps - float(ntsc)) < 0.006:
            return ntsc
    return Fraction(fps).limit_denominator(1001)


def even(n: float) -> int:
    return max(2, int(round(n / 2)) * 2)


class FrameStream:
    """Iterate decoded frames (BGR uint8) of a video as a constant-rate sequence.

    Seeks with `start` (input-side, accurate), resamples to `fps`, scales to exactly `size`.
    Use as a context manager so the ffmpeg process is always cleaned up.
    """

    def __init__(self, src: str | Path, *, fps: float | None = None, size: tuple[int, int] | None = None,
                 start: float | None = None, max_frames: int | None = None, gray: bool = False,
                 threads: int | None = None):
        self.size = size
        self.channels = 1 if gray else 3
        filters = []
        if fps:
            filters.append(f"fps={fps}")
        if size:
            filters.append(f"scale={size[0]}:{size[1]}:flags=area")
        args = [ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error"]
        if threads:
            # Several streams decode in parallel during detection; cap each so they don't oversubscribe.
            args += ["-threads", str(threads), "-filter_threads", "1"]
        if start and start > 0:
            args += ["-ss", f"{start:.6f}"]
        args += ["-i", str(src), "-an", "-sn", "-map", "0:v:0"]
        if filters:
            args += ["-vf", ",".join(filters)]
        if max_frames:
            args += ["-frames:v", str(int(max_frames))]
        # Gray output (detection) is a third of the bytes and skips a colour conversion per frame.
        args += ["-f", "rawvideo", "-pix_fmt", "gray" if gray else "bgr24", "pipe:1"]
        if size is None:
            raise ValueError("FrameStream needs an explicit size")
        self._frame_bytes = size[0] * size[1] * self.channels
        self._stderr = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=self._stderr,
                                      bufsize=self._frame_bytes)

    def read_raw(self) -> bytes | None:
        data = self._proc.stdout.read(self._frame_bytes)
        if len(data) < self._frame_bytes:
            self._finish()
            return None
        return data

    def raw_frames(self) -> Iterator[bytes]:
        while (data := self.read_raw()) is not None:
            yield data

    def __iter__(self) -> Iterator[np.ndarray]:
        w, h = self.size
        shape = (h, w) if self.channels == 1 else (h, w, 3)
        for data in self.raw_frames():
            yield np.frombuffer(data, np.uint8).reshape(shape)

    def _finish(self) -> None:
        rc = self._proc.wait()
        if rc not in (0, None):
            self._stderr.seek(0)
            raise FFmpegError(f"ffmpeg decode failed ({rc}): {self._stderr.read().decode(errors='replace')[-2000:]}")

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.kill()
        self._proc.wait()
        self._proc.stdout.close()
        self._stderr.close()

    def __enter__(self) -> "FrameStream":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def read_frame_at(src: str | Path, t: float, *, size: tuple[int, int] | None = None) -> np.ndarray | None:
    """Single frame at time t (seconds). Size defaults to the decoded size."""
    if size is None:
        # Let ffmpeg pick the size and hand over a PNG; only used for probing.
        args = [ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error"]
        if t > 0:
            args += ["-ss", f"{t:.6f}"]
        args += ["-i", str(src), "-map", "0:v:0", "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1"]
        proc = subprocess.run(args, capture_output=True)
        if proc.returncode != 0 or not proc.stdout:
            return None
        return cv2.imdecode(np.frombuffer(proc.stdout, np.uint8), cv2.IMREAD_COLOR)
    with FrameStream(src, size=size, start=t, max_frames=1) as stream:
        for frame in stream:
            return frame.copy()
    return None


def _output_args(suffix: str, crf: int, preset: str, with_audio: bool) -> list[str]:
    if suffix == ".gif":
        return ["-vf", "split[a][b];[a]palettegen[p];[b][p]paletteuse"]
    if suffix == ".webm":
        args = ["-c:v", "libvpx-vp9", "-crf", str(crf), "-b:v", "0", "-row-mt", "1", "-pix_fmt", "yuv420p"]
        return args + (["-c:a", "libopus"] if with_audio else [])
    # yuv420p needs even dimensions.
    args = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
            "-pix_fmt", "yuv420p"]
    if suffix in (".mp4", ".mov", ".m4v"):
        args += ["-movflags", "+faststart"]
    return args + (["-c:a", "aac", "-b:a", "192k"] if with_audio else [])


def _audio_input(audio_source: str | None, audio_start: float | None, audio_duration: float | None) -> list[str]:
    if not audio_source:
        return []
    args = []
    if audio_start:
        args += ["-ss", f"{audio_start:.6f}"]
    if audio_duration:
        args += ["-t", f"{audio_duration:.6f}"]
    return args + ["-i", audio_source]


class Encoder:
    """Pipe raw BGR frames into ffmpeg and encode them (optionally muxing audio from the source)."""

    def __init__(self, output: Path, *, size: tuple[int, int], fps: float, audio_source: str | None = None,
                 audio_start: float | None = None, audio_duration: float | None = None, crf: int = 18,
                 preset: str = "fast"):
        output.parent.mkdir(parents=True, exist_ok=True)
        w, h = size
        args = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "pipe:0"]
        args += _audio_input(audio_source, audio_start, audio_duration)
        args += ["-map", "0:v:0"] + (["-map", "1:a:0?"] if audio_source else [])
        args += _output_args(output.suffix.lower(), crf, preset, bool(audio_source))
        if audio_source:
            args += ["-shortest"]
        args.append(str(output))
        self._stderr = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._stderr,
                                      bufsize=w * h * 3)

    def _error(self, prefix: str) -> FFmpegError:
        self._proc.wait()
        self._stderr.seek(0)
        return FFmpegError(f"{prefix}: {self._stderr.read().decode(errors='replace')[-2000:]}")

    def write(self, frame: bytes | np.ndarray) -> None:
        try:
            self._proc.stdin.write(frame if isinstance(frame, (bytes, bytearray, memoryview)) else
                                   np.ascontiguousarray(frame).data)
        except BrokenPipeError:
            raise self._error("ffmpeg encoder stopped") from None

    def close(self) -> None:
        try:
            self._proc.stdin.close()
        except BrokenPipeError:
            pass
        if self._proc.wait() != 0:
            raise self._error("ffmpeg encode failed")
        self._stderr.close()

    def abort(self) -> None:
        if self._proc.poll() is None:
            self._proc.kill()
        self._proc.wait()
        self._stderr.close()


def assemble_video(
    frame_paths: list[Path],
    output: Path,
    *,
    fps: float,
    audio_source: str | None = None,
    audio_start: float | None = None,
    audio_duration: float | None = None,
    crf: int = 18,
    preset: str = "medium",
) -> Path:
    """Join an ordered list of image files into a video (used to build inputs, e.g. in tests)."""
    if not frame_paths:
        raise FFmpegError("no frames to assemble")
    ext = frame_paths[0].suffix
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="flowedits-assemble-") as tmp:
        tmp_dir = Path(tmp)
        # ffmpeg's image2 demuxer needs one contiguous numbered sequence.
        for n, src in enumerate(frame_paths):
            link = tmp_dir / f"seq_{n:06d}{ext}"
            try:
                link.symlink_to(src.resolve())
            except OSError:
                shutil.copyfile(src, link)
        args = ["-framerate", f"{fps}", "-start_number", "0", "-i", str(tmp_dir / f"seq_%06d{ext}")]
        args += _audio_input(audio_source, audio_start, audio_duration)
        if audio_source:
            args += ["-map", "0:v:0", "-map", "1:a:0?"]
        args += _output_args(output.suffix.lower(), crf, preset, bool(audio_source))
        if audio_source:
            args += ["-shortest"]
        run_ffmpeg(args + [str(output)])
    return output
