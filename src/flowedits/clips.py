"""Cut one video into several separate clips by time ranges."""

from __future__ import annotations

import os
import re
from pathlib import Path

from . import media
from .paths import clean_path, resolve_media_path
from .workspace import ProjectError, parse_time

KEEP_CONTAINERS = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}
_RANGE_SPLIT = re.compile(r"\s*(?:-|–|—|\bto\b|→)\s*")
QUALITY = {"draft": ("veryfast", 23), "standard": ("fast", 18), "high": ("medium", 16)}


def _end_value(value):
    return None if value is None or str(value).strip().lower() in ("", "end", "null", "none") else value


def parse_time_frames(time_frames, duration: float) -> list[tuple[float, float]]:
    """Accepts any of:
        "0:00-0:30, 0:30-1:10, 1:10-end"
        ["0:00-0:30", "1:00 to 1:20"]
        [[0, 30], ["1:00", "1:20"], [600, null]]
        [{"start": 0, "end": 30}, {"start": "1:00", "end": "end"}]
    Times use the parse_time formats; an empty/"end" end means the end of the video.
    """
    if time_frames is None or time_frames == "" or time_frames == []:
        raise ProjectError("time_frames is empty; give at least one start-end range, e.g. ['0:00-0:30']")
    items = [p for p in re.split(r"[,;\n]", time_frames) if p.strip()] if isinstance(time_frames, str) else \
        list(time_frames)

    ranges = []
    for n, item in enumerate(items, 1):
        if isinstance(item, dict):
            start, end = item.get("start", item.get("from")), item.get("end", item.get("to"))
        elif isinstance(item, (list, tuple)):
            if len(item) != 2:
                raise ProjectError(f"time frame {n} ({item!r}) needs exactly [start, end]")
            start, end = item
        else:
            parts = _RANGE_SPLIT.split(str(item).strip(), maxsplit=1)
            if len(parts) != 2:
                raise ProjectError(f"time frame {n} ({item!r}) must look like 'start-end', e.g. '1:05-1:30'")
            start, end = parts
        s = parse_time(start) or 0.0
        e = parse_time(_end_value(end))
        e = duration if e is None else min(e, duration)
        if s >= duration:
            raise ProjectError(f"time frame {n} starts at {s:g}s, after the end of the video ({duration:g}s)")
        if e <= s:
            raise ProjectError(f"time frame {n} ends ({e:g}s) before it starts ({s:g}s)")
        ranges.append((s, e))
    return ranges


def _stamp(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m):02d}m{s:04.1f}s".replace(".", "_") if s % 1 else f"{int(m):02d}m{int(s):02d}s"


def _new_folder(base: Path) -> Path:
    """<name>_clips, or _clips_2, _clips_3... so earlier results are never overwritten."""
    candidate, n = base, 2
    while candidate.exists() and any(candidate.iterdir()):
        candidate, n = base.with_name(f"{base.name}_{n}"), n + 1
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def split_by_time(video_path: str, time_frames, output_dir: str | None = None, mode: str = "exact",
                  quality: str = "standard", keep_audio: bool = True, job=None) -> dict:
    if mode not in ("exact", "fast"):
        raise ProjectError("mode must be 'exact' (frame-accurate, re-encoded) or 'fast' (instant, keyframe cuts)")
    if quality not in QUALITY:
        raise ProjectError(f"quality must be one of {', '.join(QUALITY)}")
    src = resolve_media_path(video_path, "video")
    info = media.probe_audio(src)
    if not info["has_video"]:
        raise ProjectError(f"{src} has no video stream")
    ranges = parse_time_frames(time_frames, info["duration"])

    if output_dir:
        folder = Path(clean_path(output_dir)).expanduser().resolve()
        folder.mkdir(parents=True, exist_ok=True)
    else:
        parent = src.parent if os.access(src.parent, os.W_OK) else Path.home() / "Movies"
        folder = _new_folder(parent / f"{src.stem}_clips")
    ext = src.suffix.lower() if src.suffix.lower() in KEEP_CONTAINERS else ".mp4"
    preset, crf = QUALITY[quality]
    total = sum(e - s for s, e in ranges)
    done = 0.0

    clips = []
    for n, (start, end) in enumerate(ranges, 1):
        out = folder / f"{src.stem}_part{n:02d}_{_stamp(start)}-{_stamp(end)}{ext}"
        tmp = out.with_name(f".{out.stem}.flowedits-tmp{ext}")

        def progress(fraction, n=n, start=start, end=end):
            if job:
                job.update((done + fraction * (end - start)) / total, f"clip {n}/{len(ranges)}")

        try:
            media.run_ffmpeg_progress(
                media.clip_args(str(src), tmp, start, end, exact=mode == "exact", crf=crf, preset=preset,
                                with_audio=keep_audio and info["has_audio"]),
                end - start, progress)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        os.replace(tmp, out)
        done += end - start
        clips.append({"part": n, "start": round(start, 3), "end": round(end, 3),
                      "duration": round(end - start, 3), "path": str(out)})

    result = {
        "source": str(src),
        "output_dir": str(folder),
        "clips": clips,
        "mode": mode,
        "next_steps": "Each clip is a separate video file. Open one with open_video to edit it, or extract_audio "
                      "to get its speech as text.",
    }
    if mode == "fast":
        result["note"] = "fast mode copies the streams: cuts snap to the nearest keyframes (can be off by up to ~2s)."
    return result
