"""Remove pauses and speech fumbles: analyze_cuts (plan, nothing rendered) then apply_cuts (render).

analyze_cuts transcribes with word timestamps (the shared Whisper worker, VAD off, disfluency
prompt so fillers are written down), finds silences in the audio itself (silencedetect relative to
the speech's measured loudness), and plans cuts with cuts.py. The plan is saved next to the video
as <name>_cutplan.json so the user can review it before anything changes.

apply_cuts renders the kept segments in chunks: each chunk is one small ffmpeg filter graph
(trim/atrim + concat, frame-accurate, short fades at every join) written with lossless PCM audio;
the chunks are then joined with the concat demuxer (video copied, audio encoded once). Memory and
filter-graph size stay flat however long the video is, and every chunk's audio is trimmed to its
exact video length so sound and picture can't drift apart across joins.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from . import audio, clips, cuts, media
from .media import KEEP_CONTAINERS, QUALITY
from .paths import clean_path, replace_with_backup, resolve_media_path, tmp_beside, unique_beside
from .workspace import ProjectError, parse_time

PLAN_MARKER = "flowedits_cutplan"
MAX_LISTED_CUTS = 60
MAX_INLINE_WORDS = 300
CHUNK_MAX_SEGMENTS = 24
CHUNK_MAX_SECONDS = 90.0


# ---- analyze ---------------------------------------------------------------------


def _silence_threshold(loudness_lufs: float) -> float:
    """20 dB below the speech's loudness (about -35 to -45 dB for normal recordings), within [-55, -25]."""
    return max(-55.0, min(-25.0, loudness_lufs - 20.0))


def _plan_path_for(src: Path) -> Path:
    """<name>_cutplan.json next to the video; replaces an earlier flowedits plan, never another file."""
    candidate = unique_beside(src, "_cutplan", ".json")
    first = candidate.with_name(f"{src.stem}_cutplan.json")
    if first.exists() and first != candidate:
        try:
            if PLAN_MARKER in json.loads(first.read_text()):
                return first
        except (OSError, ValueError):
            pass
    return candidate


def _summary(cut_list: list[dict], duration: float) -> dict:
    removed = sum(c["duration"] for c in cut_list)
    counts: dict[str, int] = {}
    for c in cut_list:
        counts[c["type"]] = counts.get(c["type"], 0) + 1
    return {
        "original_duration": round(duration, 3),
        "estimated_new_duration": round(duration - removed, 3),
        "total_removed": round(removed, 3),
        "cut_count": len(cut_list),
        "counts_by_type": counts,
    }


def _cuts_for_chat(cut_list: list[dict]) -> dict:
    """Every cut if there are few; otherwise pauses as one summary line and every fumble in full."""
    if len(cut_list) <= MAX_LISTED_CUTS:
        return {"cuts": cut_list}
    pauses = [c for c in cut_list if c["type"] == "pause"]
    return {
        "pauses_summary": (f"{len(pauses)} pause cuts removing {sum(c['duration'] for c in pauses):.1f}s in total, "
                           f"longest {max(c['duration'] for c in pauses):.1f}s (each one is listed in the plan file)"
                           if pauses else "no pause cuts"),
        "cuts": [c for c in cut_list if c["type"] != "pause"],
    }


def analyze_cuts(media_path: str, min_pause_seconds: float = 0.6, keep_padding_seconds: float = 0.15,
                 max_kept_pause_seconds: float = 0.35, detect_fumbles: bool = True,
                 fumble_sensitivity: str = "normal", remove_fillers: bool = True, language: str | None = None,
                 model: str = "small", start_time=None, end_time=None, job=None) -> dict:
    if model not in audio.MODELS:
        raise ProjectError(f"model must be one of {', '.join(audio.MODELS)}")
    if fumble_sensitivity not in cuts.SENSITIVITY:
        raise ProjectError(f"fumble_sensitivity must be one of {', '.join(cuts.SENSITIVITY)}")
    if min_pause_seconds <= 0 or keep_padding_seconds < 0 or max_kept_pause_seconds < 0:
        raise ProjectError("min_pause_seconds must be > 0; padding and kept pause must be >= 0")
    src = resolve_media_path(media_path, "video")
    info = media.probe(src)
    if not info["has_audio"]:
        raise ProjectError(f"{src.name} has no audio track, so there is no speech to tighten")
    duration = info["duration"]
    start, end = parse_time(start_time) or 0.0, parse_time(end_time)
    end = min(end, duration) if end is not None else duration
    if end <= start:
        raise ProjectError(f"nothing to analyze between {start}s and {end}s (the video is {duration}s)")
    span = end - start

    def step(fraction: float, message: str) -> None:
        if job:
            job.update(fraction, message)

    with tempfile.TemporaryDirectory(prefix="flowedits-cuts-") as tmp:
        wav = Path(tmp) / "speech.wav"
        step(0.01, "extracting audio")
        media.run_ffmpeg(media.audio_args(str(src), wav, start=start or None, end=end, voice_only=False,
                                          mono_16k=True))
        step(0.04, "measuring loudness and silences")
        loudness = media.measure_volume(str(src), start=start or None, end=end)
        threshold = _silence_threshold(loudness["integrated_lufs"])
        silences = media.detect_silences(str(src), noise_db=threshold, min_duration=0.15, start=start or None,
                                         end=end)
        # VAD off keeps pauses visible to Whisper; the prompt makes it write down fillers it would skip.
        text = audio.transcribe(wav, model, language, start, span, job=job, lo=0.08, hi=0.95,
                                word_timestamps=True, initial_prompt=cuts.DISFLUENCY_PROMPT, vad_filter=False)
    words = [w for seg in text["segments"] for w in seg.get("words", []) if w["w"].strip()
             and w["end"] > w["start"]]
    words = cuts.align_words_to_silence(words, silences)

    step(0.96, "planning cuts")
    fps = float(media.exact_fps(info["fps"]))
    cut_list = cuts.plan_cuts(words, silences, fps=fps, window=(start, end), min_pause=min_pause_seconds,
                              keep_padding=keep_padding_seconds, max_kept_pause=max_kept_pause_seconds,
                              detect_fumbles=detect_fumbles, sensitivity=fumble_sensitivity,
                              remove_fillers=remove_fillers)
    summary = _summary(cut_list, duration)
    stat = src.stat()
    plan = {
        PLAN_MARKER: 1,
        "created_at": time.time(),
        "source": str(src),
        "source_size": stat.st_size,
        "source_mtime": stat.st_mtime,
        "duration": duration,
        "fps": fps,
        "window": [start, end],
        "settings": {"min_pause_seconds": min_pause_seconds, "keep_padding_seconds": keep_padding_seconds,
                     "max_kept_pause_seconds": max_kept_pause_seconds, "detect_fumbles": detect_fumbles,
                     "fumble_sensitivity": fumble_sensitivity, "remove_fillers": remove_fillers,
                     "model": f"whisper-{model}"},
        "language": text["language"],
        "loudness_lufs": loudness["integrated_lufs"],
        "silence_threshold_db": threshold,
        **summary,
        "cuts": cut_list,
        "words": words,
        "outputs": [],
    }
    plan_path = _plan_path_for(src)
    plan_path.write_text(json.dumps(plan, indent=1))

    reply = {
        "source": str(src),
        "plan_path": str(plan_path),
        **summary,
        **_cuts_for_chat(cut_list),
        "language": text["language"],
        "transcript": " ".join(w["w"] for w in words),
        "silence_threshold_db": threshold,
    }
    if len(words) <= MAX_INLINE_WORDS:
        reply["words"] = [{"w": w["w"], "start": w["start"], "end": w["end"]} for w in words]
    else:
        reply["words_note"] = f"{len(words)} words with timestamps are in the plan file (words)"
    reply["next_steps"] = (
        "You can't hear the video: decide from this list. Show the user the cuts grouped by type, with each "
        "removed text and its context (pauses can be summarised as a count and total). Ask which to keep. Then "
        "call apply_cuts(plan_path=..., exclude_cut_ids=[ids to keep], extra_cuts=[extra ranges]) to render."
    )
    return reply


# ---- apply -------------------------------------------------------------------------


def _load_plan(media_path: str | None, plan_path: str | None) -> tuple[Path, dict | None]:
    if plan_path:
        p = Path(clean_path(plan_path)).expanduser()
        if not p.is_file():
            raise ProjectError(f"plan not found: {p}")
        plan = json.loads(p.read_text())
        if PLAN_MARKER not in plan:
            raise ProjectError(f"{p} is not a flowedits cut plan")
        plan["_path"] = str(p)
        src = Path(plan["source"])
        if media_path and resolve_media_path(media_path, "video") not in (src, Path(plan.get("user_path", src))):
            raise ProjectError(f"the plan was made for {plan.get('user_path', src)}, not {media_path}")
        return src, plan
    if not media_path:
        raise ProjectError("give media_path or plan_path (the plan_path returned by analyze_cuts)")
    src = resolve_media_path(media_path, "video")
    default = src.with_name(f"{src.stem}_cutplan.json")
    if default.is_file():
        plan = json.loads(default.read_text())
        if PLAN_MARKER in plan and Path(plan.get("user_path", plan["source"])) == src:
            plan["_path"] = str(default)
            return Path(plan["source"]), plan
    return src, None


def _check_unchanged(src: Path, plan: dict) -> None:
    stat = src.stat()
    if stat.st_size != plan.get("source_size") or abs(stat.st_mtime - plan.get("source_mtime", 0)) > 1:
        raise ProjectError(f"{src.name} changed after it was analysed; run analyze_cuts again")


def _video_codec_args(streams: dict, quality: str) -> list[str]:
    preset, crf = QUALITY[quality]
    hevc = streams.get("video_codec") in ("hevc", "h265")
    pix = streams.get("pix_fmt") or "yuv420p"
    if hevc:
        if pix not in ("yuv420p", "yuv420p10le", "yuv422p10le"):
            pix = "yuv420p10le" if "10" in pix else "yuv420p"
        args = ["-c:v", "libx265", "-preset", preset, "-crf", str(crf + 4), "-x265-params", "log-level=error"]
    else:
        if pix not in ("yuv420p", "yuv420p10le", "yuv422p", "yuv422p10le"):
            pix = "yuv420p"
        args = ["-c:v", "libx264", "-preset", preset, "-crf", str(crf)]
    args += ["-pix_fmt", pix]
    for key, flag in (("color_range", "-color_range"), ("color_space", "-colorspace"),
                      ("color_primaries", "-color_primaries"), ("color_trc", "-color_trc")):
        if streams.get(key):
            args += [flag, streams[key]]
    return args


def _chunks(segments: list[tuple[float, float]]) -> list[list[int]]:
    """Group consecutive kept segments: <= 24 per chunk and <= 90 s of source per chunk."""
    groups, current = [], []
    for k, (a, b) in enumerate(segments):
        if current and (len(current) >= CHUNK_MAX_SEGMENTS or b - segments[current[0]][0] > CHUNK_MAX_SECONDS):
            groups.append(current)
            current = []
        current.append(k)
    if current:
        groups.append(current)
    return groups


def _frame_bounds(segments: list[tuple[float, float]], fps: Fraction) -> list[tuple[int, int]]:
    """Kept segments as source frame numbers [k0, k1) on the constant-rate grid."""
    return [(round(a * fps), round(b * fps)) for a, b in segments]


def _chunk_graph(bounds, ids, fps: Fraction, sample_rate: int, fade: float) -> tuple[str, int]:
    """Filter graph for one chunk. Returns (graph, video frames).

    Frames are selected by NUMBER, not time: the input keeps its absolute timestamps (-copyts) and
    the fps filter's output time base is exactly 1/fps, so a frame's pts *is* its frame number and
    trim=start_pts/end_pts is integer arithmetic. Each segment is then padded and capped to exactly
    its frame count, and its audio to exactly the matching sample count (sample counts come from the
    cumulative frame count, so rounding never accumulates across segments or chunks). Audio fades in/out
    at every join to avoid clicks.
    """
    total = len(bounds)
    k_count = len(ids)
    rate = f"{fps.numerator}/{fps.denominator}"
    parts = [f"[0:v]fps={rate},split={k_count}" + "".join(f"[iv{n}]" for n in range(k_count)),
             f"[0:a]aresample={sample_rate},asplit={k_count}" + "".join(f"[ia{n}]" for n in range(k_count))]
    before = sum(k1 - k0 for k0, k1 in bounds[:ids[0]])  # frames already rendered by earlier chunks
    labels, frames = [], 0
    for n, k in enumerate(ids):
        k0, k1 = bounds[k]
        count = k1 - k0
        s0 = round((before + frames) / fps * sample_rate)
        s1 = round((before + frames + count) / fps * sample_rate)
        samples = s1 - s0
        a, b = k0 / fps, k1 / fps
        f = min(fade, float(count / fps) / 3)
        afade = ""
        if f > 0 and k > 0:
            afade += f",afade=t=in:st=0:d={f:.4f}"
        if f > 0 and k < total - 1:
            afade += f",afade=t=out:st={samples / sample_rate - f:.6f}:d={f:.4f}"
        parts.append(f"[iv{n}]trim=start_pts={k0}:end_pts={k1},setpts=PTS-STARTPTS,"
                     f"tpad=stop_mode=clone:stop={count},trim=end_frame={count}[v{n}]")
        parts.append(f"[ia{n}]atrim=start={float(a):.6f}:end={float(b):.6f},asetpts=PTS-STARTPTS,"
                     f"apad=whole_len={samples},atrim=end_sample={samples}{afade}[a{n}]")
        labels.append(f"[v{n}][a{n}]")
        frames += count
    parts.append(f"{''.join(labels)}concat=n={k_count}:v=1:a=1[v][a]")
    return ";".join(parts), frames


def render_segments(src: Path, segments: list[tuple[float, float]], out: Path, *, fps: float, streams: dict,
                    quality: str, fade_ms: float, job=None, lo: float = 0.0, hi: float = 0.95) -> dict:
    rate = media.exact_fps(fps)
    sample_rate = streams.get("sample_rate") or 48000
    channels = streams.get("channels") or 2
    bounds = [(k0, k1) for k0, k1 in _frame_bounds(segments, rate) if k1 > k0]
    groups = _chunks([(k0 / rate, k1 / rate) for k0, k1 in bounds])
    total_len = float(sum(k1 - k0 for k0, k1 in bounds) / rate)
    vargs = _video_codec_args(streams, quality)
    progress = [0.0] * len(groups)
    lock = threading.Lock()
    normalized = False

    with tempfile.TemporaryDirectory(prefix="flowedits-tighten-") as tmp:
        tmp_dir = Path(tmp)
        source = src
        if media.max_frame_gap(src) > 0.5:
            # Long stretches without frames (static screen recordings, some VFR): make a constant-rate
            # copy first so every kept segment has real frames to cut.
            if job:
                job.update(lo, "making a constant-frame-rate copy (the video has long gaps between frames)")
            source = tmp_dir / "cfr.mkv"
            media.run_ffmpeg(["-noautorotate", "-i", str(src), "-map", "0:v:0", "-map", "0:a:0", "-vf",
                              f"fps={rate.numerator}/{rate.denominator}", "-c:v", "libx264", "-preset", "ultrafast",
                              "-crf", "12", "-c:a", "pcm_s24le", str(source)])
            normalized = True

        def render_chunk(g: int) -> tuple[Path, int]:
            ids = groups[g]
            graph, frames = _chunk_graph(bounds, ids, rate, sample_rate, fade_ms / 1000)
            first, last = bounds[ids[0]][0] / rate, bounds[ids[-1]][1] / rate
            seek = max(0.0, float(first) - 0.5)
            path = tmp_dir / f"chunk_{g:04d}.mkv"
            # -copyts: absolute timestamps, so frame numbers match the source. -noautorotate: keep the
            # pixels as stored; the rotation tag is restored on the final file.
            args = ["-noautorotate", "-copyts", "-ss", f"{seek:.6f}", "-t", f"{float(last) - seek + 0.5:.6f}",
                    "-i", str(source), "-filter_complex", graph, "-map", "[v]", "-map", "[a]", *vargs,
                    "-c:a", "pcm_s24le", "-ar", str(sample_rate), "-ac", str(channels), str(path)]
            chunk_len = float(frames / rate)

            def report(f: float) -> None:
                if not job:
                    return
                with lock:
                    progress[g] = min(1.0, f) * chunk_len
                    done = sum(progress)
                job.update(lo + (hi - lo) * done / max(total_len, 1e-6), f"rendering: {done:.0f}/{total_len:.0f}s")

            media.run_ffmpeg_progress(args, chunk_len, report)
            return path, frames

        workers = max(1, min(3, (os.cpu_count() or 4) // 4, len(groups)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rendered = list(pool.map(render_chunk, range(len(groups))))

        listing = tmp_dir / "chunks.txt"
        listing.write_text("".join(f"file '{p.as_posix()}'\n" for p, _ in rendered))
        final = []
        if streams.get("rotation"):
            final += ["-display_rotation", f"{streams['rotation']:g}"]
        final += ["-f", "concat", "-safe", "0", "-i", str(listing), "-map", "0:v", "-map", "0:a", "-c:v", "copy",
                  "-c:a", "aac", "-b:a", "192k", "-ar", str(sample_rate)]
        if streams.get("video_codec") in ("hevc", "h265") and out.suffix.lower() in (".mp4", ".mov", ".m4v"):
            final += ["-tag:v", "hvc1"]  # plays in QuickTime / Photos
        if out.suffix.lower() in (".mp4", ".mov", ".m4v"):
            final += ["-movflags", "+faststart"]
        media.run_ffmpeg(final + [str(out)])
    return {"video_frames": sum(f for _, f in rendered), "fps": f"{rate.numerator}/{rate.denominator}",
            "chunks": len(groups), "constant_rate_copy": normalized}


def stream_durations(path: Path, fps: float) -> dict:
    """Video duration from its frame count and audio duration from decoding it (sync check)."""
    exe = media.ffmpeg_exe()
    v = subprocess.run([exe, "-nostdin", "-hide_banner", "-i", str(path), "-map", "0:v:0", "-c", "copy", "-f", "null",
                        "-"], capture_output=True, text=True).stderr
    a = subprocess.run([exe, "-nostdin", "-hide_banner", "-i", str(path), "-map", "0:a:0", "-f", "null", "-"],
                       capture_output=True, text=True).stderr
    frames = re.findall(r"frame=\s*(\d+)", v)
    times = re.findall(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)", a)
    video = int(frames[-1]) / fps if frames else 0.0
    h, m, s = times[-1] if times else (0, 0, 0)
    audio_len = int(h) * 3600 + int(m) * 60 + float(s)
    return {"video_duration": round(video, 3), "audio_duration": round(audio_len, 3),
            "difference_ms": round(abs(video - audio_len) * 1000, 1),
            "in_sync": abs(video - audio_len) <= 1.0 / fps + 0.011}  # 1 frame + the audio clock's 10 ms resolution


def _write_srt(path: Path, entries: list[dict]) -> None:
    path.write_text("".join(f"{n}\n{audio._srt_time(e['start'])} --> {audio._srt_time(e['end'])}\n{e['text']}\n\n"
                            for n, e in enumerate(entries, 1)))


def apply_cuts(media_path: str | None = None, plan_path: str | None = None, exclude_cut_ids=(), extra_cuts=(),
               only_types=None, audio_crossfade_ms: float = 15, output_path: str | None = None,
               replace_original: bool = False, quality: str = "standard", job=None) -> dict:
    if quality not in QUALITY:
        raise ProjectError(f"quality must be one of {', '.join(QUALITY)}")
    if replace_original and output_path:
        raise ProjectError("pass either output_path or replace_original, not both")
    src, plan = _load_plan(media_path, plan_path)
    user_video = Path(plan.get("user_path", src)) if plan else src
    if plan:
        _check_unchanged(src, plan)
    info = media.probe(src)
    fps, duration = float(media.exact_fps(info["fps"])), info["duration"]
    words = plan["words"] if plan else []

    selected = []
    if plan:
        known = {c["id"] for c in plan["cuts"]}
        unknown = sorted(set(exclude_cut_ids or ()) - known)
        if unknown:
            raise ProjectError(f"unknown cut ids {unknown}; this plan has {plan['cuts'][0]['id'] if plan['cuts'] else 'none'}"
                               f"..{plan['cuts'][-1]['id'] if plan['cuts'] else ''}")
        types = set(only_types or cuts.TYPES)
        bad = types - set(cuts.TYPES)
        if bad:
            raise ProjectError(f"only_types must be among {', '.join(cuts.TYPES)}")
        selected = [c for c in plan["cuts"] if c["id"] not in set(exclude_cut_ids or ()) and c["type"] in types]
    manual = []
    if extra_cuts:
        for a, b in clips.parse_time_frames(extra_cuts, duration):
            # An edge inside a word moves to that word's nearest boundary; words fully inside are removed.
            a, b = cuts.snap_to_words(a, b, words)
            inside = [k for k, w in enumerate(words) if w["start"] >= a - 1e-6 and w["end"] <= b + 1e-6]
            manual.append({"start": a, "end": b, "type": "manual", "confidence": 1.0,
                           "words": [inside[0], inside[-1] + 1] if inside else None, "reason": "added by hand"})
        manual = cuts.snap_cuts(manual, words, fps, (0.0, duration))
    if not selected and not manual:
        raise ProjectError("nothing to cut: no plan cuts selected and no extra_cuts (run analyze_cuts first)")
    # Planned cuts are already word-safe and frame-snapped; merging keeps any kept word between two cuts.
    merged = cuts.merge_cuts(selected + manual, words)
    # Every edge on the exact frame grid (the plan stores rounded times); the last segment ends on a whole frame.
    snap = lambda t: round(t * fps) / fps
    segments = [(snap(a), snap(b)) for a, b in cuts.keep_segments(merged, int(duration * fps + 1e-6) / fps)
                if snap(b) - snap(a) >= 1 / fps - 1e-9]
    removed = duration - sum(b - a for a, b in segments)

    ext = user_video.suffix.lower() if user_video.suffix.lower() in KEEP_CONTAINERS - {".webm"} else ".mp4"
    ours = plan.get("outputs", []) if plan else []
    if replace_original:
        dest = user_video
    elif output_path:
        dest = Path(clean_path(output_path)).expanduser().resolve()
    else:
        dest = unique_beside(user_video, "_tightened", ext, ours=ours)
    tmp = tmp_beside(dest if dest.suffix else dest.with_suffix(ext))
    streams = media.probe_streams(src)
    try:
        rendered = render_segments(src, segments, tmp, fps=fps, streams=streams, quality=quality,
                                   fade_ms=audio_crossfade_ms, job=job)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    if job:
        job.update(0.97, "checking audio/video sync")
    sync = stream_durations(tmp, fps)

    backup = None
    if replace_original:
        backup = replace_with_backup(user_video, tmp)
        if plan:
            plan["user_path"], plan["source"] = str(user_video), str(backup)
            bstat = backup.stat()
            plan["source_size"], plan["source_mtime"] = bstat.st_size, bstat.st_mtime
    else:
        os.replace(tmp, dest)

    new_duration = sum(b - a for a, b in segments)
    srt_path = None
    if words:
        srt_path = dest.with_name(f"{dest.stem}.srt") if not replace_original else \
            user_video.with_name(f"{user_video.stem}_tightened.srt")
        _write_srt(srt_path, cuts.srt_entries(words, segments))
    mapping = cuts.time_map(segments)
    map_path = (srt_path or dest).with_name(f"{dest.stem}_timemap.json")
    map_path.write_text(json.dumps({"source": str(user_video), "output": str(dest), "segments": mapping}, indent=1))
    if plan:
        plan["outputs"] = list(dict.fromkeys([*plan.get("outputs", []), str(dest)]))
        Path(plan["_path"]).write_text(json.dumps({k: v for k, v in plan.items() if k != "_path"}, indent=1))

    result = {
        "output_path": str(dest),
        "srt_path": str(srt_path) if srt_path else None,
        "time_map_path": str(map_path),
        "original_duration": round(duration, 3),
        "new_duration": round(new_duration, 3),
        "cuts_applied": len(merged),
        "total_removed": round(removed, 3),
        "av_sync": sync,
        "render": rendered,
        "time_map": mapping[:MAX_LISTED_CUTS],
    }
    if len(mapping) > MAX_LISTED_CUTS:
        result["time_map_note"] = f"{len(mapping)} segments; all of them are in {map_path.name}"
    if not words:
        result["note"] = "No word timestamps (no analyze_cuts plan), so no subtitles were written."
    if backup:
        result["original_backup"] = str(backup)
    return result
