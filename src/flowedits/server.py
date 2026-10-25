"""MCP server: edit videos and photos frame by frame, with the mechanical work done here.

The AI agent only does the creative part (deciding the edit, generating a replacement image,
hand-editing a few crops or frames). Decoding, finding the target in every frame, applying the
edit to every frame and encoding the result with the original audio all happen in this server.
"""

from __future__ import annotations

import asyncio
import functools
import json
import threading
from typing import Annotated, Literal

from mcp.server.mcpserver import Audio, Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import Field

from . import audio, clips, skill_registry, tighten
from . import operations as ops
from .jobs import JOBS, Job
from .media import FFmpegError
from .paths import find_media as find_files
from .paths import resolve_media_path
from .workspace import ProjectError, delete_project, list_projects, workspace_root

# The model-facing guide lives in skills/flowedits/system_prompt.md (also installed as a skill for
# Claude Code / Codex); every other skill folder is listed after it.
INSTRUCTIONS = skill_registry.instructions() + f"\nWorkspace: {workspace_root()}\n"

mcp = MCPServer("flowedits", instructions=INSTRUCTIONS)

WAIT = 40  # seconds a tool waits for a background job before handing back a job_id (clients time out ~60 s)

RO = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
EDIT = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)
WRITE_FILES = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
DESTRUCTIVE = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False)

PastedPath = "Path exactly as the user gave it: absolute, ~/..., quoted, file:// URL, or just a file name."
FrameSelection = Annotated[
    list[int] | str | None,
    Field(description='Frames to act on: list of indices, a range string like "0-120,200-", or null for all.'),
]
TimeValue = float | str | None
StartTime = Annotated[
    TimeValue,
    Field(description='Only frames at or after this time (seconds on the source timeline: 12.5, "12.5s", "0:12.5").'),
]
EndTime = Annotated[TimeValue, Field(description="Only frames before this time (same formats as start_time).")]
WaitSeconds = Annotated[
    float, Field(ge=0, le=50, description="How long to wait for completion before returning a job_id.")
]


def tool(annotations: ToolAnnotations, name: str | None = None):
    """Register a tool whose expected failures reach the model with their message.

    The SDK hides the text of arbitrary exceptions (only ToolError messages are shown), but our
    errors carry the fix: "several files match: ...", "lower match_threshold", "outside the window".
    """

    def decorate(fn):
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            try:
                result = await fn(*args, **kwargs)
            except (ProjectError, FFmpegError, ValueError) as exc:
                raise ToolError(str(exc)) from exc
            return _with_guide(result)

        return mcp.tool(name=name, annotations=annotations)(wrapper)

    return decorate


_guide_lock = threading.Lock()
_guide_sent = False


def _with_guide(result):
    """Attach system_prompt.md to the first tool result of the session.

    Clients normally put the server instructions in the model's context already; this makes sure
    the model has read the guide even with clients that ignore MCP instructions. It's appended
    (not prepended) so a result's first content block is always its JSON.
    """
    global _guide_sent
    result = result if isinstance(result, list) else [result]  # every tool returns content blocks
    with _guide_lock:
        if _guide_sent:
            return result
        _guide_sent = True
    guide = ("[flowedits guide: read before using more flowedits tools; shown once per session]\n\n"
             + skill_registry.instructions())
    # A separate content block, so the result's own first block stays parseable JSON.
    return [*result, guide] if isinstance(result, list) else [result, guide]


def _out(result: dict, media: bytes | Audio | None = None) -> list:
    content: list = [json.dumps(result, indent=1, default=str)]
    if isinstance(media, Audio):
        content.append(media)
    elif media:
        content.append(Image(data=media, format="jpeg"))
    return content


async def _run(fn, *args, **kwargs):
    # Quick work still touches disk/ffmpeg; keep the event loop responsive.
    return await asyncio.to_thread(fn, *args, **kwargs)


def _job_reply(job: Job) -> list:
    if job.status == "done":
        result = job.result if isinstance(job.result, dict) else {"result": job.result}
        return _out({**result, "job": {"job_id": job.id, "status": "done",
                                       "elapsed_seconds": job.to_dict()["elapsed_seconds"]}}, job.preview)
    if job.status == "error":
        raise ProjectError(f"{job.kind} failed: {job.error}")
    info = job.to_dict()
    if job.status == "running":
        info["next_steps"] = (f"Still running in the background. Call job_status(job_id='{job.id}') — it waits up "
                              f"to {WAIT}s and returns the result when done. Tell the user the progress/ETA.")
    return _out(info)


async def _job(key: str, kind: str, fn, wait_seconds: float) -> list:
    job = JOBS.start(key, kind, fn)
    await asyncio.to_thread(job.wait, wait_seconds)
    return _job_reply(job)


def _idle(project_id: str) -> None:
    JOBS.ensure_idle(project_id)


# ---- find & open -------------------------------------------------------------


@tool(RO)
async def find_media(
    query: Annotated[str, Field(description='File name or part of it, e.g. "demo.mov", "Screen Recording", "logo".')],
    kind: Literal["video", "image", "any"] = "video",
    limit: Annotated[int, Field(ge=1, le=50)] = 10,
) -> list:
    """Use when a video/photo the user mentions can't be found or matches several files. Searches Desktop,
    Downloads, Movies, Documents, Pictures and home by name, newest first."""

    def search():
        from datetime import datetime

        out = []
        for p in find_files(query, kind, limit):
            st = p.stat()
            out.append({"path": str(p), "size_mb": round(st.st_size / 1e6, 2),
                        "modified": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")})
        return {"query": query, "matches": out}

    return json.dumps(await _run(search), indent=1)


@tool(RO)
async def probe_video(video_path: Annotated[str, Field(description=f"The video. {PastedPath}")]) -> list:
    """Use to answer questions about a video (length, resolution, fps, frame count, audio) without opening it."""
    from .media import probe

    return json.dumps(await _run(lambda: probe(resolve_media_path(video_path, "video"))), indent=1)


@tool(WRITE_FILES)
async def split_video(
    video_path: Annotated[str, Field(description=f"The video to divide. {PastedPath}")],
    time_frames: Annotated[
        list[str] | list[list[float | str | None]] | list[dict] | str,
        Field(description='Time ranges, one output video each, on the original timeline. Any of: '
                          '["0:00-0:30", "0:30-1:10", "1:10-end"], [[0, 30], [30, 70]], '
                          '[{"start": "0:00", "end": "0:30"}], or "0:00-0:30, 0:30-1:10". "end" = end of video.'),
    ],
    output_dir: Annotated[str | None, Field(description="Folder for the clips. Default: <name>_clips/ next to "
                                                        "the video.")] = None,
    mode: Annotated[
        Literal["exact", "fast"],
        Field(description="exact = frame-accurate cuts (re-encoded); fast = instant, lossless, but cuts snap to "
                          "keyframes (up to ~2 s off)."),
    ] = "exact",
    quality: Literal["draft", "standard", "high"] = "standard",
    keep_audio: bool = True,
    wait_seconds: WaitSeconds = WAIT,
) -> list:
    """Use when the user wants to DIVIDE / CUT / SPLIT a video into several separate video files by time ranges
    (each range becomes its own clip). Works directly on the file; no open_video needed."""
    return await _job(f"split:{video_path}", "split_video", lambda job: clips.split_by_time(
        video_path, time_frames, output_dir, mode, quality, keep_audio, job=job), wait_seconds)


@tool(WRITE_FILES)
async def extract_audio(
    media_path: Annotated[str, Field(description=f"A video or audio file. {PastedPath}")],
    start_time: Annotated[TimeValue, Field(description="Only from this time (12.5, \"0:12.5\").")] = None,
    end_time: Annotated[TimeValue, Field(description="Only up to this time.")] = None,
    transcribe: Annotated[bool, Field(description="Turn the speech into text (local Whisper).")] = True,
    model: Annotated[
        Literal["tiny", "base", "small", "medium", "large-v3", "turbo"],
        Field(description="Speech-to-text model: tiny/base = fast, small/medium = more accurate, large-v3/turbo = "
                          "best (slow on CPU). Downloaded once on first use."),
    ] = "base",
    language: Annotated[str | None, Field(description='Spoken language code ("en", "hi", "es"...). Default: '
                                                      'auto-detect.')] = None,
    voice_only: Annotated[bool, Field(description="Save a cleaned-up voice track (speech band, denoise, loudness) "
                                                  "instead of the raw audio.")] = True,
    audio_format: Literal["mp3", "m4a", "wav", "flac", "ogg"] = "mp3",
    output_path: Annotated[str | None, Field(description="Where to save the audio. Default: <name>_voice.mp3 next "
                                                         "to the source.")] = None,
    include_audio: Annotated[bool, Field(description="Attach the audio to the reply (only for models that accept "
                                                     "audio input; max 10 MB).")] = False,
    wait_seconds: WaitSeconds = WAIT,
) -> list:
    """Use when the user wants the voice/audio out of a video, a transcript, subtitles, or to know what is said.
    You cannot hear audio: this returns the speech as text with timestamps (plus .mp3, .txt and .srt files)."""

    def work(job):
        result, data = audio.extract_audio(media_path, start_time, end_time, voice_only, audio_format, transcribe,
                                           model, language, output_path, include_audio, job=job)
        fmt = {"mp3": "mpeg", "m4a": "mp4", "ogg": "ogg", "wav": "wav", "flac": "flac"}[audio_format]
        return result, (Audio(data=data, format=fmt) if data else None)

    return await _job(f"audio:{media_path}", "extract_audio", work, wait_seconds)


@tool(WRITE_FILES)
async def analyze_cuts(
    media_path: Annotated[str, Field(description=f"The video to tighten. {PastedPath}")],
    min_pause_seconds: Annotated[float, Field(gt=0, le=10, description="Only silences longer than this become "
                                                                       "cut candidates.")] = 0.6,
    keep_padding_seconds: Annotated[float, Field(ge=0, le=2, description="Silence left on each side of a cut so "
                                                                         "speech isn't clipped.")] = 0.15,
    max_kept_pause_seconds: Annotated[float, Field(ge=0, le=3, description="A cut pause is shortened to this "
                                                                           "length (not removed) so speech breathes.")] = 0.35,
    detect_fumbles: Annotated[bool, Field(description="Find repeats, false starts, self-corrections and stutters.")] = True,
    fumble_sensitivity: Annotated[
        Literal["low", "normal", "high"],
        Field(description="low = only obvious fumbles; high = also distant repeats and longer broken-off phrases."),
    ] = "normal",
    remove_fillers: Annotated[bool, Field(description='Cut "um", "uh", "erm", "hmm"; "like", "you know", "so" only '
                                                      "when they stand alone between pauses.")] = True,
    language: Annotated[str | None, Field(description='Spoken language ("en", "hi"...). Default: auto-detect.')] = None,
    model: Annotated[
        Literal["tiny", "base", "small", "medium", "large-v3", "turbo"],
        Field(description="Speech-to-text model (word timestamps). small = good default; base = faster; medium = "
                          "more accurate. Downloaded once on first use."),
    ] = "small",
    start_time: Annotated[TimeValue, Field(description="Only analyze from this time (12.5, \"1:05\").")] = None,
    end_time: Annotated[TimeValue, Field(description="Only analyze up to this time.")] = None,
    wait_seconds: WaitSeconds = WAIT,
) -> list:
    """Use FIRST when the user wants to remove pauses / silences / ums / fumbles / mistakes, tighten a video or
    make jump cuts. Plans the cuts WITHOUT changing anything: returns a cut list (id, time, type, removed text and
    context) and saves <name>_cutplan.json. You can't hear audio — decide from this list. Show it to the user,
    then call apply_cuts."""
    return await _job(f"cuts:{media_path}", "analyze_cuts", lambda job: tighten.analyze_cuts(
        media_path, min_pause_seconds, keep_padding_seconds, max_kept_pause_seconds, detect_fumbles,
        fumble_sensitivity, remove_fillers, language, model, start_time, end_time, job=job), wait_seconds)


@tool(WRITE_FILES)
async def apply_cuts(
    plan_path: Annotated[str | None, Field(description="The plan_path returned by analyze_cuts.")] = None,
    media_path: Annotated[str | None, Field(description=f"The video (its saved plan is used if there is one). "
                                                        f"{PastedPath}")] = None,
    exclude_cut_ids: Annotated[list[str], Field(description='Cuts to keep in the video, e.g. ["c3", "c7"].')] = [],
    extra_cuts: Annotated[
        list[list[float | str]] | list[str] | str,
        Field(description='More ranges to remove, on the original timeline: [[65.2, 67.8]] or ["1:05.2-1:07.8"].'),
    ] = [],
    only_types: Annotated[
        list[Literal["pause", "repeat", "false_start", "self_correction", "filler", "stutter"]] | None,
        Field(description='Apply only these cut types, e.g. ["pause"].'),
    ] = None,
    audio_crossfade_ms: Annotated[float, Field(ge=0, le=200, description="Short audio fade at each join to prevent "
                                                                         "clicks (0 = off).")] = 15,
    output_path: Annotated[str | None, Field(description="Where to write. Default: <name>_tightened.<ext> next to "
                                                         "the original.")] = None,
    replace_original: Annotated[
        bool,
        Field(description="Overwrite the original video (only when the user asks). Keeps <name>.original.<ext>."),
    ] = False,
    quality: Annotated[Literal["draft", "standard", "high"], Field(description="Same as render_video.")] = "standard",
    wait_seconds: WaitSeconds = WAIT,
) -> list:
    """Use after analyze_cuts (and the user's review) to render the tightened video: removes the planned cuts
    minus exclude_cut_ids, plus extra_cuts. Frame-accurate, audio faded at every join, writes <name>_tightened.srt
    for the new timeline and returns a map from original times to new times."""
    return await _job(f"cuts:{plan_path or media_path}", "apply_cuts", lambda job: tighten.apply_cuts(
        media_path, plan_path, exclude_cut_ids, extra_cuts, only_types, audio_crossfade_ms, output_path,
        replace_original, quality, job=job), wait_seconds)


@tool(EDIT)
async def open_video(
    video_path: Annotated[str, Field(description=f"The video to edit. {PastedPath}")],
    target_image_path: Annotated[
        str | None,
        Field(description="Image of the thing to replace/remove/modify (logo, poster, product...), found in every "
                          f"frame. A tight crop of how it appears in the video. {PastedPath}"),
    ] = None,
    edit_start_time: Annotated[
        TimeValue,
        Field(description="Start of the period to edit; frames before it are never changed. "
                          'Seconds on the source timeline: 12.5, "12.5s", "0:12.5".'),
    ] = None,
    edit_end_time: Annotated[TimeValue, Field(description="End of the period to edit; frames after it are never changed.")] = None,
    match_threshold: Annotated[float, Field(ge=0.2, le=0.99, description="Detection confidence needed (0-1).")] = 0.7,
    detection_method: Annotated[
        Literal["auto", "template", "features"],
        Field(description="template = flat overlays; features = rotated/perspective/moving camera; auto = both."),
    ] = "auto",
    trim_start_time: Annotated[TimeValue, Field(description="CUT: drop everything before this time from the output.")] = None,
    trim_end_time: Annotated[TimeValue, Field(description="CUT: drop everything after this time from the output.")] = None,
    fps: Annotated[float | None, Field(description="Output frame rate. Default: the video's own.")] = None,
    max_width: Annotated[int | None, Field(description="Downscale wider videos to this width.")] = None,
    wait_seconds: WaitSeconds = WAIT,
) -> list:
    """Use FIRST whenever the user wants to change a video. Opens it for frame-by-frame editing (any length: frames
    are decoded on demand) and, with target_image_path, finds that image in every frame. Returns project_id, which
    frames/times contain the target and a preview. Photos/folders are also accepted (same as open_photos)."""
    return await _job(f"open:{video_path}", "open_video", lambda job: ops.split_video(
        video_path, target_image_path, fps, trim_start_time, trim_end_time, None, max_width, match_threshold,
        detection_method, edit_start_time, edit_end_time, job=job), wait_seconds)


@tool(EDIT)
async def open_photos(
    photo_path: Annotated[str, Field(description=f"A photo, or a folder of photos (each is one frame). {PastedPath}")],
    target_image_path: Annotated[
        str | None,
        Field(description=f"Image of the thing to replace/remove/modify, found in every photo. {PastedPath}"),
    ] = None,
    match_threshold: Annotated[float, Field(ge=0.2, le=0.99)] = 0.7,
    detection_method: Literal["auto", "template", "features"] = "auto",
    wait_seconds: WaitSeconds = WAIT,
) -> list:
    """Use FIRST whenever the user wants to change a photo or a set of photos. Each photo becomes one frame, so all
    editing tools work the same. Finish with save_photos."""
    return await _job(f"open:{photo_path}", "open_photos", lambda job: ops.open_photos(
        photo_path, target_image_path, match_threshold, detection_method, job=job), wait_seconds)


@tool(EDIT)
async def locate_target(
    project_id: str,
    target_image_path: Annotated[str, Field(description=f"Image to find in each frame. {PastedPath}")],
    match_threshold: Annotated[float, Field(ge=0.2, le=0.99)] = 0.7,
    method: Literal["auto", "template", "features"] = "auto",
    max_gap: Annotated[int, Field(ge=0, description="Fill up to this many missed frames between detections.")] = 3,
    smooth_window: Annotated[int, Field(ge=1, description="Average corners over N frames to remove jitter.")] = 3,
    wait_seconds: WaitSeconds = WAIT,
) -> list:
    """Use to set or change the image to track, or to retry when too few/too many frames matched (lower
    match_threshold, or method='features' for tilted/rotated targets). Searches only inside the edit window."""
    _idle(project_id)
    return await _job(project_id, "locate_target", lambda job: ops.locate_target(
        project_id, target_image_path, match_threshold, method, max_gap, smooth_window, job=job), wait_seconds)


@tool(EDIT)
async def set_edit_window(
    project_id: str,
    start_time: Annotated[TimeValue, Field(description='Window start (12.5, "12.5s", "0:12.5"). null = from 0.')] = None,
    end_time: Annotated[TimeValue, Field(description="Window end. null = to the end of the video.")] = None,
) -> list:
    """Use when the user limits changes to a time period after opening the video (or pass both null to clear).
    Frames outside the window are never modified."""
    _idle(project_id)
    return json.dumps(await _run(ops.set_edit_window, project_id, start_time, end_time), indent=1)


# ---- edit ----------------------------------------------------------------------


@tool(EDIT)
async def apply_to_target(
    project_id: str,
    operation: Annotated[
        Literal["replace", "remove", "blur", "pixelate", "fill", "highlight"],
        Field(description="replace: put replacement image on the target; remove: erase + fill from surroundings; "
                          "blur/pixelate: obscure; fill: solid color; highlight: outline it (to check tracking)."),
    ],
    replacement_path: Annotated[
        str | None,
        Field(description="For replace: ONE image you made (PNG transparency supported), or a folder of images to "
                          f"show in sequence over time. {PastedPath}"),
    ] = None,
    frame_indices: FrameSelection = None,
    start_time: StartTime = None,
    end_time: EndTime = None,
    fit: Annotated[
        Literal["cover", "contain", "stretch"],
        Field(description="How the replacement fills the target's shape when aspect ratios differ."),
    ] = "cover",
    feather: Annotated[int, Field(ge=0, le=50, description="Edge softening in pixels.")] = 2,
    padding: Annotated[int, Field(ge=0, le=100, description="Grow the affected area by this many pixels.")] = 4,
    opacity: Annotated[float, Field(ge=0, le=1)] = 1.0,
    strength: Annotated[int, Field(ge=1, le=200, description="Blur radius / pixel block size.")] = 25,
    fill_color: Annotated[str, Field(description="Hex color for fill.")] = "#000000",
    frames_per_image: Annotated[
        int | None,
        Field(description="With a folder of replacements: frames each image stays on screen. Default: spread evenly."),
    ] = None,
    base: Annotated[
        Literal["original", "current"],
        Field(description="original = replace earlier edits on these frames; current = stack on top of them."),
    ] = "original",
) -> list:
    """Use to change the located target in EVERY frame where it appears with one call — it follows the target's
    position, size and perspective. Instant: the edit is recorded and previewed; render_video/save_photos
    produces the result. Only frames inside the edit window (and start_time/end_time) are changed."""
    _idle(project_id)
    result, preview = await _run(
        ops.apply_to_target, project_id, operation, replacement_path, frame_indices, fit, feather, padding,
        opacity, strength, fill_color, frames_per_image, base, start_time, end_time,
    )
    return _out(result, preview)


@tool(WRITE_FILES)
async def export_target_regions(
    project_id: str,
    frame_indices: FrameSelection = None,
    start_time: StartTime = None,
    end_time: EndTime = None,
    base: Literal["original", "current"] = "original",
    wait_seconds: WaitSeconds = WAIT,
) -> list:
    """Use when specific frames need DIFFERENT artwork on the target. Saves the target area of each frame as an
    upright crop (regions/region_<index>.png) to edit in place; then call import_target_regions."""
    _idle(project_id)
    return await _job(project_id, "export_target_regions", lambda job: ops.export_target_regions(
        project_id, frame_indices, base, start_time, end_time, job=job), wait_seconds)


@tool(EDIT)
async def import_target_regions(project_id: str, feather: Annotated[int, Field(ge=0, le=50)] = 2) -> list:
    """Use after editing exported region crops: pastes changed crops back with the original perspective."""
    _idle(project_id)
    result, preview = await _run(ops.import_target_regions, project_id, feather)
    return _out(result, preview)


@tool(WRITE_FILES)
async def export_frames(
    project_id: str,
    frame_indices: FrameSelection = None,
    start_time: StartTime = None,
    end_time: EndTime = None,
    edited: Annotated[bool, Field(description="Include edits made so far.")] = True,
    wait_seconds: WaitSeconds = WAIT,
) -> list:
    """Use to get whole frames as PNG files (max 300 per call) to edit by hand; send each back with update_frame."""
    return await _job(project_id, "export_frames", lambda job: ops.export_frames(
        project_id, frame_indices, start_time, end_time, edited, job=job), wait_seconds)


@tool(EDIT)
async def update_frame(
    project_id: str,
    frame_index: int,
    image_path: Annotated[str, Field(description="Edited full frame (resized to fit; transparent pixels keep the "
                                                 f"current frame). {PastedPath}")],
) -> list:
    """Use to replace one whole frame with an image you edited. Refused outside the edit window."""
    _idle(project_id)
    return json.dumps(await _run(ops.update_frame, project_id, frame_index, image_path), indent=1)


@tool(EDIT)
async def reset_frames(
    project_id: str,
    frame_indices: FrameSelection = None,
    start_time: StartTime = None,
    end_time: EndTime = None,
) -> list:
    """Use for undo: frames revert to the original (all edited frames when nothing is selected)."""
    _idle(project_id)
    return json.dumps(await _run(ops.reset_frames, project_id, frame_indices, start_time, end_time), indent=1)


# ---- look ----------------------------------------------------------------------


@tool(RO)
async def view_frame(
    project_id: str,
    frame_index: int,
    edited: Annotated[bool, Field(description="Show with edits applied.")] = True,
    annotate: Annotated[bool, Field(description="Outline the detected target.")] = False,
    max_width: Annotated[int, Field(ge=128, le=4096)] = 1024,
) -> list:
    """Use to look at one frame closely (returns the image and saves it as a PNG you can edit)."""
    result, image = await _run(ops.view_frame, project_id, frame_index, edited, annotate, max_width)
    return _out(result, image)


@tool(RO)
async def contact_sheet(
    project_id: str,
    count: Annotated[int, Field(ge=1, le=36)] = 12,
    only_edited: bool = False,
    only_with_target: bool = False,
    frame_indices: FrameSelection = None,
    start_time: StartTime = None,
    end_time: EndTime = None,
    edited: bool = True,
    annotate: bool = False,
    columns: Annotated[int, Field(ge=1, le=8)] = 4,
) -> list:
    """Use to check edits or tracking across the whole video in ONE image (evenly spaced frames). After
    apply_to_target, call with only_edited=true before rendering."""
    result, image = await _run(ops.contact_sheet, project_id, count, frame_indices, only_with_target, only_edited,
                               edited, annotate, columns, start_time, end_time)
    return _out(result, image)


@tool(RO)
async def list_frames(
    project_id: str,
    frame_indices: FrameSelection = None,
    start_time: StartTime = None,
    end_time: EndTime = None,
    only_with_target: bool = False,
    limit: Annotated[int, Field(ge=1, le=1000)] = 100,
) -> list:
    """Use for exact per-frame data: time, edit state, edit-window membership, target position (quad/bbox)."""
    return json.dumps(
        await _run(ops.list_frames, project_id, frame_indices, only_with_target, limit, start_time, end_time),
        indent=1,
    )


@tool(RO)
async def project_status(project_id: str) -> list:
    """Use to recall a project's state: source, edit window, target, recorded edits, outputs, running job."""
    status = await _run(ops.project_status, project_id)
    job = JOBS.running(project_id)
    if job:
        status["running_job"] = job.to_dict()
    return json.dumps(status, indent=1, default=str)


# ---- finish --------------------------------------------------------------------


@tool(WRITE_FILES)
async def render_video(
    project_id: str,
    output_path: Annotated[
        str | None,
        Field(description="Where to write (.mp4, .mov, .mkv, .webm or .gif). Default: next to the original as "
                          "<name>_edited.<ext>."),
    ] = None,
    quality: Annotated[
        Literal["draft", "standard", "high"],
        Field(description="draft = fastest (quick check of a long video), standard = default, high = best/slowest."),
    ] = "standard",
    keep_audio: bool = True,
    replace_original: Annotated[
        bool,
        Field(description="Overwrite the user's original video (only when they ask). Keeps <name>.original.<ext>."),
    ] = False,
    use_edited: Annotated[bool, Field(description="false = re-encode without any edits.")] = True,
    wait_seconds: WaitSeconds = WAIT,
) -> list:
    """Use LAST for videos: renders every frame (edits applied, untouched frames copied) into the final video with
    the original audio. 10 minutes of 1080p takes a few minutes — returns a job_id to poll with job_status."""
    _idle(project_id)
    return await _job(project_id, "render_video", lambda job: ops.assemble(
        project_id, output_path, keep_audio, None, use_edited, replace_original, quality, job=job), wait_seconds)


@tool(WRITE_FILES)
async def save_photos(
    project_id: str,
    output_path: Annotated[
        str | None,
        Field(description="A file (one photo) or a folder. Default: next to each original as <name>_edited.<ext>."),
    ] = None,
    replace_original: Annotated[
        bool,
        Field(description="Overwrite the original photos (only when the user asks). Keeps <name>.original.<ext>."),
    ] = False,
    frame_indices: FrameSelection = None,
    wait_seconds: WaitSeconds = WAIT,
) -> list:
    """Use LAST for photos: writes every edited photo in its own format (unedited ones are skipped)."""
    _idle(project_id)
    return await _job(project_id, "save_photos", lambda job: ops.save_photos(
        project_id, output_path, replace_original, frame_indices, job=job), wait_seconds)


# ---- jobs & projects -------------------------------------------------------------


@tool(RO)
async def read_skill(
    name: Annotated[str | None, Field(description="Skill name; omit to list all skills.")] = None,
    file: Annotated[str | None, Field(description="A resource file inside the skill (e.g. references/x.md).")] = None,
) -> list:
    """Use when a request matches one of the skills in the server instructions (or to list them): returns the
    skill's step-by-step instructions and its resource files."""
    return json.dumps(skill_registry.read_skill(name, file), indent=1)


@tool(RO)
async def job_status(job_id: str, wait_seconds: WaitSeconds = WAIT) -> list:
    """Use whenever a tool returned a job_id: waits up to wait_seconds, then returns progress/ETA, or the full
    result (and preview) once done. Keep calling until status is "done"."""
    job = JOBS.get(job_id)
    await asyncio.to_thread(job.wait, wait_seconds)
    return _job_reply(job)


@tool(EDIT)
async def cancel_job(job_id: str) -> list:
    """Use when the user wants to stop a running render/detection. Partial output files are removed."""
    job = JOBS.get(job_id)
    job.cancel()
    await asyncio.to_thread(job.wait, 10)
    return json.dumps(job.to_dict(), indent=1)


@tool(RO, name="list_projects")
async def list_projects_tool() -> list:
    """Use to find earlier projects (most recent first) and running jobs."""
    return json.dumps({"projects": list_projects()[:50], "jobs": JOBS.list()[:20]}, indent=1)


@tool(DESTRUCTIVE, name="delete_project")
async def delete_project_tool(project_id: str) -> list:
    """Use only when the user asks to delete a project's working data. Never touches their videos/photos or
    rendered outputs."""
    _idle(project_id)
    await _run(delete_project, project_id)
    return json.dumps({"deleted": project_id})



@mcp.prompt()
def edit_image_in_video(
    video_path: str, target_image_path: str, instruction: str, start_time: str = "", end_time: str = ""
) -> list:
    """Replace/remove/change an image that appears in a video (or photo), optionally only during a time period."""
    window = ""
    if start_time or end_time:
        window = (f"\nOnly change the video between {start_time or 'the start'} and {end_time or 'the end'}; every "
                  f"other frame must stay untouched (pass edit_start_time / edit_end_time).")
    return f"""Edit {video_path}.
The image at {target_image_path} appears in it. Instruction: {instruction}{window}

1. open_video (or open_photos for photos) with the path and target_image_path. If it returns a job_id,
   call job_status until done. Check the preview outlines the right thing; if few frames matched,
   call locate_target with a lower match_threshold or method="features".
2. remove/hide -> apply_to_target(operation remove/blur/pixelate). Replace -> create ONE image matching
   the target's aspect ratio, save it, apply_to_target(operation="replace", replacement_path=...).
3. contact_sheet(only_edited=true) to verify, then render_video (videos) or save_photos (photos),
   polling job_status if needed. Report the output path."""


def _file_reader(path):
    def read() -> str:
        return path.read_text()
    return read


def _skill_prompt(name: str):
    def prompt() -> str:
        return skill_registry.read_skill(name)["content"]
    return prompt


def _register_skills() -> None:
    """Every skill file as an MCP resource, and every SKILL.md as an MCP prompt (slash command in clients)."""
    mcp.resource("flowedits://system_prompt", name="system_prompt", mime_type="text/markdown",
                 description="How to pick flowedits tools. Read before using any tool.")(skill_registry.system_prompt)
    for skill in skill_registry.discover().values():
        for rel in ["SKILL.md", *skill.files]:
            mcp.resource(f"flowedits://skills/{skill.name}/{rel}", name=f"{skill.name}/{rel}",
                         mime_type="text/markdown", description=skill.description[:200])(_file_reader(skill.path / rel))
        mcp.prompt(name=f"skill-{skill.name}", description=skill.description[:300])(_skill_prompt(skill.name))


_register_skills()


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
