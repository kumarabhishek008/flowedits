"""Apply a project's edit recipe to frames."""

from __future__ import annotations

from typing import Iterator

import cv2
import numpy as np

from . import adjust, edit, text
from .workspace import Project, parse_indices

TARGET_OPS = {"replace", "remove", "blur", "pixelate", "fill", "highlight", "paste_region", "recolor"}


def _sequence_position(project: Project, op: dict, i: int) -> int:
    """Position of frame i in the op's original frame order (drives image sequences)."""
    cache = project._cache.setdefault("seq_pos", {})
    if op["id"] not in cache:
        order = parse_indices(op.get("order", op["frames"]), project.frame_count)
        cache[op["id"]] = {f: n for n, f in enumerate(order)}
    return cache[op["id"]].get(i, 0)


def apply_op(project: Project, op: dict, frame: np.ndarray, i: int) -> np.ndarray:
    kind = op["op"]
    if kind == "overlay_frame":
        img = project.asset(op["image"])
        h, w = frame.shape[:2]
        if img.shape[:2] != (h, w):
            import cv2

            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        return edit._composite(frame, img[:, :, :3], img[:, :, 3] / 255.0)
    if kind == "adjust":
        return _adjust(project, op, frame, i)

    det = project.detection(i)
    if kind in TARGET_OPS and det is None:
        return frame  # target no longer detected here (e.g. after re-running locate_target)
    quad = det["quad"]
    p = op.get("params", {})
    pad, feather = p.get("padding", 4), p.get("feather", 2)
    # Each operation runs on a crop around the target; the margin covers what it touches outside the quad.
    if kind == "replace":
        images = op["images"]
        n = _sequence_position(project, op, i)
        img = project.asset(images[(n // max(1, op.get("per_image", 1))) % len(images)])

        def do_replace(roi, q):
            rep = img
            if p.get("match_lighting") and p.get("reference_luma"):
                gain = edit.match_gain(roi, q, p["reference_luma"])
                if abs(gain - 1.0) > 0.02:
                    rep = img.copy()
                    rep[:, :, :3] = cv2.convertScaleAbs(img[:, :, :3], alpha=gain)
            return edit.replace(roi, q, rep, fit=p.get("fit", "cover"), feather=feather, padding=pad,
                                opacity=p.get("opacity", 1.0))

        return edit.on_region(frame, quad, pad + feather + 48, do_replace)
    if kind == "recolor":
        return edit.on_region(frame, quad, pad + feather + 4, lambda roi, q: edit.recolor(
            roi, q, p["bg"], p["fg"], p["color"], padding=pad, feather=feather))
    if kind == "remove":
        return edit.on_region(frame, quad, pad + 48, lambda roi, q: edit.remove(roi, q, padding=pad))
    if kind == "blur":
        strength = p.get("strength", 25)
        return edit.on_region(frame, quad, pad + 2 * strength + 8,
                              lambda roi, q: edit.blur(roi, q, strength=strength, padding=pad))
    if kind == "pixelate":
        return edit.on_region(frame, quad, pad + 2, lambda roi, q: edit.pixelate(
            roi, q, block=max(2, p.get("strength", 25) // 2), padding=pad))
    if kind == "fill":
        return edit.on_region(frame, quad, pad + 2, lambda roi, q: edit.fill(roi, q, tuple(p["color"]), padding=pad))
    if kind == "highlight":
        return edit.annotate(frame, quad)
    if kind == "paste_region":
        pq = op["quads"].get(str(i), quad)
        img = project.asset(op["images"][str(i)])
        return edit.on_region(frame, pq, feather + 4, lambda roi, q: edit.warp_onto(roi, q, img, feather=feather))
    raise ValueError(f"unknown edit operation {kind!r}")


def _fade(project: Project, op: dict, i: int) -> float:
    """Brightness factor for fade_in/fade_out, measured from the first/last frame of the op's span."""
    p = op["params"]
    if project.is_photos or not ("fade_in_seconds" in p or "fade_out_seconds" in p):
        return 1.0
    first, last = op["span"]
    k = 1.0
    if p.get("fade_in_seconds"):
        k = min(k, (i - first + 1) / (p["fade_in_seconds"] * project.fps))
    if p.get("fade_out_seconds"):
        k = min(k, (last - i + 1) / (p["fade_out_seconds"] * project.fps))
    return max(0.0, min(1.0, k))


def _adjust(project: Project, op: dict, frame: np.ndarray, i: int) -> np.ndarray:
    params = {**op["params"], **op.get("measured", {})}
    fade = _fade(project, op, i)
    if op.get("region"):
        return adjust.apply_in_region(frame, params, op["region"], op.get("region_shape", "rect"),
                                      op.get("feather", 0), fade)
    return adjust.apply(frame, params, fade)


def caption_index(project: Project) -> dict[int, list[dict]]:
    """frame -> captions shown on it."""
    if "caption_index" not in project._cache:
        index: dict[int, list[dict]] = {}
        for entry in (project.manifest.get("captions") or {}).get("entries", []):
            for i in parse_indices(entry["frames"], project.frame_count):
                index.setdefault(i, []).append(entry)
        project._cache["caption_index"] = index
    return project._cache["caption_index"]


def has_output_layer(project: Project, i: int) -> bool:
    """True when frame i is changed by the output transform or captions (not by the edit recipe)."""
    return bool(project.manifest.get("transform")) or i in caption_index(project)


def finish(project: Project, img: np.ndarray, i: int | None = None) -> np.ndarray:
    """The last steps before writing: output transform (crop / rotate / flip / resize), then captions.

    Captions are drawn after the transform, so they stay inside a 9:16 crop and keep their size.
    """
    out = adjust.transform(img, project.manifest.get("transform"), even=not project.is_photos)
    entries = caption_index(project).get(i) if i is not None else None
    if entries:
        t = None if project.is_photos else project.frame_time(i)
        out = text.draw_captions(project._cache, out, entries, t)
    return out


def output_frame(project: Project, i: int) -> np.ndarray:
    """Frame i exactly as it will be written: edits, output transform, captions."""
    return finish(project, frame(project, i), i)


def render(project: Project, i: int, frame: np.ndarray) -> np.ndarray:
    """Frame i with every edit that covers it applied, in order."""
    ops = project.ops_for(i)
    if not ops:
        return frame
    out = np.array(frame)  # writable copy; stream frames are read-only views
    for op in ops:
        out = apply_op(project, op, out, i)
    return out


def frame(project: Project, i: int, edited: bool = True) -> np.ndarray:
    original = project.read_original(i)
    return render(project, i, original) if edited else original


def frames(project: Project, indices: list[int], edited: bool = True) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (i, frame) for the given indices, decoding efficiently: seeks for a few, one pass for many."""
    indices = sorted(set(indices))
    if not indices:
        return
    span = indices[-1] - indices[0] + 1
    if project.is_photos or len(indices) <= 16 or span > 40 * len(indices):
        for i in indices:
            yield i, frame(project, i, edited)
        return
    wanted = set(indices)
    for i, raw in project.source.stream(indices[0], span):
        if i in wanted:
            yield i, render(project, i, raw) if edited else np.array(raw)
