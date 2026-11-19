"""OpenCV edits without AI: adjust_frames (color/tone/detail/effects) and transform_output (geometry)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from flowedits import adjust
from test_paths import home  # noqa: F401  (fixture)
from test_pipeline import FPS, H, N_FRAMES, W, env  # noqa: F401  (fixture)


def _gray(v: int, w: int = 64, h: int = 48) -> np.ndarray:
    return np.full((h, w, 3), v, np.uint8)


def test_pure_adjustments():
    img = _gray(100)
    assert adjust.apply(img, {"brightness": 40}).mean() > 110
    assert adjust.apply(img, {"exposure": -1}).mean() < 60
    color = np.zeros((10, 10, 3), np.uint8)
    color[:] = (40, 120, 220)
    gray = adjust.apply(color, {"grayscale": True})
    assert np.ptp(gray[0, 0].astype(int)) == 0
    desat = adjust.apply(color, {"saturation": -100})
    assert np.ptp(desat[0, 0].astype(int)) <= 2
    warm = adjust.apply(_gray(128), {"temperature": 60})[0, 0].astype(int)
    assert warm[2] > warm[0] + 20  # more red than blue
    assert adjust.apply(img, {"invert": True})[0, 0, 0] == 155
    assert adjust.apply(img, {}, fade=0.0).max() == 0
    vig = adjust.apply(_gray(200, 200, 200), {"vignette": 80})
    assert vig[100, 100, 0] > vig[2, 2, 0] + 50
    with pytest.raises(adjust.AdjustError):
        adjust.normalize({"brightness": 500})
    assert adjust.normalize({"brightness": 0, "gamma": 1.0, "grayscale": False}) == {}


def test_auto_white_balance_is_measured_once():
    cast = np.zeros((40, 40, 3), np.uint8)
    cast[:] = (60, 100, 160)  # orange cast
    measured = adjust.measure([cast], {"auto_white_balance": True})
    out = adjust.apply(cast, {"auto_white_balance": True, **measured})[0, 0].astype(int)
    assert np.ptp(out) < 10


def test_region_only_changes_inside():
    img = _gray(100, 200, 100)
    out = adjust.apply_in_region(img, {"brightness": 80}, [0.5, 0, 0.5, 1.0])
    assert out[50, 20, 0] == 100 and out[50, 180, 0] > 130


def test_transform_geometry():
    img = np.zeros((360, 640, 3), np.uint8)
    t = {"aspect_ratio": adjust.parse_aspect("9:16")}
    assert adjust.transform(img, t, even=True).shape[:2] == (360, 202)
    assert adjust.transform(img, {"rotate": 90}).shape[:2] == (640, 360)
    assert adjust.transform(img, {"width": 320}).shape[:2] == (180, 320)
    assert adjust.transform(img, {"crop": [0.25, 0.25, 0.5, 0.5]}).shape[:2] == (180, 320)
    marked = img.copy()
    marked[:, :10] = 255
    assert adjust.transform(marked, {"flip": "horizontal"})[0, -1, 0] == 255


def test_video_adjust_window_and_render(env):  # noqa: F811
    ops, video, _, _, tmp_path = env
    result, _ = ops.split_video(str(video))
    pid = result["project_id"]

    res, preview = ops.adjust_frames(pid, {"grayscale": True}, start_time=0, end_time=1.0)
    assert res["frames_adjusted"] == FPS and preview
    # Re-running replaces the earlier adjustment instead of stacking.
    ops.adjust_frames(pid, {"brightness": 30}, start_time=0, end_time=1.0)
    status = ops.project_status(pid)
    assert [e["op"] for e in status["edits"]] == ["adjust"]
    # A region adjustment stacks with the whole-frame one.
    ops.adjust_frames(pid, {"pixelate": 16}, region=[0, 0, 0.25, 0.25])
    assert len(ops.project_status(pid)["edits"]) == 2

    ops.transform_output(pid, aspect_ratio="1:1", width=200)
    out = ops.assemble(pid, output_path=str(tmp_path / "out.mp4"))
    assert out["size"] == [200, 200] and out["audio"] and out["frames"] == N_FRAMES

    cap = cv2.VideoCapture(out["output_path"])
    ok, first = cap.read()
    cap.release()
    assert ok and first.shape[:2] == (200, 200)

    reset = ops.reset_frames(pid)
    assert reset["output_transform_removed"] and "output_transform" not in ops.project_status(pid)


def test_photo_adjust_and_transform_save(env, home):  # noqa: F811
    ops, *_ = env
    photo = home / "Pictures" / "dark.jpg"
    photo.parent.mkdir()
    cv2.imwrite(str(photo), np.full((300, 400, 3), 50, np.uint8))

    pid = ops.open_photos(str(photo))[0]["project_id"]
    ops.adjust_frames(pid, {"brightness": 50, "auto_levels": True})
    ops.transform_output(pid, rotate=90)
    saved = ops.save_photos(pid)
    img = cv2.imread(saved["saved"][0]["saved_to"])
    assert img.shape[:2] == (400, 300) and img.mean() > 80

    # A transform alone is enough to save.
    pid2 = ops.open_photos(str(photo))[0]["project_id"]
    ops.transform_output(pid2, crop=[0, 0, 100, 100])
    img2 = cv2.imread(ops.save_photos(pid2, output_path=str(home / "crop.png"))["saved"][0]["saved_to"])
    assert img2.shape[:2] == (100, 100)
