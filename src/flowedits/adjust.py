"""Whole-frame OpenCV edits that need no AI: color/tone, detail, effects, and output geometry.

Two kinds of edit live here:

- **Adjustments** (`adjust_frames`): recorded in the edit recipe as an ``"adjust"`` op on chosen
  frames, optionally limited to a rectangle/ellipse area. They keep the frame size.
- **Output transform** (`transform_output`): crop / aspect / rotate / flip / resize of the whole
  output, stored once in the manifest and applied as the last step of rendering.

Everything is deterministic: values that would be estimated per frame (white balance, levels) are
measured once on sample frames when the edit is recorded, so videos don't flicker.
"""

from __future__ import annotations

import cv2
import numpy as np

# name -> (default, low, high). A value equal to its default is "no change" and isn't stored.
NUMERIC = {
    "brightness": (0.0, -100.0, 100.0),
    "contrast": (0.0, -100.0, 100.0),
    "exposure": (0.0, -3.0, 3.0),
    "gamma": (1.0, 0.2, 5.0),
    "saturation": (0.0, -100.0, 100.0),
    "hue_shift": (0.0, -180.0, 180.0),
    "temperature": (0.0, -100.0, 100.0),
    "tint": (0.0, -100.0, 100.0),
    "sepia": (0.0, 0.0, 1.0),
    "local_contrast": (0.0, 0.0, 1.0),
    "denoise": (0.0, 0.0, 30.0),
    "blur": (0.0, 0.0, 200.0),
    "sharpen": (0.0, 0.0, 100.0),
    "pixelate": (0.0, 0.0, 200.0),
    "vignette": (0.0, 0.0, 100.0),
    "fade_in_seconds": (0.0, 0.0, 60.0),
    "fade_out_seconds": (0.0, 0.0, 60.0),
}
FLAGS = ("grayscale", "invert", "auto_white_balance", "auto_levels")


class AdjustError(ValueError):
    pass


def normalize(values: dict) -> dict:
    """Validate adjustment values and keep only the ones that change something."""
    out: dict = {}
    for name, value in values.items():
        if value is None:
            continue
        if name in FLAGS:
            if value:
                out[name] = True
            continue
        if name not in NUMERIC:
            raise AdjustError(f"unknown adjustment {name!r}")
        default, lo, hi = NUMERIC[name]
        v = float(value)
        if not lo <= v <= hi:
            raise AdjustError(f"{name} must be between {lo:g} and {hi:g} (got {v:g})")
        if abs(v - default) > 1e-9:
            out[name] = v
    return out


# ---- measuring (done once, when the edit is recorded) ----------------------


def measure(samples: list[np.ndarray], params: dict) -> dict:
    """Fixed values for the auto adjustments, measured on a few sample frames."""
    extra: dict = {}
    if not samples:
        return extra
    small = [cv2.resize(s, (320, max(1, round(s.shape[0] * 320 / s.shape[1]))), interpolation=cv2.INTER_AREA)
             for s in samples]
    pixels = np.concatenate([s.reshape(-1, 3) for s in small]).astype(np.float32)
    if params.get("auto_white_balance"):
        # Gray world, ignoring clipped highlights and deep shadows that carry no color information.
        luma = pixels.mean(axis=1)
        keep = pixels[(luma > 20) & (luma < 235)]
        means = (keep if len(keep) > 100 else pixels).mean(axis=0)
        gains = np.clip(means.mean() / np.maximum(means, 1.0), 0.5, 2.0)
        extra["wb_gains"] = [round(float(g), 4) for g in gains]
    if params.get("auto_levels"):
        luma = cv2.cvtColor(np.concatenate(small, axis=0), cv2.COLOR_BGR2GRAY)
        lo, hi = np.percentile(luma, [0.5, 99.5])
        if hi - lo < 10:  # flat image: stretching would only amplify noise
            lo, hi = 0.0, 255.0
        extra["levels"] = [round(float(lo), 2), round(float(hi), 2)]
    return extra


# ---- applying ---------------------------------------------------------------


def _tone_lut(p: dict) -> np.ndarray | None:
    """One per-channel lookup table for every pointwise tone/color change (fast: cv2.LUT)."""
    keys = ("brightness", "contrast", "exposure", "gamma", "temperature", "tint", "wb_gains", "levels")
    if not any(k in p for k in keys):
        return None
    v = np.arange(256, dtype=np.float32) / 255.0
    chans = [v.copy(), v.copy(), v.copy()]  # B, G, R
    if "wb_gains" in p:
        chans = [c * g for c, g in zip(chans, p["wb_gains"])]
    if "levels" in p:
        lo, hi = (x / 255.0 for x in p["levels"])
        chans = [(c - lo) / max(1e-3, hi - lo) for c in chans]
    ev = 2.0 ** p.get("exposure", 0.0)
    b = p.get("brightness", 0.0) / 200.0
    c = p.get("contrast", 0.0) / 100.0
    k = 1.0 + (c * 1.5 if c > 0 else c)
    g = p.get("gamma", 1.0)
    t = p.get("temperature", 0.0) / 100.0
    tint = p.get("tint", 0.0) / 100.0
    gains = (1.0 - 0.2 * t, 1.0 - 0.15 * tint, 1.0 + 0.2 * t)  # warmer = more red, less blue
    out = []
    for ch, gain in zip(chans, gains):
        x = np.clip(ch * ev * gain, 0, 1)
        x = (x - 0.5) * k + 0.5 + b
        x = np.clip(x, 0, 1) ** (1.0 / g)
        out.append(np.clip(np.round(x * 255), 0, 255).astype(np.uint8))
    return np.stack(out, axis=1).reshape(256, 1, 3)


_SEPIA = np.float32([[0.131, 0.534, 0.272], [0.168, 0.686, 0.349], [0.189, 0.769, 0.393]])  # BGR -> BGR
_vignette_cache: dict = {}


def _vignette_mask(h: int, w: int, strength: float) -> np.ndarray:
    key = (h, w, strength)
    if key not in _vignette_cache:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / np.sqrt(2)
        mask = 1.0 - strength * np.clip((d - 0.35) / 0.65, 0, 1) ** 1.8
        if len(_vignette_cache) > 16:
            _vignette_cache.clear()
        _vignette_cache[key] = mask[..., None].astype(np.float32)
    return _vignette_cache[key]


def apply(img: np.ndarray, p: dict, fade: float = 1.0) -> np.ndarray:
    """Apply adjustment params to a BGR uint8 image. `fade` is 0 (black) .. 1 (unchanged)."""
    out = img
    if "denoise" in p:
        h = p["denoise"]
        out = cv2.fastNlMeansDenoisingColored(out, None, h, h, 5, 15)
    if "local_contrast" in p:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=1.0 + 3.0 * p["local_contrast"], tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    lut = _tone_lut(p)
    if lut is not None:
        out = cv2.LUT(out, lut)
    if "hue_shift" in p:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
        shift = int(round(p["hue_shift"] / 2))  # OpenCV hue is 0..179
        hsv[:, :, 0] = ((hsv[:, :, 0].astype(np.int16) + shift) % 180).astype(np.uint8)
        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if "saturation" in p:
        s = 1.0 + p["saturation"] / 100.0
        gray = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        out = cv2.addWeighted(out, s, gray, 1.0 - s, 0)
    if p.get("grayscale"):
        out = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if "sepia" in p:
        toned = np.clip(cv2.transform(out.astype(np.float32), _SEPIA), 0, 255).astype(np.uint8)
        out = cv2.addWeighted(toned, p["sepia"], out, 1.0 - p["sepia"], 0)
    if p.get("invert"):
        out = cv2.bitwise_not(out)
    if "blur" in p:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=max(0.3, p["blur"] / 2))
    if "sharpen" in p:
        sigma = max(1.0, out.shape[1] / 1200)
        soft = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma)
        amount = p["sharpen"] / 50.0
        out = cv2.addWeighted(out, 1.0 + amount, soft, -amount, 0)
    if "pixelate" in p:
        block = max(2, int(p["pixelate"]))
        h, w = out.shape[:2]
        small = cv2.resize(out, (max(1, w // block), max(1, h // block)), interpolation=cv2.INTER_LINEAR)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    if "vignette" in p:
        mask = _vignette_mask(out.shape[0], out.shape[1], p["vignette"] / 100.0)
        out = np.clip(out.astype(np.float32) * mask, 0, 255).astype(np.uint8)
    if fade < 1.0:
        out = cv2.convertScaleAbs(out, alpha=max(0.0, fade))
    return out if out is not img else img.copy()


def _margin(p: dict) -> int:
    """Pixels around a region that the adjustments read from (so its edge looks right)."""
    return int(p.get("blur", 0) * 1.5 + p.get("pixelate", 0) + (20 if "denoise" in p else 0) + 8)


def region_rect(region, w: int, h: int) -> tuple[int, int, int, int]:
    """[x, y, w, h] in pixels, or in fractions of the frame when every value is <= 1."""
    if len(region) != 4:
        raise AdjustError("region must be [x, y, width, height]")
    x, y, rw, rh = (float(v) for v in region)
    if max(x, y, rw, rh) <= 1.0:
        x, y, rw, rh = x * w, y * h, rw * w, rh * h
    x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
    x1, y1 = min(w, int(round(x + rw))), min(h, int(round(y + rh)))
    if x1 - x0 < 1 or y1 - y0 < 1:
        raise AdjustError(f"region {list(region)} is outside the {w}x{h} frame")
    return x0, y0, x1 - x0, y1 - y0


def apply_in_region(img: np.ndarray, p: dict, region, shape: str = "rect", feather: int = 0,
                    fade: float = 1.0) -> np.ndarray:
    """Adjust only inside a rectangle/ellipse, with a soft edge of `feather` pixels."""
    h, w = img.shape[:2]
    x, y, rw, rh = region_rect(region, w, h)
    m = _margin(p) + feather
    x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(w, x + rw + m), min(h, y + rh + m)
    roi = np.ascontiguousarray(img[y0:y1, x0:x1])
    adjusted = apply(roi, p, fade)
    mask = np.zeros(roi.shape[:2], np.float32)
    lx, ly = x - x0, y - y0
    if shape == "ellipse":
        cv2.ellipse(mask, (lx + rw // 2, ly + rh // 2), (max(1, rw // 2), max(1, rh // 2)), 0, 0, 360, 1.0, -1)
    else:
        mask[ly:ly + rh, lx:lx + rw] = 1.0
    if feather > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=feather / 2)
    a = mask[..., None]
    out = img.copy()
    out[y0:y1, x0:x1] = np.clip(roi * (1 - a) + adjusted * a, 0, 255).astype(np.uint8)
    return out


# ---- output transform (crop / rotate / flip / resize) ------------------------

ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
FLIPS = {"horizontal": 1, "vertical": 0, "both": -1}


def parse_aspect(value: str | float) -> float:
    if isinstance(value, (int, float)):
        ratio = float(value)
    else:
        s = str(value).strip().replace("/", ":").replace("x", ":")
        a, sep, b = s.partition(":")
        try:
            ratio = float(a) / float(b) if sep else float(a)
        except (ValueError, ZeroDivisionError):
            raise AdjustError(f"aspect_ratio must look like '16:9', '9:16', '1:1' or 1.777 (got {value!r})") from None
    if not 0.05 < ratio < 20:
        raise AdjustError(f"aspect_ratio {value!r} is out of range")
    return ratio


def crop_rect(t: dict, w: int, h: int, even: bool) -> tuple[int, int, int, int]:
    x, y, cw, ch = region_rect(t["crop"], w, h) if t.get("crop") else (0, 0, w, h)
    if t.get("aspect_ratio"):
        # Largest centered box of that aspect inside the crop (or the frame).
        ratio = t["aspect_ratio"]
        if cw / ch > ratio:
            nw = int(round(ch * ratio))
            x, cw = x + (cw - nw) // 2, nw
        else:
            nh = int(round(cw / ratio))
            y, ch = y + (ch - nh) // 2, nh
    if even:  # H.264 / yuv420p needs even dimensions
        cw, ch = max(2, cw - cw % 2), max(2, ch - ch % 2)
    return x, y, cw, ch


def output_size(t: dict | None, w: int, h: int, even: bool = False) -> tuple[int, int]:
    if not t:
        return w, h
    _, _, cw, ch = crop_rect(t, w, h, even)
    if t.get("rotate") in (90, 270):
        cw, ch = ch, cw
    tw, th = t.get("width"), t.get("height")
    if tw and th:
        cw, ch = int(tw), int(th)
    elif tw:
        cw, ch = int(tw), max(1, int(round(ch * tw / cw)))
    elif th:
        cw, ch = max(1, int(round(cw * th / ch))), int(th)
    if even:
        cw, ch = max(2, cw - cw % 2), max(2, ch - ch % 2)
    return cw, ch


def transform(img: np.ndarray, t: dict | None, even: bool = False) -> np.ndarray:
    if not t:
        return img
    h, w = img.shape[:2]
    x, y, cw, ch = crop_rect(t, w, h, even)
    out = img[y:y + ch, x:x + cw]
    if t.get("rotate") in ROTATIONS:
        out = cv2.rotate(out, ROTATIONS[t["rotate"]])
    if t.get("flip") in FLIPS:
        out = cv2.flip(out, FLIPS[t["flip"]])
    size = output_size(t, w, h, even)
    if (out.shape[1], out.shape[0]) != size:
        interp = cv2.INTER_AREA if size[0] < out.shape[1] else cv2.INTER_CUBIC
        out = cv2.resize(out, size, interpolation=interp)
    return np.ascontiguousarray(out)
