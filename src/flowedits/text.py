"""Text drawn into frames without AI: burned-in captions, titles, and text replacements for a target.

Pillow only shapes and rasterizes the letters (any installed font, any script incl. Devanagari,
Arabic, CJK). OpenCV builds the design (outline, shadow, glow, gradient, boxes, word highlight,
animation, tilt), analyses frames to pick a readable position and colors, and composites the
result. Rendered text images are cached, so a caption on screen for 90 frames is drawn a few times.

A *design* (style) is a flat dict; see DEFAULT_STYLE for every key and PRESETS for ready-made looks.
Sizes inside a design are fractions of the font size, so a design looks the same at any resolution.
"""

from __future__ import annotations

import difflib
import os
import re
import sys
import threading
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .workspace import ProjectError

# ---- fonts ---------------------------------------------------------------------

FONT_EXTS = {".ttf", ".otf", ".ttc", ".otc"}


def font_dirs() -> list[Path]:
    home = Path.home()
    extra = [Path(p).expanduser() for p in os.environ.get("FLOWEDITS_FONT_DIRS", "").split(os.pathsep) if p]
    if sys.platform == "darwin":
        dirs = ["/System/Library/Fonts", "/Library/Fonts", home / "Library/Fonts"]
    elif sys.platform == "win32":
        dirs = ["C:/Windows/Fonts", Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/Windows/Fonts"]
    else:
        dirs = ["/usr/share/fonts", "/usr/local/share/fonts", home / ".fonts", home / ".local/share/fonts"]
    return extra + [Path(d) for d in dirs]


@lru_cache(maxsize=1)
def font_index() -> tuple[dict, ...]:
    """Every installed font face: family, style, file and face index (fonts in .ttc files are numbered)."""
    out, seen = [], set()
    for d in font_dirs():
        if not d.is_dir():
            continue
        for path in sorted(d.rglob("*")):
            if path.suffix.lower() not in FONT_EXTS:
                continue
            for idx in range(64):
                try:
                    family, style = ImageFont.truetype(str(path), 12, index=idx).getname()
                except Exception:
                    break
                family, style = family or path.stem, style or "Regular"
                if (family, style) not in seen and not family.startswith("."):
                    seen.add((family, style))
                    out.append({"name": f"{family} {style}", "family": family, "style": style,
                                "path": str(path), "index": idx})
                if path.suffix.lower() not in (".ttc", ".otc"):
                    break
    return tuple(out)


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


_PLAIN_STYLES = {"regular", "roman", "book", "normal", "medium", "plain"}


def resolve_font(spec: str) -> tuple[str, int]:
    """A font name ("Futura", "Avenir Next Bold", "impact") or a font file -> (path, face index)."""
    p = Path(os.path.expanduser(str(spec).strip().strip("'\"")))
    if p.suffix.lower() in FONT_EXTS or os.sep in str(spec):
        if not p.is_file():
            raise ProjectError(f"font file not found: {p}")
        return str(p), 0
    want = _tokens(spec)
    joined = "".join(want)
    if not want:
        raise ProjectError("empty font name")
    best, best_score = None, -1e9
    for f in font_index():
        fam, sty = "".join(_tokens(f["family"])), "".join(_tokens(f["style"]))
        if joined == fam + sty or joined == fam + "".join(t for t in _tokens(f["style"]) if t not in _PLAIN_STYLES):
            score = 300.0
        elif joined == fam:
            score = 200.0
        elif joined in fam + sty or all(t in fam + sty for t in want):
            score = 100.0
        else:
            continue
        if sty in _PLAIN_STYLES:
            score += 20
        if "italic" in sty and "italic" not in joined and "oblique" not in joined:
            score -= 30
        score -= len(fam + sty) * 0.1
        if score > best_score:
            best, best_score = f, score
    if best is None:
        families = sorted({f["family"] for f in font_index()})
        close = difflib.get_close_matches(spec, families, n=8, cutoff=0.4)
        hint = f" Close matches: {', '.join(close)}." if close else ""
        raise ProjectError(f"font {spec!r} is not installed.{hint} Call list_fonts to see what's available, "
                           "or pass the path of a .ttf/.otf file.")
    return best["path"], best["index"]


def list_fonts(query: str | None = None, limit: int = 200) -> dict:
    fonts = font_index()
    if query:
        q = "".join(_tokens(query))
        hits = [f for f in fonts if q in "".join(_tokens(f["name"]))]
        return {"query": query, "matches": [{k: f[k] for k in ("name", "family", "style", "path")}
                                            for f in hits[:limit]], "total": len(hits)}
    families: dict[str, list[str]] = {}
    for f in fonts:
        families.setdefault(f["family"], []).append(f["style"])
    names = sorted(families)
    return {"families": [{"family": n, "styles": families[n][:12]} for n in names[:limit]],
            "total_families": len(names), "truncated": len(names) > limit}


# Fallbacks when no font is chosen: a bold Latin font, or one that covers the text's script.
_LATIN_BOLD = ["Arial Bold", "Helvetica Neue Bold", "DejaVu Sans Bold", "Liberation Sans Bold", "Arial"]
_SCRIPT_FONTS = {
    "devanagari": ["Kohinoor Devanagari Semibold", "Devanagari Sangam MN Bold", "Noto Sans Devanagari Bold",
                   "Nirmala UI Bold"],
    "bengali": ["Kohinoor Bangla Semibold", "Noto Sans Bengali Bold", "Nirmala UI Bold"],
    "gujarati": ["Kohinoor Gujarati Semibold", "Noto Sans Gujarati Bold", "Nirmala UI Bold"],
    "telugu": ["Kohinoor Telugu Semibold", "Noto Sans Telugu Bold", "Nirmala UI Bold"],
    "tamil": ["Tamil Sangam MN Bold", "Noto Sans Tamil Bold", "Nirmala UI Bold"],
    "arabic": ["SF Arabic Bold", "Geeza Pro Bold", "Noto Sans Arabic Bold", "Arial Bold"],
    "hebrew": ["SF Hebrew Bold", "Arial Hebrew Bold", "Noto Sans Hebrew Bold", "Arial Bold"],
    "cjk": ["Hiragino Sans GB W6", "PingFang SC Semibold", "Apple SD Gothic Neo Bold", "Noto Sans CJK SC Bold",
            "Microsoft YaHei Bold"],
}
_ANY = ["Arial Unicode MS", "DejaVu Sans", "Arial"]
_RANGES = [("devanagari", 0x0900, 0x097F), ("bengali", 0x0980, 0x09FF), ("gujarati", 0x0A80, 0x0AFF),
           ("tamil", 0x0B80, 0x0BFF), ("telugu", 0x0C00, 0x0C7F), ("arabic", 0x0600, 0x06FF),
           ("hebrew", 0x0590, 0x05FF), ("cjk", 0x3040, 0x9FFF), ("cjk", 0xAC00, 0xD7AF)]


def _script(text: str) -> str | None:
    for ch in text:
        c = ord(ch)
        for name, lo, hi in _RANGES:
            if lo <= c <= hi:
                return name
    return None


def _first_font(names) -> tuple[str, int] | None:
    for name in names:
        try:
            return resolve_font(name)
        except ProjectError:
            continue
    return None


def find_font(text: str, font: str | None = None, candidates=()) -> tuple[str | None, int]:
    """The chosen font, else the first installed of `candidates`, else one that can draw the text's script."""
    if font:
        return resolve_font(font)
    script = _script(text)
    names = (_SCRIPT_FONTS.get(script, []) + _ANY) if script else (list(candidates) + _LATIN_BOLD + _ANY)
    return _first_font(names) or (None, 0)


@lru_cache(maxsize=128)
def _font(path: str | None, index: int, size: int) -> ImageFont.FreeTypeFont:
    if path is None:
        return ImageFont.load_default(size=size)
    return ImageFont.truetype(path, size=size, index=index)


def parse_color(value: str | None, default=(255, 255, 255)) -> tuple[int, int, int]:
    """'#RRGGBB' / '#RGB' -> (R, G, B)."""
    if not value:
        return default
    v = str(value).strip().lstrip("#")
    if len(v) == 3:
        v = "".join(c * 2 for c in v)
    if not re.fullmatch(r"[0-9a-fA-F]{6}", v):
        raise ProjectError(f"color must be hex like #RRGGBB (got {value!r})")
    return int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16)


def to_hex(bgr) -> str:
    b, g, r = (int(round(float(v))) for v in bgr)
    return f"#{r:02X}{g:02X}{b:02X}"


# ---- designs -------------------------------------------------------------------

DEFAULT_STYLE: dict = {
    "font": None,                 # installed font name ("Futura Bold") or a .ttf/.otf path; None = automatic
    "font_size": None,            # px; None = 6.5% of the shorter side of the output x font_scale
    "font_scale": 1.0,
    "color": "#FFFFFF",           # text fill ("auto" = picked from the video)
    "gradient": None,             # ["#top", "#bottom"] fill instead of color
    "gradient_direction": "vertical",
    "outline_color": "#000000",   # None = no outline
    "outline_width": 0.07,        # x font size
    "shadow_color": None,         # drop shadow
    "shadow_offset": [0.05, 0.07],
    "shadow_blur": 0.06,
    "shadow_opacity": 0.75,
    "glow_color": None,           # neon glow
    "glow_radius": 0.25,
    "glow_strength": 1.2,
    "box_color": None,            # background box ("auto" = only when the area is busy)
    "box_opacity": 0.6,
    "box_radius": 0.3,
    "box_padding": 0.35,
    "highlight_color": None,      # color of the word being spoken ("auto" = accent from the video)
    "highlight_style": "text",    # text = recolor the word; box = colored box behind it
    "uppercase": False,
    "align": "center",
    "line_spacing": 1.15,
    "position": "bottom",         # bottom | top | center | auto | [x, y] center point in fractions
    "margin": 0.08,               # from the edge, fraction of the output height
    "max_width": 0.88,            # wrap width, fraction of the output width
    "animation": "none",          # none | fade | pop | slide_up | word_by_word
    "animation_seconds": 0.18,
    "rotate": 0.0,                # tilt in degrees (counter-clockwise)
    "opacity": 1.0,
}

PRESETS: dict[str, dict] = {
    "classic": {},
    "bold_pop": {"fonts": ["Impact", "Anton", "Arial Black", "Helvetica Neue Condensed Black"], "uppercase": True,
                 "outline_width": 0.11, "highlight_color": "#FFE500", "animation": "pop", "shadow_color": "#000000",
                 "shadow_offset": [0.03, 0.06], "shadow_blur": 0.02, "font_scale": 1.15},
    "karaoke": {"highlight_color": "#00E5FF", "outline_width": 0.08},
    "highlight_box": {"fonts": ["Montserrat Black", "Avenir Next Heavy", "Arial Black"], "uppercase": True,
                      "highlight_color": "#7C4DFF", "highlight_style": "box", "outline_width": 0.05},
    "word_by_word": {"animation": "word_by_word", "uppercase": True, "outline_width": 0.09, "font_scale": 1.1},
    "neon": {"fonts": ["Avenir Next Demi Bold", "Futura Medium", "Arial Rounded MT Bold"], "outline_color": None,
             "glow_color": "#FF2BD6", "glow_radius": 0.3, "glow_strength": 1.8, "color": "#FFF5FE"},
    "boxed": {"outline_color": None, "box_color": "#000000", "box_opacity": 0.72},
    "minimal": {"fonts": ["Helvetica Neue Medium", "Avenir Next Medium", "Arial"], "outline_color": None,
                "shadow_color": "#000000", "shadow_opacity": 0.85, "shadow_blur": 0.12, "shadow_offset": [0, 0.04],
                "font_scale": 0.8},
    "gradient": {"fonts": ["Arial Black", "Futura Bold"], "gradient": ["#FFE082", "#FF6F00"],
                 "outline_color": "#2B1500", "outline_width": 0.06, "uppercase": True},
    "retro": {"fonts": ["Cooper Black", "Rockwell Extra Bold", "Rockwell Bold", "Georgia Bold"],
              "color": "#FFF3C4", "outline_color": "#3B1F0E", "outline_width": 0.06, "shadow_color": "#E4572E",
              "shadow_offset": [0.08, 0.08], "shadow_blur": 0.0, "shadow_opacity": 1.0, "rotate": -3},
    "typewriter": {"fonts": ["American Typewriter Semibold", "Courier New Bold", "Courier"], "color": "#141414",
                   "outline_color": None, "box_color": "#FFFFFF", "box_opacity": 0.92, "box_radius": 0.08,
                   "animation": "word_by_word"},
    "title": {"position": "center", "font_scale": 1.7, "animation": "fade", "animation_seconds": 0.5,
              "shadow_color": "#000000", "outline_width": 0.04},
}
ANIMATIONS = ("none", "fade", "pop", "slide_up", "word_by_word")
COLOR_KEYS = ("color", "outline_color", "shadow_color", "glow_color", "box_color", "highlight_color")
AUTO_KEYS = ("color", "outline_color", "box_color", "highlight_color", "position")


def build_style(preset: str | None = None, **overrides) -> dict:
    """DEFAULT_STYLE <- preset <- overrides (None = not given; "" or "none" clears an optional color)."""
    if preset and preset not in PRESETS:
        raise ProjectError(f"unknown preset {preset!r}; choose one of: {', '.join(PRESETS)}")
    style = {**DEFAULT_STYLE, **PRESETS.get(preset or "classic", {})}
    for k, v in overrides.items():
        if v is None:
            continue
        if k not in DEFAULT_STYLE and k != "fonts":
            raise ProjectError(f"unknown design key {k!r}; valid keys: {', '.join(DEFAULT_STYLE)}")
        if isinstance(v, str) and v.lower() in ("", "none", "off") and k in COLOR_KEYS + ("gradient",):
            v = None
        style[k] = v
    if preset:
        style["preset"] = preset
    return validate_style(style)


def validate_style(s: dict) -> dict:
    for k in COLOR_KEYS:
        if s.get(k) and s[k] != "auto":
            parse_color(s[k])
    if s.get("gradient"):
        g = s["gradient"]
        if not isinstance(g, (list, tuple)) or len(g) < 2:
            raise ProjectError('gradient must be a list of 2+ hex colors, e.g. ["#FFD54F", "#FF6F00"]')
        for c in g:
            parse_color(c)
    if s["animation"] not in ANIMATIONS:
        raise ProjectError(f"animation must be one of {', '.join(ANIMATIONS)}")
    if s["highlight_style"] not in ("text", "box"):
        raise ProjectError("highlight_style must be text or box")
    if s["align"] not in ("left", "center", "right"):
        raise ProjectError("align must be left, center or right")
    pos = s["position"]
    if not (pos in ("bottom", "top", "center", "auto") or (isinstance(pos, (list, tuple)) and len(pos) == 2)):
        raise ProjectError("position must be bottom, top, center, auto or [x, y] fractions of the frame")
    if s.get("font"):
        resolve_font(s["font"])
    return s


# ---- drawing --------------------------------------------------------------------


def _layout(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[list[int]]:
    """Word indices per line, wrapped to max_width ("\\n" forces a break)."""
    words = text.replace("\n", " \n ").split(" ")
    lines: list[list[int]] = [[]]
    flat: list[str] = []
    for w in words:
        if w == "\n":
            lines.append([])
            continue
        if not w:
            continue
        idx = len(flat)
        flat.append(w)
        trial = " ".join(flat[i] for i in lines[-1] + [idx])
        if lines[-1] and draw.textlength(trial, font=font) > max_width:
            lines.append([idx])
        else:
            lines[-1].append(idx)
    return [ln for ln in lines if ln] or [[]]


def _over(rgb: np.ndarray, a: np.ndarray, color, alpha: np.ndarray) -> None:
    """Composite `color` (BGR, or an image) with `alpha` over the canvas (straight alpha), in place."""
    alpha = np.clip(alpha, 0, 1)
    out_a = alpha + a * (1 - alpha)
    col = np.asarray(color, np.float32)
    num = col * alpha[..., None] + rgb * (a * (1 - alpha))[..., None]
    rgb[:] = num / np.maximum(out_a, 1e-6)[..., None]
    a[:] = out_a


def _bgr(hex_color) -> tuple[float, float, float]:
    r, g, b = parse_color(hex_color)
    return float(b), float(g), float(r)


def text_image(text: str, size: int, max_width: int, style: dict | None = None, active_word: int | None = None,
               visible_words: int | None = None) -> np.ndarray:
    """The text drawn with a design, as a BGRA image.

    active_word: index of the word to highlight; visible_words: draw only the first N words (the layout
    stays the same, so captions don't jump while they are revealed).
    """
    s = style if style is not None else DEFAULT_STYLE
    words_text = text.upper() if s.get("uppercase") else text
    path, index = find_font(words_text, s.get("font"), s.get("fonts", ()))
    font = _font(path, index, max(4, int(size)))
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    lines = _layout(probe, words_text, font, max_width)
    words = [w for w in words_text.replace("\n", " ").split(" ") if w]

    stroke = int(round(size * s["outline_width"])) if s.get("outline_color") else 0
    box_pad = int(round(size * s["box_padding"])) if s.get("box_color") else 0
    glow_r = size * s["glow_radius"] if s.get("glow_color") else 0.0
    sdx, sdy = ((size * s["shadow_offset"][0], size * s["shadow_offset"][1]) if s.get("shadow_color") else (0, 0))
    s_blur = size * s["shadow_blur"] if s.get("shadow_color") else 0.0
    hl_pad = int(round(size * 0.14)) if s.get("highlight_color") and s["highlight_style"] == "box" else 0
    extra = int(np.ceil(max(glow_r * 2.2, abs(sdx) + s_blur * 2.5, abs(sdy) + s_blur * 2.5, hl_pad))) + 2

    ascent, descent = font.getmetrics()
    line_h = int(round((ascent + descent) * s["line_spacing"]))
    space = probe.textlength(" ", font=font)
    line_w = [probe.textlength(" ".join(words[i] for i in ln), font=font) if ln else 0 for ln in lines]
    inner = stroke + box_pad
    block_w = int(np.ceil(max(line_w) if line_w else 0)) + 2 * inner
    block_h = line_h * (len(lines) - 1) + ascent + descent + 2 * inner
    W, H = block_w + 2 * extra, block_h + 2 * extra

    fill_m = Image.new("L", (W, H), 0)
    stroke_m = Image.new("L", (W, H), 0)
    hl_m = Image.new("L", (W, H), 0)
    df, ds, dh = ImageDraw.Draw(fill_m), ImageDraw.Draw(stroke_m), ImageDraw.Draw(hl_m)
    hl_rect = None
    per_word = visible_words is not None
    for n, ln in enumerate(lines):
        if not ln:
            continue
        lw = line_w[n]
        x0 = extra + inner + {"left": 0, "right": block_w - 2 * inner - lw}.get(s["align"], (block_w - 2 * inner - lw) / 2)
        y = extra + inner + n * line_h
        if not per_word:
            line_text = " ".join(words[i] for i in ln)
            df.text((x0, y), line_text, font=font, fill=255)
            if stroke:
                ds.text((x0, y), line_text, font=font, fill=255, stroke_width=stroke, stroke_fill=255)
        x = x0
        for i in ln:
            w_len = probe.textlength(words[i], font=font)
            if per_word and i < visible_words:
                df.text((x, y), words[i], font=font, fill=255)
                if stroke:
                    ds.text((x, y), words[i], font=font, fill=255, stroke_width=stroke, stroke_fill=255)
            if i == active_word and (not per_word or i < visible_words):
                dh.text((x, y), words[i], font=font, fill=255)
                hl_rect = (x - hl_pad, y - hl_pad * 0.5, x + w_len + hl_pad, y + ascent + descent + hl_pad * 0.5)
            x += w_len + space

    fill = np.asarray(fill_m, np.float32) / 255.0
    outer = np.maximum(np.asarray(stroke_m, np.float32) / 255.0, fill) if stroke else fill
    rgb = np.zeros((H, W, 3), np.float32)
    a = np.zeros((H, W), np.float32)

    if s.get("box_color"):
        box = Image.new("L", (W, H), 0)
        ImageDraw.Draw(box).rounded_rectangle([extra, extra, extra + block_w - 1, extra + block_h - 1],
                                              radius=int(size * s["box_radius"]), fill=255)
        _over(rgb, a, _bgr(s["box_color"]), np.asarray(box, np.float32) / 255.0 * s["box_opacity"])
    if s.get("shadow_color"):
        m = cv2.warpAffine(outer, np.float32([[1, 0, sdx], [0, 1, sdy]]), (W, H))
        if s_blur > 0.3:
            m = cv2.GaussianBlur(m, (0, 0), sigmaX=s_blur)
        _over(rgb, a, _bgr(s["shadow_color"]), m * s["shadow_opacity"])
    if s.get("glow_color") and glow_r > 0:
        wide = cv2.GaussianBlur(outer, (0, 0), sigmaX=max(0.5, glow_r))
        tight = cv2.GaussianBlur(outer, (0, 0), sigmaX=max(0.5, glow_r / 3))
        _over(rgb, a, _bgr(s["glow_color"]), np.clip((wide + 0.7 * tight) * s["glow_strength"], 0, 1))
    if hl_rect and s["highlight_style"] == "box":
        hb = Image.new("L", (W, H), 0)
        ImageDraw.Draw(hb).rounded_rectangle(hl_rect, radius=int(size * 0.18), fill=255)
        _over(rgb, a, _bgr(s["highlight_color"]), np.asarray(hb, np.float32) / 255.0)
    if stroke:
        _over(rgb, a, _bgr(s["outline_color"]), outer)
    # Fill: solid or gradient, with the active word recolored.
    if s.get("gradient"):
        stops = np.float32([_bgr(c) for c in s["gradient"]])
        n = H if s["gradient_direction"] == "vertical" else W
        pos = np.linspace(0, len(stops) - 1, n)
        lo = np.floor(pos).astype(int).clip(0, len(stops) - 2)
        ramp = stops[lo] + (stops[lo + 1] - stops[lo]) * (pos - lo)[:, None]
        color = np.repeat(ramp[:, None, :], W, 1) if s["gradient_direction"] == "vertical" else \
            np.repeat(ramp[None, :, :], H, 0)
    else:
        color = np.empty((H, W, 3), np.float32)
        color[:] = _bgr(s["color"] if s.get("color") not in (None, "auto") else "#FFFFFF")
    if hl_rect and s["highlight_style"] == "text":
        hl = np.asarray(hl_m, np.float32)[..., None] / 255.0
        color = color * (1 - hl) + np.float32(_bgr(s["highlight_color"])) * hl
    _over(rgb, a, color, fill)

    out = np.dstack([np.clip(rgb, 0, 255), np.clip(a * s.get("opacity", 1.0), 0, 1) * 255]).astype(np.uint8)
    if s.get("rotate"):
        out = _rotate(out, float(s["rotate"]))
    return out


def _rotate(img: np.ndarray, degrees: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))


def overlay(frame: np.ndarray, image_bgra: np.ndarray, x: int, y: int, alpha: float = 1.0) -> np.ndarray:
    """Alpha-composite image_bgra onto frame at (x, y), clipped to the frame. Modifies frame in place."""
    fh, fw = frame.shape[:2]
    ih, iw = image_bgra.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(fw, x + iw), min(fh, y + ih)
    if x1 <= x0 or y1 <= y0 or alpha <= 0:
        return frame
    src = image_bgra[y0 - y:y1 - y, x0 - x:x1 - x]
    a = src[:, :, 3:4].astype(np.float32) / 255.0 * alpha
    roi = frame[y0:y1, x0:x1, :3].astype(np.float32)
    frame[y0:y1, x0:x1, :3] = np.clip(roi * (1 - a) + src[:, :, :3] * a, 0, 255).astype(np.uint8)
    return frame


# ---- captions as an output layer --------------------------------------------------

_cache_lock = threading.Lock()


def font_px(style: dict, out_w: int, out_h: int) -> int:
    return int(style.get("font_size") or max(10, round(min(out_w, out_h) * 0.065 * style.get("font_scale", 1.0))))


def _word_state(entry: dict, style: dict, t: float | None) -> tuple[int | None, int | None]:
    """(active word, visible words) at time t."""
    words = entry.get("words")
    if t is None or not words:
        return None, None
    started = [n for n, w in enumerate(words) if w["start"] <= t + 1e-6]
    active = started[-1] if started else None
    if not style.get("highlight_color"):
        active = None
    visible = (len(started) or 1) if style.get("animation") == "word_by_word" else None
    return active, visible


def caption_image(project_cache: dict, entry: dict, out_w: int, out_h: int, t: float | None = None):
    """(BGRA image, x, y, alpha) for one caption at time t on an out_w x out_h frame."""
    s = entry["style"]
    active, visible = _word_state(entry, s, t)
    key = (entry["text"], entry.get("style_id", 0), out_w, out_h, active, visible)
    cache = project_cache.setdefault("caption_images", {})
    img = cache.get(key)
    if img is None:
        size = font_px(s, out_w, out_h)
        img = text_image(entry["text"], size, int(out_w * s["max_width"]), s, active, visible)
        with _cache_lock:
            if len(cache) > 1024:
                cache.clear()
            cache[key] = img
    ih, iw = img.shape[:2]
    pos = s["position"]
    margin = int(out_h * s["margin"])
    if isinstance(pos, (list, tuple)):
        x, y = int(pos[0] * out_w - iw / 2), int(pos[1] * out_h - ih / 2)
    else:
        x = (out_w - iw) // 2
        y = {"top": margin, "center": (out_h - ih) // 2}.get(pos, out_h - margin - ih)

    alpha = 1.0
    anim = s.get("animation", "none")
    if t is not None and anim in ("fade", "pop", "slide_up") and "start" in entry:
        p = float(np.clip((t - entry["start"]) / max(0.01, s["animation_seconds"]), 0, 1))
        if anim == "fade":
            alpha = p
        elif anim == "slide_up":
            alpha, y = p, y + int((1 - p) * font_px(s, out_w, out_h) * 0.6)
        elif anim == "pop" and p < 1:
            k = 0.7 + 0.3 * (1 + 2.2 * (p - 1) ** 3 + 1.2 * (p - 1) ** 2)  # ease-out with a small overshoot
            nw, nh = max(1, int(iw * k)), max(1, int(ih * k))
            cx, cy = x + iw // 2, y + ih // 2
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            x, y = cx - nw // 2, cy - nh // 2
    return img, x, y, alpha


def draw_captions(project_cache: dict, frame: np.ndarray, entries: list[dict], t: float | None = None) -> np.ndarray:
    h, w = frame.shape[:2]
    out = np.array(frame)
    for entry in entries:
        img, x, y, alpha = caption_image(project_cache, entry, w, h, t)
        overlay(out, img, x, y, alpha)
    return out


# ---- reading the video to choose a design (OpenCV analysis) -------------------------

ZONES = {"top": (0.04, 0.30), "center": (0.36, 0.64), "bottom": (0.70, 0.96)}


def analyze_frames(samples: list[np.ndarray]) -> dict:
    """Brightness and busyness where captions could go, the video's color palette, and a suggested design."""
    if not samples:
        return {}
    small = [cv2.resize(s, (360, max(1, round(s.shape[0] * 360 / s.shape[1]))), interpolation=cv2.INTER_AREA)
             for s in samples]
    zones = {}
    for name, (a, b) in ZONES.items():
        lum, busy = [], []
        for img in small:
            h = img.shape[0]
            band = cv2.cvtColor(img[int(h * a):int(h * b)], cv2.COLOR_BGR2GRAY)
            lum.append(float(band.mean()))
            busy.append(float((cv2.Canny(band, 60, 160) > 0).mean()))
        zones[name] = {"brightness": round(float(np.mean(lum)), 1), "busyness": round(float(np.mean(busy)), 3)}

    px = np.concatenate([s.reshape(-1, 3) for s in small]).astype(np.float32)
    px = px[np.random.default_rng(0).choice(len(px), min(len(px), 30000), replace=False)]
    k = 5
    _, labels, centers = cv2.kmeans(px, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 2,
                                    cv2.KMEANS_PP_CENTERS)
    share = np.bincount(labels.ravel(), minlength=k) / len(labels)
    order = np.argsort(-share)
    palette = [{"color": to_hex(centers[i]), "share": round(float(share[i]), 3)} for i in order]
    hsv = cv2.cvtColor(np.uint8(centers[None]), cv2.COLOR_BGR2HSV)[0].astype(np.float32)
    vivid = hsv[:, 1] * hsv[:, 2] / 255.0
    best = int(np.argmax(vivid))
    if vivid[best] > 90:
        acc = hsv[best].copy()
        acc[1], acc[2] = max(acc[1], 200), 255  # the video's own hue, pushed to a bright, readable accent
        accent = to_hex(cv2.cvtColor(np.uint8([[acc]]), cv2.COLOR_HSV2BGR)[0, 0])
    else:
        accent = "#FFE500"

    # Bottom is the convention; move to the top only when it is clearly calmer there.
    position = "top" if zones["top"]["busyness"] < zones["bottom"]["busyness"] * 0.6 else "bottom"
    z = zones[position]
    light = z["brightness"] > 170
    suggestion = {
        "position": position,
        "color": "#111111" if light else "#FFFFFF",
        "outline_color": "#FFFFFF" if light else "#000000",
        "box_color": ("#FFFFFF" if light else "#000000") if z["busyness"] > 0.09 else None,
        "highlight_color": accent,
    }
    return {"zones": zones, "palette": palette, "accent_color": accent, "suggested": suggestion,
            "how_to_read": "busyness = share of edge pixels (detail/people) in that band; brightness 0-255."}


def resolve_auto(style: dict, analysis: dict | None) -> dict:
    """Replace "auto" values with the suggestions from analyze_frames."""
    if not any(style.get(k) == "auto" for k in AUTO_KEYS):
        return style
    sug = (analysis or {}).get("suggested") or {}
    out = dict(style)
    for k in AUTO_KEYS:
        if out.get(k) == "auto":
            out[k] = sug.get(k, DEFAULT_STYLE[k])
    return out


# ---- caption timing -----------------------------------------------------------------

_SRT_TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)")


def parse_srt(path: Path) -> list[dict]:
    entries = []
    for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")):
        lines = [ln for ln in block.strip().split("\n") if ln.strip()]
        timing = next((n for n, ln in enumerate(lines) if "-->" in ln), None)
        if timing is None:
            continue
        a, _, b = lines[timing].partition("-->")
        ta, tb = _SRT_TIME.search(a), _SRT_TIME.search(b)
        if not ta or not tb:
            continue
        sec = [int(g[0]) * 3600 + int(g[1]) * 60 + int(g[2]) + int(g[3].ljust(3, "0")[:3]) / 1000
               for g in (ta.groups(), tb.groups())]
        text = "\n".join(re.sub(r"<[^>]+>", "", ln) for ln in lines[timing + 1:]).strip()
        if text and sec[1] > sec[0]:
            entries.append({"start": sec[0], "end": sec[1], "text": text})
    return entries


def estimate_words(entry: dict) -> list[dict]:
    """Word timings spread over a caption by word length (for .srt/text captions without word timing)."""
    words = [w for w in entry["text"].replace("\n", " ").split(" ") if w]
    if not words:
        return []
    span = entry["end"] - entry["start"]
    weights = np.array([len(w) + 2 for w in words], np.float64)
    edges = entry["start"] + np.concatenate([[0], np.cumsum(weights)]) / weights.sum() * span
    return [{"w": w, "start": round(float(edges[n]), 3), "end": round(float(edges[n + 1]), 3)}
            for n, w in enumerate(words)]


def group_words(segments: list[dict], words_per_caption: int | None = None, max_chars: int = 42,
                max_gap: float = 0.6) -> list[dict]:
    """Whisper word timestamps -> short captions that break at pauses, sentence ends and length."""
    words = [w for s in segments for w in s.get("words", [])]
    if not words:  # no word timing: fall back to whole segments
        return [{"start": s["start"], "end": s["end"], "text": s["text"].strip()} for s in segments if s["text"].strip()]
    out: list[dict] = []
    cur: list[dict] = []

    def flush():
        if cur:
            out.append({"start": cur[0]["start"], "end": cur[-1]["end"],
                        "text": " ".join(w["w"].strip() for w in cur).strip(),
                        "words": [{"w": w["w"].strip(), "start": w["start"], "end": w["end"]} for w in cur]})
            cur.clear()

    for w in words:
        if cur:
            text_len = len(" ".join(x["w"].strip() for x in cur)) + 1 + len(w["w"].strip())
            full = (len(cur) >= words_per_caption) if words_per_caption else text_len > max_chars
            if full or w["start"] - cur[-1]["end"] > max_gap:
                flush()
        cur.append(w)
        if not words_per_caption and re.search(r"[.!?।]$", w["w"].strip()):
            flush()
    flush()
    # Keep each caption up a minimum time without overlapping the next one.
    for n, e in enumerate(out):
        nxt = out[n + 1]["start"] if n + 1 < len(out) else e["end"] + 1.0
        e["end"] = round(min(max(e["end"], e["start"] + 0.5), nxt), 3)
        e["start"] = round(e["start"], 3)
    return [e for e in out if e["text"]]


# ---- text replacement for a target -----------------------------------------------------


def dominant_colors(image_bgr: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(background, foreground) BGR colors: the larger and the smaller of two k-means color clusters."""
    px = image_bgr.reshape(-1, 3) if mask is None else image_bgr[mask > 0]
    px = px.astype(np.float32)
    if len(px) > 20000:
        px = px[np.random.default_rng(0).choice(len(px), 20000, replace=False)]
    if len(px) < 2:
        c = px.mean(axis=0) if len(px) else np.float32([128, 128, 128])
        return c, 255 - c
    _, labels, centers = cv2.kmeans(px, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
                                    3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=2)
    bg, fg = (0, 1) if counts[0] >= counts[1] else (1, 0)
    if np.linalg.norm(centers[bg] - centers[fg]) < 40:  # nearly one color: pick a readable contrast
        luma = float(centers[bg] @ np.float32([0.114, 0.587, 0.299]))
        centers[fg] = (20, 20, 20) if luma > 128 else (240, 240, 240)
    return centers[bg], centers[fg]


def replacement_from_text(text: str, target_bgra: np.ndarray, text_rgb=None, background_rgb=None,
                          font: str | None = None, design: dict | None = None) -> np.ndarray:
    """An image with the target's aspect ratio and colors, showing `text` as large as fits.

    `design` may add outline/shadow/glow/gradient/rotate etc. (same keys as caption designs).
    """
    th, tw = target_bgra.shape[:2]
    bg, fg = dominant_colors(target_bgra[:, :, :3], target_bgra[:, :, 3] if target_bgra.shape[2] == 4 else None)
    bg_bgr = tuple(int(v) for v in (background_rgb[::-1] if background_rgb else bg))
    fg_hex = "#%02X%02X%02X" % tuple(int(v) for v in (text_rgb if text_rgb else fg[::-1]))
    style = build_style(**{"outline_color": "none", **(design or {}), "font": font or (design or {}).get("font")})
    if not (design or {}).get("color") and not style.get("gradient"):
        style["color"] = fg_hex
    scale = max(1.0, 600 / max(tw, th))  # draw big, the warp scales it down sharply
    W, H = int(round(tw * scale)), int(round(th * scale))
    canvas = np.zeros((H, W, 4), np.uint8)
    canvas[:, :, :3] = bg_bgr
    canvas[:, :, 3] = 255
    # Largest font size whose wrapped text fits in the box.
    lo, hi, best = 6, max(8, H), None
    while lo <= hi:
        mid = (lo + hi) // 2
        img = text_image(text, mid, int(W * 0.88), style)
        if img.shape[1] <= W * 0.96 and img.shape[0] <= H * 0.92:
            best, lo = img, mid + 1
        else:
            hi = mid - 1
    if best is None:
        best = text_image(text, 6, int(W * 0.88), style)
    overlay(canvas, best, (W - best.shape[1]) // 2, (H - best.shape[0]) // 2)
    return canvas
