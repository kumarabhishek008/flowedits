---
name: flowedits
description: Edit videos, photos and audio with the flowedits MCP server — color correct, brighten, sharpen, crop, rotate or resize (OpenCV, no AI), burn in captions/subtitles or titles, change a sign's text or a logo's color, replace, remove or blur a logo/object in every frame, edit only a time range, split a video into clips by time ranges, extract the voice and transcribe it, remove pauses and fumbles. Use whenever the user wants to change, cut, split or transcribe a video, photo or audio file.
---

# flowedits

Before calling any flowedits MCP tool, read [system_prompt.md](system_prompt.md) in this folder. It maps
what the user asks to the right tool and lists the rules: paths, target images, background jobs,
time formats, and where outputs are saved.

The short version:

1. Open the media: `open_video` or `open_photos`, with `target_image_path` when the user names a thing
   to change.
2. Describe the edit: `apply_to_target`. It's instant and you need only one image.
3. Check the result: `contact_sheet(only_edited=true)`.
4. Produce the output: `render_video` or `save_photos`. If you get a `job_id`, keep calling
   `job_status` until it's done.

For ordinary edits — brightness, contrast, color, black & white, sharpen, denoise, blur/pixelate an
area, vignette, fades — call `adjust_frames`; to crop, go vertical (9:16), rotate, flip or resize, call
`transform_output`. Both are OpenCV only: no generated image needed. For captions burned into the
video call `add_captions` (it transcribes and times them itself); to change the words on a sign or logo
use `apply_to_target(operation="replace_text", text=...)`, and `operation="recolor"` to change its color.
Caption and text designs (font, preset, glow, gradient, word highlight, animation, "auto" colors read
from the video) are tried with `preview_text_design` first; `list_fonts` shows installed fonts.

For other tasks: `split_video(video_path, time_frames=[...])` cuts clips,
`extract_audio(media_path)` returns the speech as text, and `analyze_cuts` → `apply_cuts` removes pauses
and fumbles.

More task recipes are available as skills. Call `read_skill()` to list them.
