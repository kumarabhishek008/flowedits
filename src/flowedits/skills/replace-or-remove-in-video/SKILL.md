---
name: replace-or-remove-in-video
description: Replace, remove, blur or recolor a logo, watermark, sign, poster or product that appears throughout a video or in photos — including only during a time range — with the flowedits MCP tools.
---

# Replace or remove something in a video

1. **Open with the target.** Call `open_video(video_path, target_image_path=<image of the thing>)`. Use
   `open_photos` for photos. Add `edit_start_time` / `edit_end_time` if only part of the video should
   change. If you get a `job_id`, call `job_status` until it's done.
2. **Check the detection.** The preview shows the target outlined, and the reply lists
   `time_ranges_with_target`.
   - Too few frames matched: call `locate_target` again with `match_threshold=0.55`, or
     `method="features"` for tilted, rotated or moving-camera shots.
   - The wrong thing is outlined: ask the user for a tighter crop of the target.
3. **Apply the edit once.** It's recorded for every frame where the target appears:
   - new words on a sign/logo/label: `apply_to_target(operation="replace_text", text="NEW TEXT")`. The
     server draws it in the target's own colors (override with `text_color` / `background_color`), so
     no image needs to be created
   - new color: `apply_to_target(operation="recolor", fill_color="#E53935")`; shading is kept
   - replace with a picture: create ONE image (see [references/replacement-images.md](references/replacement-images.md)),
     then `apply_to_target(operation="replace", replacement_path=...)`
   - remove: `apply_to_target(operation="remove")`
   - hide: `operation="blur"` or `"pixelate"`
   - solid color: `operation="fill"` with `fill_color`
   - lighting changes during the shot: add `match_lighting=true` to `replace` / `replace_text`
4. **Verify** with `contact_sheet(only_edited=true)`. To adjust, call `apply_to_target` again; it
   replaces the earlier edit on those frames.
5. **Produce the output** with `render_video` (or `save_photos`), then poll `job_status`. Tell the user
   the `output_path`.
