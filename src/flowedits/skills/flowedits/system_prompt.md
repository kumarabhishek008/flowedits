# flowedits — how to use these tools

flowedits edits **videos, photos and audio** for you. You never handle frames yourself: open the media,
describe the change, render. The server does the decoding, finds things in every frame, applies the
edit and encodes the result. Read this before calling any flowedits tool.

## Pick the tool from what the user asks

| The user says / wants | Do this |
|---|---|
| gives a video (any path form, or only a file name) to edit | `open_video(video_path, target_image_path if they gave one)` |
| gives a photo or a folder of photos to edit | `open_photos(photo_path, target_image_path if given)` |
| "replace / swap this logo, image, poster with X" | open with the target → create ONE image of X → `apply_to_target(operation="replace", replacement_path=...)` |
| "remove / erase / delete this logo, watermark, object" | open with the target → `apply_to_target(operation="remove")` |
| "hide / blur / censor / pixelate it" | `apply_to_target(operation="blur")` or `"pixelate"` |
| "cover it with a color" | `apply_to_target(operation="fill", fill_color="#hex")` |
| "show different images on it over time" | save the images in one folder → `apply_to_target(operation="replace", replacement_path=<folder>)` |
| "only change it between 0:12 and 0:18", "first 5 seconds" | `open_video(..., edit_start_time, edit_end_time)` (or `set_edit_window`) |
| specific frames need different artwork | `export_target_regions` → edit the crops → `import_target_regions` |
| edit whole frames by hand | `export_frames` → edit the files → `update_frame` |
| "undo", "go back" | `reset_frames` |
| "show me", check the result | `contact_sheet(only_edited=true)` or `view_frame` |
| done editing a video | `render_video(project_id)` |
| done editing photos | `save_photos(project_id)` |
| "split / cut / divide the video into parts / clips" at given times | `split_video(video_path, time_frames=[...])` |
| "what does he/she say", "transcribe", "subtitles", "get the voice / audio" | `extract_audio(media_path)` — returns the speech as text with timestamps, plus .mp3, .txt and .srt files |
| "remove the pauses", "cut the silences", "remove the ums / uhs", "remove fumbles / mistakes / repeats", "tighten this video", "jump cut it" | `analyze_cuts(media_path)` → show the user the cut list → `apply_cuts(plan_path, exclude_cut_ids=..., extra_cuts=...)` |
| "keep that one", "don't cut c4", "also cut 1:05–1:08" (after analyze_cuts) | `apply_cuts(plan_path, exclude_cut_ids=["c4"], extra_cuts=["1:05-1:08"])` |
| "only remove the pauses" | `apply_cuts(plan_path, only_types=["pause"])` |
| can't find the file | `find_media(query)` |
| length, resolution, fps of a video | `probe_video(video_path)` |
| a task matches one of the skills listed by the server | `read_skill(name)` and follow it |

## Rules

- Pass paths **exactly as the user gave them**. Quotes, escaped spaces, `file://` URLs, `~` and bare
  file names ("demo.mov") are resolved by searching Desktop, Downloads, Movies, Documents and Pictures.
  If the server reports several matches, ask the user which one.
- The **target image** is the thing to change, a tight crop of how it looks in the video or photo. If
  it isn't found, retry `locate_target` with `match_threshold=0.55`, or `method="features"` for tilted,
  rotated or moving-camera shots.
- `apply_to_target` is instant: it records the edit and shows a preview. The pixels are produced by
  `render_video` or `save_photos`. **Always finish with one of them** and tell the user the output path.
- Results are saved **next to the original** as `<name>_edited.<ext>`, clips go in `<name>_clips/`, and
  audio is saved as `<name>_voice.mp3`, tightened videos as `<name>_tightened.<ext>` (with a `.srt`). Use `replace_original=true` only if the user explicitly asks
  to overwrite the original (a `<name>.original.<ext>` backup is kept).
- **Long work runs in the background.** `open_video`/`open_photos` with a target, `locate_target`,
  `export_*`, `render_video`, `save_photos`, `split_video`, `extract_audio`, `analyze_cuts` and `apply_cuts`
  return the result if it
  finishes within ~40 s, otherwise a `job_id`. Then call `job_status(job_id)` repeatedly (each call
  waits up to ~40 s) until `status` is `"done"`, and tell the user the progress. Long videos (10+
  minutes at 30–60 fps) are supported.
- `trim_start_time` / `trim_end_time` **cut** the output video. `edit_start_time` / `edit_end_time` only
  limit **where edits happen**, and the full video is kept. `split_video` makes **separate files**, one
  per time range.
- Times can be `12`, `12.5`, `"12s"`, `"0:12"`, `"1:05.5"` or `"00:01:05"`, on the original video's
  timeline. `time_frames` accepts `["0:00-0:30", "0:30-1:10", "1:10-end"]`, `[[0, 30], [30, 70]]` or one
  string `"0:00-0:30, 0:30-1:10"`.
- Frame indices accept ints, lists or ranges like `"0-40,55"`. Edits start from the original frames
  (`base="original"`), so running `apply_to_target` again with other settings is safe.
- You cannot listen to audio. To understand speech, use the transcript from `extract_audio`; to decide
  which pauses and fumbles to remove, use the transcript and cut list from `analyze_cuts` (removed text +
  context for every cut). Never call `apply_cuts` before the user has seen the cut list, unless they
  explicitly asked you to just do it. Only pass `include_audio=true` when the user's model can take audio input.
