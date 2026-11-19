# flowedits

An MCP server for editing videos frame by frame (and photos the same way), cutting videos into clips,
turning their speech into text, and removing pauses and speech fumbles. The AI agent handles the
creative part: it decides the edit and makes one replacement image (or edits a few crops). The server
does all the mechanical work:

- decoding the video frame by frame (any length; nothing is extracted to disk)
- finding a target image (logo, poster, product, sign...) in **every** frame, including its position,
  scale and perspective
- applying the edit to that target in every frame
- encoding the result with the original audio, saved next to your original

It handles long videos: 10 minutes at 30 fps (18,000 frames) is supported. See
[Long videos](#long-videos).

## How it works

```
video.mp4 ─open_video─► project (frames decoded on demand through ffmpeg pipes)
target.png ───────────► position of the target in each frame   (template match + SIFT homography,
                                                                  parallel, gap filling, smoothing)
ONE image ─apply_to_target─► recorded in the edit recipe       (instant; re-renders if the target
                                                                  is located again)
render_video ─► decode ► apply the recipe to edited frames ► encode ─► video_edited.mp4 (+ audio)
```

Edits are stored as a **recipe**, an ordered list of operations, not as edited pixels.
`apply_to_target` returns instantly with a preview. The pixels are produced in one streaming pass by
`render_video` (videos) or `save_photos` (photos). Frames without edits pass straight through.

## Tools

The model reads [`system_prompt.md`](src/flowedits/skills/flowedits/system_prompt.md) before using any tool
(see [Guide and skills](#guide-and-skills)). It's a table of **what the user says → which tool to call**,
plus the rules. Every tool description also starts with "Use when…" and has MCP hints (read-only /
destructive).

| Tool | Use when |
|---|---|
| `open_video` | The user wants to change a video. Opens it and, with `target_image_path`, finds that image in every frame. `edit_start_time`/`edit_end_time` limit edits to a time period |
| `open_photos` | The user wants to change a photo or a folder of photos (each photo is one frame) |
| `locate_target` | Setting or changing the image to track, or retrying with another threshold/method |
| `set_edit_window` | Limiting (or un-limiting) edits to a time period after opening |
| `apply_to_target` | Changing the target in every frame at once: `replace` (an image, or a folder shown in sequence), `replace_text` (new words drawn in the target's colors, no image needed), `recolor` (new ink color, shading kept), `remove`, `blur`, `pixelate`, `fill`, `highlight`. `match_lighting` makes a replacement follow the scene's brightness |
| `adjust_frames` | Classic edits with OpenCV, no AI: brightness, contrast, exposure, gamma, saturation, hue, temperature/tint, B&W, sepia, invert, auto white balance, auto levels, clarity (CLAHE), denoise, sharpen, blur, pixelate, vignette, fade in/out. On all frames or a time range, the whole frame or a `region` (rect/ellipse, feathered) |
| `add_captions` | Burning captions into the video: transcribes the speech itself (local Whisper, word timing), or uses an `.srt`, or fixed `text` for a title. Styled with real fonts (any script), outline or box, top/bottom/center, Reels-style `words_per_caption` |
| `preview_text_design` / `list_fonts` | Designing captions and text: try a look on a real frame (records nothing) with a preset (`bold_pop`, `karaoke`, `highlight_box`, `word_by_word`, `neon`, `boxed`, `minimal`, `gradient`, `retro`, `typewriter`, `title`), any installed font by name, and gradient/outline/shadow/glow/box/highlight/animation/tilt. `"auto"` values come from OpenCV analysis of the video (calm vs busy areas, brightness, its color palette) |
| `transform_output` | Crop, aspect ratio (e.g. `"9:16"`), rotate 90/180/270, flip, resize of the whole output, applied last when rendering |
| `export_target_regions` / `import_target_regions` | Specific frames need different artwork on the target |
| `export_frames` / `update_frame` | Editing whole frames by hand |
| `reset_frames` | Undo |
| `contact_sheet`, `view_frame`, `list_frames`, `project_status` | Checking tracking and edits (images are returned to the model) |
| `split_video` | Dividing a video into separate clips: `time_frames=["0:00-0:30", "0:30-1:10", "1:10-end"]` makes one file per range |
| `extract_audio` | Getting the voice out of a video or audio file, as text (local Whisper speech-to-text with timestamps) plus `.mp3`, `.txt` and `.srt` files |
| `analyze_cuts` / `apply_cuts` | Removing pauses, ums and fumbles: plan a reviewable cut list, then render `<name>_tightened.<ext>` with subtitles for the new timeline |
| `read_skill` | A request matches one of the [skills](#guide-and-skills) |
| `render_video` | Finished with a video: writes `<name>_edited.<ext>` next to the original, with audio |
| `save_photos` | Finished with photos: writes `<name>_edited.<ext>` next to each original |
| `job_status`, `cancel_job` | A tool returned a `job_id` (long work runs in the background) |
| `find_media`, `probe_video` | Finding a file by name, or reading a video's length / fps / resolution |
| `list_projects`, `delete_project` | Managing earlier projects |

There is also an MCP prompt, `edit_image_in_video(video_path, target_image_path, instruction,
start_time, end_time)`, that walks the agent through the workflow.

### Typical agent session

1. `open_video("~/Movies/ad.mp4", target_image_path="old_logo.png")`: the reply lists the frames and
   times where the logo appears, with a preview.
2. The agent generates `new_logo.png` with its image model.
3. `apply_to_target(project_id, "replace", replacement_path="new_logo.png")`
4. `contact_sheet(project_id, only_edited=true)` to check the result.
5. `render_video(project_id)` → `~/Movies/ad_edited.mp4`

That's five tool calls and one generated image, however long the video is.

## Long videos

A tool that may run for a while (`open_video`/`open_photos` with a target, `locate_target`,
`export_*`, `render_video`, `save_photos`) waits up to about 40 seconds. If it finishes in that time it
returns the result directly. Otherwise it returns a `job_id`, and the agent calls
`job_status(job_id)` (each call waits up to about 40 seconds) until the job is done, reporting
progress and an ETA along the way. This keeps every call under MCP client timeouts. While a job
runs, editing tools on that project are refused with a message naming the job. `cancel_job` stops a
job and removes any partial output.

What makes long videos work:

- **Nothing is extracted.** Frames are decoded on demand through ffmpeg pipes, so 18,000 frames of
  1080p need no temporary disk space (as PNGs they would take about 50 GB).
- **Detection is parallel.** The video is split into chunks, one thread per chunk (up to 8), each
  with its own ffmpeg decoder. Frames are analysed at up to 1280 px wide and positions are scaled
  back to full size.
- **The target is not searched for in every frame while it's missing.** While it's being tracked,
  every frame gets a cheap search near its last size. While it's missing, only every 5th frame gets
  the full search, and when the target reappears the skipped frames are searched backwards, so no
  appearance is missed.
- **Rendering is one pass.** Decode → apply edits → encode with the source audio. Frames without
  edits are copied through untouched.

Benchmark (Apple M5, 10 cores): a 10-minute 1080p, 30 fps video with a moving logo (18,000 frames):

| Step | Time |
|---|---|
| `open_video` | 0.2 s |
| `locate_target` (all 18,000 frames; the logo was found in exactly its 5 on-screen periods) | 92 s |
| `apply_to_target` (replace, 15,005 frames) | 0.2 s |
| `render_video` (standard quality, with audio) | 214 s |

That's about 5 minutes in total, with no temporary disk space. Rendering runs at encoding speed
(edits are applied only to a crop around the target, on a thread pool).
`render_video(quality="draft")` encodes faster for a quick check, and `"high"` gives the best
quality. Use `edit_start_time`/`edit_end_time` when only part of a long video needs changing: only
that part is searched.

## Splitting a video into clips

```
split_video("~/Movies/talk.mp4", time_frames=["0:00-2:30", "2:30-5:00", "5:00-end"])
# -> ~/Movies/talk_clips/talk_part01_00m00s-02m30s.mp4, talk_part02_..., talk_part03_...
```

- `time_frames` accepts `["0:00-0:30", "1:00 to 1:20", "1:10-end"]`, `[[0, 30], [60, 80]]`,
  `[{"start": "0:00", "end": "0:30"}]` or one string `"0:00-0:30, 0:30-1:10"`. `end`, or a missing
  end, means the end of the video. Ranges may overlap or leave gaps.
- `mode="exact"` (the default) cuts on the exact frame and re-encodes. `mode="fast"` copies the
  streams: it's instant and lossless, but cuts snap to keyframes.
- Clips go in `<name>_clips/` next to the video. If that folder already has files, a new
  `_clips_2/` folder is used. Pass `output_dir` to choose the folder. The video doesn't need to be
  opened first.

## Getting the voice as text

```
extract_audio("~/Movies/talk.mp4")
# -> transcript + timestamped segments in the reply,
#    talk_voice.mp3, talk_voice_transcript.txt and talk_voice.srt next to the video
```

LLMs like Claude can't listen to audio through MCP, so `extract_audio` turns speech into text **locally**
with [faster-whisper](https://github.com/SYSTRAN/faster-whisper). No API key is needed, and the model is
downloaded once into the Hugging Face cache on first use.

- `model`: `tiny` / `base` (the default, fast) or `small` / `medium` (more accurate). `large-v3` and
  `turbo` give the best results but are slow on a CPU. `language` is detected automatically.
- `start_time` / `end_time` transcribe part of the file. Timestamps stay on the original timeline.
- `voice_only=true` (the default) saves a cleaned-up voice track (speech band, denoise, loudness).
  The transcript always uses the unfiltered audio.
- `include_audio=true` also attaches the audio file to the reply (up to 10 MB), for models that accept
  audio input.
- Works on audio files too (`.mp3`, `.m4a`, `.wav`, …). Speech-to-text runs in a separate worker
  process, because its decoder library clashes with OpenCV's inside one macOS process.

## Removing pauses and fumbles

Two steps, so the user can check the cut list before anything is rendered. The assistant can't hear
the video, so every cut comes with the words it removes and the words around it.

```
analyze_cuts("~/Movies/vlog.mov")
# -> cut list (id, time, type, confidence, removed text, context) + <name>_cutplan.json
apply_cuts(plan_path, exclude_cut_ids=["c4"], extra_cuts=["1:05.2-1:07.8"])
# -> vlog_tightened.mov + vlog_tightened.srt + a map from original times to new times
```

**What gets cut** (`analyze_cuts`):

- **Pauses:** the audio must be silent (ffmpeg `silencedetect` at 20 dB below the speech's measured
  EBU R128 loudness, usually -35 to -45 dB) *and* the transcript must have no words there. A pause
  longer than `min_pause_seconds` (0.6) is shortened to `max_kept_pause_seconds` (0.35), keeping at
  least `keep_padding_seconds` (0.15) on each side, so the speech still breathes. Whisper's word edges
  are clipped to the measured silence, because without VAD it stretches sentence-final words over the
  pause.
- **Fumbles,** from Whisper word timestamps (VAD off; a disfluency prompt makes it write down "um" and
  "uh"):
  - repeats (keeps the last take)
  - false starts and cut-off words
  - self-corrections ("sorry", "no wait", "let me say that again", "scratch that", "I mean")
  - stutters ("the the", "th- the")
  - fillers ("um", "uh" anywhere; "like", "you know" and "so" only between pauses)

  `fumble_sensitivity` (`low` / `normal` / `high`) changes the repeat window, the fragment length and
  the minimum confidence. Emphasis like "very very" isn't cut at `normal`.
- **Cut edges** fall between words, on frame boundaries. Cuts less than 0.25 s apart are merged
  unless a kept word lies between them.
- The reply lists every cut. With more than 60 cuts, pauses become one summary line and every fumble
  is still listed. The full plan, including every word with its timestamp, is in
  `<name>_cutplan.json`.

**Rendering** (`apply_cuts`):

- **Selection:** the plan's cuts, minus `exclude_cut_ids`, plus `extra_cuts`, optionally filtered with
  `only_types`.
- **Frame-accurate re-encode, in chunks.** Each chunk is at most 24 kept segments and 90 s of source,
  rendered as one small ffmpeg graph and run in parallel. The chunks are joined with the concat
  demuxer: video is copied and audio is encoded once. Frames are selected by number, not by time:
  `-copyts` plus the `fps` filter's 1/fps time base make each frame's timestamp its frame number.
  Every segment is padded or capped to its exact frame and sample count, so audio and video can't
  drift across hundreds of joins. The result is checked: video frames vs decoded audio, within one
  frame.
- **Audio** gets a 15 ms fade-out and fade-in at every join (`audio_crossfade_ms`) to prevent
  clicks. It's a fade rather than an overlapping crossfade, because an overlap would shorten the
  audio at every join and break sync.
- **Kept from the original:** resolution, frame rate (exact NTSC rates like 30000/1001), codec family
  (HEVC stays HEVC 10-bit with the `hvc1` tag for QuickTime), colour range, primaries and transfer
  (e.g. BT.2020 / HLG), the rotation tag, and the audio sample rate and channels.
- **Variable frame rate:** footage with only uneven frame spacing is cut on the source's average
  rate. Videos with long gaps between frames (static screen recordings) are first converted to a
  constant-rate copy.
- **Outputs:** `<name>_tightened.<ext>` and `<name>_tightened.srt` (captions for the new timeline,
  built from the kept words) next to the original, plus `<name>_tightened_timemap.json` mapping
  original times to new times. `replace_original=true` keeps a `<name>.original.<ext>` backup.

Measured on a 5-minute 1080p, 29.97 fps talk (Apple M5, measured while other jobs were running): `analyze_cuts`
(whisper-small) about 1.5 min, `apply_cuts` about 1.5 min. 76 cuts took it from 5:04 to 3:18, and audio
and video were within 12 ms of each other at the end.

## Guide and skills

**`system_prompt.md` is read before any tool is used.** It lives in
[`src/flowedits/skills/flowedits/system_prompt.md`](src/flowedits/skills/flowedits/system_prompt.md) and
reaches the model three ways:

1. It's the server's **MCP instructions**. Claude Code, Claude Desktop and Codex put these in the
   model's context before it calls any tool.
2. It's **attached to the first tool result** of every session, for clients that ignore server
   instructions.
3. It's an MCP resource (`flowedits://system_prompt`) and part of the `flowedits` skill.

**Skills** are task recipes in [`src/flowedits/skills/`](src/flowedits/skills). Each one is a folder
with a `SKILL.md` and optional resource files. That's the same format Claude Code and Codex use.

| Skill | For |
|---|---|
| `flowedits` | The core guide (`SKILL.md` + `system_prompt.md`) |
| `replace-or-remove-in-video` | Replace, remove or blur a logo or object, with a reference on making replacement images |
| `split-video-into-clips` | Turning "cut it into parts" into `time_frames` |
| `transcribe-video` | Transcripts, subtitles, "what is said" |
| `remove-pauses-and-fumbles` | analyze → review the cut list with the user → apply (with a reference on cut types) |

- **In every MCP client:** the server lists all skills in its instructions and serves them through
  `read_skill(name)`, MCP resources (`flowedits://skills/<name>/<file>`) and MCP prompts
  (`skill-<name>`). Restart the server after adding a skill.
- **As native Claude Code and Codex skills:**

  ```bash
  uv run flowedits-skills install     # symlinks each skill into ~/.claude/skills and ~/.codex/skills
  uv run flowedits-skills list
  uv run flowedits-skills uninstall   # removes only the links it created
  ```

  The links point at this repo, so edits show up right away. After adding a new skill folder, run
  `install` again. Existing skills with the same name that aren't flowedits links are never touched.
- **In the Claude app (Claude Desktop / claude.ai):** its Settings → Capabilities → **Skills** section
  doesn't read `~/.claude/skills` (that folder is Claude Code's). It only shows uploaded skills. Build
  one ZIP per skill, then upload each with **Upload skill**:

  ```bash
  uv run flowedits-skills package     # -> dist/claude-app-skills/<name>.zip
  ```

  Uploaded copies don't update themselves. Run `package` again and re-upload after changing a skill.
- **Adding a skill:** create `src/flowedits/skills/<name>/SKILL.md` with `name` and `description` front
  matter, as explained in [the skills README](src/flowedits/skills/README.md). To keep your own skills
  elsewhere, list their folders in `FLOWEDITS_SKILLS_DIRS`.

## Photos

Photos use the same workflow. Open one photo or a whole folder:

```
open_photos("~/Pictures/Shop Front.jpg", target_image_path="old_logo.png")
apply_to_target(project_id, "replace", replacement_path="new_logo.png")
save_photos(project_id)   # -> ~/Pictures/Shop Front_edited.jpg
```

- `open_video` also accepts a photo or a folder.
- Each photo is one frame (`frame_index`), and the target is found in each photo independently. A
  folder can mix sizes, and only some photos need to contain the target.
- Edited photos keep their format and full resolution. Unedited photos are skipped. `output_path`
  takes a file (one photo) or a folder. `replace_original=true` overwrites the originals and keeps
  `<name>.original.<ext>` backups.
- Time options are video-only. Select photos with `frame_indices` instead.
- Saved photos don't keep EXIF metadata. The rotation from EXIF is applied to the pixels, so the
  photo still displays the right way up.

## Pasting paths

Paste the path to a video or image in any form and the server finds the file:

- `/Users/me/Movies/My Trip.mov`, `~/Movies/My Trip.mov` or `"…/My Trip.mov"` (quoted)
- `/Users/me/Movies/My\ Trip.mov` (escaped spaces, as when you drag a file into a terminal)
- `file:///Users/me/Movies/My%20Trip.mov`
- only the name, `My Trip.mov` or `my trip`: the server searches Desktop, Downloads, Movies, Documents,
  Pictures, your home folder and any folders listed in `FLOWEDITS_SEARCH_DIRS`
- macOS screen recordings work even though their file names contain an invisible special space
  before "PM"

If the name matches several files, the server lists them so you can pick one.

Results are saved **next to the original** as `<name>_edited.<ext>`. Your original is never
overwritten unless you ask: `replace_original=true` writes the edited version to the original's path
and keeps the untouched file as `<name>.original.<ext>`.

## Editing only part of a video

```
open_video("~/Movies/ad.mp4", target_image_path="old_logo.png",
           edit_start_time="0:12", edit_end_time="0:18.5")
```

- The target is only searched for between 12 s and 18.5 s, and only those frames can be changed.
  `update_frame` refuses frames outside that period.
- `render_video` still outputs the **whole** video. Frames outside the period are copied unchanged.
- `set_edit_window` changes or clears the period later. If the new period includes frames that
  haven't been searched, it says to run `locate_target` again.
- `apply_to_target`, `export_*`, `reset_frames`, `contact_sheet` and `list_frames` also take
  `start_time` / `end_time` to narrow a single call further. They can never go outside the edit
  window.

Times are on the original video's timeline: `12`, `12.5`, `"12.5s"`, `"0:12.5"` or `"00:00:12.5"`.
`trim_start_time` / `trim_end_time` are different: they cut the output video itself.

## Install

Requires Python 3.10+. ffmpeg is used from `PATH` if present. Otherwise the static build bundled
with `imageio-ffmpeg` is used, so you don't need to install anything else.

```bash
uv sync
```

### Claude Code / Claude Desktop config

```json
{
  "mcpServers": {
    "flowedits": {
      "command": "uv",
      "args": ["--directory", "/Users/abhishek/flowedits", "run", "flowedits"],
      "env": { "FLOWEDITS_WORKSPACE": "/Users/abhishek/.flowedits/projects" }
    }
  }
}
```

Or with the Claude Code CLI:

```bash
claude mcp add flowedits -- uv --directory /Users/abhishek/flowedits run flowedits
```

## Configuration

| Env var | Default | |
|---|---|---|
| `FLOWEDITS_WORKSPACE` | `~/.flowedits/projects` | Where projects (detections, edit recipes, photo copies) are stored |
| `FLOWEDITS_SEARCH_DIRS` | (none) | Extra folders, separated by `:`, to search when only a file name is given |
| `FLOWEDITS_SKILLS_DIRS` | (none) | Extra skill folders, separated by `:` |
| `FFMPEG_BINARY` | ffmpeg on `PATH`, otherwise the bundled build | ffmpeg to use |

## Tips

- The target image should be a tight crop of how the target looks in the video. A screenshot
  taken from one of the frames works best.
- If too few frames match, check `best_score_in_unmatched_frames`. Lower `match_threshold`, or use
  `method="features"` when the target is rotated, tilted or filmed by a moving camera.
- `remove` fills the area from its surroundings (OpenCV inpainting), which works best for small or
  medium targets. For a large target, `replace` with a generated background patch usually looks
  better.
- Projects made by flowedits before the streaming redesign can't be opened. Open the video again.

## Tests

```bash
uv run pytest
```
