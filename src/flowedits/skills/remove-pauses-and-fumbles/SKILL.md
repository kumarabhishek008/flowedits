---
name: remove-pauses-and-fumbles
description: Tighten a talking video — remove pauses/silences, ums and uhs, repeated phrases, false starts, self-corrections and stutters ("remove the pauses", "cut the silences", "remove the ums", "remove my mistakes", "tighten this", "jump cut") — by reviewing a cut list with the user before rendering, using flowedits analyze_cuts and apply_cuts.
---

# Remove pauses and fumbles

You can't hear the video. Every decision comes from the transcript and the cut list, which include the
removed words and the words around each cut.

1. **Analyze.** Call `analyze_cuts(media_path)`. Nothing is changed yet. If you get a `job_id`, call
   `job_status` until it's done (a 5-minute video takes about a minute with the default `small` model).
   - Only part of the video: `start_time` / `end_time`.
   - Pauses only: `detect_fumbles=false, remove_fillers=false`.
   - Gentler or harder: `fumble_sensitivity="low"` or `"high"`. Shorter or longer remaining pauses:
     `max_kept_pause_seconds`.
2. **Show the user the cut list, grouped by type.** Start with the totals: `original_duration` →
   `estimated_new_duration` (`total_removed` saved).
   - **Fumbles** (repeat, false_start, self_correction, stutter, filler): list each one with its id, time,
     the removed text in quotes, and its context, e.g.
     `c4 (0:12) repeat: …street where I grew up. "So this is," → so this is the street…`.
     Point out low-confidence cuts (`confidence` < 0.7).
   - **Pauses:** give the count and total time. Mention any long ones (over 2 s).
   - Ask what to keep or add. Don't render before the user answers, unless they said to just do it.
3. **Apply the user's changes** with `apply_cuts(plan_path=<plan_path>, ...)`:
   - Keep some cuts in the video: `exclude_cut_ids=["c4", "c9"]`.
   - Remove more: `extra_cuts=["1:05.2-1:07.8"]` (original timeline; edges snap to word gaps and frames).
   - Only some types: `only_types=["pause", "filler"]`.
   - Overwrite the original only if the user asks: `replace_original=true` (a backup is kept).
4. **Report** the `output_path`, `new_duration` and `total_removed`, and the `.srt` for the new timeline
   (`srt_path`). If `av_sync.in_sync` is false, say so.
   - For later edits, `time_map` converts original times to new times. More detail is in
     [references/cut-types.md](references/cut-types.md).
