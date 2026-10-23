---
name: split-video-into-clips
description: Divide one video into several separate video files by time ranges (e.g. "cut this into 0:00-0:30 and 0:30-1:00", "split into 1-minute parts", "make clips of the intro and the outro") using the flowedits split_video tool.
---

# Split a video into clips

1. Turn what the user said into a list of start–end ranges on the original video's timeline:
   - Explicit ranges: `["0:00-0:30", "0:30-1:15", "1:15-end"]`.
   - "Every N seconds" or "into N equal parts": call `probe_video` to get the `duration`, then compute the
     ranges yourself. For example, a 185 s video in 1-minute parts is
     `["0:00-1:00", "1:00-2:00", "2:00-3:00", "3:00-end"]`.
   - "end" (or leaving the end empty) means the end of the video.
2. Call `split_video(video_path, time_frames=[...])`.
   - The default, `mode="exact"`, gives frame-accurate cuts (the clips are re-encoded).
   - Use `mode="fast"` only when the user wants speed or untouched quality. It copies the streams, so
     cuts snap to keyframes and can be off by up to about 2 s.
   - Ranges may overlap or skip parts of the video. Each range becomes its own file.
3. If you get a `job_id`, call `job_status(job_id)` until it's done.
4. Tell the user the `output_dir` and list each clip's time range and file name. By default the clips
   go in `<name>_clips/` next to the original. A new folder is used if that one already has files.

To edit a clip afterwards, pass its path to `open_video`. To get a clip's speech, use `extract_audio`.
