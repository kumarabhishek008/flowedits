---
name: transcribe-video
description: Get the voice/speech out of a video or audio file as text — transcripts, subtitles (.srt), "what is being said", summaries of spoken content, quotes with timestamps — using the flowedits extract_audio tool (local Whisper, no API key).
---

# Transcribe a video

You can't listen to audio. `extract_audio` turns the speech into text you can read.

1. Call `extract_audio(media_path)`. It accepts videos and audio files, using the same path handling as
   the other tools.
   - Only part of the file: add `start_time` / `end_time`. Timestamps stay on the original timeline.
   - Better accuracy (slower): `model="small"` or `"medium"`. The default `"base"` is fast and fine for
     clear speech. `"tiny"` is the quickest. The first use of a model downloads it once.
   - Known language: `language="en"`, `"hi"`, `"es"` and so on. It's detected automatically otherwise.
   - `voice_only=true` (the default) cleans up the saved audio file for listening (speech band,
     denoise, loudness). The transcript is always made from the unfiltered audio.
2. If you get a `job_id`, call `job_status(job_id)` until it's done. 10 minutes of speech takes about
   a minute with `base`.
3. Use the result:
   - `transcript`: the full text. Answer questions about it, summarise it or quote it.
   - `segments`: `[{start, end, text}]` in seconds. Use them to cite when something is said, or to pick
     `time_frames` for `split_video` (for example "cut out the part where they talk about pricing").
   - `transcript_path` (.txt), `subtitles_path` (.srt) and `audio_path` (.mp3) are saved next to the
     original. Tell the user where.

To put the captions **into the video** (burned in), don't build anything yourself: `open_video`, then
`add_captions(project_id)` transcribes, times and draws them (or `subtitles_path=<the .srt>` to reuse a
transcript you already have), then `render_video`. For a particular look, try it first with
`preview_text_design` (presets like `bold_pop`, `karaoke`, `neon`, any installed font, `"auto"` colors).

Only pass `include_audio=true` if the user's model accepts audio input. It attaches the audio file to
the reply (up to 10 MB).
