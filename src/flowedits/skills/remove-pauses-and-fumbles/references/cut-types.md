# Cut types in analyze_cuts

| type | What it is | What's removed | What's kept |
|---|---|---|---|
| `pause` | Silence in the audio with no words in the transcript, longer than `min_pause_seconds` | Most of the silence | `max_kept_pause_seconds` of it (at least `keep_padding_seconds` on each side) |
| `repeat` | The same 2–6 word sequence said twice within a few seconds (one word said twice in a row is a `stutter`) ("so this is, so this is the street") | The first take | The last, complete take |
| `false_start` | A phrase broken off, then restarted ("we went to the — we walked to the park") | The broken-off part | The restart |
| `self_correction` | "sorry", "no wait", "let me say that again", "scratch that", "I mean" | The corrected phrase and the marker | The correction |
| `stutter` | The same word right away ("the the", "I I I"), or a cut-off word ("th- the") | The extra copies | The last one |
| `filler` | "um", "uh", "erm", "hmm" anywhere; "like", "you know", "so" only between pauses | The filler and most of the pause around it | Surrounding speech |
| `manual` | Your `extra_cuts` | The range (edges moved out of words) | — |

## How cuts are chosen

- **Pauses** must show up in the audio itself (silence detected 20 dB below the speech's loudness) and
  have no words in the transcript. A silent gap the transcript fills, or a word gap with sound in it
  (music, breathing, noise), isn't cut.
- **Cut edges** fall between words and on frame boundaries, never inside a word. Cuts less than 0.25 s
  apart are merged, unless a kept word lies between them.
- **Confidence:** emphasis like "very very" scores low and isn't cut at normal sensitivity. "I mean" and
  "sorry" count only after a pause or a comma.
- **Sensitivity** (`low` / `normal` / `high`): how far apart a repeat can be (2.5 / 4 / 6 s), how long a
  broken-off fragment can be (3 / 5 / 7 words), and the minimum confidence for a cut (0.75 / 0.6 / 0.45).

## Timelines

- `analyze_cuts` and `extra_cuts` use the **original** timeline.
- `apply_cuts` returns `time_map`: each kept segment's `original_start`/`original_end` →
  `new_start`/`new_end`. A time inside a removed part maps to the join point.
