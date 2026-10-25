"""Removing pauses and fumbles: the fumble detector, cut geometry, timelines, and analyze -> apply end to end."""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path

import pytest

from flowedits import cuts


def W(text: str, word: float = 0.3, gap: float = 0.05, pause: float = 0.7, t0: float = 0.0) -> list[dict]:
    """Made-up word timings: each token `word` long, `gap` apart; "|" inserts a pause."""
    out, t = [], t0
    for tok in text.split():
        if tok == "|":
            t += pause
            continue
        out.append({"w": tok, "start": round(t, 3), "end": round(t + word, 3), "p": 0.9})
        t += word + gap
    return out


def removed(text: str, **kw) -> list[tuple[str, str]]:
    ws = W(text)
    return [(f["type"], " ".join(w["w"] for w in ws[slice(*f["words"])])) for f in cuts.find_fumbles(ws, **kw)]


# ---- fumble detector -------------------------------------------------------------------


def test_repeats_keep_the_last_take():
    assert removed("so this is, so this is the street where I grew up.") == [("repeat", "so this is,")]
    assert removed("we went to the um we went to the park") == [("repeat", "we went to the um")]
    # Across a sentence boundary it's not a repeat.
    assert removed("we walked to the park first. The park is close.") == []
    assert removed("I head to the market. The market has fruit.") == []


def test_false_starts():
    assert removed("we went to the, | we drove to the store.") == [("false_start", "we went to the,")]
    assert removed("We ate. We left early.") == []  # a finished sentence is not a false start
    assert ("false_start", "I wan-") in removed("I wan- | we should leave now")


def test_stutters_function_words_vs_emphasis():
    assert removed("the the house was there and I I I loved it.") == [("stutter", "the"), ("stutter", "I I")]
    assert removed("that was very very good.") == []  # emphasis is kept at normal sensitivity
    assert removed("that was very very good.", sensitivity="high") == [("stutter", "very")]
    assert removed("th- the plan is simple.") == [("stutter", "th-")]


def test_fillers_standalone_vs_mid_sentence():
    assert removed("I like this house a lot.") == []
    assert removed("it was | like | really nice.") == [("filler", "like")]
    assert removed("you know the answer is so simple") == []  # mid-sentence: kept
    assert removed("it was um really nice and, uh, | you know | big.") == [
        ("filler", "um"), ("filler", "uh,"), ("filler", "you know")]
    assert removed("it was um really nice", remove_fillers=False) == []


def test_self_corrections():
    found = removed("we drove to the store. Sorry, no wait, let me say that again. We drove to the market.")
    assert found == [("self_correction", "we drove to the store. Sorry, no wait, let me say that again.")]
    assert removed("the red car, | scratch that, | the blue car") == [("self_correction", "the red car, scratch that,")]
    assert removed("I mean it when I say thanks") == []  # "I mean" mid-sentence is not a correction


def test_sensitivity_changes_repeat_window():
    words = W("so this is | | | | | | so this is the street", pause=0.8)
    assert not [f for f in cuts.find_fumbles(words, "low") if f["type"] == "repeat"]
    assert [f for f in cuts.find_fumbles(words, "high") if f["type"] == "repeat"]


# ---- cut geometry ------------------------------------------------------------------------


def test_pause_cut_keeps_padding_and_shortened_pause():
    words = W("hello there | | general kenobi", pause=1.0)  # 2 s pause between "there" and "general"
    silence = [(words[1]["end"], words[2]["start"])]
    [c] = cuts.pause_cuts(words, silence, (0, 10), min_pause=0.6, keep_padding=0.15, max_kept_pause=0.35)
    assert c["start"] == pytest.approx(words[1]["end"] + 0.175)
    assert c["end"] == pytest.approx(words[2]["start"] - 0.175)
    # A gap the audio says isn't silent (music, breathing) is not cut.
    assert cuts.pause_cuts(words, [], (0, 10), 0.6, 0.15, 0.35) == []
    # Silence shorter than min_pause: no cut.
    assert cuts.pause_cuts(words, [(words[1]["end"], words[1]["end"] + 0.5)], (0, 10), 0.6, 0.15, 0.35) == []


def test_fumble_cut_never_touches_kept_words():
    words = W("so this is, so this is the street")
    span = cuts.find_fumbles(words)[0]
    c = cuts.fumble_cut(words, span, (0, 10), 0.15, 0.35)
    assert c["start"] <= words[0]["start"] and c["end"] <= words[3]["start"] and c["end"] >= words[2]["end"]


def test_merge_close_cuts_unless_a_kept_word_is_between():
    words = W("a b c d e f")
    a = {"start": 1.0, "end": 1.2, "type": "pause", "confidence": 0.9, "words": None, "reason": "p"}
    b = {"start": 1.35, "end": 1.6, "type": "filler", "confidence": 0.9, "words": None, "reason": "f"}
    [m] = cuts.merge_cuts([a, b], [])
    assert (m["start"], m["end"], m["type"]) == (1.0, 1.6, "filler")  # specific type wins over pause
    kept_between = [{"w": "yes", "start": 1.22, "end": 1.33, "p": 0.9}]
    assert len(cuts.merge_cuts([a, b], kept_between)) == 2
    assert len(cuts.merge_cuts([a, {**b, "start": 1.5}], [])) == 2  # 0.3 s apart: not merged


def test_snap_to_frames_and_split_around_kept_words():
    fps = 30.0
    words = [{"w": "keep", "start": 1.40, "end": 1.62, "p": 0.9}]
    c = {"start": 1.012, "end": 2.004, "type": "pause", "confidence": 0.9, "words": None, "reason": "p"}
    pieces = cuts.snap_cuts([c], words, fps, (0, 10))
    assert len(pieces) == 2  # split around the kept word
    for p in pieces:
        assert abs(p["start"] * fps - round(p["start"] * fps)) < 1e-6  # exact frame boundaries
        assert abs(p["end"] * fps - round(p["end"] * fps)) < 1e-6
        assert p["end"] <= 1.40 + 1e-9 or p["start"] >= 1.62 - 1e-9  # never inside the word
    # A removed word inside the cut doesn't block it.
    c2 = {**c, "words": [0, 1]}
    assert len(cuts.snap_cuts([c2], words, fps, (0, 10))) == 1
    # Too short after snapping (< 2 frames): dropped.
    assert cuts.snap_cuts([{**c, "start": 1.0, "end": 1.03}], [], fps, (0, 10)) == []


def test_snap_to_words_moves_hand_cut_edges_out_of_words():
    words = W("one two three four")  # two = 0.35-0.65, three = 0.7-1.0
    assert cuts.snap_to_words(0.40, 0.95, words) == (0.35, 1.0)
    assert cuts.snap_to_words(0.60, 0.75, words) == (0.65, 0.7)
    # Snapping inward would leave nothing: the cut grows to cover the word instead.
    assert cuts.snap_to_words(0.0, 0.15, words) == (0.0, 0.3)


def test_words_clipped_to_measured_silence():
    words = [{"w": "up.", "start": 2.7, "end": 4.28, "p": 0.9}, {"w": "Um,", "start": 4.78, "end": 4.98, "p": 0.9},
             {"w": "early", "start": 6.0, "end": 7.2, "p": 0.9}]
    aligned = cuts.align_words_to_silence(words, [(2.9, 4.6), (5.5, 6.9)])
    assert aligned[0]["end"] == pytest.approx(2.95)            # stretched over the pause: clipped
    assert aligned[1] == words[1]                               # untouched
    assert aligned[2]["start"] == pytest.approx(6.85) and aligned[2]["end"] == 7.2  # started early in silence


def test_timeline_remapping_and_srt():
    segments = cuts.keep_segments([{"start": 2.0, "end": 3.0}, {"start": 5.0, "end": 5.5}], 8.0)
    assert segments == [(0.0, 2.0), (3.0, 5.0), (5.5, 8.0)]
    assert cuts.time_map(segments)[1] == {"original_start": 3.0, "original_end": 5.0, "new_start": 2.0,
                                           "new_end": 4.0}
    assert cuts.to_new_time(1.0, segments) == 1.0
    assert cuts.to_new_time(2.5, segments) == 2.0  # inside a cut: the join point
    assert cuts.to_new_time(6.0, segments) == pytest.approx(4.5)
    words = [{"w": "hello", "start": 0.5, "end": 0.9}, {"w": "gone", "start": 2.2, "end": 2.6},
             {"w": "world.", "start": 3.2, "end": 3.6}]
    entries = cuts.srt_entries(words, segments)
    assert [e["text"] for e in entries] == ["hello", "world."]  # "gone" was cut; a 1.3 s pause splits cues
    assert entries[0]["start"] == 0.5 and entries[0]["end"] == 0.9
    assert entries[1]["start"] == pytest.approx(2.2) and entries[1]["end"] == pytest.approx(2.6)


def test_plan_cuts_end_to_end_on_word_list():
    words = W("so this is, so this is the street | | um | | where I grew up.", pause=0.6)
    silences = [(words[6]["end"], words[7]["start"]), (words[7]["end"], words[8]["start"])]
    plan = cuts.plan_cuts(words, silences, fps=30, window=(0, words[-1]["end"] + 1))
    types = [c["type"] for c in plan]
    assert types[0] == "repeat" and "filler" in types
    assert [c["id"] for c in plan] == [f"c{n}" for n in range(1, len(plan) + 1)]
    filler = next(c for c in plan if c["type"] == "filler")
    assert filler["text"] == "um" and "street" in filler["context_before"] and "where" in filler["context_after"]
    assert "pause" in filler.get("merged_types", [])  # the pauses around "um" merged into one cut


# ---- integration -----------------------------------------------------------------------------


@pytest.fixture()
def talk_video(tmp_path):
    if not shutil.which("say"):
        pytest.skip("needs macOS `say` for synthetic speech")
    from flowedits import media

    parts = []
    for n, (text, silence) in enumerate([("So this is, so this is the street where I grew up.", 1.6),
                                         ("Um, the house was right there.", 2.0),
                                         ("We walked to the park.", 0.0)]):
        aiff = tmp_path / f"p{n}.aiff"
        subprocess.run(["say", "-o", str(aiff), text], check=True)
        parts.append((aiff, silence))
    inputs, graph = [], []
    for n, (aiff, silence) in enumerate(parts):
        inputs += ["-i", str(aiff)]
        graph.append(f"[{n}:a]aresample=48000,apad=pad_dur={silence}[s{n}]")
    graph.append("".join(f"[s{n}]" for n in range(len(parts))) + f"concat=n={len(parts)}:v=0:a=1[a]")
    wav = tmp_path / "speech.wav"
    media.run_ffmpeg([*inputs, "-filter_complex", ";".join(graph), "-map", "[a]", "-ac", "2", str(wav)])
    video = tmp_path / "My Talk.mp4"
    media.run_ffmpeg(["-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30", "-i", str(wav), "-map", "0:v",
                      "-map", "1:a", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac",
                      "-shortest", str(video)])
    return video


def _audio_seconds(path: Path) -> float:
    from flowedits import media

    wav = path.with_suffix(".check.wav")
    media.run_ffmpeg(["-i", str(path), "-map", "0:a:0", "-ac", "1", "-c:a", "pcm_s16le", str(wav)])
    with wave.open(str(wav)) as w:
        return w.getnframes() / w.getframerate()


def test_analyze_then_apply(talk_video):
    from flowedits import media, tighten

    plan = tighten.analyze_cuts(f'"{talk_video}"', model="tiny")
    assert Path(plan["plan_path"]).name == "My Talk_cutplan.json"
    saved = json.loads(Path(plan["plan_path"]).read_text())
    assert saved["cuts"] == plan["cuts"] and saved["words"]
    types = plan["counts_by_type"]
    assert types.get("repeat") == 1 and types.get("filler", 0) >= 1, plan["cuts"]
    assert plan["estimated_new_duration"] < plan["original_duration"] - 2.5  # the two long silences go

    # Keep the repeat (the user changed their mind) and cut an extra range by hand.
    repeat = next(c for c in plan["cuts"] if c["type"] == "repeat")
    result = tighten.apply_cuts(plan_path=plan["plan_path"], exclude_cut_ids=[repeat["id"]],
                                extra_cuts=[[0.0, 0.2]])
    out = Path(result["output_path"])
    assert out.name == "My Talk_tightened.mp4"
    fps = 30.0
    segments = [(m["original_start"], m["original_end"]) for m in json.loads(Path(result["time_map_path"]).read_text())["segments"]]
    expected = sum(b - a for a, b in segments)
    assert result["new_duration"] == pytest.approx(expected, abs=1e-3)
    frames = media.probe(out)["frame_count"]
    assert abs(frames / fps - expected) <= 1 / fps + 1e-6
    assert result["av_sync"]["in_sync"], result["av_sync"]
    assert abs(_audio_seconds(out) - expected) <= 1 / fps + 0.025  # within a frame (+ one AAC frame of padding)
    # The excluded repeat is still in the video (apart from the first 0.2 s, removed by the hand cut).
    inside_repeat = (max(repeat["start"], 0.2) + repeat["end"]) / 2
    assert any(m["original_start"] <= inside_repeat < m["original_end"] for m in result["time_map"])
    assert not any(m["original_start"] < 0.2 - 1 / fps for m in result["time_map"])

    # Subtitles line up with the new timeline: each cue matches the remapped word times.
    srt = Path(result["srt_path"]).read_text()
    assert "-->" in srt and "house" in srt
    words = saved["words"]
    house = next(w for w in words if "house" in w["w"].lower())
    new_t = cuts.to_new_time(house["start"], segments)
    cue_times = []
    for block in srt.strip().split("\n\n"):
        lines = block.splitlines()
        a, b = lines[1].split(" --> ")
        to_s = lambda t: int(t[:2]) * 3600 + int(t[3:5]) * 60 + float(t[6:].replace(",", "."))
        if "house" in lines[2]:
            cue_times.append((to_s(a), to_s(b)))
    assert any(a - 0.01 <= new_t <= b + 0.01 for a, b in cue_times)

    # Re-running replaces our own output; replace_original keeps a backup.
    again = tighten.apply_cuts(media_path=str(talk_video), only_types=["pause"])
    assert Path(again["output_path"]) == out
    final = tighten.apply_cuts(plan_path=plan["plan_path"], replace_original=True, quality="draft")
    assert Path(final["original_backup"]).name == "My Talk.original.mp4"
    assert media.probe(talk_video)["duration"] < plan["original_duration"] - 2


def test_apply_errors(talk_video, tmp_path):
    from flowedits import tighten
    from flowedits.workspace import ProjectError

    with pytest.raises(ProjectError, match="nothing to cut"):
        tighten.apply_cuts(media_path=str(talk_video))
    with pytest.raises(ProjectError, match="media_path or plan_path"):
        tighten.apply_cuts()
    plan = tighten.analyze_cuts(str(talk_video), model="tiny", detect_fumbles=False, remove_fillers=False)
    assert set(plan["counts_by_type"]) <= {"pause"}
    with pytest.raises(ProjectError, match="unknown cut ids"):
        tighten.apply_cuts(plan_path=plan["plan_path"], exclude_cut_ids=["c999"])
    talk_video.touch()  # pretend the video was edited after the analysis
    import os
    os.utime(talk_video, (1, 1))
    with pytest.raises(ProjectError, match="changed after"):
        tighten.apply_cuts(plan_path=plan["plan_path"])
