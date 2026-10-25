"""split_video by time frames, extract_audio + transcription, skills and the first-call guide."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from test_pipeline import FPS, env  # noqa: F401  (fixture)


# ---- split_video ------------------------------------------------------------------


def test_parse_time_frames_forms():
    from flowedits.clips import parse_time_frames
    from flowedits.workspace import ProjectError

    assert parse_time_frames("0:00-0:30, 0:30-1:10,1:10-end", 100) == [(0, 30), (30, 70), (70, 100)]
    assert parse_time_frames(["0-30", "1:00 to 1:20", "90-"], 100) == [(0, 30), (60, 80), (90, 100)]
    assert parse_time_frames([[0, 30], ["1:00", "1:20"], [95, None]], 100) == [(0, 30), (60, 80), (95, 100)]
    assert parse_time_frames([{"start": 5, "end": "end"}], 100) == [(5, 100)]
    assert parse_time_frames(["90-200"], 100) == [(90, 100)]  # end clamped to the video length
    for bad, msg in (([], "empty"), (["30-10"], "before it starts"), (["120-130"], "after the end"),
                     (["abc"], "start-end"), ([[1, 2, 3]], "exactly")):
        with pytest.raises(ProjectError, match=msg):
            parse_time_frames(bad, 100)


def test_split_video_exact_and_fast(env):  # noqa: F811
    _, video, _, _, tmp_path = env
    from flowedits import media
    from flowedits.clips import split_by_time

    # The fixture video is 2 s at 24 fps with audio.
    result = split_by_time(str(video), ["0-0.5", "0.5-1.5", "1.5-end"])
    folder = Path(result["output_dir"])
    assert folder == video.parent / "input_clips"
    assert [c["duration"] for c in result["clips"]] == [0.5, 1.0, 0.5]
    for clip, frames in zip(result["clips"], (12, 24, 12)):
        info = media.probe(clip["path"])
        assert abs(info["frame_count"] - frames) <= 1, (clip, info)
        assert info["has_audio"]
    assert Path(result["clips"][0]["path"]).name == "input_part01_00m00s-00m00_5s.mp4"

    # Running again never overwrites: a new folder is used.
    again = split_by_time(str(video), "0-1")
    assert Path(again["output_dir"]).name == "input_clips_2"

    fast = split_by_time(str(video), [[0, 1]], output_dir=str(tmp_path / "fast"), mode="fast")
    assert Path(fast["clips"][0]["path"]).exists() and "keyframes" in fast["note"]


# ---- extract_audio ------------------------------------------------------------------


@pytest.fixture()
def talking_video(tmp_path):
    if not shutil.which("say"):
        pytest.skip("needs macOS `say` to synthesise speech")
    from flowedits import media

    speech = tmp_path / "speech.aiff"
    subprocess.run(["say", "-o", str(speech), "The quick brown fox jumps over the lazy dog."], check=True)
    video = tmp_path / "Talking Head.mp4"
    media.run_ffmpeg(["-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24:duration=8", "-i", str(speech),
                      "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                      "-c:a", "aac", "-shortest", str(video)])
    return video


def test_extract_audio_transcribes_speech(talking_video):
    from flowedits import media
    from flowedits.audio import extract_audio

    pasted = "'" + str(talking_video).replace(" ", "\\ ") + "'"
    result, data = extract_audio(pasted, model="tiny", include_audio=True)
    text = result["transcript"].lower()
    assert "fox" in text and "dog" in text, text
    assert result["language"] == "en"
    assert Path(result["audio_path"]).name == "Talking Head_voice.mp3"
    assert media.probe_audio(result["audio_path"])["has_audio"]
    assert "-->" in Path(result["subtitles_path"]).read_text()
    assert Path(result["transcript_path"]).read_text().strip() == result["transcript"]
    assert data and data[:3] in (b"ID3", b"\xff\xfb", b"\xff\xf3")  # an MP3 is attached

    # A later start keeps timestamps on the original timeline and never overwrites earlier files.
    later, _ = extract_audio(str(talking_video), start_time=1.0, transcribe_speech=False, voice_only=False,
                             audio_format="wav")
    assert Path(later["audio_path"]).name == "Talking Head_audio.wav"
    assert later["start"] == 1.0 and "Not transcribed" in later["note"]


def test_extract_audio_errors(env):  # noqa: F811
    _, _, logo_path, _, tmp_path = env
    from flowedits import media
    from flowedits.audio import extract_audio
    from flowedits.workspace import ProjectError

    silent = tmp_path / "silent.mp4"
    media.run_ffmpeg(["-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=1", "-pix_fmt", "yuv420p",
                      str(silent)])
    with pytest.raises(ProjectError, match="no audio"):
        extract_audio(str(silent), transcribe_speech=False)
    with pytest.raises(ProjectError, match="audio_format"):
        extract_audio(str(silent), audio_format="xyz")


# ---- skills ---------------------------------------------------------------------------


def test_skills_discovery_and_read(tmp_path, monkeypatch):
    from flowedits import skill_registry as sr

    extra = tmp_path / "my-skills" / "make-gif"
    extra.mkdir(parents=True)
    (extra / "SKILL.md").write_text("---\nname: make-gif\ndescription: Turn a clip into a GIF: use render_video.\n"
                                    "---\n\n# Steps\n1. render_video(output_path='x.gif')\n")
    monkeypatch.setenv("FLOWEDITS_SKILLS_DIRS", str(tmp_path / "my-skills"))

    skills = sr.discover()
    assert {"flowedits", "split-video-into-clips", "transcribe-video", "replace-or-remove-in-video",
            "make-gif"} <= set(skills)
    assert skills["make-gif"].description.startswith("Turn a clip into a GIF: use")  # colons survive
    instructions = sr.instructions()
    assert instructions.startswith("# flowedits")
    assert "`make-gif`" in instructions and "split_video(video_path, time_frames" in instructions

    listed = sr.read_skill()
    assert {s["name"] for s in listed["skills"]} >= {"make-gif", "flowedits"}
    core = sr.read_skill("flowedits")
    assert "system_prompt.md" in core["other_files"] and not core["content"].startswith("---")
    ref = sr.read_skill("replace-or-remove-in-video", "references/replacement-images.md")
    assert "aspect ratio" in ref["content"]
    with pytest.raises(ValueError, match="unknown skill"):
        sr.read_skill("nope")
    with pytest.raises(ValueError, match="not a file"):
        sr.read_skill("flowedits", "../../server.py")


def test_skills_installer(tmp_path, monkeypatch):
    from flowedits import skill_registry as sr

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    own = tmp_path / "codex" / "skills" / "transcribe-video"
    own.mkdir(parents=True)
    (own / "SKILL.md").write_text("mine")

    report = sr.install(["claude", "codex"])
    claude_skills = tmp_path / "claude" / "skills"
    assert (claude_skills / "flowedits" / "system_prompt.md").exists()
    assert (claude_skills / "split-video-into-clips").is_symlink()
    assert any(line.startswith("skip   codex") for line in report)
    assert (own / "SKILL.md").read_text() == "mine"  # never replaced

    sr.install(["claude", "codex"])  # idempotent
    removed = sr.uninstall(["claude", "codex"])
    assert len(removed) == 2 * len(sr.discover()) - 1  # every skill in both clients, minus the skipped one
    assert not any(claude_skills.iterdir()) and own.exists()


def test_guide_attached_to_first_tool_call_only(monkeypatch):
    from flowedits import server

    monkeypatch.setattr(server, "_guide_sent", False)
    first = asyncio.run(server.mcp.call_tool("read_skill", {}))
    second = asyncio.run(server.mcp.call_tool("read_skill", {}))
    text = lambda r: " ".join(getattr(c, "text", "") for c in (r.content if hasattr(r, "content") else r))
    assert "flowedits guide" in text(first) and "flowedits guide" not in text(second)
    json.loads(text(second))  # later results stay plain JSON


def test_package_zips_for_claude_app(tmp_path):
    import zipfile

    from flowedits import skill_registry as sr

    made = {p.name: p for p in sr.package(tmp_path / "zips")}
    assert set(made) >= {"flowedits.zip", "split-video-into-clips.zip", "transcribe-video.zip"}
    with zipfile.ZipFile(made["flowedits.zip"]) as zf:
        assert sorted(zf.namelist()) == ["flowedits/SKILL.md", "flowedits/system_prompt.md"]
        meta, _ = sr.parse_front_matter(zf.read("flowedits/SKILL.md").decode())
        assert meta["name"] == "flowedits" and len(meta["description"]) <= 1024


def test_every_tool_works_through_the_sdk_on_first_and_later_calls(monkeypatch, env):  # noqa: F811
    """Regression: tools declared `-> str` used to fail inside the SDK when the guide was attached."""
    from flowedits import server

    video = env[1]
    monkeypatch.setattr(server, "_guide_sent", False)
    for _ in range(2):
        for name, args in (("read_skill", {}), ("list_projects", {}), ("find_media", {"query": "zzz-none"}),
                           ("probe_video", {"video_path": str(video)})):
            result = asyncio.run(server.mcp.call_tool(name, args))
            blocks = result.content if hasattr(result, "content") else result
            assert not getattr(result, "is_error", False), (name, blocks)
            json.loads(blocks[0].text)  # first block is always the tool's JSON
