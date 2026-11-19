"""Captions burned in without AI, and text/color replacement of a target without generated images."""

from __future__ import annotations

import asyncio
import json

import cv2
import numpy as np

from flowedits import text
from test_clips_audio_skills import talking_video  # noqa: F401  (fixture)
from test_pipeline import FPS, N_FRAMES, env, logo_pos  # noqa: F401  (fixture)


def test_text_image_and_scripts():
    img = text.text_image("Hello world", 40, 400)
    assert img.shape[2] == 4 and img[:, :, 3].max() == 255
    wrapped = text.text_image("one two three four five six seven", 40, 200)
    assert wrapped.shape[0] > img.shape[0] * 1.5  # wrapped to several lines
    hindi = text.text_image("नमस्ते दुनिया", 40, 400)
    assert (hindi[:, :, 3] > 0).sum() > 500  # drawn with a Devanagari font, not empty boxes


def test_group_words_and_srt(tmp_path):
    words = [{"w": w, "start": i * 0.3, "end": i * 0.3 + 0.25, "p": 1.0}
             for i, w in enumerate("this is a test. and here is more".split())]
    caps = text.group_words([{"start": 0, "end": 3, "text": "", "words": words}], words_per_caption=3)
    assert [c["text"] for c in caps] == ["this is a", "test. and here", "is more"]
    sentences = text.group_words([{"start": 0, "end": 3, "text": "", "words": words}])
    assert sentences[0]["text"] == "this is a test."
    srt = tmp_path / "x.srt"
    srt.write_text("1\n00:00:00,500 --> 00:00:01,200\nHi <i>there</i>\n\n2\n00:00:01,500 --> 00:00:02,000\nBye\n")
    assert text.parse_srt(srt) == [{"start": 0.5, "end": 1.2, "text": "Hi there"},
                                   {"start": 1.5, "end": 2.0, "text": "Bye"}]


def test_title_and_srt_captions_render(env):  # noqa: F811
    ops, video, _, _, tmp_path = env
    pid = ops.split_video(str(video))[0]["project_id"]
    srt = tmp_path / "subs.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nFIRST LINE\n\n")
    res, preview = ops.add_captions(pid, subtitles_path=str(srt), style={"box_color": "#000000"})
    assert res["captions_added"] == 1 and preview
    ops.add_captions(pid, text_value="TITLE", start_time=1.0, style={"position": "top"}, mode="append")
    assert ops.project_status(pid)["edited_count"] == 0  # captions are an output layer, not frame edits

    plain = ops.view_frame(pid, 5, edited=False)[1]
    captioned = ops.view_frame(pid, 5)[1]
    assert plain != captioned
    ops.transform_output(pid, aspect_ratio="9:16")
    out = ops.assemble(pid, output_path=str(tmp_path / "cap.mp4"))
    assert out["frames"] == N_FRAMES and out["size"][0] < out["size"][1]

    cap = cv2.VideoCapture(out["output_path"])
    frames = [cap.read()[1] for _ in range(N_FRAMES)]
    cap.release()
    h = frames[0].shape[0]
    # Bottom caption box only in the first second; top title only after it.
    assert frames[5][int(h * 0.8):].mean() < frames[40][int(h * 0.8):].mean() - 5
    assert ops.add_captions(pid, mode="clear")[0]["captions_removed"] == 2


def test_captions_from_speech(talking_video):  # noqa: F811
    from flowedits import operations as ops

    pid = ops.split_video(str(talking_video))[0]["project_id"]
    res, _ = ops.add_captions(pid, model="tiny", words_per_caption=3)
    joined = " ".join(c["text"] for c in res["captions"]).lower()
    assert "fox" in joined and "dog" in joined
    assert all(len(c["text"].split()) <= 3 for c in res["captions"])
    assert res["subtitles_path"].endswith("Talking Head_captions.srt")


def test_replace_text_and_recolor(env):  # noqa: F811
    ops, video, logo_path, _, tmp_path = env
    pid = ops.split_video(str(video), str(logo_path))[0]["project_id"]

    res, _ = ops.apply_to_target(pid, "replace_text", text="NEW", padding=0, feather=0, match_lighting=True)
    assert res["frames_edited"] == N_FRAMES and res["generated_replacement"]
    made = cv2.imread(res["generated_replacement"])
    assert abs(made.shape[1] / made.shape[0] - 120 / 80) < 0.05
    assert made[2, 2].mean() > 200  # the logo's white background was kept

    ops.apply_to_target(pid, "recolor", fill_color="#00FF00", padding=0, feather=0)
    frame = cv2.imdecode(np.frombuffer(ops.view_frame(pid, 10)[1], np.uint8), cv2.IMREAD_COLOR)
    x, y = logo_pos(10)
    b, g, r = frame[y + 40, x + 35].astype(int)  # the blue-ish circle is now green
    assert g > 150 and g > r + 60 and g > b + 60, (b, g, r)
    bg = frame[y + 8, x + 100].astype(int)  # white background stays white
    assert bg.min() > 180, bg


def test_new_tools_through_the_sdk(env):  # noqa: F811
    from flowedits import server

    video = env[1]
    pid = env[0].split_video(str(video))[0]["project_id"]
    for name, args in (("add_captions", {"project_id": pid, "text": "Hi", "position": "center"}),
                       ("adjust_frames", {"project_id": pid, "brightness": 10}),
                       ("transform_output", {"project_id": pid, "rotate": 90})):
        result = asyncio.run(server.mcp.call_tool(name, args))
        blocks = result.content if hasattr(result, "content") else result
        assert not getattr(result, "is_error", False), (name, blocks)
        json.loads(blocks[0].text)


# ---- designs ---------------------------------------------------------------------------


def test_fonts_by_name_and_listing():
    fonts = text.font_index()
    assert fonts, "no fonts installed?"
    family = fonts[0]["family"]
    path, index = text.resolve_font(family.lower())  # case-insensitive name lookup
    assert path and index >= 0
    assert text.list_fonts(family[:4])["matches"]
    assert text.list_fonts()["total_families"] > 0
    import pytest
    from flowedits.workspace import ProjectError

    with pytest.raises(ProjectError, match="not installed"):
        text.resolve_font("Definitely Not A Real Font 123")


def test_presets_and_design_validation():
    import pytest
    from flowedits.workspace import ProjectError

    for name in text.PRESETS:
        st = text.build_style(name)
        img = text.text_image("Design check", 40, 600, st, active_word=1)
        assert img[:, :, 3].max() > 200, name
    custom = text.build_style("neon", glow_color="#00FF88", rotate=8, gradient=["#FFFFFF", "#88FFDD"])
    assert custom["glow_color"] == "#00FF88" and custom["preset"] == "neon"
    assert text.build_style("classic", outline_color="none")["outline_color"] is None
    with pytest.raises(ProjectError):
        text.build_style("nope")
    with pytest.raises(ProjectError):
        text.build_style(None, sparkle=True)
    with pytest.raises(ProjectError):
        text.build_style(None, color="red-ish")


def test_word_highlight_follows_time():
    st = text.build_style("karaoke")
    entry = {"text": "one two three", "start": 0.0, "end": 3.0, "style": st, "style_id": 1}
    entry["words"] = text.estimate_words(entry)
    assert text._word_state(entry, st, 0.1) == (0, None)
    assert text._word_state(entry, st, 2.9) == (2, None)
    reveal = text.build_style("word_by_word")
    assert text._word_state(entry, reveal, 1.5)[1] == 2
    a = text.caption_image({}, entry, 640, 360, 0.1)[0]
    b = text.caption_image({}, entry, 640, 360, 2.9)[0]
    assert a.shape == b.shape and not np.array_equal(a, b)  # same layout, different word lit


def test_analysis_picks_calm_zone_and_accent():
    frame = np.full((360, 640, 3), 40, np.uint8)
    frame[250:, :] = np.random.default_rng(0).integers(0, 255, (110, 640, 3), dtype=np.uint8)  # busy bottom
    frame[:120, :300] = (30, 30, 220)  # a strong red in the video
    res = text.analyze_frames([frame])
    assert res["suggested"]["position"] == "top"
    r, g, b = text.parse_color(res["accent_color"])
    assert r > 200 and g < 120 and b < 120
    st = text.resolve_auto(text.build_style(None, position="auto", highlight_color="auto"), res)
    assert st["position"] == "top" and st["highlight_color"] == res["accent_color"]


def test_preview_and_auto_design_on_video(env):  # noqa: F811
    ops, video, logo_path, _, tmp_path = env
    pid = ops.split_video(str(video), str(logo_path))[0]["project_id"]
    res, img = ops.preview_text_design(pid, {"preset": "bold_pop", "position": "auto"}, "Hello there")
    assert img and res["analysis"]["palette"] and res["design"]["position"] in ("top", "bottom")
    assert ops.project_status(pid).get("edited_count") == 0  # preview records nothing

    srt = tmp_path / "s.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,500\nhello big world\n\n")
    res, _ = ops.add_captions(pid, subtitles_path=str(srt),
                              style={"preset": "highlight_box", "highlight_color": "auto", "color": "auto"})
    assert res["analysis"] and res["design"]["highlight_color"].startswith("#")
    assert "auto" not in json.dumps(res["design"])

    made, _ = ops.apply_to_target(pid, "replace_text", text="GLOW", design={"glow_color": "#00FFFF", "rotate": 5})
    assert made["frames_edited"] == N_FRAMES



def test_back_to_back_captions_never_share_a_frame(env):  # noqa: F811
    from flowedits.render import caption_index

    ops, video, _, _, tmp_path = env
    pid = ops.split_video(str(video))[0]["project_id"]
    srt = tmp_path / "c.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:00,517\nfirst\n\n2\n00:00:00,517 --> 00:00:00,983\nsecond\n\n"
                   "3\n00:00:00,983 --> 00:00:00,990\nshort\n")
    ops.add_captions(pid, subtitles_path=str(srt))
    index = caption_index(ops.load_project(pid))
    assert index and all(len(v) == 1 for v in index.values())
    assert any(e["text"] == "short" for v in index.values() for e in v)
