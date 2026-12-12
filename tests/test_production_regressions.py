from pathlib import Path
import subprocess
import zipfile

import numpy as np
import pytest
import soundfile as sf

from drama_studio.align.base import ASRSegment
from drama_studio.media.ffmpeg_wrapper import (
    extract_audio_to_wav,
    find_ffmpeg_binaries,
    probe_media,
)
from drama_studio.nlp.document_reader import read_source
from drama_studio.nlp.review_store import save_decision
from drama_studio.nlp.script_extractor import extract_script_episodes
from drama_studio.nlp.script_io import parse_dialogue_script
from drama_studio.nlp.script_matcher import match_asr_to_script


def test_source_ledger_headers_duplicates_and_unattributed_review(tmp_path):
    p = tmp_path / "novel.txt"
    p.write_text(
        "大纲材料\n第１２集：回来吗？\n场景12-1 工作室 日 内\n人物：小林、甲2\n"
        "小林：知道。\n小林：知道。\n需要继续吗？\n窗外传来水声。\n"
        "甲2：\n（轻声）\n这是最后一句。\n第十三集 开门！\n旁白：天亮了。",
        encoding="utf-16",
    )
    res = extract_script_episodes(p, language="zh")
    assert res.available_episodes == [12, 13]
    assert res.episodes[12].lines == [
        "知道。",
        "知道。",
        "需要继续吗？",
        "这是最后一句。",
    ]
    assert res.episodes[13].lines == ["天亮了。"]
    ep = res.episodes[12]
    assert {r.start for r in ep.passages if r.status == "review"} == {1, 8}
    assert ep.passages[-1].speaker == "甲2"
    assert res.preamble[0].start == 1
    assert (
        extract_script_episodes(p, excluded_voices=["narration"]).episodes[13].lines
        == []
    )


def test_table_and_textbox_order_without_fallback_copy(tmp_path):
    p = tmp_path / "EP.7.docx"

    def para(s):
        return f"<w:p><w:r><w:t>{s}</w:t></w:r></w:p>"

    def row(cols):
        return (
            "<w:tr>" + "".join("<w:tc>" + para(s) + "</w:tc>" for s in cols) + "</w:tr>"
        )

    body = (
        para("EP. 7")
        + para("LEE: Before.")
        + "<w:tbl>"
        + row(["场次", "角色", "对白"])
        + row(["7-1", "LEE", "Repeat."])
        + row(["7-1", "LEE", "Repeat."])
        + "</w:tbl>"
        + "<w:p><mc:AlternateContent><mc:Choice><w:txbxContent>"
        + para("LEE: Box.")
        + "</w:txbxContent></mc:Choice><mc:Fallback>"
        + para("LEE: Box.")
        + "</mc:Fallback></mc:AlternateContent></w:p>"
        + para("LEE: After.")
    )
    with zipfile.ZipFile(p, "w") as z:
        z.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"><w:body>'
            + body
            + "</w:body></w:document>",
        )
    result = extract_script_episodes(p, language="en")
    assert result.episodes[7].lines == [
        "Before.",
        "Repeat.",
        "Repeat.",
        "Box.",
        "After.",
    ]
    assert any(r.cell for r in result.source)


def test_english_screenplay_credits_and_parentheses(tmp_path):
    p = tmp_path / "episode007.fountain"
    p.write_text(
        "INT. ROOM - DAY\nON-SCREEN: TEN YEARS AGO\nADA (V.O.)\n(whispering)\n"
        "I kept it (the blue one).\nPlease take it.\n\nA chair falls.\n"
        "ADA (CONT’D)\nAgain.\nON-SCREEN: END",
        encoding="utf8",
    )
    ep = extract_script_episodes(p, language="en").episodes[7]
    assert ep.lines == ["I kept it (the blue one).", "Please take it.", "Again."]
    assert any(
        r.original == "A chair falls." and r.status == "review" for r in ep.passages
    )
    assert ep.passages[-2].speaker == "ADA"


def test_review_survives_reopen_and_source_revision(tmp_path):
    p = tmp_path / "one.txt"
    p.write_text("第1集\n小甲：等我。\n旧的未知内容。\n", encoding="utf8")
    store = tmp_path / "project"
    res = extract_script_episodes(p, review_dir=store)
    save_decision(
        store,
        res.fingerprint,
        1,
        "zh",
        res.episodes[1].passages[-1],
        "dialogue",
        "改好的台词。",
    )
    assert (
        extract_script_episodes(p, review_dir=store).episodes[1].lines[-1]
        == "改好的台词。"
    )
    p.write_text("第1集\n小甲：等我。\n新的未知内容。\n", encoding="utf8")
    assert extract_script_episodes(p, review_dir=store).episodes[1].lines == ["等我。"]


@pytest.mark.parametrize(
    "script,audio",
    [
        ("我们要今天一起回家", "我们今天回家"),
        ("他已经来了", "他还没来"),
        ("We will never go back.", "We will go back."),
    ],
)
def test_conflict_keeps_observed_words(tmp_path, script, audio):
    p = tmp_path / "one.txt"
    p.write_text("A: " + script, encoding="utf8")
    lang = "en" if audio.isascii() else "zh"
    res = match_asr_to_script(
        [ASRSegment(0, 1000, audio, language=lang)], parse_dialogue_script(p)
    )
    assert [c.raw_text for c in res.cues] == [audio]
    assert res.anomalies


def test_empty_script_keeps_audio(tmp_path):
    p = tmp_path / "empty.md"
    p.write_text("", encoding="utf8")
    res = match_asr_to_script(
        [ASRSegment(0, 1000, "走吧", language="zh")], parse_dialogue_script(p)
    )
    assert [cue.raw_text for cue in res.cues] == ["走吧"]


@pytest.mark.parametrize("delay", ["2.2", "1.8"])
def test_positive_video_pts_and_resampling(tmp_path, delay):
    ff, _ = find_ffmpeg_binaries()
    video = tmp_path / "offset.mov"
    subprocess.run(
        [
            str(ff),
            "-v",
            "error",
            "-y",
            "-copyts",
            "-itsoffset",
            "2",
            "-f",
            "lavfi",
            "-i",
            "color=s=32x32:r=24000/1001:d=1",
            "-itsoffset",
            delay,
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=580:sample_rate=44100:duration=0.8",
            "-c:v",
            "mpeg4",
            "-c:a",
            "pcm_s16le",
            "-avoid_negative_ts",
            "disabled",
            str(video),
        ],
        check=True,
    )
    info = probe_media(video)
    track = info.audio_tracks[0]
    assert info.video_start_time_ms > 1500
    assert abs(info.fps - 24000 / 1001) < 1e-8
    wav = extract_audio_to_wav(
        video,
        tmp_path / "aligned.wav",
        video_start_time_ms=info.video_start_time_ms,
        target_duration_ms=info.duration_ms,
    )
    sig, sr = sf.read(wav)
    start_ms = np.flatnonzero(abs(sig) > 0.03)[0] * 1000 / sr
    assert abs(start_ms - max(0, track.start_time_ms - info.video_start_time_ms)) < 3
    assert 990 < len(sig) * 1000 / sr < 1030

    from drama_studio.media.ffmpeg_wrapper import mux_audio_with_video

    wrapped = mux_audio_with_video(video, wav, tmp_path / "package.mp4")
    delivery = probe_media(wrapped)
    assert abs(delivery.video_start_time_ms) < 2
    assert abs(delivery.av_offset_ms) < 3
    assert abs(delivery.duration_ms - info.duration_ms) < 3
