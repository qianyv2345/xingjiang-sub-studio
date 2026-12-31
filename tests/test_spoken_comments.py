"""Spoken comment extraction, local ASR matching and reviewed caption insertion."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from drama_studio.align.base import ASRSegment
from drama_studio.align.script_projection import project_script_timeline
from drama_studio.exporters.exporter import export_episode_outputs
from drama_studio.models import (
    AnomalyItem,
    AnomalySeverity,
    AnomalyType,
    AudioAnalysisReport,
    EpisodeTask,
    ExportConfig,
    MediaInfo,
    Orientation,
    PipelineResult,
    SubtitleCue,
    SubtitleTemplate,
)
from drama_studio.nlp.extra_captions import (
    apply_caption_decision,
    caption_gap,
    plan_caption,
    row_for_gap,
)
from drama_studio.nlp.review_store import save_decision
from drama_studio.nlp.script_extractor import (
    export_extracted_episodes,
    extract_script_episodes,
    prepare_project_scripts,
)
from drama_studio.nlp.script_io import parse_dialogue_script
from drama_studio.nlp.script_review import comment_payload
from drama_studio.nlp.script_timing import script_first_match
from drama_studio.nlp.segmenter import verify_text_integrity
from drama_studio.nlp.spoken_comments import (
    legacy_comment_draft,
    match_spoken_comments,
    review_comment_laughs,
)
from drama_studio.nlp.srt_io import load_srt
from drama_studio.nlp.transcript_review import bind_review_timeline, pending_checks
from drama_studio.queue_session import load_edit_state, save_edit_state

MASTER = """第23集
甲：挖开看看。
【弹幕：一个敢想，一个敢干。】
【弹幕：这句没有念出来。】
【弹幕：江辰真厉害呀！】
△ 直播间出现弹幕，说“好棒”。
【字幕：屏幕上有字幕】
乙：你等一下！
第24集
甲：下一集。
"""


@pytest.mark.parametrize(
    "line",
    [
        "【弹幕：别翻页！】",
        "【弹幕】:别翻页！",
        "弹幕：别翻页！",
        "△ 【弹幕：别翻页！】",
    ],
)
def test_explicit_label_only(line):
    assert comment_payload(line) == "别翻页！"
    for other in (
        "【字幕：别翻页！】",
        "【弹幕：】",
        "△ 他盯着弹幕：别翻页！",
        "王强：直播间出现弹幕",
    ):
        assert not comment_payload(other)


def test_script_pairing_preserves_candidates_without_polluting_dialogue_or_reusing_stale_bindings(
    tmp_path,
):
    script = tmp_path / "剧本.txt"
    script.write_text(MASTER, encoding="utf8")
    cache = tmp_path / "review"
    out = tmp_path / "out"
    result = extract_script_episodes(script, episodes=[23], review_dir=cache)
    item = result.episodes[23]
    assert item.lines == ["挖开看看。", "你等一下！"]
    assert len(item.comments) == 3
    plain = export_extracted_episodes(result, out)[23]
    [bound], _ = prepare_project_scripts([script], [23], "zh", [], cache, out)
    assert Path(bound) != plain
    assert plain.read_text("utf8") == "挖开看看。\n\n你等一下！\n"
    assert (
        parse_dialogue_script(bound).comments
        == parse_dialogue_script(script, episode=23).comments
        == item.comments
    )
    rebound = extract_script_episodes(bound).episodes[23]
    assert rebound.lines == item.lines and rebound.comments == item.comments
    [disabled], _ = prepare_project_scripts([script], [23], "zh", ["danmu"], cache, out)
    assert not parse_dialogue_script(disabled).comments
    row = next(r for r in item.passages if r.voice == "danmu")
    save_decision(cache, result.fingerprint, 23, "zh", row, "other", "")
    [revised], _ = prepare_project_scripts([script], [23], "zh", [], cache, out)
    assert len(parse_dialogue_script(revised).comments) == 2
    assert len(parse_dialogue_script(bound).comments) == 3


def test_only_whole_comments_in_the_corresponding_gap_are_inserted(tmp_path):
    path = tmp_path / "剧本.txt"
    path.write_text(MASTER, encoding="utf8")
    doc = parse_dialogue_script(path, episode=23)
    clips = [
        ASRSegment(100, 800, "挖开看看"),
        ASRSegment(1500, 2800, "一个敢想一个敢干"),
        ASRSegment(3100, 4400, "江晨真厉害呀"),
        ASRSegment(4900, 5900, "你等一下"),
        ASRSegment(6400, 8200, "这句没有念出来"),
    ]
    revised, matched = match_spoken_comments(doc, clips)
    assert [c["text"] for c in matched] == ["一个敢想，一个敢干。", "江辰真厉害呀！"]
    assert [t.turn_id for t in revised.turns] == list(range(4))
    assert len(doc.turns) == 2
    match = script_first_match(clips, revised, 9000)
    project_script_timeline(match, 9000)
    assert [r["asr_text"] for r in match.extra_audio_segments] == ["这句没有念出来"]
    assert not pending_checks(match.to_report_dict())
    assert 1400 < match.cues[1].start_ms < 1700 and 4100 < match.cues[2].end_ms < 4500
    assert not match_spoken_comments(doc, [clips[0], clips[3]])[1]
    assert not match_spoken_comments(
        doc, [clips[0], replace(clips[1], text="一个敢想"), clips[3]]
    )[1]


def test_head_and_tail_match_without_consuming_a_duplicate_or_inventing_a_laugh(
    tmp_path,
):
    path = tmp_path / "第1集.md"
    path.write_text(
        "【弹幕：哈哈哈哈，这组合有意思。】\n【弹幕：这组合有意思。】\n开始了。\n【弹幕：别翻页啊。】",
        encoding="utf8",
    )
    doc = parse_dialogue_script(path)
    clips = [
        ASRSegment(0, 2000, "这组合有意思"),
        ASRSegment(3000, 3500, "开始了"),
        ASRSegment(4000, 5100, "别翻页啊"),
    ]
    revised, accepted = match_spoken_comments(doc, clips)
    assert [v["text"] for v in accepted] == ["这组合有意思。", "别翻页啊。"]
    assert len(revised.turns) == 3
    assert not match_spoken_comments(doc, [clips[1]])[1]


def test_polarity_and_quantity_are_not_silently_changed(tmp_path):
    p = tmp_path / "第1集.md"
    p.write_text(
        "开始吧。\n【弹幕：赶快去买东西。】\n【弹幕：那就投十票吧。】", encoding="utf8"
    )
    clip = ASRSegment(0, 5200, "开始吧。赶快去卖东西。那就投石票吧。")
    assert not match_spoken_comments(parse_dialogue_script(p), [clip])[1]


def test_leading_laugh_requires_two_consistent_rechecks_and_a_real_pause(tmp_path):
    from drama_studio.cache import load_script_match_cache, save_script_match_cache

    p = tmp_path / "第1集.md"
    p.write_text("开始吧。\n【弹幕：哈哈哈哈，这组合有意思。】", encoding="utf8")
    doc = parse_dialogue_script(p)
    clips = [
        ASRSegment(0, 600, "开始吧"),
        ASRSegment(2050, 3500, "这组合有意思", src_win_start_ms=1930),
    ]
    _, candidates = match_spoken_comments(doc, clips)
    assert [r["text"] for r in candidates] == ["这组合有意思。"]
    for other in ("", "呵呵", "哈哈这个"):
        same, _ = review_comment_laughs(
            clips,
            candidates,
            lambda spans, answer=other: {spans[0]: "哈哈", spans[1]: answer},
        )
        assert same is clips
    close = [clips[0], replace(clips[1], start_ms=900)]
    assert review_comment_laughs(
        close, candidates, lambda _: pytest.fail("no pause")
    ) == (close, [])
    updated, evidence = review_comment_laughs(
        clips, candidates, lambda spans: {w: "哈哈哈！" for w in spans}
    )
    assert len(evidence) == 2 and clips[1].text == "这组合有意思"
    assert updated[1].src_win_start_ms == updated[1].start_ms == 600
    full, accepted = match_spoken_comments(doc, updated)
    assert accepted[0]["text"] == "哈哈哈哈，这组合有意思。"
    match = script_first_match(updated, full, 5000)
    project_script_timeline(match, 5000)
    match.comment_checks = evidence
    save_script_match_cache(tmp_path / "match.json", match)
    assert load_script_match_cache(tmp_path / "match.json").comment_checks == evidence


def _case(tmp_path):
    path = tmp_path / "第1集.md"
    path.write_text("准备出发。\n下次再见。", encoding="utf8")
    doc = parse_dialogue_script(path)
    segs = [
        ASRSegment(200, 1100, "准备出发。"),
        ASRSegment(1400, 4600, "江晨别走。赶快回来！"),
        ASRSegment(5100, 6000, "下次再见。"),
        ASRSegment(6600, 7500, "我看见了"),
    ]
    match = script_first_match(segs, doc, 8000)
    project_script_timeline(match, 8000)
    report = match.to_report_dict()
    bind_review_timeline(report, match.cues, match.anomalies)
    clip = Path(__file__).parent / "fixtures" / "第01集_粗剪.mp4"
    task = EpisodeTask("test", "第01集", str(clip), script_path=str(path))
    media = MediaInfo(
        str(clip),
        clip.name,
        "mp4",
        8000,
        720,
        1280,
        24,
        "24/1",
        "9:16",
        Orientation.PORTRAIT,
    )
    result = PipelineResult(
        task.episode_label,
        media,
        deepcopy(match.cues),
        deepcopy(match.cues),
        match.anomalies,
        AudioAnalysisReport(16000, 1, 8000, 0.9, *([0.0] * 16)),
        "",
        "",
        delivery_qc={"status": "pending", "issues": []},
        script_match_report=report,
    )
    return task, result, report["differences"], SubtitleTemplate.preset_portrait_9_16()


def test_legacy_project_draft_requires_the_whole_gap_and_the_same_dialogue(tmp_path):
    _, result, (first, _), _ = _case(tmp_path)
    master = tmp_path / "剧本.md"
    master.write_text(
        "第1集\n甲：准备出发。\n【弹幕：江辰别走。】\n【弹幕：赶快回来！】\n乙：下次再见。",
        encoding="utf8",
    )
    item = extract_script_episodes(master).episodes[1]
    result.asr_segments = [
        {"text": s, "start_ms": i * 2000, "end_ms": (i + 1) * 2000}
        for i, s in enumerate(
            ("准备出发", "江晨别走。赶快回来！", "下次再见", "我看见了")
        )
    ]
    before = deepcopy(first)
    draft = legacy_comment_draft(result, first, item)
    assert [r["text"] for r in draft] == ["江辰别走。", "赶快回来！"]
    assert first == before
    assert not legacy_comment_draft(
        result, dict(first, asr_text="江晨别走。赶快回来！哼"), item
    )
    item.lines[0] = "别跑了"
    assert not legacy_comment_draft(result, first, item)


def test_manual_insertions_export_reload_undo_and_strict_integrity(tmp_path):
    task, result, (first, last), tpl = _case(tmp_path)
    report = result.script_match_report
    raw = deepcopy(result.raw_cues)
    actions = []
    for row, wording in [(last, "我看见了"), (first, "江辰别走。\n赶快回来！")]:
        gap = caption_gap(result, row)
        captions, addition = plan_caption(result, row, wording, tpl, gap.start, gap.end)
        assert all(t.interpolated for c in captions for t in c.char_timings)
        result.processed_cues[gap.index : gap.index] = captions
        apply_caption_decision(report, row, addition, undo=False)
        actions.append((row, addition, gap.index, len(captions)))
        with pytest.raises(ValueError, match="已处理"):
            plan_caption(result, row, wording, tpl, gap.start, gap.end)
    assert not pending_checks(report) and report["extra_audio_count"] == 0
    assert all(entry["action"] == "captioned" for entry in report["extra_audio"])
    assert result.raw_cues == raw
    save_edit_state(tmp_path, "test", task, result)
    loaded = load_edit_state(tmp_path, "test", task)
    opts = ExportConfig(output_dir=str(tmp_path / "out"), export_wav=False)
    files = export_episode_outputs(loaded, opts)
    assert [c.effective_text for c in load_srt(files["srt"])] == [
        "准备出发。",
        "江辰别走",
        "赶快回来",
        "下次再见。",
        "我看见了",
    ]
    loaded.processed_cues[1].display_text = "替换已确认文字"
    assert not export_episode_outputs(loaded, opts)
    assert loaded.delivery_qc["status"] == "blocked"
    for row, addition, index, count in reversed(actions):
        del result.processed_cues[index : index + count]
        apply_caption_decision(report, row, addition, undo=True)
    assert "caption_additions" not in report
    assert report["extra_audio_count"] == 2
    assert all(entry["action"] == "extra" for entry in report["extra_audio"])
    assert verify_text_integrity(raw, result.processed_cues)[0]


def test_collision_stale_preview_and_manual_gap_are_checked(tmp_path):
    _, result, (first, _), tpl = _case(tmp_path)
    before = deepcopy(result.processed_cues)
    with pytest.raises(ValueError, match="相邻"):
        plan_caption(result, first, "别走", tpl, 900, 4600)
    with pytest.raises(ValueError, match="重新选择"):
        plan_caption(result, dict(first), "别走", tpl, 1400, 4600)
    result.delivery_qc["status"] = "preview"
    with pytest.raises(ValueError, match="完整处理"):
        plan_caption(result, first, "别走", tpl, 1400, 4600)
    result.delivery_qc["status"] = "pending"
    gap = AnomalyItem(
        AnomalyType.UNCOVERED_SPEECH,
        AnomalySeverity.WARNING,
        1300,
        4500,
        None,
        "未覆盖",
    )
    assert row_for_gap(result, gap) is first
    manual = row_for_gap(result, replace(gap, start_ms=6150, end_ms=6400))
    with pytest.raises(ValueError, match="填写"):
        plan_caption(result, manual, "。", tpl, 6150, 6400)
    captions, _ = plan_caption(result, manual, "快", tpl, 6150, 6400)
    assert captions[0].effective_text == "快"
    assert before == result.processed_cues
    result.processed_cues.insert(1, SubtitleCue(2, 1300, 5000, "已覆盖", locked=True))
    with pytest.raises(ValueError, match="覆盖"):
        caption_gap(result, first)
