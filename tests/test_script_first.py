"""Acceptance for the desktop's script-first mode, separate from SRT repair and pure ASR."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import pytest

from drama_studio.align.asr_engine import ASRRunResult
from drama_studio.align.base import ASRSegment, AlignerOutput, UtteranceWindow
from drama_studio.align.engine import run_forced_alignment_only
from drama_studio.align.qwen_aligner import Qwen3AlignerBackend
from drama_studio.align.script_projection import project_script_timeline
from drama_studio.align.tail_retry import retry_stretched_tails
from drama_studio.app import configure_runtime_environment
from drama_studio.cache import load_script_match_cache, save_script_match_cache
from drama_studio.exporters.exporter import export_episode_outputs
from drama_studio.models import (
    AlignmentConfig,
    AudioLevelingConfig,
    CharTimestamp,
    EpisodeTask,
    ExportConfig,
    SubtitleCue,
    SubtitleTemplate,
)
from drama_studio.nlp.script_io import ScriptDocument, ScriptTurn
from drama_studio.nlp.script_timing import letters, script_first_match
from drama_studio.nlp.srt_io import load_srt
from drama_studio.nlp.transcript_review import bind_review_timeline, pending_checks
from drama_studio.pipeline import process_single_episode
from drama_studio.queue_session import load_edit_state, save_edit_state


FX = Path(__file__).parent / "fixtures"


def _match(lines, speech, *, lang="zh", duration=12000):
    doc = ScriptDocument(
        "dialogue.md",
        turns=[
            ScriptTurn(n, line, letters(line), language=lang)
            for n, line in enumerate(lines, 1)
        ],
        language=lang,
    )
    segments = [ASRSegment(s, e, text, language=lang) for s, e, text in speech]
    match = script_first_match(segments, doc, duration)
    project_script_timeline(match, duration)
    assert [c.raw_text for c in match.cues] == lines
    assert all(0 <= c.start_ms < c.end_ms <= duration for c in match.cues)
    assert all(a.end_ms <= b.start_ms for a, b in zip(match.cues, match.cues[1:]))
    return match


def test_strict_default_honours_script_not_recognizer_or_correction_dictionary():
    assert AlignmentConfig().script_text_policy == "strict"
    result = _match(
        ["齐物，不许动。", "下午三点前回来！"],
        [(500, 1800, "起雾，可以动"), (3000, 5000, "下午五点前回来")],
    )
    assert "可以" not in "".join(c.raw_text for c in result.cues)
    assert result.to_report_dict()["text_policy"] == "strict"


def test_consecutive_missing_sentences_and_one_character_line_need_separate_decisions():
    result = _match(
        ["路上小心。", "好。", "我会早点回来。", "再见。"],
        [(100, 1000, "路上小心"), (4000, 4600, "再见")],
    )
    rows = pending_checks(result.to_report_dict())
    assert [r["script_text"] for r in rows] == ["好", "我会早点回来"]
    assert rows[0]["end_ms"] <= rows[1]["start_ms"]
    assert all(r["action"] == "missing" for r in rows)
    assert result.cues[-1].start_ms >= 3900


def test_silence_keeps_all_sentences_and_never_marks_them_as_aligned():
    result = _match(["等一下。", "别走。", "你听我说！"], [], duration=4500)
    assert result.overall_confidence == 0
    assert len(pending_checks(result.to_report_dict())) == 3
    assert all(v == -1 for v in result.script_anchors)


@pytest.mark.parametrize(
    "lang,lines,extra",
    [
        ("zh", ["门开了。", "快进来！"], "今天风真大"),
        ("en", ["The door is open.", "Come inside!"], "I can't believe it"),
    ],
)
def test_unwritten_ad_lib_has_real_interval_and_is_not_an_export_gate(
    lang, lines, extra
):
    result = _match(
        lines,
        [(300, 1300, lines[0]), (3500, 4650, extra), (8100, 9350, lines[1])],
        lang=lang,
    )
    report = result.to_report_dict()
    assert report["extra_audio_count"] == 1 and not pending_checks(report)
    bind_review_timeline(report, result.cues, result.anomalies)
    row = next(r for r in report["differences"] if r["action"] == "extra")
    assert row["asr_text"] == extra
    assert (row["start_ms"], row["end_ms"]) == (3500, 4650)
    assert report["extra_audio"][0]["start_ms"] == 3500
    assert result.anomalies[0].anomaly_type.value == "script_extra_audio"
    assert result.cues[0].end_ms <= 1300 and result.cues[1].start_ms >= 8100


def test_reordered_phrase_uses_complete_recorded_interval_in_document_order():
    result = _match(
        ["后年再来，便准备入国子监。", "好。", "我在国子监等你。"],
        [
            (0, 800, "后年再来"),
            (1000, 1200, "好"),
            (1200, 2600, "我在国子监等你"),
            (2600, 4000, "便准备入国子监"),
        ],
    )
    report = result.to_report_dict()
    assert report["extra_audio_count"] == 0
    (row,) = pending_checks(report)
    assert row["action"] == "reordered" and row["script_text"] == "便准备入国子监"
    assert row["audition_start_ms"] == 1000 and row["audition_end_ms"] == 4000
    assert row["end_ms"] - row["start_ms"] >= 1200
    assert result.cues[-1].end_ms == 4000


def test_repeated_phrase_is_not_silently_suppressed_as_a_move():
    result = _match(["快走！", "没有时间了。"], [(200, 2000, "快走快走没有时间了")])
    assert [r["asr_text"] for r in result.extra_audio_segments] == ["快走"]
    assert not pending_checks(result.to_report_dict())


def test_confirmation_is_local_and_invalidated_only_by_changed_times(tmp_path):
    result = _match(
        ["走吧。", "带上钥匙。", "别忘了。", "记住。"],
        [(0, 500, "走吧"), (5000, 6000, "记住")],
    )
    report = result.to_report_dict()
    bind_review_timeline(report, result.cues, result.anomalies)
    for row in pending_checks(report):
        row["confirmed"] = True
    assert not pending_checks(report)
    path = tmp_path / "match.json"
    save_script_match_cache(path, result)
    cached = load_script_match_cache(path)
    assert len(pending_checks(cached.to_report_dict())) == 2
    result.cues[1].start_ms += 175
    bind_review_timeline(report, result.cues, result.anomalies)
    assert [r["script_text"] for r in pending_checks(report)] == ["带上钥匙"]
    data = json.loads(path.read_text("utf8"))
    data["script_anchors"][0] = 99999
    path.write_text(json.dumps(data), encoding="utf8")
    assert load_script_match_cache(path) is None


def test_effect_after_utterance_only_shortened_if_two_passes_agree():
    window = UtteranceWindow([SubtitleCue(1, 0, 3200, "敢拦我！")], 0, 3400, "敢拦我！")
    first = [
        CharTimestamp("敢", 200, 400),
        CharTimestamp("拦", 400, 2800, 0.58),
        CharTimestamp("我", 2800, 2825, 0.58),
    ]
    good = [first[0], CharTimestamp("拦", 400, 560), CharTimestamp("我", 560, 880)]
    calls = []

    def retry(s, e, text):
        calls.append((s, e, text))
        return good

    assert retry_stretched_tails(window, first, retry) == good
    assert len(calls) == 2 and calls[0][1] < calls[1][1] < 2800
    inconsistent = iter([good, first])
    assert retry_stretched_tails(window, first, lambda *_: next(inconsistent)) == first
    held = deepcopy(first)
    held[1].confidence = 0.96
    assert (
        retry_stretched_tails(window, held, lambda *_: pytest.fail("unneeded retry"))
        == held
    )


def _force(tmp_path, monkeypatch, *, allow=False, fail=False):
    monkeypatch.setattr(Qwen3AlignerBackend, "is_available", lambda *_: True)
    monkeypatch.setattr(
        Qwen3AlignerBackend, "align_utterances_batch", lambda *a, **kw: []
    )

    def single(self, audio, start, end, text, **kw):
        if fail:
            raise RuntimeError("offline model failure")
        return AlignerOutput([CharTimestamp("好", 500, 750)], "recovered")

    monkeypatch.setattr(Qwen3AlignerBackend, "align_utterance", single)
    return run_forced_alignment_only(
        raw_cues=[SubtitleCue(1, 500, 750, "好")],
        audio_16k=np.zeros(32000, np.float32),
        vad_spans=[(450, 820)],
        duration_ms=2000,
        language="zh",
        alignment_cfg=AlignmentConfig(
            backend="qwen3", device="cpu", allow_vad_fallback=allow
        ),
        cache_dir=tmp_path,
        skip_global_offset=True,
    )


def test_incomplete_batch_retries_individual_windows_and_explicit_fallback_is_visible(
    tmp_path, monkeypatch
):
    result = _force(tmp_path, monkeypatch)
    assert result.aligner_used == "recovered" and result.cacheable
    with pytest.raises(RuntimeError, match="offline model failure"):
        _force(tmp_path, monkeypatch, fail=True)
    fallback = _force(tmp_path, monkeypatch, allow=True, fail=True)
    assert not fallback.cacheable and any(
        "VAD" in item.message for item in fallback.pre_warnings
    )


def test_full_strict_pipeline_holds_export_resumes_and_revalidates_caches(
    tmp_path, monkeypatch
):
    configure_runtime_environment()
    from drama_studio import pipeline

    script = tmp_path / "第01集.md"
    script.write_text("大家听我说。\n快去找人。\n我马上来。", encoding="utf8")
    spoken = [ASRSegment(900, 2600, "大家听我说"), ASRSegment(6200, 7600, "我马上来")]
    monkeypatch.setattr(pipeline, "select_asr_model_id", lambda *a: ("mock", []))
    monkeypatch.setattr(
        pipeline,
        "run_asr_transcription",
        lambda *a, **kw: ASRRunResult(deepcopy(spoken), "zh", "mock"),
    )
    task = EpisodeTask(
        "strict", "第01集", str(FX / "第01集_粗剪.mp4"), script_path=str(script)
    )
    cfg = ExportConfig(output_dir=str(tmp_path / "out"))

    def run(**kw):
        return process_single_episode(
            task,
            SubtitleTemplate.preset_portrait_9_16(),
            AudioLevelingConfig.from_mode("standard"),
            AlignmentConfig(backend="vad_fallback", language="zh", device="cpu"),
            cfg,
            tmp_path / "models",
            tmp_path / "work",
            **kw,
        )

    first = run()
    assert (
        first.delivery_qc["status"] == "awaiting_confirmation"
        and not first.exported_files
    )
    assert not list((tmp_path / "out").glob("*"))
    (row,) = pending_checks(first.script_match_report)
    assert row["script_text"] == "快去找人"
    row["confirmed"] = True
    save_edit_state(tmp_path, "A", task, first)
    restored = load_edit_state(tmp_path, "A", task)
    assert not pending_checks(restored.script_match_report)
    result = export_episode_outputs(restored, cfg)
    assert letters("".join(c.raw_text for c in load_srt(result["srt"]))) == letters(
        script.read_text("utf8")
    )
    assert load_edit_state(tmp_path, "B", task) is None
    second = run()
    assert {"script_match", "forced_align", "layout"}.issubset(second.cache_hits)
    assert pending_checks(second.script_match_report) and not second.exported_files
    for pattern, key in [
        ("align_*.json", "aligned_windows"),
        ("script_match_*.json", "differences"),
    ]:
        f = next((tmp_path / "work").rglob(pattern))
        data = json.loads(f.read_text("utf8"))
        data[key] = []
        f.write_text(json.dumps(data), encoding="utf8")
    repaired = run()
    assert not {"forced_align", "script_match"}.intersection(repaired.cache_hits)
    assert pending_checks(repaired.script_match_report)
    spoken.insert(1, ASRSegment(3200, 4600, "快去找人"))
    preview = run(stage_action="asr_only", force_recompute=True)
    assert preview.delivery_qc["status"] == "preview" and not preview.exported_files
    fixed = run()
    assert "asr" in fixed.cache_hits and "script_match" not in fixed.cache_hits
    assert (
        not pending_checks(fixed.script_match_report) and "srt" in fixed.exported_files
    )
    fixed.processed_cues[0].display_text = "偷换文稿"
    assert (
        not export_episode_outputs(fixed, cfg)
        and fixed.delivery_qc["status"] == "blocked"
    )


def test_short_unanchored_sound_is_only_a_possible_ad_lib():
    result = _match(["口出狂言。"], [(200, 360, "你"), (720, 1690, "口出狂言")])
    (row,) = result.differences
    assert row["action"] == "possible_extra" and row["asr_text"] == "你"
    assert row["uncertainty"] and not pending_checks(result.to_report_dict())
    assert result.extra_audio_segments[0]["action"] == "possible_extra"


@pytest.mark.parametrize(
    "lang,lines,opening,later",
    [
        ("zh", ["快走！", "他们来了。"], "快走", "他们来了"),
        ("en", ["Hold on!", "I am coming."], "Hold on", "I am coming"),
    ],
)
def test_repeated_opening_uses_first_call_and_flags_second(lang, lines, opening, later):
    result = _match(
        lines,
        [(100, 650, opening), (850, 1600, opening), (2100, 3100, later)],
        lang=lang,
    )
    assert result.cues[0].start_ms == 100
    assert result.cues[0].end_ms == 650
    assert result.cues[1].start_ms == 2100
    [extra] = result.extra_audio_segments
    assert (extra["start_ms"], extra["end_ms"], extra["asr_text"]) == (
        850,
        1600,
        opening,
    )
    assert not pending_checks(result.to_report_dict())


def test_preamble_with_only_partial_repeat_remains_an_extra():
    result = _match(
        ["哥哥！", "快回来！"],
        [(100, 900, "走吧哥哥"), (1200, 1900, "哥哥"), (2300, 3000, "快回来")],
    )
    assert result.cues[0].start_ms == 1200
    [extra] = result.extra_audio_segments
    assert extra["asr_text"] == "走吧哥哥"


def test_english_contractions_compounds_and_real_interjections_stay_distinct():
    lines = [
        "I should've known it was you.",
        "You threw me out for an Omega.",
        "You could’ve protected the pureblood Alphas.",
        "We can't go, and they won't listen.",
    ]
    speech = [
        (100, 2000, "I should have known it was you."),
        (2500, 3000, "Omega."),
        (3300, 5000, "You threw me out for an Omega."),
        (5500, 7600, "You could have protected the pure-blood Alphas."),
        (8200, 10800, "We cannot go, and they will not listen."),
    ]
    result = _match(lines, speech, lang="en")
    assert not pending_checks(result.to_report_dict())
    [extra] = result.extra_audio_segments
    assert extra["asr_text"] == "Omega"
    assert (extra["start_ms"], extra["end_ms"]) == (2500, 3000)
    assert "it was you" in extra["before"]
    assert "You threw me out" in extra["after"]
    assert result.overall_confidence == 1.0
    assert result.cues[1].start_ms >= 3300


@pytest.mark.parametrize("foreign", [False, True])
def test_english_gap_needs_two_consistent_unprompted_readings(foreign):
    lines = ["They're fake.", "It's a trap!", "All this for nothing?"]
    doc = ScriptDocument(
        "en.md",
        turns=[
            ScriptTurn(i, t, letters(t), language="en") for i, t in enumerate(lines, 1)
        ],
        language="en",
    )
    segments = [ASRSegment(100, 1300, lines[0], language="en")]
    if foreign:
        segments.append(ASRSegment(1600, 2600, "你说。", language="zh"))
    segments.append(ASRSegment(3000, 5300, lines[-1], language="en"))
    original = deepcopy(segments)

    def attempt(second):
        def listen(windows):
            assert len(windows) == 2 and windows[0] != windows[1]
            assert all(1300 <= start < end <= 3000 for start, end in windows)
            return {windows[0]: "it's a trap.", windows[1]: second}

        result = script_first_match(segments, doc, 6000, listen=listen)
        project_script_timeline(result, 6000)
        report = result.to_report_dict()
        bind_review_timeline(report, result.cues, result.anomalies)
        return result, report

    _, unresolved = attempt("I saw a truck.")
    [waiting] = pending_checks(unresolved)
    assert waiting["script_text"] == "It's a trap!" and waiting["cue_index"] == 2
    recovered, report = attempt("It’s a trap!")
    assert not pending_checks(report)
    assert [cue.raw_text for cue in recovered.cues] == lines and segments == original
    assert 1300 <= recovered.cues[1].start_ms < recovered.cues[1].end_ms <= 3000
    [row] = report["differences"]
    assert row["action"] == "recovered" and row["retry_text"] == "it's a trap."
    assert row["cue_index"] == 2
    assert report["matched_segments"] <= report["total_asr_segments"]


def test_english_misheard_word_split_is_not_a_separate_ad_lib():
    result = _match(
        ["Bella, wake up.", "I'd wager Rachel's with her."],
        [
            (100, 1900, "Let her wake up."),
            (3200, 4900, "I'd pay your Rachel's with her."),
        ],
        lang="en",
    )
    assert not result.extra_audio_segments and not pending_checks(
        result.to_report_dict()
    )
    assert [(row["asr_text"], row["script_text"]) for row in result.differences] == [
        ("Let her", "Bella"),
        ("pay your", "wager"),
    ]
    assert all(row["action"] == "different" for row in result.differences)
