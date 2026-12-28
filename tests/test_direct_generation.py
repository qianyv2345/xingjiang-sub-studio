"""Direct-generation regressions. No script, reference SRT, or model from a real project needed."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from drama_studio.align.asr_engine import split_asr_segment_sentences
from drama_studio.align.asr_windows import build_asr_speech_windows, probe_edge_speech
from drama_studio.align.base import ASRSegment
from drama_studio.align.qwen_asr_backend import Qwen3ASRBackend
from drama_studio.cache import load_script_match_cache, save_script_match_cache
from drama_studio.models import (
    AnomalyItem,
    AnomalySeverity,
    AnomalyType,
    CharTimestamp,
    SubtitleCue,
)
from drama_studio.nlp.script_io import ScriptDocument, ScriptTurn
from drama_studio.nlp.script_matcher import match_asr_to_script
from drama_studio.nlp.script_proofread import proofread_transcript
from drama_studio.nlp.transcript_review import bind_review_timeline, replace_review_word


def _doc(*lines: str) -> ScriptDocument:
    return ScriptDocument(
        "sample.md",
        turns=[ScriptTurn(i, line, _compact(line)) for i, line in enumerate(lines)],
    )


def _compact(text):
    return "".join(ch for ch in text if ch.isalnum())


def test_segment_and_script_may_have_different_sentence_boundaries(tmp_path):
    raw = [ASRSegment(0, 500, "起雾。"), ASRSegment(500, 3200, "王安石脸上有花吗？")]
    doc = _doc("齐物，王安石脸上有花么？")
    result = match_asr_to_script(raw, doc)
    assert _compact("".join(c.raw_text for c in result.cues)) == "齐物王安石脸上有花么"
    assert raw[0].text == "起雾。"
    report = result.to_report_dict()
    assert report["corrected_count"] == 2 and report["review_count"] == 0
    assert report["differences"][0]["asr_text"] == "起雾"
    save_script_match_cache(tmp_path / "cache.json", result)
    assert load_script_match_cache(tmp_path / "cache.json").to_report_dict() == report


def test_correct_only_anchored_words_keep_real_additions_and_omissions():
    doc = _doc("师弟齐物近日去了京城。", "今晚过来喝茶。", "走吧。")
    segs = [ASRSegment(0, 4500, "师弟其物近日去了京城，大哥，走吧！")]
    result = match_asr_to_script(segs, doc, listen=lambda _: {})
    assert (
        _compact("".join(c.raw_text for c in result.cues))
        == "师弟齐物近日去了京城大哥走吧"
    )
    assert result.to_report_dict()["review_count"] > 0


@pytest.mark.parametrize(
    "spoken,expected",
    [
        ("今年要给他五百块钱", "今年要给他伍百块钱"),
        ("我今天不会带他们回去", "我今天布会带他们回去"),
        ("这位公子要拿走三十两", "这位公子要拿走五十两"),
        ("这些钱我绝对不会交给他", "这些钱我一定会交给他"),
        ("他的任务已经全部完成", "他的任务仍然没有完成"),
        ("我们今天就要去买新车", "我们今天就要去开新车"),
    ],
)
def test_polarity_quantities_and_unconfirmed_word_changes_are_preserved(
    spoken, expected
):
    result = match_asr_to_script([ASRSegment(0, 3500, spoken)], _doc(expected))
    assert _compact("".join(c.raw_text for c in result.cues)) == spoken


def test_missing_syllables_require_independent_audio_and_neighbouring_anchor():
    doc = _doc("先好好睡一觉！", "齐物！", "快回来见我！")
    segs = [
        ASRSegment(100, 1690, "先好好睡一觉。"),
        ASRSegment(1690, 3210, "快回来见我。"),
    ]

    def retry(windows):
        assert 1 <= len(windows) <= 2
        assert all(0 <= a < b <= 3210 for a, b in windows)
        return {windows[-1]: "起雾，快回来！"}

    for candidate in ("", "齐物", "齐物，出发", "快回来见我"):
        unchanged, rows = proofread_transcript(segs, doc, lambda ws: {ws[0]: candidate})
        assert unchanged == segs and rows[0]["action"] == "missing"
    recovered, rows = proofread_transcript(segs, doc, retry)
    assert (
        rows[0]["action"] == "recovered" and rows[0]["retry_text"] == "起雾，快回来！"
    )
    assert recovered[1].text == "齐物，快回来见我。"
    assert segs[1].text == "快回来见我。"


def test_unrelated_script_or_swapped_turn_is_not_pasted_over_recording():
    segs = [
        ASRSegment(0, 2200, "等会儿我们还得回家。"),
        ASRSegment(2200, 3500, "请进吧。"),
    ]
    for doc in (_doc("你们全都不许出来。"), _doc("请进吧。", "等会儿我们还得回家。")):
        got, _ = proofread_transcript(
            segs, doc, lambda _: pytest.fail("unrelated words do not need ASR retries")
        )
        assert got == segs


def test_quotes_and_short_bursts_cannot_form_phantom_or_overlapping_cues():
    split = split_asr_segment_sentences(
        ASRSegment(230, 470, "他说：“好的！”没事。走！行。"), [(250, 440)]
    )
    assert [s.text for s in split] == ["他说：“好的！”", "没事。", "走！", "行。"]
    assert all(230 <= s.start_ms < s.end_ms <= 470 for s in split)
    assert all(a.end_ms <= b.start_ms for a, b in zip(split, split[1:]))
    assert split_asr_segment_sentences(ASRSegment(0, 500, "”。")) == []
    en = split_asr_segment_sentences(
        ASRSegment(0, 900, "Dr. Smith arrived. Hi!", language="en")
    )
    assert [s.text for s in en] == ["Dr. Smith arrived.", "Hi!"]


def test_windows_are_bounded_and_never_recognize_the_same_margin_twice(monkeypatch):
    audio = np.full(16000 * 20, 0.04, dtype=np.float32)
    spans = [(3100, 4350), (4700, 6100), (6020, 19500)]
    windows = build_asr_speech_windows(
        audio, spans, 20000, merge_gap_ms=100, max_window_ms=3000
    )
    assert all(0 <= s < e <= 20000 and e - s <= 3000 for s, e in windows)
    assert all(e <= s for (_, e), (s, _) in zip(windows, windows[1:]))
    assert all(
        any(s <= x < e for s, e in windows) for a, b in spans for x in range(a, b, 5)
    )
    monkeypatch.setattr(
        "drama_studio.align.asr_windows.detect_speech_segments",
        lambda *a, **kw: ([(540, 1240)], [], []),
    )
    probes = probe_edge_speech(audio, windows, 20000)
    assert probes[0][0] == 0 and probes[0][1] < windows[0][0]
    assert not probe_edge_speech(np.zeros_like(audio), windows, 20000)
    assert not build_asr_speech_windows(np.zeros_like(audio), spans, 20000)


def test_incomplete_model_response_retries_individually_or_raises(
    tmp_path, monkeypatch
):
    class Fake:
        drop_all = False

        def transcribe(self, audio, **kwargs):
            return (
                []
                if self.drop_all or len(audio) > 1
                else [SimpleNamespace(text="回来", language="Chinese")]
            )

    fake = Fake()
    backend = Qwen3ASRBackend("qwen3_asr_0.6b", tmp_path)
    monkeypatch.setattr(backend, "_load_model", lambda dev: (fake, "cpu"))
    monkeypatch.setattr(backend, "_recommended_batch_size", lambda dev: 4)
    audio, windows = np.zeros(32000, dtype=np.float32), [(0, 900), (900, 1900)]
    r = backend.transcribe_windows(audio, windows)
    assert len(r.segments) == 2 and "逐段" in r.warnings[0]
    fake.drop_all = True
    with pytest.raises(RuntimeError, match="未完整返回"):
        backend.transcribe_windows(audio, windows)


def test_mid_batch_model_downgrade_does_not_reverse_early_and_late_speech(
    tmp_path, monkeypatch
):
    from drama_studio.align import qwen_asr_backend as module

    class Fake:
        def __init__(self, large):
            self.large = large

        def transcribe(self, audio, **kwargs):
            if self.large and len(audio[0][0]) > 10000:
                raise RuntimeError("CUDA out of memory")
            return [SimpleNamespace(language="Chinese", text=str(len(audio[0][0])))]

    monkeypatch.setattr(
        module, "get_gpu_vram_info", lambda: {"available": True, "free_mb": 6000}
    )
    monkeypatch.setattr(module, "release_torch_memory", lambda: None)
    monkeypatch.setattr(module, "is_model_cached", lambda *args: True)
    monkeypatch.setattr(
        Qwen3ASRBackend,
        "_load_model",
        lambda self, dev: (Fake(self.model_id.endswith("1.7b")), "cuda:0"),
    )
    monkeypatch.setattr(Qwen3ASRBackend, "_recommended_batch_size", lambda *a: 1)
    result = Qwen3ASRBackend("qwen3_asr_1.7b", tmp_path).transcribe_windows(
        np.zeros(64000, dtype=np.float32), [(0, 1800), (1900, 2200), (2300, 3300)]
    )
    assert [s.start_ms for s in result.segments] == [0, 1900, 2300]
    assert "降级" in result.warnings[0]


def test_bind_after_layout_and_wording_edit_preserves_linebreaks_and_locks():
    cues = [
        SubtitleCue(1, 100, 500, "回来"),
        SubtitleCue(
            2,
            700,
            1450,
            "齐物快走",
            "齐\n物快走",
            char_timings=[
                CharTimestamp("齐", 755, 900),
                CharTimestamp("物", 920, 1080),
            ],
        ),
    ]
    row = dict(
        asr_text="起雾",
        script_text="齐物",
        applied=True,
        offset=2,
        start_ms=640,
        end_ms=1040,
    )
    report = {"differences": [row]}
    issue = AnomalyItem(
        AnomalyType.SCRIPT_CORRECTION, AnomalySeverity.INFO, 640, 1040, 1, "校正"
    )
    bind_review_timeline(report, cues, [issue])
    assert (row["cue_index"], row["start_ms"], row["end_ms"]) == (2, 755, 1080)
    assert (issue.cue_index, issue.start_ms) == (2, 755)
    edited = replace_review_word(cues, row, use_script=False)
    assert (
        edited[1].effective_text == "起\n雾快走"
        and cues[1].effective_text == "齐\n物快走"
    )
    assert (
        replace_review_word(edited, row, use_script=True)[1].effective_text
        == "齐\n物快走"
    )
    cues[1].locked = True
    with pytest.raises(ValueError, match="锁定"):
        replace_review_word(cues, row, use_script=False)
    with pytest.raises(ValueError, match="增删"):
        replace_review_word(cues, {**row, "asr_text": ""}, use_script=True)
