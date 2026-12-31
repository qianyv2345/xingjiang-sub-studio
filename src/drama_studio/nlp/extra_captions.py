"""Place a reviewed line into free time without changing the original script."""

from __future__ import annotations

import itertools
from copy import deepcopy
from dataclasses import dataclass, replace
from difflib import SequenceMatcher

import numpy as np

from drama_studio.align.engine import relayout_cues_with_template
from drama_studio.models import (
    AnomalyType,
    CharTimestamp,
    PipelineResult,
    SubtitleCue,
    SubtitleTemplate,
)
from drama_studio.nlp.punctuation import extract_canonical_spoken_sequence
from drama_studio.nlp.script_timing import letters
from drama_studio.nlp.segmenter import verify_text_integrity
from drama_studio.nlp.sentences import speech_sentences


@dataclass(frozen=True)
class CaptionGap:
    index: int
    lower: int
    upper: int
    start: int
    end: int


def caption_gap(result: PipelineResult, row: dict) -> CaptionGap:
    """Prefer the largest uncovered portion of this recording, never a different gap."""
    start, end = row["start_ms"], row["end_ms"]
    cues = result.processed_cues
    choices = []
    for i in range(len(cues) + 1):
        lo = cues[i - 1].end_ms + 1 if i else 0
        hi = cues[i].start_ms - 1 if i < len(cues) else result.media_info.duration_ms
        left, right = max(lo, start), min(hi, end)
        if right > left and hi - lo >= 80:
            choices.append(CaptionGap(i, lo, hi, left, right))
    if not choices:
        raise ValueError(
            "这段声音已被字幕覆盖。请先核对相邻字幕，必要时调整边界再补入。"
        )
    return max(choices, key=lambda gap: gap.end - gap.start)


def row_for_gap(result: PipelineResult, issue) -> dict | None:
    """An uncovered speech warning may refer to one part of a longer ASR insertion."""
    if issue.anomaly_type not in {
        AnomalyType.UNCOVERED_SPEECH,
        AnomalyType.SCRIPT_EXTRA_AUDIO,
    }:
        return None
    candidates = [
        r
        for r in result.script_match_report.get("differences", ())
        if r["action"] in {"extra", "possible_extra"}
        and r["start_ms"] < issue.end_ms
        and r["end_ms"] > issue.start_ms
    ]
    if candidates:
        return max(
            candidates,
            key=lambda r: (
                min(r["end_ms"], issue.end_ms) - max(r["start_ms"], issue.start_ms)
            ),
        )
    if issue.anomaly_type == AnomalyType.UNCOVERED_SPEECH:
        # No recognized words. The operator must supply the actual wording.
        return {
            "action": "manual",
            "start_ms": issue.start_ms,
            "end_ms": issue.end_ms,
            "asr_text": "",
            "script_text": "",
            "before": "",
            "after": "",
            "line_text": "",
            "line_number": 0,
            "applied": False,
        }
    return None


def _word_times(
    result: PipelineResult, row: dict, text: str, start: int, end: int
) -> list[CharTimestamp]:
    """Keep measured pauses through spelling edits. Fall back locally for older projects."""
    original = letters(row["asr_text"])
    observed = row.get("observed_ms", [])
    estimated = bool(row.get("estimated_timing"))
    if not observed and original:
        # Results saved before per-character review times still contain ASR segments.
        source = ""
        coarse = []
        for part in result.asr_segments:
            if part["end_ms"] <= row["start_ms"] or part["start_ms"] >= row["end_ms"]:
                continue
            words = letters(part["text"])
            source += words
            for j in range(len(words)):
                a, b = part["start_ms"], part["end_ms"]
                coarse.append(
                    (
                        a + round((b - a) * j / len(words)),
                        a + round((b - a) * (j + 1) / len(words)),
                    )
                )
        if source.count(original) == 1:
            pos = source.index(original)
            observed = coarse[pos : pos + len(original)]
        estimated = True
    anchors = {}
    if len(observed) == len(original):
        for kind, a, b, i, j in SequenceMatcher(
            None, original, text, autojunk=False
        ).get_opcodes():
            if kind == "equal" or (kind == "replace" and b - a == j - i):
                for k in range(i, j):
                    left, right = observed[a + k - i]
                    if left < end and right > start:
                        anchors[k] = (max(start, left), min(end, right))
    # Linear interpolation is confined to the space between reliable anchors.
    times = []
    cursor = start
    for stop, (left, right) in [*anchors.items(), (len(text), (end, end))]:
        left = max(cursor, min(left, end - (len(text) - stop)))
        count = stop - len(times)
        left = max(left, cursor + count)
        for j in range(count):
            a = cursor + round((left - cursor) * j / count)
            b = cursor + round((left - cursor) * (j + 1) / count)
            times.append(CharTimestamp(text[len(times)], a, b, 0.55, True))
        if stop < len(text):
            cursor = max(left + 1, min(right, end - (len(text) - stop - 1)))
            times.append(
                CharTimestamp(
                    text[stop], left, cursor, 0.65 if estimated else 0.9, estimated
                )
            )
    return times


def plan_caption(
    result: PipelineResult,
    row: dict,
    text: str,
    template: SubtitleTemplate,
    start: int,
    end: int,
) -> tuple[list[SubtitleCue], dict]:
    """Return preview cues and the exact text authorized by this one decision."""
    report = result.script_match_report
    if (
        report.get("text_policy") != "strict"
        or result.delivery_qc.get("status") == "preview"
    ):
        raise ValueError("请先完整处理文稿匹配，再补字幕。")
    if row.get("action") not in {"extra", "possible_extra", "manual"}:
        raise ValueError("该片段已处理，请重新选择。")
    if row["action"] != "manual" and not any(
        r is row for r in report.get("differences", ())
    ):
        raise ValueError("这条提示已更新，请重新选择。")
    gap = caption_gap(result, row)
    if (
        start < gap.lower
        or end > gap.upper
        or start >= row["end_ms"]
        or end <= row["start_ms"]
    ):
        raise ValueError("起止时间须覆盖所选录音，且不能压住相邻字幕。")
    text = text.strip()
    words = letters(text)
    if not words:
        raise ValueError("请填写实际听到的台词。")
    if end - start < max(80, len(words)):
        raise ValueError("时间过短，请延长补字幕范围。")
    times = _word_times(result, row, words, start, end)
    source = []
    k = 0
    for line in text.splitlines():
        for phrase in speech_sentences(line):
            stamps = times[k : k + len(letters(phrase))]
            k += len(stamps)
            if stamps:
                source.append(
                    SubtitleCue(
                        len(source) + 1,
                        stamps[0].start_ms,
                        stamps[-1].end_ms,
                        phrase,
                        char_timings=stamps,
                        turn_id=len(source),
                    )
                )
    if k != len(words):
        raise ValueError("断句后文字不一致，请核对输入。")
    # The editor's start/end are explicit bounds, not a request for additional padding.
    layout = replace(
        template, lead_frames=0, tail_frames=0, lead_offset_ms=0, tail_offset_ms=0
    )
    captions, issues, intact = relayout_cues_with_template(
        source,
        layout,
        duration_ms=result.media_info.duration_ms,
        vad_spans=result.vad_spans_ms,
        audio_16k=np.empty(0),
        video_fps=result.media_info.fps or 25,
    )
    if not intact or not captions:
        raise ValueError("无法按当前模板完整断句，请手动分行。")
    if any(x.anomaly_type == AnomalyType.OVER_CHAR_LIMIT for x in issues):
        raise ValueError("文字超过当前模板，请在合适的位置换行。")
    captions[0].start_ms, captions[-1].end_ms = start, end
    if any(c.duration_ms < 80 for c in captions) or any(
        a.end_ms >= b.start_ms for a, b in itertools.pairwise(captions)
    ):
        raise ValueError("这段空隙容不下全部字幕，请调整时间或精简补入的内容。")
    prefix = " ".join(c.effective_text for c in result.processed_cues[: gap.index])
    turn = max((c.turn_id for c in result.processed_cues), default=-1) + 1
    pos = 0
    for i, cue in enumerate(captions, gap.index + 1):
        cue.index = i
        cue.turn_id += turn
        cue.anomaly_flags.clear()
        # Relayout redistributes each token uniformly. Preserve measured pauses
        # and distinguish estimated stamps when an old project has no alignment.
        count = len(letters(cue.effective_text))
        stamps = times[pos : pos + count]
        pos += count
        if stamps and "".join(t.char for t in stamps) == letters(cue.effective_text):
            cue.char_timings = stamps
            cue.confidence = sum(t.confidence for t in stamps) / len(stamps)
    addition = {
        "text": text,
        "position": len(extract_canonical_spoken_sequence(prefix)),
        "letter_offset": len(letters(prefix)),
        "start_ms": start,
        "end_ms": end,
        "asr_text": row["asr_text"],
        "source": row["action"],
    }
    combined = (
        result.processed_cues[: gap.index]
        + captions
        + result.processed_cues[gap.index :]
    )
    ok, message = verify_text_integrity(
        result.raw_cues,
        combined,
        additions=[*report.get("caption_additions", ()), addition],
    )
    if not ok:
        raise ValueError(f"补入后无法保留文稿原字。{message}")
    return captions, addition


def apply_caption_decision(
    report: dict, row: dict, addition: dict, *, undo: bool
) -> None:
    """Update the audit trail and script offsets together with the timeline undo step."""
    rows = report.setdefault("differences", [])
    at = addition["letter_offset"]
    width = len(letters(addition["text"]))
    delta, threshold = (-width, at + width) if undo else (width, at)
    for other in rows:
        if other is row or other.get("observed_offsets"):
            continue
        if other.get("offset", -1) >= threshold:
            other["offset"] += delta
        if other.get("audition_offsets"):
            a, b = other["audition_offsets"]
            other["audition_offsets"] = [
                a + delta if a >= threshold else a,
                b + delta if b > threshold else b,
            ]
    if undo:
        report["caption_additions"].pop()
        if not report["caption_additions"]:
            report.pop("caption_additions")
        if addition["source"] == "manual":
            rows.remove(row)
        else:
            row.update(action=addition["source"], applied=bool(row.get("script_text")))
            row.pop("caption_text", None)
    else:
        report.setdefault("caption_additions", []).append(deepcopy(addition))
        if addition["source"] == "manual":
            rows.append(row)
        row.update(action="captioned", caption_text=addition["text"], applied=True)
    if addition["source"] != "manual":
        for entry in report.get("extra_audio", ()):
            if all(
                entry.get(k) == row.get(k) for k in ("start_ms", "end_ms", "asr_text")
            ):
                entry["action"] = row["action"]
                if undo:
                    entry.pop("caption_text", None)
                else:
                    entry["caption_text"] = addition["text"]
                break
    report["extra_audio_count"] = sum(
        r["action"] in {"extra", "possible_extra"} for r in rows
    )
    report["corrected_count"] = sum(bool(r.get("applied")) for r in rows)
