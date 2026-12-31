"""Resolve transcript differences against the *displayed* subtitle timeline."""

from __future__ import annotations

from copy import deepcopy

from drama_studio.models import AnomalyItem, AnomalySeverity, AnomalyType, SubtitleCue


def _distance(cue: SubtitleCue, time_ms: int) -> int:
    return max(0, cue.start_ms - time_ms, time_ms - cue.end_ms)


def bind_review_timeline(
    report: dict, cues: list[SubtitleCue], issues: list[AnomalyItem]
) -> None:
    """Map pre-layout words and warnings to final cues, even after resegmentation."""
    if not cues:
        return
    for issue in issues:
        if issue.anomaly_type not in {
            AnomalyType.TEXT_MISMATCH,
            AnomalyType.SCRIPT_EXTRA_AUDIO,
            AnomalyType.SCRIPT_DUPLICATE_LINE,
            AnomalyType.SCRIPT_CORRECTION,
            AnomalyType.APPROVED_SPELLING,
            AnomalyType.SCRIPT_MISSING_LINE,
        }:
            continue
        if (
            issue.anomaly_type
            in {AnomalyType.TEXT_MISMATCH, AnomalyType.SCRIPT_MISSING_LINE}
            and issue.cue_index is None
        ):
            continue
        issue.cue_index = min(cues, key=lambda c: _distance(c, issue.start_ms)).index

    if not report.get("differences"):
        return
    positions = [
        (i, j)
        for i, cue in enumerate(cues)
        for j, ch in enumerate(cue.effective_text)
        if ch.isalnum()
    ]
    if not positions:
        return
    text = "".join(cues[i].effective_text[j] for i, j in positions)
    for row in report["differences"]:
        if row.get("observed_offsets") or row.get("action") == "captioned":
            # A line outside the script must stay attached to the recording.
            row["cue_index"] = min(
                cues, key=lambda c: _distance(c, row["start_ms"])
            ).index
            continue
        spoken = (
            row["script_text"]
            if row["applied"] or report.get("text_policy") == "strict"
            else row["asr_text"]
        )
        if report.get("text_policy") == "strict":
            spoken = "".join(ch for ch in spoken if ch.isalnum())
        offset = row.get("offset", -1)
        valid = 0 <= offset < len(text) and text.startswith(spoken, offset)
        if not valid:
            # Numeric expansion (3.14 → 三点一四) can shift subsequent offsets.
            candidates = [
                pos
                for pos, (i, _) in enumerate(positions)
                if spoken
                and text.startswith(spoken, pos)
                and _distance(cues[i], row["start_ms"]) <= 1500
            ]
            if len(candidates) == 1:
                offset, valid = candidates[0], True
            else:
                cue = min(cues, key=lambda c: _distance(c, row["start_ms"]))
                row.update(cue_index=cue.index, offset=-1)
                continue
        i, _ = positions[offset]
        cue = cues[i]
        row.update(cue_index=cue.index, offset=offset)
        if not spoken:
            # The expected line was not heard. Keep the approximate gap time.
            continue
        last = cues[positions[offset + len(spoken) - 1][0]]
        old_start = row["start_ms"]
        start_ms, end_ms = cue.start_ms, last.end_ms
        if last is cue:
            chars = [ct for ct in cue.char_timings if ct.char.isalnum()]
            local = sum(
                ch.isalnum() for ch in cue.effective_text[: positions[offset][1]]
            )
            if "".join(ct.char for ct in chars[local : local + len(spoken)]) == spoken:
                start_ms = max(start_ms, chars[local].start_ms)
                end_ms = min(end_ms, chars[local + len(spoken) - 1].end_ms)
                if start_ms >= end_ms:
                    start_ms, end_ms = cue.start_ms, last.end_ms
        if row.get("needs_confirmation"):
            new_bounds = (start_ms, end_ms)
            if row.get("audition_offsets"):
                lo, hi = row["audition_offsets"]
                if 0 <= lo < hi <= len(positions):
                    row["audition_start_ms"] = cues[positions[lo][0]].start_ms
                    row["audition_end_ms"] = cues[positions[hi - 1][0]].end_ms
            if (row["start_ms"], row["end_ms"]) != new_bounds:
                row["confirmed"] = False
        row.update(start_ms=start_ms, end_ms=end_ms)
        for issue in issues:
            if (
                issue.anomaly_type
                in {AnomalyType.SCRIPT_CORRECTION, AnomalyType.SCRIPT_MISSING_LINE}
                and issue.start_ms == old_start
            ):
                issue.cue_index, issue.start_ms, issue.end_ms = (
                    cue.index,
                    start_ms,
                    end_ms,
                )
    sync_review_issues(report, issues)


def sync_review_issues(report: dict, issues: list[AnomalyItem]) -> None:
    """A confirmed exception remains in the audit trail without prompting for a second decision."""
    if report.get("text_policy") != "strict":
        return
    report["review_count"] = len(pending_checks(report))
    extra_rows = {
        (r["start_ms"], r["end_ms"]): r for r in report.get("differences", [])
        if r.get("observed_offsets")
    }
    for issue in issues:
        if issue.anomaly_type != AnomalyType.SCRIPT_EXTRA_AUDIO:
            continue
        extra = extra_rows.get((issue.start_ms, issue.end_ms))
        if not extra:
            continue
        if extra.get("action") == "captioned":
            issue.message = f"已补字幕 · 「{extra['caption_text'][:42]}」"
            issue.suggestion = "按试听核对的文字补入，原始识别保留在文稿对照中。"
        else:
            tag = "实录多说" if extra.get("action") == "extra" else "疑似多说"
            issue.message = f"{tag} · 「{extra['asr_text'][:42]}」"
            issue.suggestion = "请试听原声。弹幕配音或漏句可用「补成字幕」，重复声和音效可跳过。"
    rows = [r for r in report.get("differences", []) if r.get("needs_confirmation")]
    missing = [
        item for item in issues if item.anomaly_type == AnomalyType.SCRIPT_MISSING_LINE
    ]
    for issue, row in zip(missing, rows):
        issue.message = issue.message.removeprefix("已确认 · ")
        issue.start_ms, issue.end_ms = row["start_ms"], row["end_ms"]
        issue.cue_index = row.get("cue_index", issue.cue_index)
        if row.get("confirmed"):
            issue.severity = AnomalySeverity.INFO
            issue.message = "已确认 · " + issue.message
            issue.suggestion = "已确认保留文稿原句和当前时间。"
        else:
            issue.severity = AnomalySeverity.WARNING
            issue.suggestion = (
                "字幕保留文稿原句，时间为估计值。请在文稿对照中试听并确认。"
            )

    # In a projected script the estimated regions can be due to a missing
    # line or a reordered block, even when the acoustic model was installed.
    for issue in issues:
        if (
            issue.anomaly_type != AnomalyType.LOW_CONFIDENCE
            or not issue.message.startswith("VAD估算时间轴")
        ):
            continue
        if any(
            r.get("audition_start_ms", r["start_ms"]) < issue.end_ms
            and r.get("audition_end_ms", r["end_ms"]) > issue.start_ms
            for r in rows
        ):
            issue.message = "此处为文稿暂定时间，详见文稿对照。"
            issue.suggestion = "试听对应片段，必要时调整时间。"
            issue.severity = AnomalySeverity.INFO


def replace_review_word(
    cues: list[SubtitleCue], row: dict, *, use_script: bool
) -> list[SubtitleCue]:
    """Edit only an unambiguous, equal-length difference, retaining line breaks and timing."""
    source, target = row["asr_text"], row["script_text"]
    if not use_script:
        source, target = target, source
    offset = row.get("offset", -1)
    if not source or len(source) != len(target) or offset < 0:
        raise ValueError("涉及增删字或位置不明确，请先试听，再到字幕校对中手动修改。")
    locations = [
        (i, j)
        for i, cue in enumerate(cues)
        for j, ch in enumerate(cue.effective_text)
        if ch.isalnum()
    ][offset : offset + len(source)]
    current = "".join(cues[i].effective_text[j] for i, j in locations)
    if (
        current != source
        or cues[locations[0][0]].index != row.get("cue_index")
        or _distance(cues[locations[0][0]], row["start_ms"]) > 500
    ):
        raise ValueError("当前字幕已修改，或已是所选写法，请在字幕校对中核对。")
    edited = deepcopy(cues)
    for (i, j), char in zip(locations, target, strict=True):
        cue = edited[i]
        if cue.locked:
            raise ValueError("这段字幕已锁定，请先解锁。")
        text = cue.effective_text
        cue.display_text = text[:j] + char + text[j + 1 :]
    return edited


def pending_checks(report: dict) -> list[dict]:
    """Confirmation belongs to a particular edited result, never to a shared cache."""
    return [
        row
        for row in report.get("differences", ())
        if row.get("needs_confirmation") and not row.get("confirmed")
    ]


def confirmation_status(report: dict) -> dict:
    waiting = pending_checks(report)
    if not waiting:
        return {"status": "pending", "issues": []}
    return {
        "status": "awaiting_confirmation",
        "issues": [
            {
                "level": "review",
                "code": "script_confirmation",
                "start_ms": row["start_ms"],
                "message": f"第 {row['line_number']} 句「{row['script_text'][:60]}」需试听确认",
            }
            for row in waiting
        ],
    }
