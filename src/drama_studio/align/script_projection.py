"""Transfer observed character times to locked script text without reordering it."""

from __future__ import annotations

from dataclasses import replace
from difflib import SequenceMatcher

import numpy as np

from drama_studio.align.engine import AlignedUtteranceData, ForcedAlignmentStageResult
from drama_studio.models import CharTimestamp
from drama_studio.nlp.script_matcher import ScriptMatchResult
from drama_studio.nlp.script_timing import letters


def _observed_chars(
    match: ScriptMatchResult, stage: ForcedAlignmentStageResult | None
) -> list[CharTimestamp]:
    """Fill backend-specific omissions locally, keeping indices tied to source cues."""
    chars: list[CharTimestamp] = []
    offsets: dict[int, int] = {}
    for cue in match.timing_cues or []:
        offsets[cue.index] = len(chars)
        spoken = letters(cue.raw_text)
        for i, ch in enumerate(spoken):
            start = cue.start_ms + round(cue.duration_ms * i / len(spoken))
            end = cue.start_ms + round(cue.duration_ms * (i + 1) / len(spoken))
            chars.append(
                CharTimestamp(ch, start, max(start + 1, end), cue.confidence, True)
            )
    if not stage:
        return chars
    for window in stage.aligned_windows:
        start = offsets[window.cues_snapshot[0].index]
        source = letters("".join(c.raw_text for c in window.cues_snapshot))
        actual = [ct for ct in window.char_timings if ct.char.isalnum()]
        # Never align a repeated word to its occurrence in another acoustic window.
        mapping = SequenceMatcher(
            None,
            [c.casefold() for c in source],
            [ct.char.casefold() for ct in actual],
            autojunk=False,
        )
        for a, b, size in mapping.get_matching_blocks():
            chars[start + a : start + a + size] = actual[b : b + size]
    return chars


def _project_chars(
    script: str, anchors: list[int], observed: list[CharTimestamp], duration_ms: int
) -> list[CharTimestamp]:
    """Interpolate only unobserved intervals; do not extend neighbouring words across a gap."""
    count = len(script)
    if len(anchors) != count or any(i < -1 or i >= len(observed) for i in anchors):
        raise ValueError("文稿时间索引失效，请重新运行文稿匹配。")
    index = np.arange(count)
    mid = np.array(
        [
            (observed[i].start_ms + observed[i].end_ms) / 2 if i >= 0 else np.nan
            for i in anchors
        ]
    )
    known = np.flatnonzero(np.isfinite(mid))
    if len(known):
        first, last = known[0], known[-1]
        left = max(0, mid[first] - (first + 1) * 180)
        right = min(duration_ms, mid[last] + (count - last) * 180)
        mid = np.interp(index, [-1, *known, count], [left, *mid[known], right])
    else:
        mid = (index + 0.5) * duration_ms / count

    # Resolve dense overlaps symmetrically. Keep longer, real pauses in place.
    widths = np.array(
        [
            (55 if c.isascii() else 120) if anchor < 0 else (32 if c.isascii() else 65)
            for c, anchor in zip(script, anchors, strict=True)
        ]
    )
    if widths.sum() > duration_ms:
        widths = 1 + np.floor(
            (widths - 1) * (duration_ms - count) / max(1, widths.sum() - count)
        )
    centers = np.cumsum(widths) - widths / 2
    shifted = np.clip(mid - centers, 0, duration_ms - widths.sum())
    mid = (
        np.maximum.accumulate(shifted) + np.minimum.accumulate(shifted[::-1])[::-1]
    ) / 2 + centers
    bounds = [0, *np.rint((mid[:-1] + mid[1:]) / 2).astype(int).tolist(), duration_ms]
    projected = []
    for pos, (char, origin) in enumerate(zip(script, anchors, strict=True)):
        left, right = bounds[pos], bounds[pos + 1]
        center = float(mid[pos])
        if origin < 0:
            start, end = round(center - 110), round(center + 110)
            confidence, estimated = 0.25, True
        else:
            ct = observed[origin]
            start, end = (
                min(ct.start_ms, round(center - 10)),
                max(ct.end_ms, round(center + 10)),
            )
            confidence, estimated = ct.confidence, ct.interpolated
        start = max(left, min(right - 1, start))
        end = min(right, max(start + 1, end))
        projected.append(
            CharTimestamp(char, int(start), int(end), confidence, estimated)
        )
    return projected


def project_script_timeline(
    match: ScriptMatchResult,
    duration_ms: int,
    stage: ForcedAlignmentStageResult | None = None,
) -> ForcedAlignmentStageResult | None:
    """Build a coarse preview or a layout-ready stage from the same script source."""
    observed = _observed_chars(match, stage)
    script = letters("".join(c.raw_text for c in match.cues))
    chars = _project_chars(script, match.script_anchors, observed, duration_ms)
    # A moved phrase and the words it crossed have no valid one-to-one
    # timing in document order. Use the observed block's edges, avoiding
    # false pauses (and one-character captions) inside a displaced phrase.
    for left, right in {
        tuple(row["audition_offsets"])
        for row in match.differences
        if row.get("audition_offsets")
    }:
        start, end = chars[left].start_ms, chars[right - 1].end_ms
        for pos in range(left, right):
            begin = start + round((end - start) * (pos - left) / (right - left))
            stop = start + round((end - start) * (pos - left + 1) / (right - left))
            chars[pos] = CharTimestamp(script[pos], begin, stop, 0.45, True)
    windows = []
    breaks = {
        i
        for row in match.differences
        if row["action"] == "reordered"
        for i in (row["offset"], row["offset"] + len(letters(row["script_text"])))
    }
    cursor = 0
    for cue in match.cues:
        size = len(letters(cue.raw_text))
        chunk = chars[cursor : cursor + size]
        cursor += size
        cue.start_ms, cue.end_ms = chunk[0].start_ms, chunk[-1].end_ms
        cue.confidence = sum(ct.confidence for ct in chunk) / size
        if stage:
            # Place a hard layout boundary around a displaced phrase, so the
            # first word cannot be attached to an unaffected clause.
            turn = 0
            turns = []
            for pos in range(size):
                if pos and cursor - size + pos in breaks:
                    turn += 1
                turns.append(turn)
            windows.append(
                AlignedUtteranceData(
                    clean_text=cue.raw_text,
                    window_start_ms=cue.start_ms,
                    window_end_ms=cue.end_ms,
                    char_timings=chunk,
                    win_char_turns=turns,
                    win_char_hints=[],
                    per_cue_turn=[0],
                    cues_snapshot=[cue],
                    max_local_turn=turn,
                )
            )
    pending = [row for row in match.differences if row.get("needs_confirmation")]
    extras = iter(match.extra_audio_segments)
    for row in match.differences:
        if row.get("observed_offsets"):
            lo, hi = row["observed_offsets"]
            row.update(start_ms=observed[lo].start_ms, end_ms=observed[hi - 1].end_ms)
            if stage:
                # The review may happen after a restart or cache eviction.
                row["observed_ms"] = [[ct.start_ms, ct.end_ms] for ct in observed[lo:hi]]
                row["estimated_timing"] = any(ct.interpolated for ct in observed[lo:hi])
            next(extras).update(start_ms=row["start_ms"], end_ms=row["end_ms"])
            continue
        offset = min(row["offset"], len(chars) - 1)
        last = min(
            len(chars) - 1, offset + max(1, len(letters(row["script_text"]))) - 1
        )
        row["start_ms"], row["end_ms"] = chars[offset].start_ms, chars[last].end_ms
        if row.get("audition_offsets"):
            left, right = row["audition_offsets"]
            row.update(
                audition_start_ms=chars[left].start_ms,
                audition_end_ms=chars[right - 1].end_ms,
            )
    for issue, row in zip(
        match.anomalies, pending + match.extra_audio_segments, strict=True
    ):
        issue.start_ms, issue.end_ms = row["start_ms"], row["end_ms"]
    return replace(stage, aligned_windows=windows) if stage else None
