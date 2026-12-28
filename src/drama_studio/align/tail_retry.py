"""Recheck isolated Chinese sentence endings that ran into a later sound effect."""

from __future__ import annotations

from collections.abc import Callable

from drama_studio.align.base import UtteranceWindow
from drama_studio.models import CharTimestamp


def retry_stretched_tails(
    window: UtteranceWindow,
    timings: list[CharTimestamp],
    align: Callable[[int, int, str], list[CharTimestamp]],
) -> list[CharTimestamp]:
    """Require two local alignments to agree. Never clamp all long syllables by duration alone."""

    def suspicious(c: CharTimestamp) -> bool:
        return (
            c.confidence <= 0.65
            and c.end_ms - c.start_ms > 700
            and "\u4e00" <= c.char <= "\u9fff"
        )

    if not any(suspicious(c) for c in timings):
        return timings
    result = list(timings)
    cursor = 0
    for cue in window.cues:
        text = "".join(ch for ch in cue.raw_text if ch.isalnum())
        start, end = cursor, cursor + len(text)
        cursor = end
        part = timings[start:end]
        if "".join(ct.char for ct in part) != text or len(part) < 2:
            continue
        k = next(
            (i for i in range(max(1, len(part) - 2), len(part)) if suspicious(part[i])),
            None,
        )
        if k is None or part[k - 1].confidence < 0.7:
            continue
        anchor = part[k - 1].end_ms
        if part[k].end_ms - part[k].start_ms <= 900 and part[k].start_ms - anchor < 300:
            continue
        trim = max(0, len(part) - 16)
        left = max(window.window_start_ms, part[trim].start_ms - 180)
        limit = min(
            window.window_end_ms,
            timings[end].start_ms if end < len(timings) else window.window_end_ms,
        )
        right = min(limit, anchor + 680 + 300 * (len(part) - k - 1))
        if limit - right < 150 or right <= left + 100 or part[-1].end_ms <= right + 150:
            continue
        trials = []
        for padding in (0, 160):
            finish = min(limit, right + padding)
            attempt = part[:trim] + align(
                left, finish, text[trim:] if trim else cue.raw_text
            )
            if "".join(ct.char for ct in attempt) != text:
                break
            if (
                abs(attempt[k - 1].end_ms - anchor) > 240
                or attempt[-1].end_ms > finish - 60
                or any(suspicious(ct) or ct.end_ms <= ct.start_ms for ct in attempt[k:])
                or attempt[k].start_ms < part[k - 1].start_ms
                or attempt[k].start_ms - anchor > 300
            ):
                break
            trials.append(attempt)
        if len(trials) != 2 or any(
            abs(a.end_ms - b.end_ms) > 160 or abs(a.start_ms - b.start_ms) > 160
            for a, b in zip(trials[0][k:], trials[1][k:], strict=True)
        ):
            continue
        best = max(trials, key=lambda seq: sum(c.confidence for c in seq[k:]))
        # Keep the earlier, stable part of the original multi-speaker window.
        first = (
            k - 1
            if best[k].start_ms < anchor
            and abs(best[k - 1].start_ms - part[k - 1].start_ms) <= 130
            else k
        )
        result[start + first : end] = best[first:]
    return result
