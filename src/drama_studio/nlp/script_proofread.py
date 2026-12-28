"""Evidence-based Chinese word corrections, independent of sentence segmentation.

The raw recognizer transcript is immutable. The script supplies spellings, but
new syllables require independent recognition of a shorter piece of audio.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from functools import lru_cache
import re
from typing import Any

from pypinyin import lazy_pinyin

from drama_studio.align.base import ASRSegment
from drama_studio.nlp.script_io import ScriptDocument

Span = tuple[int, int]
Listen = Callable[[list[Span]], dict[Span, str]]
_HAN = re.compile(r"[\u4e00-\u9fff]+")
_NEGATION = frozenset("不无没未非莫勿别否甭")
_NUMBERS = frozenset("零〇一二两三四五六七八九十百千万亿")
_QUANTITY = (
    frozenset("年月日天岁时分秒块元角毛次个只张件本人米斤辆瓶套位亿万") | _NUMBERS
)


@lru_cache(maxsize=2048)
def _syllables(text: str) -> tuple[str, ...]:
    return tuple(lazy_pinyin(text))


def _compact(text: str) -> str:
    return "".join(ch for ch in text if ch.isalnum())


def _near(a: str, b: str) -> bool:
    """Only accept a single, common phonetic contrast in strongly anchored text."""
    if a == b:
        return True
    if min(len(a), len(b)) < 2:
        return False
    if a.rstrip("g") == b.rstrip("g") and a.rstrip("g").endswith("n"):
        return True
    if len(a) >= 3 and len(b) >= 3 and a[1:] == b[1:]:
        # Sharing a vowel alone (来 / 开, …) is insufficient.
        return any(
            {a[0], b[0]} <= pair
            for pair in (
                set("bp"),
                set("dt"),
                set("gk"),
                set("nl"),
                set("jqx"),
                set("ptq"),
            )
        )
    return (
        a + "n" == b
        or b + "n" == a
        or {a, b} in ({"yi", "ni"}, {"ai", "ei"}, {"yo", "you"})
    )


def protected_word(text: str, i: int, j: int, expected: str) -> bool:
    """Do not silently edit polarity, amounts, dates, or ordinals."""
    heard = text[i:j]
    if (heard, expected) in {("买", "卖"), ("卖", "买"), ("上", "下"), ("下", "上")}:
        return True
    if any(c in _NEGATION or c.isdigit() for c in heard + expected):
        return True
    if any(c in _NUMBERS for c in heard + expected):
        return (
            (i > 0 and text[i - 1] in _NUMBERS | {"第"})
            or (j < len(text) and text[j] in _QUANTITY)
            or any(c in _NUMBERS for c in expected)
            or j == len(text)
        )
    return False


@dataclass
class _Change:
    start: int
    end: int
    heard: str
    expected: str
    start_ms: int
    end_ms: int
    action: str
    probes: tuple[Span, ...] = ()
    evidence: str = ""


def _correction(heard: str, expected: str, left: int, right: int) -> str:
    if len(heard) != len(expected) or not 1 <= len(heard) <= 5 or max(left, right) < 3:
        return ""
    a, b = _syllables(heard), _syllables(expected)
    if a == b:
        return "homophone"
    if left + right < 7 or (min(left, right) < 2 and len(heard) > 1):
        return ""
    # A nearby syllable needs more evidence than a spelling change. In a
    # compound, every differing position must agree or be phonetically close.
    for x, y in zip(a, b, strict=True):
        if x == y or {x, y} == {"ma", "me"}:
            continue
        if min(left, right) < 2 or not _near(x, y):
            return ""
    return "near"


def _confirms(change: _Change, transcript: str, candidate: str) -> bool:
    """Require the *unprompted* retry to contain the word and a neighbouring anchor."""
    heard = _compact(candidate)
    if not heard or not _HAN.fullmatch(heard):
        return False
    # Interjections may be written 呦/哟 or 诶/哎. Normalise only these
    # characters, never a general sound-alike, for the independent check.
    variants = str.maketrans("呦诶", "哟哎")
    syllables = _syllables(heard.translate(variants))
    left = transcript[max(0, change.start - 2) : change.start]
    right = transcript[change.end : change.end + 2]
    for word, context in (
        (change.expected + right, right),
        (left + change.expected, left),
    ):
        if len(context) != 2 or not _HAN.fullmatch(context):
            continue
        target = _syllables(word.translate(variants))
        if any(
            syllables[i : i + len(target)] == target
            for i in range(len(syllables) - len(target) + 1)
        ):
            return True
    return False


def proofread_transcript(
    segments: list[ASRSegment],
    document: ScriptDocument,
    listen: Listen | None = None,
) -> tuple[list[ASRSegment], list[dict[str, Any]]]:
    """Correct anchored words across punctuation and ASR cuts, and record every difference."""
    if document.language != "zh" or not segments:
        return segments, []
    positions = [
        (i, j)
        for i, s in enumerate(segments)
        for j, c in enumerate(s.text)
        if c.isalnum()
    ]
    text = "".join(segments[i].text[j] for i, j in positions)
    script = _compact("".join(t.raw_line for t in document.turns))
    # Full-screenplay or unrelated inputs still use the local span matcher.
    if not text or not script or len(text) * len(script) > 16_000_000:
        return segments, []
    matcher = SequenceMatcher(None, text, script, autojunk=False)
    ops = matcher.get_opcodes()
    matches = sum(j - i for tag, i, j, _, _ in ops if tag == "equal")
    if matches < min(len(text), len(script)) * 0.55 or matches < 3:
        return segments, []

    times = []
    for seg in segments:
        count = len(_compact(seg.text))
        times.extend(
            seg.start_ms + round((seg.end_ms - seg.start_ms) * u / count)
            for u in range(count)
        )
    times.append(segments[-1].end_ms)
    changes: list[_Change] = []
    for no, (tag, i, j, a, b) in enumerate(ops):
        if tag == "equal":
            continue
        heard, expected = text[i:j], script[a:b]
        if not _HAN.fullmatch(heard + expected):
            continue
        left = i - ops[no - 1][1] if no else 0
        right = ops[no + 1][2] - j if no + 1 < len(ops) else 0
        # Never assign a new word to English speech in a mixed-language episode.
        seg_id = positions[min(i, len(positions) - 1)][0]
        if segments[seg_id].language != "zh":
            continue
        start_ms = times[i]
        end_ms = (
            min(segments[positions[j - 1][0]].end_ms, times[j]) if heard else start_ms
        )
        if not heard:
            start_ms = max(0, start_ms - min(2500, 300 * len(expected)))
        change = _Change(
            i,
            j,
            heard,
            expected,
            start_ms,
            max(start_ms + 1, end_ms),
            "missing" if not heard else ("extra" if not expected else "different"),
        )
        changes.append(change)
        if not expected or protected_word(text, i, j, expected):
            continue
        if heard:
            change.action = _correction(heard, expected, left, right) or "different"
        if not listen or change.action not in {"missing", "different"}:
            continue
        if not 2 <= len(expected) <= 6 or left < 2 or right < 2 or left + right < 8:
            continue
        if expected in text[max(0, i - 12) : j + 12] or (
            heard and len(heard) != len(expected)
        ):
            continue
        # Unrelated substitutions are kept for review unless a second acoustic
        # pass agrees with the script. Do not feed the proposed text to ASR.
        # The short cut can isolate a second speaker talking over the tail
        # of the first. The longer one retains context around a fast line.
        change.probes = (
            (max(0, start_ms - 150), min(segments[-1].end_ms, end_ms + 640)),
            (max(0, start_ms - 350), min(segments[-1].end_ms, end_ms + 1450)),
        )

    if listen:
        requests = list(dict.fromkeys(w for c in changes for w in c.probes))[:12]
        readings = listen(requests) if requests else {}
        for change in changes:
            for probe in change.probes:
                if not readings.get(probe):
                    continue
                change.evidence = readings[probe]
                if _confirms(change, text, change.evidence):
                    change.action = "recovered"
                    break

    edits: dict[int, dict[int, str]] = {}
    differences = []
    shift = 0
    for c in changes:
        applied = c.action in {"homophone", "near", "recovered"}
        if applied:
            if c.heard:
                for pos, char in enumerate(c.expected, c.start):
                    seg_id, offset = positions[pos]
                    edits.setdefault(seg_id, {})[offset] = char
            else:
                seg_id, offset = positions[c.start]
                original = segments[seg_id].text[offset]
                edits.setdefault(seg_id, {})[offset] = c.expected + "，" + original
        differences.append(
            {
                "action": c.action,
                "start_ms": c.start_ms,
                "end_ms": c.end_ms,
                "offset": c.start + shift,
                "asr_text": c.heard,
                "script_text": c.expected,
                "applied": applied,
                "before": text[max(0, c.start - 8) : c.start],
                "after": text[c.end : c.end + 8],
                "retry_text": c.evidence,
            }
        )
        if applied:
            shift += len(c.expected) - len(c.heard)

    corrected = list(segments)
    for idx, substitutions in edits.items():
        seg = segments[idx]
        revised = "".join(substitutions.get(j, ch) for j, ch in enumerate(seg.text))
        corrected[idx] = replace(seg, text=revised, raw_char_timings=[])
    return corrected, differences


def review_english_gaps(
    segments: list[ASRSegment], sentences: list[str], listen: Listen
) -> tuple[list[ASRSegment], list[dict[str, Any]]]:
    """Retry short missing English lines *without* passing their text to ASR.

    Require unique script context on both sides, an isolated gap (or a
    short fragment decoded as Chinese), and agreement from two different
    windows. Never take time from the neighbouring lines or replace the
    original recognizer record.
    """
    if len(segments) < 2 or len(sentences) < 3:
        return segments, []
    lines = [_compact(s) for s in sentences]
    targets: dict[tuple[str, str], list[str]] = {}
    for left, phrase, right in zip(lines, lines[1:], lines[2:]):
        if min(len(left), len(right)) < 5 or not 5 <= len(phrase) <= 48:
            continue
        key = (left[-5:].casefold(), right[:5].casefold())
        targets.setdefault(key, []).append(phrase)
    spoken = [_compact(seg.text).casefold() for seg in segments]
    probes: dict[int, tuple[int, str, Span, Span]] = {}
    for i in range(1, len(segments)):
        # Auto-language mode sometimes substitutes a short Mandarin
        # phrase for a shouted English line. Do not replace a real ad lib.
        foreign = bool(_HAN.fullmatch(spoken[i]))
        j = i + int(foreign)
        if j >= len(segments):
            continue
        choices = targets.get((spoken[i - 1][-5:], spoken[j][:5]), [])
        if len(choices) != 1:
            continue
        start = segments[i].start_ms if foreign else segments[i - 1].end_ms
        end = segments[i].end_ms if foreign else segments[j].start_ms
        if not 480 <= end - start <= 6000:
            continue
        margin = min(140, (end - start) // 8)
        probes[i] = (j, choices[0], (start, end), (start + margin, end - margin))
        if len(probes) >= 12:
            break
    if not probes:
        return segments, []
    transcripts = listen([win for _, _, a, b in probes.values() for win in (a, b)])
    result, checks = [], []
    cursor = 0
    for i, seg in enumerate(segments):
        if i in probes:
            j, target, window, narrower = probes[i]
            if all(
                _compact(transcripts.get(w, "")).casefold() == target.casefold()
                for w in (window, narrower)
            ):
                start, end = window
                sample = transcripts[window]
                result.append(
                    ASRSegment(
                        start,
                        end,
                        sample,
                        language="en",
                        confidence=0.8,
                        model_used=seg.model_used,
                        src_win_start_ms=start,
                        src_win_end_ms=end,
                    )
                )
                checks.append(
                    dict(
                        action="recovered",
                        start_ms=start,
                        end_ms=end,
                        offset=cursor,
                        asr_text=seg.text if j != i else "",
                        script_text=target,
                        applied=True,
                        before="",
                        after="",
                        retry_text=sample,
                    )
                )
                cursor += len(_compact(sample))
                if j != i:
                    continue
        result.append(seg)
        cursor += len(spoken[i])
    return result, checks
