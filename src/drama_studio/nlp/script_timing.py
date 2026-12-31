"""Script-first alignment. The recognizer provides evidence, never subtitle wording."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re

from pypinyin import lazy_pinyin

from drama_studio.align.base import ASRSegment
from drama_studio.models import AnomalyItem, AnomalySeverity, AnomalyType, SubtitleCue
from drama_studio.nlp.script_io import ScriptDocument
from drama_studio.nlp.script_matcher import ScriptMatchResult
from drama_studio.nlp.script_proofread import (
    Listen,
    proofread_transcript,
    review_english_gaps,
)
from drama_studio.nlp.sentences import speech_sentences


def letters(text: str) -> str:
    return "".join(c for c in text if c.isalnum())


@dataclass(frozen=True)
class _Word:
    key: str
    offset: int


def _contraction(raw: str, offset: int) -> list[_Word]:
    """Expand common spoken forms for timing only. Offsets stay in the original spelling."""
    text = raw.casefold().replace("’", "'")
    if text == "cannot":
        return [_Word("can", offset), _Word("not", offset + 3)]
    if text.endswith("n't") and len(text) > 3:
        base = text[:-3]
        return [
            _Word({"wo": "will", "ca": "can", "sha": "shall"}.get(base, base), offset),
            _Word("not", offset + len(base)),
        ]
    base, _, ending = text.partition("'")
    expansion = {"ve": "have", "re": "are", "ll": "will", "m": "am"}.get(ending)
    if expansion and base:
        return [_Word(base, offset), _Word(expansion, offset + len(base))]
    return []


def _words(cues: list[SubtitleCue]) -> tuple[str, list[_Word]]:
    """Compare English by word, Chinese by syllable. Offsets count displayed letters."""
    words = []
    chars = []
    offset = 0
    for cue in cues:
        for match in re.finditer(
            r"[A-Za-zÀ-ɏ]+(?:['’][A-Za-zÀ-ɏ]+)*|\d+|[^\W_]", cue.raw_text
        ):
            value = letters(match[0])
            key = (
                lazy_pinyin(value)[0]
                if "\u4e00" <= value[0] <= "\u9fff"
                else value.casefold()
            )
            parts = _contraction(match[0], offset) if value[0].isascii() else []
            words.extend(parts or [_Word(key, offset)])
            chars.append(value)
            offset += len(value)
    return "".join(chars), words


def _offset(words: list[_Word], idx: int, text: str) -> int:
    return words[idx].offset if idx < len(words) else len(text)


def _line_at(lines: list[SubtitleCue], offset: int) -> SubtitleCue:
    for c in lines:
        size = len(letters(c.raw_text))
        if offset < size:
            return c
        offset -= size
    return lines[-1]


def _coarse_starts(cues: list[SubtitleCue]) -> list[int]:
    times = []
    for c in cues:
        n = len(letters(c.raw_text))
        times.extend(c.start_ms + round(c.duration_ms * i / n) for i in range(n))
    times.append(cues[-1].end_ms if cues else 0)
    return times


def _anchor_range(anchors: list[int], a: int, b: int, i: int, j: int) -> None:
    """Map script letters to observed letters. A negative value means no acoustic anchor."""
    if j > i:
        for k in range(a, b):
            anchors[k] = i + min(j - i - 1, int((k - a + 0.5) * (j - i) / (b - a)))


def _anchor_first_call(
    ops: list[tuple[str, int, int, int, int]],
    opening: SubtitleCue,
    heard: str,
    recognized: list[_Word],
) -> list[tuple[str, int, int, int, int]]:
    """Keep the first of repeated opening lines and annotate the later calls.

    Longest-match alignment attaches a repeated greeting to the last call
    when the following sentence matches too. Shift only literal, complete
    copies, never a partial phrase, a homophone or an unrelated preamble.
    """
    if len(ops) < 2 or ops[0][0] != "insert" or ops[1][0] != "equal":
        return ops
    phrase, units = _words([opening])
    width = len(units)
    skipped = ops[0][4]
    _, _, end, _, last = ops[1]
    if not width or end < width or skipped % width:
        return ops
    limit = _offset(recognized, skipped + width, heard)
    if heard[:limit].casefold() != phrase.casefold() * (skipped // width + 1):
        return ops
    shifted = [
        ("equal", 0, width, 0, width),
        ("insert", width, width, width, width + skipped),
    ]
    if end > width:
        shifted.append(("equal", width, end, width + skipped, last))
    return shifted + ops[2:]


def _relocations(
    spans: list[tuple[str, int, int, int, int]], script: str, heard: str
) -> dict[int, int]:
    """A move must have a unique missing and extra occurrence, separated only by a matching phrase."""
    deleted: dict[str, list[int]] = {}
    inserted: dict[str, list[int]] = {}
    for index, (tag, a, b, i, j) in enumerate(spans):
        if tag == "delete" and b - a >= 2:
            deleted.setdefault(script[a:b].casefold(), []).append(index)
        if tag == "insert" and j - i >= 2:
            inserted.setdefault(heard[i:j].casefold(), []).append(index)
    pairs = {}
    for text in deleted.keys() & inserted.keys():
        if len(deleted[text]) == len(inserted[text]) == 1:
            d, e = deleted[text][0], inserted[text][0]
            if abs(d - e) == 2 and spans[min(d, e) + 1][0] == "equal":
                # Never smear a whole episode when a phrase is repeated much later.
                if abs(spans[d][1] - spans[e][1]) <= 60:
                    pairs[d] = e
    return pairs


def script_first_match(
    segments: list[ASRSegment],
    document: ScriptDocument,
    duration_ms: int,
    *,
    listen: Listen | None = None,
    min_confidence: float = 0.54,
) -> ScriptMatchResult:
    """Build immutable script lines and a separate monotone map onto the actual recording."""
    lines = []
    for turn in document.turns:
        for sentence in speech_sentences(turn.raw_line):
            lines.append(
                SubtitleCue(
                    len(lines) + 1, 0, 1, sentence, sentence, turn_id=turn.turn_id
                )
            )
    if not lines:
        raise ValueError("这份分集文稿没有可用对白，请检查集号、语言或文稿内容。")

    english = document.language == "en"
    if english and listen:
        evidence, checks = review_english_gaps(
            segments, [line.raw_text for line in lines], listen
        )
    else:
        evidence, checks = proofread_transcript(segments, document, listen)
    spoken = [
        SubtitleCue(
            i,
            s.start_ms,
            s.end_ms,
            s.text,
            s.text,
            confidence=s.confidence,
            turn_id=i,
            src_win_start_ms=s.src_win_start_ms,
            src_win_end_ms=s.src_win_end_ms,
        )
        for i, s in enumerate(evidence, 1)
    ]
    script, words = _words(lines)
    heard, recognized = _words(spoken)
    if duration_ms <= 0 or len(script) > duration_ms:
        raise ValueError("分集文稿与视频时长不相符，请确认粗剪和文稿的集号。")
    matcher = SequenceMatcher(
        None,
        [w.key for w in words],
        [w.key for w in recognized],
        autojunk=len(words) * len(recognized) > 16_000_000,
    )
    ops = _anchor_first_call(matcher.get_opcodes(), lines[0], heard, recognized)
    hits = sum(b - a for tag, a, b, _, _ in ops if tag == "equal")
    anchors = [-1] * len(script)
    starts = _coarse_starts(spoken)
    transcript = (" " if document.language == "en" else "").join(
        c.raw_text for c in spoken
    )
    offsets = [pos for pos, char in enumerate(transcript) if char.isalnum()]
    rows: list[dict] = []
    extra = []
    missing = []
    anomalies = []
    spans = [
        (
            tag,
            _offset(words, a, script),
            _offset(words, b, script),
            _offset(recognized, i, heard),
            _offset(recognized, j, heard),
        )
        for tag, a, b, i, j in ops
    ]
    # Word boundaries may differ in compounds such as pureblood / pure-blood.
    compounds = {
        index
        for index, (tag, a, b, i, j) in enumerate(spans)
        if english
        and tag == "replace"
        and script[a:b].casefold() == heard[i:j].casefold()
    }
    hits += sum(ops[k][2] - ops[k][1] for k in compounds)
    coverage = hits / max(1, len(words))
    original = " ".join(line.raw_text for line in lines) if english else ""
    original_positions = [idx for idx, c in enumerate(original) if c.isalnum()]
    moves = _relocations(spans, script, heard)
    line_ends = []
    cursor = 0
    for line in lines:
        cursor += len(letters(line.raw_text))
        line_ends.append(cursor)

    def difference(action, a, b, i, j, *, needs_confirmation=False, retry_text=""):
        if a == b and i == j:
            return
        line = _line_at(lines, a)
        row = dict(
            action=action,
            offset=a,
            asr_text=heard[i:j],
            script_text=script[a:b],
            before=script[max(0, a - 8) : a],
            after=script[b : b + 8],
            applied=b > a,
            start_ms=starts[i],
            end_ms=max(starts[i] + 1, starts[j]),
            needs_confirmation=needs_confirmation,
            confirmed=False,
            line_text=line.raw_text,
            line_number=line.index,
            retry_text=retry_text,
        )
        if english:
            # Keep review labels readable while offsets count only spoken letters.
            left = (
                original_positions[a] if a < len(original_positions) else len(original)
            )
            right = original_positions[b - 1] + 1 if b > a else left
            row.update(
                script_text=line.raw_text
                if script[a:b] == letters(line.raw_text)
                else original[left:right],
                before=" ".join(original[:left].split()[-4:]),
                after=" ".join(original[right:].split()[:4]),
                asr_text=transcript[offsets[i] : offsets[j - 1] + 1] if j > i else "",
            )
        rows.append(row)
        return row

    def add_extra(row: dict, i: int, j: int) -> None:
        # Preserve word boundaries and contractions in the review, even when
        # comparisons were made on a punctuation-free stream of letters.
        phrase = transcript[offsets[i] : offsets[j - 1] + 1]
        row.update(asr_text=phrase, observed_offsets=[i, j])
        # Single interjections and short unanchored sounds can also be
        # laughter, impacts or another speaker. Keep repeats distinguishable.
        word = letters(phrase).casefold()
        repeated = len(word) >= 2 and (
            word in letters(row["before"]).casefold()
            or word in letters(row["after"]).casefold()
        )
        if len(word) <= 3 and not repeated:
            row["action"] = "possible_extra"
            row["uncertainty"] = "原声片段较短，可能是叹词、叠声或音效，请以试听为准。"
        extra.append(
            {
                "start_ms": row["start_ms"],
                "end_ms": row["end_ms"],
                "asr_text": phrase,
                "before": row["before"],
                "after": row["after"],
                "action": row["action"],
            }
        )

    for index, (_, wa, wb, wi, wj) in enumerate(ops):
        tag, a, b, i, j = spans[index]
        if index in compounds:
            _anchor_range(anchors, a, b, i, j)
            continue
        if tag == "equal":
            for u in range(wb - wa):
                sa, sb = words[wa + u].offset, _offset(words, wa + u + 1, script)
                ia, ib = (
                    recognized[wi + u].offset,
                    _offset(recognized, wi + u + 1, heard),
                )
                _anchor_range(anchors, sa, sb, ia, ib)
                if not english and script[sa:sb].casefold() != heard[ia:ib].casefold():
                    difference("homophone", sa, sb, ia, ib)
            continue
        if tag == "insert":
            if index not in moves.values():
                add_extra(difference("extra", a, b, i, j), i, j)
            continue

        # Review absent lines individually, even when the entire recording is silent.
        # A substitution may give us a usable timestamp but never supplies output text.
        count, observed = wb - wa, wj - wi
        scarce = not observed or observed * 2 < count
        displaced = index in moves
        cuts = [a, *(v for v in line_ends if a < v < b), b]
        for left, right in zip(cuts, cuts[1:]):
            line = _line_at(lines, left)
            whole_line = right - left == len(letters(line.raw_text))
            no_match = whole_line and (coverage < min_confidence or count >= 2)
            confirm = (
                displaced
                or no_match
                or (scarce and (count >= 2 or whole_line or document.language == "en"))
            )
            lo = i + round((left - a) * (j - i) / (b - a))
            hi = i + round((right - a) * (j - i) / (b - a))
            if observed and not scarce and not no_match:
                _anchor_range(anchors, left, right, lo, hi)
            action = (
                "reordered" if displaced else ("missing" if confirm else "different")
            )
            row = difference(action, left, right, lo, hi, needs_confirmation=confirm)
            # A replacement may simply be one word decoded as two
            # ("Bella" / "let her"). Keep that in the wording comparison.
            # A standalone insertion is handled above, even for a single word.
            if not confirm and hi > lo and observed >= count + 2:
                row["action"] = "possible_extra"
                add_extra(row, lo, hi)
            if confirm:
                missing.append(
                    {
                        "turn_id": line.turn_id,
                        "text": row["script_text"],
                        "line_number": line.index,
                    }
                )
            if displaced:
                _, pre, post, first, last = spans[moves[index]]
                row.update(
                    audition_offsets=[min(pre, a), max(post, b)],
                    asr_text=transcript[
                        offsets[min(first, i)] : offsets[max(last, j) - 1] + 1
                    ],
                )
            if not observed:
                row["start_ms"] = max(0, starts[i] - min(2500, (right - left) * 220))

    # Sharing the entire swapped passage keeps the document in order without
    # squeezing the displaced sentence into the silence ahead of its neighbour.
    for deleted, inserted in moves.items():
        _, a, b, i, j = spans[deleted]
        _, pre, post, first, last = spans[inserted]
        _anchor_range(anchors, min(pre, a), max(post, b), min(first, i), max(last, j))

    # Include local ASR rechecks in the audit, keeping original spellings available.
    inverse = {origin: pos for pos, origin in enumerate(anchors) if origin >= 0}
    for check in checks:
        if not check["applied"] or check["offset"] not in inverse:
            continue
        a = inverse[check["offset"]]
        if not script.startswith(check["script_text"], a):
            continue
        line = _line_at(lines, a)
        rows.append(
            {
                **check,
                "script_text": line.raw_text if english else check["script_text"],
                "offset": a,
                "line_text": line.raw_text,
                "line_number": line.index,
                "needs_confirmation": False,
                "confirmed": False,
            }
        )

    # An unrelated or silent recording must never be presented as a timed match.
    if coverage < min_confidence and not missing:
        rows.append(
            dict(
                action="uncertain",
                offset=0,
                asr_text="",
                script_text=lines[0].raw_text
                if english
                else letters(lines[0].raw_text),
                line_text=lines[0].raw_text,
                line_number=1,
                before="",
                after="",
                applied=True,
                start_ms=0,
                end_ms=duration_ms,
                needs_confirmation=True,
                confirmed=False,
                retry_text="",
            )
        )
    rows.sort(key=lambda row: row["offset"])
    for row in rows:
        if row["needs_confirmation"]:
            reason = {
                "reordered": "实录顺序与文稿不同",
                "missing": "缺少可靠语音",
                "uncertain": "整集语音与文稿匹配度低",
            }[row["action"]]
            anomalies.append(
                AnomalyItem(
                    AnomalyType.SCRIPT_MISSING_LINE,
                    AnomalySeverity.WARNING,
                    row["start_ms"],
                    row["end_ms"],
                    row["line_number"],
                    f"{reason} · 「{row['script_text'][:42]}」",
                    "字幕保留文稿原句，时间为估计值。请在文稿对照中试听并确认。",
                )
            )
    for row in extra:
        label = "实录多说" if row["action"] == "extra" else "疑似多说"
        anomalies.append(
            AnomalyItem(
                AnomalyType.SCRIPT_EXTRA_AUDIO,
                AnomalySeverity.INFO,
                row["start_ms"],
                row["end_ms"],
                None,
                f"{label} · 「{row['asr_text'][:42]}」",
                "请试听原声。弹幕配音或漏句可用「补成字幕」，重复声和音效可跳过。",
            )
        )
    return ScriptMatchResult(
        cues=lines,
        anomalies=anomalies,
        overall_confidence=coverage,
        matched_count=len(segments) if hits else 0,
        total_asr_segments=len(segments),
        matched_script_unit_indices=[
            i
            for i, c in enumerate(lines)
            if not any(m["line_number"] == c.index for m in missing)
        ],
        skipped_script_turns=missing,
        extra_audio_segments=extra,
        duplicate_lines=[],
        differences=rows,
        timing_cues=spoken,
        script_anchors=anchors,
    )
