"""Match optional on-screen comments to independently recognized speech."""

from __future__ import annotations

import re
from dataclasses import replace
from difflib import SequenceMatcher
from functools import lru_cache

from pypinyin import lazy_pinyin

from drama_studio.align.base import ASRSegment
from drama_studio.models import PipelineResult
from drama_studio.nlp.script_io import (
    ScriptDocument,
    ScriptTurn,
    _extract_spoken_and_punct,
)
from drama_studio.nlp.script_proofread import Listen, protected_word
from drama_studio.nlp.script_review import ExtractedEpisode


@lru_cache(maxsize=8192)
def _syllable(ch: str) -> str:
    return lazy_pinyin(ch)[0] if "\u4e00" <= ch <= "\u9fff" else ch.casefold()


def _letters(text: str) -> str:
    return "".join(c for c in text if c.isalnum())


def _sounds(text: str) -> list[str]:
    return [_syllable(c) for c in text if c.isalnum()]


def match_spoken_comments(
    document: ScriptDocument, segments: list[ASRSegment]
) -> tuple[ScriptDocument, list[dict]]:
    """Use only insertions at the original dialogue boundary.

    A comment must be heard in full, in order, outside ordinary dialogue.
    Homophones may correct spelling, never supply missing words. Short sounds,
    partial readings and repeats without a distinct occurrence stay in review.
    """
    if document.language != "zh" or not document.comments or not segments:
        return document, []
    base = []
    positions = [0]
    for turn in document.turns:
        base.extend(_sounds(turn.raw_line))
        positions.append(len(base))
    heard = "".join(_letters(seg.text) for seg in segments)
    sounds = _sounds(heard)
    comparison = SequenceMatcher(
        None, base, sounds, autojunk=len(base) * len(sounds) > 16_000_000
    )
    gaps = {
        a: (lo, hi) for op, a, _, lo, hi in comparison.get_opcodes() if op == "insert"
    }
    turns = list(document.turns)
    accepted = []
    for position, original in document.comments:
        offset = positions[position]
        if offset not in gaps:
            continue
        lo, hi = gaps[offset]
        # A laugh is often absent from ASR. Do not invent a timestamp for it
        # or discard the clearly heard sentence immediately following it.
        short = re.sub(r"^(?:哈{2,}|呵{2,})[，、,！!。\s]+", "", original)
        for candidate in dict.fromkeys((original, short)):
            key = _sounds(candidate)
            n = len(key)
            if n < 4 or len(set(key)) < 2 or n > hi - lo:
                continue
            start = next(
                (i for i in range(lo, hi - n + 1) if sounds[i : i + n] == key), None
            )
            if start is None:
                continue
            observed = heard[start : start + n]
            # Avoid matching short unrelated phrases that only sound alike.
            changes = [
                (i, a)
                for i, (a, b) in enumerate(
                    zip(_letters(candidate), observed, strict=True)
                )
                if a != b
            ]
            if len(changes) > n * 0.25 or any(
                protected_word(observed, i, i + 1, c) for i, c in changes
            ):
                continue
            spoken, punctuation = _extract_spoken_and_punct(candidate)
            turn_id = position + len(accepted)
            turns.insert(
                turn_id,
                ScriptTurn(turn_id, candidate, spoken, "弹幕", punctuation, "zh"),
            )
            accepted.append(
                {
                    "turn_id": turn_id,
                    "original": original,
                    "text": candidate,
                    "asr_text": observed,
                    "observed_start": start,
                }
            )
            gaps[offset] = (start + n, hi)
            break
    if not accepted:
        return document, []
    turns = [replace(turn, turn_id=i) for i, turn in enumerate(turns)]
    return replace(document, turns=turns, comments=[]), accepted


def review_comment_laughs(
    segments: list[ASRSegment], accepted: list[dict], listen: Listen
) -> tuple[list[ASRSegment], list[tuple[int, int, str]]]:
    """Check leading laughter only at a real pause before a matched comment.

    Two unprompted cuts must agree on the sound. Preserve the source ASR for
    comparison and use the extended copy only as input to forced alignment.
    """
    prefixes = {
        row["observed_start"]: row["original"].removesuffix(row["text"])
        for row in accepted
        if row["original"] != row["text"]
    }
    if not prefixes:
        return segments, []
    windows = {}
    offset = 0
    for i, seg in enumerate(segments):
        prefix = prefixes.get(offset)
        offset += len(_letters(seg.text))
        if not prefix or not _letters(seg.text):
            continue
        end = seg.start_ms
        start = max(segments[i - 1].end_ms if i else 0, end - 2000)
        if end - start >= 500:
            windows[i] = (prefix, (start, end), (start + 120, end - 120))
    if not windows:
        return segments, []
    probes = [span for _, full, inner in windows.values() for span in (full, inner)]
    answers = listen(probes)
    evidence = [(a, b, answers.get((a, b), "")) for a, b in probes]
    updated = list(segments)
    for i, (prefix, full, inner) in windows.items():
        sounds = [_letters(answers.get(w, "")) for w in (full, inner)]
        if not all(len(s) >= 2 and set(s) == {prefix[0]} for s in sounds):
            continue
        segment = segments[i]
        updated[i] = replace(
            segment,
            start_ms=full[0],
            text=prefix + segment.text,
            src_win_start_ms=min(segment.src_win_start_ms, full[0]),
            raw_char_timings=[],
        )
    return updated if updated != segments else segments, evidence


def legacy_comment_draft(
    result: PipelineResult, row: dict, episode: ExtractedEpisode
) -> list[dict]:
    """Offer script spelling for an old recording only if it covers the whole selection."""
    if not episode.comments or not row.get("observed_offsets"):
        return []
    if _letters("".join(episode.lines)) != _letters(
        "".join(c.raw_text for c in result.raw_cues)
    ):
        return []
    turns = [
        ScriptTurn(i, line, _letters(line)) for i, line in enumerate(episode.lines)
    ]
    doc = ScriptDocument("", [], turns, "zh", episode.comments)
    segments = [
        ASRSegment(s["start_ms"], s["end_ms"], s["text"]) for s in result.asr_segments
    ]
    _, accepted = match_spoken_comments(doc, segments)
    lo, hi = row["observed_offsets"]
    selected = [r for r in accepted if lo <= r["observed_start"] < hi]
    # Never drop a second voice, a short sound, or another unmatched word.
    if not selected or selected[0]["observed_start"] != lo:
        return []
    heard = "".join(r["asr_text"] for r in selected)
    if len(heard) != hi - lo or heard != _letters(row["asr_text"]):
        return []
    return selected
