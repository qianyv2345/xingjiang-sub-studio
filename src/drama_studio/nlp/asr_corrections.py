"""Apply project-approved spellings to observed ASR words in unscripted mode."""

from dataclasses import replace
import re


def read_corrections(text):
    entries = {}
    for i, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        left, arrow, right = raw.partition("→")
        key, value = left.strip(), right.strip()
        if (
            not arrow
            or not key
            or not value
            or "→" in value
            or len(key) > 100
            or len(value) > 100
        ):
            raise ValueError(
                f"第 {i} 行应写成「识别写法 → 正确写法」，每端最多 100 个字符。"
            )
        if key.casefold() in {word.casefold() for word in entries}:
            raise ValueError(f"第 {i} 行与已有写法重复。")
        entries[key] = value
    return entries


def apply_corrections(segments, spelling):
    if not spelling:
        return segments, []
    folded = {k.casefold(): v for k, v in spelling.items()}
    patterns = []
    for key in sorted(spelling, key=len, reverse=True):
        # English aliases are whole words/phrases. Chinese spelling corrections
        # may occur in a continuous utterance without whitespace boundaries.
        left = r"(?<![A-Za-zÀ-ɏ0-9'’_-])" if re.match(r"[A-Za-zÀ-ɏ0-9]", key) else ""
        right = r"(?![A-Za-zÀ-ɏ0-9'’_-])" if re.search(r"[A-Za-zÀ-ɏ0-9]$", key) else ""
        patterns.append(left + re.escape(key) + right)
    rule = re.compile("|".join(patterns), re.IGNORECASE)
    corrected, notices = [], []
    for segment in segments:
        text = rule.sub(lambda m: folded.get(m[0].casefold(), m[0]), segment.text)
        if text == segment.text:
            corrected.append(segment)
        else:
            corrected.append(replace(segment, text=text, raw_char_timings=[]))
            notices.append((segment.start_ms, segment.end_ms, segment.text, text))
    return corrected, notices
