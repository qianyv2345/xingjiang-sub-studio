"""Sentence boundaries shared by transcript timing and dialogue matching."""

from __future__ import annotations

import re

_BOUNDARY = re.compile(r"(?<=[。？！?!])\s*|(?<=\.)\s+(?=[A-Z\"'\u4e00-\u9fff])")
_ABBREVIATION = re.compile(r"\b(Dr|Mr|Mrs|Ms|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.\s+")
_CLOSE = re.compile(r"^[。？！?!…’”」』》】）)]+")


def speech_sentences(text: str) -> list[str]:
    """Keep closing quotes and repeated punctuation with the words they follow."""
    protected = _ABBREVIATION.sub(r"\1<DOT> ", text.strip())
    sentences: list[str] = []
    prefix = ""
    for part in _BOUNDARY.split(protected):
        part = part.replace("<DOT>", ".").strip()
        if not part:
            continue
        closing = _CLOSE.match(part)
        if closing and sentences:
            sentences[-1] += closing[0]
            part = part[closing.end() :].lstrip()
        if not any(c.isalnum() for c in part):
            if sentences:
                sentences[-1] += part
            else:
                prefix += part
            continue
        sentences.append(prefix + part)
        prefix = ""
    return sentences
