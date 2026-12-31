"""Source ledger and independent checks used by both the batch extractor and the review dialog."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Literal
import re

from drama_studio.nlp.document_reader import SourceLine


_COMMENT = re.compile(r"^(?:【弹幕】|弹幕)\s*[:：]\s*([^【】\n]+)$")


def comment_payload(line: str) -> str:
    """Only an explicit comment label can supply an optional spoken line."""
    line = re.sub(r"^[△▲※★•]\s*", "", line.strip())
    if line.startswith("【弹幕") and line.endswith("】"):
        line = line[1:-1].strip()
    match = _COMMENT.fullmatch(line)
    return match[1].strip() if match and any(c.isalnum() for c in match[1]) else ""


@dataclass(slots=True)
class Passage:
    start: int
    end: int
    original: str
    status: Literal["dialogue", "other", "review"]
    scene: str = ""
    speaker: str = ""
    text: str = ""
    language: str = ""
    reason: str = ""
    voice: str = ""
    part: int = 0

    @property
    def key(self) -> str:
        return f"{self.start}.{self.part}"


@dataclass(slots=True)
class ExtractedEpisode:
    episode: int
    title: str
    lines: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    passages: list[Passage] = field(default_factory=list)
    # Each candidate follows this many selected turns. Plain dialogue exports
    # stay clean, and a bound copy can preserve the condition until ASR runs.
    comments: list[tuple[int, str]] = field(default_factory=list)

    @property
    def markdown_text(self) -> str:
        return "\n\n".join(self.lines) + ("\n" if self.lines else "")

    @property
    def matching_text(self) -> str:
        lines = list(self.lines)
        for position, text in reversed(self.comments):
            lines.insert(position, f"【弹幕：{text}】")
        return "\n\n".join(lines) + ("\n" if lines else "")

    def select(self, language: str, excluded_voices=()):
        self.lines, self.comments = [], []
        for r in self.passages:
            if r.language != language or r.voice in excluded_voices:
                continue
            if r.status == "dialogue":
                self.lines.append(r.text)
            elif r.voice == "danmu" and r.reason == "弹幕候选" and language == "zh":
                self.comments.append((len(self.lines), r.text))

    def statistics(self):
        counts = Counter(r.status for r in self.passages)
        return {key: counts[key] for key in ("dialogue", "other", "review")}

    def scene_statistics(self):
        counts = Counter(
            r.scene or "未标场景" for r in self.passages if r.status == "dialogue"
        )
        return dict(counts)


@dataclass(slots=True)
class ScriptExtractionResult:
    source_path: str
    detected_format: str
    output_language: str
    available_episodes: list[int] = field(default_factory=list)
    episodes: dict[int, ExtractedEpisode] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    source: list[SourceLine] = field(default_factory=list)
    preamble: list[Passage] = field(default_factory=list)
    fingerprint: str = ""
    ambiguous_episodes: list[int] = field(default_factory=list)


# This pass reads the original source independently of the turn recognizer. An
# action line containing a second attributed utterance must remain reviewable.
_EMBEDDED = re.compile(
    r"(?:说[道着]?|喊道|问道|答道|[】」”])\s*[:：]\s*[“「\"‘]?\S|[。！？!?】]\s*[\w·]{1,12}[（(][^()（）]{1,20}[）)]\s*[:：]"
)
_ADDRESS = re.compile(
    r"^(?:我[们想要的可还不]|你[们想要的可还不]|刚才我们|请[你您]|难道|要不要|为什么|怎么回事)|[吗呢么][？?]$"
)


def audit_passages(
    item: ExtractedEpisode, source: list[SourceLine], *, plain_script=False
):
    covered = set()
    seen = set()
    last = 0
    for r in item.passages:
        if r.start < last or r.key in seen:
            item.warnings.append(
                f"第{item.episode}集原文第 {r.start} 行存在重复位置或顺序异常。"
            )
        seen.add(r.key)
        last = r.start
        covered.update(range(r.start, r.end + 1))
        if r.status == "other" and r.reason == "动作" and _EMBEDDED.search(r.original):
            r.status, r.reason = "review", "动作段内可能含对白"
    for line in source:
        if line.text.strip() and line.number not in covered:
            item.passages.append(
                Passage(
                    line.number,
                    line.number,
                    line.text,
                    "review",
                    reason="首次解析未覆盖",
                )
            )
    item.passages.sort(key=lambda r: (r.start, r.part))
    previous = None
    for r in item.passages:
        if (
            r.status == "review"
            and r.reason == "未署名"
            and r.text
            and (
                plain_script
                or (
                    previous
                    and previous.status == "dialogue"
                    and previous.scene == r.scene
                    and previous.language == r.language
                    and _ADDRESS.search(r.text)
                )
            )
        ):
            r.status = "dialogue"
            r.speaker = "" if plain_script else previous.speaker
            r.voice = "" if plain_script else previous.voice
            r.reason = "单集纯台词稿" if plain_script else "上下文复核补提续句"
        previous = r
