"""Local zero-LLM episode splitter & dialogue extractor for .docx / .md / .txt scripts."""

from __future__ import annotations

from collections import Counter
from contextlib import closing, nullcontext
from drama_studio.storage import atomic_bytes
from drama_studio.nlp.review_store import ReviewStore
import hashlib
from functools import lru_cache
import unicodedata
from pathlib import Path
import re

from drama_studio.nlp.document_reader import SourceLine, read_source
from drama_studio.nlp.script_review import ExtractedEpisode, Passage, ScriptExtractionResult, audit_passages, comment_payload


_CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000}

_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z\u00C0-\u024F]")
_SPOKEN_CONTENT_RE = re.compile(r"[0-9A-Za-z\u00C0-\u024F\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")

_EPISODE_HEADER_RE = re.compile(
    r"^\s*(?:第\s*([0-9]+|[零〇一二两三四五六七八九十百千万]+)\s*[集话回章节]|(?:Episode|EP\.?|S\d+E)[ _\-]*0*(\d+))(.*)$",
    re.IGNORECASE,
)

_DIVIDER_RE = re.compile(
    r"^\s*(?:[—\-=*~_]{2,}|[—\-=*~_]+\s*(?:以上为|第.*开始付费|全剧终|本集完|第一季|第二季|完结).*|(?:全剧终|本集完|剧终|未完待续|第一季结束|第二季结束|付费点)[。！!]*)\s*$"
)

_SCENE_NUM_RE = re.compile(r"^\s*(?:场\s*)?\d+\s*[-—·.]\s*\d+\b")
_SCENE_TIME_LOC_RE = re.compile(
    r"(?:(?:^|[·\s/|｜(（])(?:日|夜|晨|黄昏|深夜|清晨)\s*[·/\s|｜]\s*(?:内|外|内外)(?:[)）\s]|$)|·(?:日|夜|晨|黄昏)·(?:内|外)\s*$)"
)

_META_KEYS = {
    "人物",
    "出场人物",
    "角色",
    "角色表",
    "演员表",
    "场景",
    "时间",
    "地点",
    "环境",
    "背景",
    "字幕",
    "花字",
    "字卡",
    "字幕卡",
    "屏幕文字",
    "屏幕",
    "画面",
    "特写",
    "镜头",
    "景别",
    "近景",
    "远景",
    "全景",
    "中景",
    "空镜",
    "转场",
    "音效",
    "配乐",
    "音乐",
    "bgm",
    "插入画面",
    "插入神迹画面",
    "道具",
    "牌子",
    "封面",
    "墓碑",
    "旗子",
    "册子",
    "碑文",
    "纸条",
    "书信",
    "手机屏幕",
    "弹幕",
    "提示",
    "系统提示",
    "提示音",
    "备注",
    "批注",
    "说明",
    "字数",
    "时长",
    "动作",
    "卡点",
    "尾卡",
    "scene",
    "setting",
    "characters",
    "cast",
    "sfx",
    "bgm",
    "note",
    "特效",
    "视觉",
    "读数",
    "最终读数",
    "检测屏",
    "screen",
    "caption",
    "subtitle",
    "title card", "on-screen", "on screen", "insert", "super", "角色名", "对白", "台词",
    "flashback",
    "location",
    "time",
    "prop",
}

_SPEAKER_LINE_RE = re.compile(
    r"^\s*(?:【([^】]{1,42})】|([^\n：:]{1,48}))\s*[：:]\s*(.*)$"
)

_STAGE_CUE_BRACKET_RE = re.compile(r"[（(]([^()（）]{1,90})[）)]")
_SQUARE_STAGE_RE = re.compile(
    r"[【\[]([^\]】]{1,90})[】\]]"
)

_ENGLISH_STAGE_TAG_RE = re.compile(
    r"^(?:O\.?S\.?|V\.?O\.?|OS|VO|CONT'?D|BEAT|PAUSE|SFX|LAUGHS?|SIGHS?|WHISPERS?|"
    r"(?:Looking|Turning|Smiling|Laughing|Crying|Pointing|Holding|Picking|Shoving|"
    r"Whispering|Shouting|Sighing|Pausing|Stepping|Walking|Nodding|Shaking|Gasping|"
    r"Coldly|Angrily|Softly|Quietly|Mockingly|Gently|Voice|Off-screen)\b.*)$",
    re.IGNORECASE,
)

_PINYIN_TONE_RE = re.compile(r"[āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ]")
_QUOTED_SFX_RE = re.compile(
    r'^\s*[“"\'「『]+(?:铛|刺啦|轰|轰隆|啪|咚|咔嚓|砰|叮|滴|哔|哗啦|咕咚|嘶|噗|bang|crash|thud|ding|beep|slam)[—\-！!。.\s]*[”"\'」』]+\s*$',
    re.IGNORECASE,
)

# Detect multiple speaker turns merged onto one line, e.g. `老太妃：好，好。萧承砚：告退。`
_MERGED_TURN_SPLIT_RE = re.compile(
    r"(?<=[。！？!?…”\"』」])\s*(?=(?:【[^】]{1,20}】|[\u4e00-\u9fffA-Za-z][^\n：:，。？！、；,?!;]{0,18})\s*[：:])"
)


def _parse_cn_or_arabic_int(token: str) -> int | None:
    s = token.strip()
    if not s:
        return None
    if all(ch in _CN_DIGITS for ch in s):
        return int("".join(str(_CN_DIGITS[ch]) for ch in s))
    if s.isdigit():
        return int(s)
    total = 0
    section = 0
    number = 0
    for ch in s:
        if ch in _CN_DIGITS:
            number = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            if unit == 10000:
                section = (section + number) * unit
                total += section
                section = 0
            else:
                if number == 0 and unit == 10 and section == 0:
                    number = 1
                section += number * unit
            number = 0
        else:
            return None
    return total + section + number


def _strip_markdown_noise(line: str) -> str:
    s = line.strip()
    s = re.sub(r"^\s*#{1,6}\s+", "", s)
    # Strip paired bold/italic markers anywhere around segments while keeping inner text.
    if "**" in s:
        s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    if "__" in s:
        s = re.sub(r"__([^_]+)__", r"\1", s)
    return s.strip()


def _parse_episode_header(line: str) -> tuple[int, str] | None:
    clean = unicodedata.normalize("NFKC", _strip_markdown_noise(line)).replace("\u200b", "").replace("\ufeff", "")
    clean_nobrk = clean.strip("【】[] ")
    if not clean_nobrk or len(clean_nobrk) > 60:
        return None
    if any(k in clean_nobrk for k in ("以上为", "开始付费", "付费点")):
        return None
    m = _EPISODE_HEADER_RE.match(clean_nobrk)
    if not m:
        return None
    num_tok = m.group(1) or m.group(2)
    ep = _parse_cn_or_arabic_int(num_tok)
    if ep is None or ep <= 0:
        return None
    tail = m.group(3) or ""
    if tail and not (tail[0].isspace() or tail[0] in ":：·—-([（【" or tail.startswith("字数")):
        return None
    if re.match(r"^\s*[-~至到]\s*(?:第?\d+|[一二三四五六七八九十]+)\s*[集话]", tail):
        return None
    return ep, clean_nobrk


def _normalize_key(raw_key: str) -> str:
    k = _strip_markdown_noise(raw_key)
    k = k.strip("△▲※★•·[]【】()（） ")
    k = re.sub(r"\s+", " ", k)
    return k.lower()


_META_KEY_PREFIXES = (
    "镜头",
    "画面",
    "特写",
    "全景",
    "近景",
    "远景",
    "中景",
    "空镜",
    "快切",
    "切镜",
    "切回",
    "转场",
    "闪回",
    "回忆",
    "字幕",
    "花字",
    "字卡",
    "音效",
    "配乐",
    "插入",
    "系统提示",
    "提示音",
    "道具",
    "旁注",
    "备注",
    "批注",
    "说明",
    "特效",
    "屏幕",
    "视觉",
    "最终读数",
    "读数",
    "检测",
)


def _is_meta_key(raw_key: str) -> bool:
    k = _normalize_key(raw_key)
    if not k:
        return False
    # Strip trailing digits/subtags and inspect parenthetical-free base as well
    k_clean = re.sub(r"[（(][^()（）]{1,40}[）)]", "", k).strip()
    base = re.sub(r"\d+$", "", k_clean).strip()
    if k in _META_KEYS or k_clean in _META_KEYS or base in _META_KEYS:
        return True
    return any(base.startswith(prefix) for prefix in _META_KEY_PREFIXES)


def _looks_like_spoken_speaker(raw_speaker: str) -> bool:
    sp = _strip_markdown_noise(raw_speaker).strip("△▲※★•·[]【】 ")
    if not sp or len(sp) > 48:
        return False
    if re.fullmatch(r"(?i)(?:V\.?O\.?|O\.?S\.?|O\.?C\.?)", sp):
        return True
    if _is_meta_key(sp):
        return False
    # Strip acting / stage cues inside parentheses BEFORE checking punctuation or word counts.
    core = re.sub(r"[（(][^()（）]{0,30}[）)]", "", sp).strip()
    core = re.sub(r"\s*(?:OS|VO|os|vo)\s*$", "", core).strip()
    if not core:
        return False
    # Reject URLs, timestamps, or narrative multi-clause fragments outside parentheses.
    if any(p in core for p in ("。", "？", "！", "；", "?", "!", ";", "http", "www")):
        return False
    if "，" in core or ("," in core and not re.match(r"^[A-Za-z0-9 .,'\-]{1,24}$", core)):
        return False
    if core.isdigit():
        return False
    cjk_count = len(_CJK_CHAR_RE.findall(core))
    if cjk_count > 0:
        core_no_q = re.sub(r"Q版", "", core)
        return 1 <= len(core_no_q) <= 14
    # English speaker label: up to 4 words plus optional voice modifier.
    if _LATIN_CHAR_RE.search(core):
        words = core.split()
        if not (1 <= len(words) <= 4):
            return False
        if core.lower() in {"note", "warning", "tips", "remember", "scene", "flashback", "caption"}:
            return False
        return True
    return False


def _strip_acting_cues(text: str) -> str:
    """Remove acting directions, pinyin glosses, and inline stage tags while keeping speech."""
    s = _strip_markdown_noise(text).strip()
    # If speech itself is enclosed in `【...】` (e.g. `系统VO：【恭喜宿主……】`), unwrap it.
    if s.startswith("【") and s.endswith("】") and s.count("【") == 1 and s.count("】") == 1:
        inner = s[1:-1].strip()
        if not _is_meta_key(inner.split("：", 1)[0].split(":", 1)[0]):
            s = inner

    # Strip trailing dangling `【...` only if nothing spoken follows; inline `[stage]` notes:
    def _replace_square(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if any(k in inner.lower() for k in ("音效", "配乐", "画面", "镜头", "特写", "字幕", "sfx", "bgm", "pause", "beat", "laugh", "sigh")):
            return " "
        return match.group(0)

    s = _SQUARE_STAGE_RE.sub(_replace_square, s)

    def _replace_paren(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if not inner:
            return " "
        # Pinyin glosses like `(hè)`, `(jū)`, or any CJK acting cue like `（得意）`, `（OS）`.
        if _CJK_CHAR_RE.search(inner):
            # Retain meaningful asides within dialogue. A leading cue or a
            # recognizable action embedded in the line is production notation.
            if match.start() == 0 or re.search(r"动作|镜头|画面|配乐|音效|卡点|吻上|(?:一|手|伸手)指|神色|语气|冷笑|苦笑|笑着|轻笑|低声|哭|委屈|哽咽|摇头|点头|转身|抬|捏|走近|推|尝|脚下|OS|VO", inner, re.I):
                return ""
            return match.group(0)
        if _PINYIN_TONE_RE.search(inner):
            return " "
        if match.start() == 0 and re.search(r"\b(?:eyes|voice|rings|clears|smil\w*|frown\w*|nod\w*|\w+ly|\w+ing)\b", inner, re.I):
            return ""
        if _ENGLISH_STAGE_TAG_RE.match(inner):
            return " "
        return match.group(0)

    s = _STAGE_CUE_BRACKET_RE.sub(_replace_paren, s)
    # Remove spaces inserted around stripped CJK glosses or before CJK/English punctuation.
    s = re.sub(r"([\u4e00-\u9fff])\s+([\u4e00-\u9fff，。？！、；：”’）】])", r"\1\2", s)
    s = re.sub(r"\s+([,.!?;:，。？！、；：])", r"\1", s)
    s = re.sub(r"([“‘])\s+", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


def _is_non_spoken_text(text: str) -> bool:
    if not text:
        return True
    if _QUOTED_SFX_RE.match(text):
        return True
    # Pure punctuation / dashes / ellipsis check
    return _SPOKEN_CONTENT_RE.search(text) is None


def _is_english_line(text: str) -> bool:
    cjk = len(_CJK_CHAR_RE.findall(text))
    if cjk > 0:
        return False
    if _LATIN_CHAR_RE.search(text):
        return True
    # Pure numeric/currency line such as `$3,000? $300?` or `100%!`
    return bool(re.search(r"[$€£¥%0-9]", text))


def _looks_like_english_title_card(text: str) -> bool:
    """Detect all-caps character card subtitles like `RODRIGUES — PRESIDENT OF DAWN ACADEMY`."""
    stripped = text.strip()
    if "—" in stripped or "–" in stripped or " - " in stripped:
        letters = [c for c in stripped if c.isalpha()]
        if letters and sum(1 for c in letters if c.isupper()) / len(letters) >= 0.75:
            return True
    return False


def _preprocess_structural_segments(raw_line: str) -> list[tuple[str, str]]:
    """Classify and split one raw line into ordered `('meta'|'speech', payload)` tokens."""
    s = _strip_markdown_noise(raw_line)
    if not s:
        return []
    if _DIVIDER_RE.match(s):
        return [("meta", s)]
    if _SCENE_NUM_RE.match(s) or (_SCENE_TIME_LOC_RE.search(s) and not _SPEAKER_LINE_RE.match(s)):
        return [("meta", s)]

    # Strip accidental leading action markers (`△`, `▲`, `※`, `★`) to inspect what's inside.
    had_triangle = bool(re.match(r"^\s*[△▲※★•]\s*", s))
    body = re.sub(r"^\s*[△▲※★•]+\s*", "", s).strip()
    if not body:
        return []

    # Type B `【...】` stage directions & accidentally merged `[action] Speaker: dialogue`.
    if body.startswith("【"):
        if "】" in body:
            close_idx = body.find("】")
            bracket_inner = body[1:close_idx].strip()
            trailing = body[close_idx + 1 :].strip()
            # Check if `[Speaker]: dialogue` or `[Action] Speaker: dialogue`.
            if trailing:
                if trailing[0] in ("：", ":"):
                    sp = bracket_inner
                    rest = trailing[1:].strip()
                    if _looks_like_spoken_speaker(sp):
                        return [("speech", f"{sp}：{rest}")]
                    return [("meta", body)]
                segments: list[tuple[str, str]] = [("meta", body[: close_idx + 1])]
                for part in _MERGED_TURN_SPLIT_RE.split(trailing):
                    if part.strip():
                        segments.append(("speech_candidate", part.strip()))
                return segments
            # Nothing after `】`: could be `【老人：王爷！...】` vs `【沈明姝走上前】`
            if "：" in bracket_inner or ":" in bracket_inner:
                key = re.split(r"[：:]", bracket_inner, maxsplit=1)[0].strip()
                if not _is_meta_key(key) and _looks_like_spoken_speaker(key) and not had_triangle:
                    return [("speech", bracket_inner)]
            return [("meta", body)]
        # Unclosed `【`: e.g. ep 44 `【镜头一转...` vs `【老人：王爷！...`
        inner = body[1:].strip()
        if "：" in inner or ":" in inner:
            key = re.split(r"[：:]", inner, maxsplit=1)[0].strip()
            if not _is_meta_key(key) and _looks_like_spoken_speaker(key):
                return [("speech", inner)]
        return [("meta", body)]

    # Parenthesized standalone stage note `(Beat)` / `（全剧终）`.
    if re.match(r"^\s*[（(\[].{1,120}[）)\]]\s*$", body):
        return [("meta", body)]

    # Check `had_triangle` BEFORE `_MERGED_TURN_SPLIT_RE` so quotes/colons inside a stage action
    # never split a `△` action line into fake speech turns.
    if had_triangle:
        m = _SPEAKER_LINE_RE.match(body)
        if m:
            sp = (m.group(1) or m.group(2) or "").strip()
            if _looks_like_spoken_speaker(sp) and not _is_meta_key(sp):
                return [("speech", body)]
        return [("meta", body)]

    # Split merged turns on the same line (e.g. `萧承砚（拱手）：... 老太妃：...`)
    if _MERGED_TURN_SPLIT_RE.search(body):
        out: list[tuple[str, str]] = []
        for part in _MERGED_TURN_SPLIT_RE.split(body):
            p = part.strip()
            if p:
                out.append(("speech_candidate", p))
        return out

    return [("speech_candidate", body)]


_SCENE = re.compile(r"^(?:(?:场景?|SCENE)\s*)?\d+\s*[-‐‑–—·.]\s*\d+(?!\d)|^(?:INT\.|EXT\.|INT\./EXT\.|I/E\.)\s*", re.I)
_STANDALONE_EN = re.compile(r"^[A-Z][A-Z0-9 .’'#-]{1,32}(?:\s*\((?:V\.?O\.?|O\.?S\.?|CONT['’]D|O\.?C\.?)\))*$")
_SPEECH_TAG = re.compile(r"\s*(?:[（(][^()（）]*[）)]|(?:\b(?:V\.O\.|O\.S\.)|OS|VO))\s*$", re.I)
_ACTION = re.compile(r"^[△▲※★【]|^(?:画面|字幕|人物|角色表|音效|NOTE|ACTION)\s*[:：]", re.I)
_STOP_LABELS = {"GET OUT", "LET GO", "COME ON", "OH NO", "GET DOWN", "YES", "NO", "STOP", "WAIT", "OK", "HELP", "WHAT", "OH", "I", "HEY", "SFX", "CUT TO", "FADE IN"}
_TABLE_LABELS = {"角色", "人物", "说话人", "角色名", "speaker", "character"}
_TABLE_TEXT = {"台词", "对白", "dialogue", "dialog", "lines"}


def _voice(s: str) -> str:
    if re.search(r"(?i)O\.S\.|off[- ]?screen|O\.C\.", s):
        return "offscreen"
    if re.search(r"内心|心声|独白|(?<![a-z])O\.?S\.?(?![a-z])", s, re.I):
        return "inner"
    if re.search(r"旁白|narrator|narration", s, re.I):
        return "narration"
    if re.search(r"画外|电话|广播|(?<![a-z])V\.?O\.?(?![a-z])", s, re.I):
        return "offscreen"
    return ""


def _body(s: str) -> str:
    return _strip_markdown_noise(s.replace("\ufeff", "").replace("\u200b", "").replace("\xa0", " "))


def _physical_groups(rows: list[SourceLine]):
    """Join physical PDF wraps before interpreting stage directions or parentheses."""
    i = 0
    while i < len(rows):
        row = rows[i]
        text = _body(row.text)
        end = i
        if row.page and text:
            while end + 1 < len(rows):
                other = _body(rows[end + 1].text)
                if (not other or _ACTION.match(other) or _SCENE.match(other) or _parse_episode_header(other)
                        or _SPEAKER_LINE_RE.match(other) or _DIVIDER_RE.match(other)
                        or re.search(r"[。？！.!?】）)]$", text) or _SCENE.match(text)):
                    break
                sep = " " if text[-1:].isascii() and other[:1].isascii() else ""
                text += sep + other
                end += 1
        yield row, rows[end].number, text
        i = end + 1


def _classify_episode(ep: int, title: str, rows: list[SourceLine], *, plain_script=False) -> ExtractedEpisode:
    item = ExtractedEpisode(ep, title)
    names = set()
    for row in rows:
        s = _body(row.text)
        m = _SPEAKER_LINE_RE.match(s)
        if m:
            name = (m[1] or m[2]).strip()
            if _looks_like_spoken_speaker(name):
                names.add(_SPEECH_TAG.sub("", name).strip())
            elif _normalize_key(name) in {"人物", "出场人物", "角色", "cast"}:
                names.update(re.split(r"[、,，;；\s]+", m[3]))
    scene = pending = pending_voice = ""
    last_speech = None
    table_columns: dict[int, dict[int, str]] = {}
    table_speakers = {}
    for line in rows:
        if line.cell:
            table, row_id, col = line.cell
            label = _body(line.text).lower()
            if label in _TABLE_LABELS | _TABLE_TEXT:
                table_columns.setdefault(table, {})[col] = "speaker" if label in _TABLE_LABELS else "text"
    for row, end, s in _physical_groups(rows):
        if not s:
            last_speech = None
            continue

        def put(status, original=s, *, text="", speaker="", reason="", voice=""):
            part = item.passages[-1].part + 1 if item.passages and item.passages[-1].start == row.number else 0
            rec = Passage(row.number, end, original, status, scene, speaker, text,
                          ("en" if _is_english_line(text) else "zh") if text else "", reason, voice, part)
            item.passages.append(rec)
            return rec

        if _SCENE.match(s) or _SCENE_TIME_LOC_RE.search(s) and not _SPEAKER_LINE_RE.match(s):
            scene = s
            put("other", reason="场景")
            pending, last_speech = "", None
            continue
        if row.cell:
            table, row_id, col = row.cell
            cols = table_columns.get(table, {})
            if s.lower() in _TABLE_LABELS | _TABLE_TEXT:
                put("other", reason="表头")
                continue
            if cols:
                if cols.get(col) == "speaker":
                    table_speakers[table, row_id] = s
                    put("other", reason="表格角色")
                elif cols.get(col) == "text":
                    who = table_speakers.get((table, row_id), "")
                    last_speech = put("dialogue", speaker=who, text=_strip_acting_cues(s), reason="对白列", voice=_voice(who))
                else:
                    put("review", text=s, reason="未分类表格列")
                continue
            if col == 1 and _looks_like_spoken_speaker(s) and not re.search(r"[。！？，：!?：:]", s):
                table_speakers[table, row_id] = s
                put("other", reason="表格角色")
                continue
            if col == 2 and (table, row_id) in table_speakers:
                who = table_speakers[table, row_id]
                last_speech = put("dialogue", speaker=who, text=_strip_acting_cues(s), reason="同排角色", voice=_voice(who))
                continue

        if comment := comment_payload(s):
            put("other", text=comment, speaker="弹幕", voice="danmu", reason="弹幕候选")
            pending, last_speech = "", None
            continue
        for kind, payload in _preprocess_structural_segments(s):
            if kind == "meta" or _looks_like_english_title_card(payload):
                put("other", payload, reason="动作" if _ACTION.match(payload) else "舞台说明")
                # An acting cue may sit between a standalone name and its dialogue.
                if not re.fullmatch(r"[（(].+[）)]", payload):
                    pending = ""
                last_speech = None
                continue
            m = _SPEAKER_LINE_RE.match(payload)
            if m:
                sp = (m[1] or m[2]).strip()
                if _is_meta_key(sp):
                    put("other", payload, reason="标注")
                    pending, last_speech = "", None
                    continue
                if _looks_like_spoken_speaker(sp):
                    who = _SPEECH_TAG.sub("", sp).strip() or sp
                    clean = _strip_acting_cues(m[3])
                    if not m[3].strip():
                        pending, pending_voice = who, _voice(sp)
                        put("other", payload, speaker=who, reason="角色")
                        last_speech = None
                    elif _is_non_spoken_text(clean):
                        put("other", payload, reason="无可读台词")
                        pending, last_speech = "", None
                    else:
                        last_speech = put("dialogue", payload, text=clean, speaker=who, voice=_voice(sp), reason="署名对白")
                        pending = ""
                    continue
            name = _SPEECH_TAG.sub("", payload).strip()
            if ((name in names or _STANDALONE_EN.fullmatch(payload)) and name.upper() not in _STOP_LABELS
                    and not plain_script and not _looks_like_english_title_card(payload)):
                pending, pending_voice = name, _voice(payload)
                put("other", payload, speaker=name, reason="角色")
                last_speech = None
                continue
            clean = _strip_acting_cues(payload)
            if _is_non_spoken_text(clean):
                put("other", payload, reason="无可读台词")
                continue
            if pending:
                last_speech = put("dialogue", payload, text=clean, speaker=pending, voice=pending_voice, reason="角色分行")
                pending = ""
            elif _is_english_line(clean) and last_speech and last_speech.language == "zh":
                last_speech = put("dialogue", payload, text=clean, speaker=last_speech.speaker, voice=last_speech.voice, reason="紧邻中文译文")
            elif last_speech and last_speech.reason in {"角色分行", "英文续段"} and last_speech.language == "en" and _is_english_line(clean):
                last_speech = put("dialogue", payload, text=clean, speaker=last_speech.speaker, voice=last_speech.voice, reason="英文续段")
            else:
                reason = "未署名"
                if _LATIN_CHAR_RE.match(clean) and len(_CJK_CHAR_RE.findall(clean)) >= 4:
                    reason = "疑似漏标冒号或漏翻"
                    item.warnings.append(f"第{ep}集原文第 {row.number} 行{reason}")
                put("review", payload, text=clean, reason=reason)
                last_speech = None
    audit_passages(item, rows, plain_script=plain_script)
    return item


@lru_cache(maxsize=2)
def _partition(path: str, digest: str):
    rows, warnings = read_source(Path(path))
    warnings = list(warnings)
    buckets: dict[int, list[SourceLine]] = {}
    titles = {}
    prefix = []
    cur = None
    repeated = set()
    for index, row in enumerate(rows):
        h = _parse_episode_header(row.text)
        # A known transcription error is unambiguous only with a matching
        # numbered scene immediately following the otherwise standalone title.
        typo = re.fullmatch(r"\s*第\s*(\d+)\s*级\s*", row.text)
        if not h and typo:
            ep = int(typo[1])
            following = next((r.text.strip() for r in rows[index+1:index+4] if r.text.strip()), "")
            if re.match(rf"^(?:场景?\s*)?{ep}\s*[-—.]\s*1(?!\d)", following):
                h = ep, row.text.strip()
                warnings.append(f"原文第 {row.number} 行标题使用「级」，已依据相邻场次归入第 {ep} 集。")
        revision = re.fullmatch(r"\s*(?:第\s*\d+\s*集\s*)?(?:更改为|改为)\s*第?\s*(\d+)\s*集\s*", row.text)
        if revision:
            ep = int(revision[1])
            following = next((r.text.strip() for r in rows[index+1:index+4] if r.text.strip()), "")
            if re.search(rf"(?:更改为|改为)\s*{ep}\s*[-—.]\s*1\s*$", following):
                h = ep, row.text.strip()
                warnings.append(f"原文第 {row.number} 行按修订说明和相邻场号归入第 {ep} 集。")
        if h:
            if h[0] in buckets:
                repeated.add(h[0])
            if h[0] in buckets or (cur is not None and h[0] < cur):
                warnings.append(f"原文第 {row.number} 行集号重复或顺序异常，第 {h[0]} 集请复核。")
            cur, titles[h[0]] = h
            buckets.setdefault(cur, [])
        else:
            (prefix if cur is None else buckets[cur]).append(row)
    plain = False
    if not buckets and any(row.text.strip() for row in rows):
        from drama_studio.media.pairing import extract_episode_number
        num = extract_episode_number(Path(path).stem)
        numbered = num or (_parse_episode_header(Path(path).stem) or (None,))[0]
        inferred = numbered or 1
        buckets[inferred], prefix = prefix, []
        titles[inferred] = f"第{inferred}集"
        warnings.append(f"正文无分集标题，{'按文件名' if numbered else '暂按单集'}归入第 {inferred} 集。")
        nonempty = [_body(r.text) for r in rows if r.text.strip() and not comment_payload(_body(r.text))]
        plain = (Path(path).suffix.lower() in {".txt", ".md", ".markdown"} and bool(numbered)
                 and not any(_SPEAKER_LINE_RE.match(s) or _SCENE.match(s) or _ACTION.match(s)
                             or _STANDALONE_EN.fullmatch(s) and s not in _STOP_LABELS for s in nonempty))
    # Headers do not guarantee that every intervening episode exists.
    for a, b in zip(sorted(buckets), sorted(buckets)[1:]):
        if b > a + 1:
            warnings.append(f"第 {a} 集与第 {b} 集之间缺少集号，请核对原文。")
    return rows, warnings, buckets, titles, prefix, plain, repeated


def extract_script_episodes(path: str | Path, *, language: str = "auto", start_episode: int | None = None,
                            end_episode: int | None = None, episodes=None, excluded_voices=(), review_dir: Path | None = None) -> ScriptExtractionResult:
    p = Path(path).resolve()
    with p.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    rows, warnings, buckets, titles, prefix, plain, repeated = _partition(str(p), digest)
    wanted = set(episodes) if episodes is not None else None
    selected = [ep for ep in sorted(buckets) if (wanted is None or ep in wanted)
                and (start_episode is None or ep >= start_episode) and (end_episode is None or ep <= end_episode)]
    with closing(ReviewStore(review_dir)) if review_dir else nullcontext(None) as store:
        items = {}
        for ep in selected:
            def parse(number=ep):
                return _classify_episode(number, titles[number], buckets[number], plain_script=plain)
            items[ep] = store.episode(digest, ep, parse) if store else parse()
    counts = Counter(r.language for item in items.values() for r in item.passages if r.status == "dialogue")
    fmt = "bilingual" if counts["en"] and counts["zh"] else "english" if counts["en"] else "domestic"
    auto_en = counts["en"] and (not counts["zh"] or counts["en"] >= max(2, counts["zh"] * .25))
    lang = language if language in {"en", "zh"} else ("en" if auto_en else "zh")
    preamble = [Passage(r.number, r.number, r.text, "review", text=r.text, reason="首个集标题前的材料") for r in prefix if r.text.strip()]
    if preamble and min(buckets) in items:
        items[min(buckets)].passages[0:0] = preamble
    if review_dir:
        with closing(ReviewStore(review_dir)) as store:
            for item in items.values():
                store.apply(digest, item, lang)
    notices = list(warnings)
    for ep, item in items.items():
        item.select(lang, excluded_voices)
        pending_count = item.statistics()["review"]
        if pending_count:
            item.warnings.append(f"第{ep}集有 {pending_count} 处待检查，可按原文位置复核。")
        if not item.lines:
            item.warnings.append(f"第{ep}集所选语言的对白为空，请核对原文。")
        if lang == "en" and fmt == "bilingual":
            pending = None
            for r in item.passages:
                if r.status == "dialogue":
                    if r.language == "zh" and pending:
                        item.warnings.append(f"第{ep}集原文第 {pending.start} 行疑似缺少英文译文。")
                    pending = r if r.language == "zh" else None
            if pending:
                item.warnings.append(f"第{ep}集原文第 {pending.start} 行疑似缺少英文译文。")
        notices.extend(item.warnings)
    if not rows or not any(r.text.strip() for r in rows):
        notices.append("剧本正文为空。")
    if preamble:
        notices.append(f"首个集标题前有 {len(preamble)} 行材料，可在原文对照中检查。")
    return ScriptExtractionResult(str(p), fmt, lang, sorted(buckets), items, notices, rows, preamble, digest, sorted(repeated))



def export_extracted_episodes(
    result: ScriptExtractionResult,
    output_dir: str | Path,
    *,
    for_matching: bool = False,
) -> dict[int, Path]:
    """Write extracted episodes as UTF-8 LF `第{ep}集.md` files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[int, Path] = {}
    for ep, item in sorted(result.episodes.items()):
        if not item.lines and not (for_matching and item.comments):
            continue
        target = out / f"第{ep}集.md"
        if for_matching and item.comments:
            # Pairing must not replace a plain transcript or an earlier reviewed
            # version. The source and the exact selected lines define the copy.
            key = hashlib.sha256((result.fingerprint + item.matching_text).encode("utf8")).hexdigest()[:20]
            target = out / key / target.name
        if target.resolve() == Path(result.source_path).resolve():
            raise ValueError("导出位置与原始剧本相同，请选择其他目录。")
        content = (item.matching_text if for_matching else item.markdown_text).encode("utf-8")
        if not target.is_file() or target.read_bytes() != content:
            atomic_bytes(target, content)
        written[ep] = target
    return written

def prepare_project_scripts(masters, episodes, language, excluded_voices, review_dir, output_dir):
    """Resolve one unambiguous source per episode before writing automatic bindings."""
    from dataclasses import replace
    matches, notices, files = {}, [], []
    for master in masters:
        try:
            result = extract_script_episodes(master, language=language, episodes=episodes,
                                            review_dir=review_dir, excluded_voices=excluded_voices)
            for ep in result.episodes:
                matches.setdefault(ep, []).append(result)
            notices.extend(result.warnings[:8])
        except Exception as exc:
            notices.append(f"自动拆集失败 · {Path(master).name} · {exc}")
    for ep, options in matches.items():
        if len(options) != 1:
            notices.append(f"第 {ep} 集在多份剧本中出现，请手动指定文稿。")
            continue
        result = options[0]
        if ep in result.ambiguous_episodes:
            notices.append(f"第 {ep} 集在同一剧本内出现重复标题，请在原文对照中核对版本后绑定。")
            continue
        item = result.episodes[ep]
        # Manual review or a source revision produces a new automatic binding;
        # existing queued episodes retain the exact document they were assigned.
        key = hashlib.sha256((result.fingerprint + item.markdown_text).encode("utf8")).hexdigest()[:20]
        single = replace(result, episodes={ep: item})
        folder = output_dir if item.comments else output_dir / key
        files.extend(str(path) for path in export_extracted_episodes(single, folder, for_matching=True).values())
    return files, notices
