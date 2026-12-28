"""Batch import and automatic video + SRT pairing utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import uuid

from drama_studio.media.ffmpeg_wrapper import SUPPORTED_SUBTITLE_EXTS, SUPPORTED_VIDEO_EXTS
from drama_studio.models import EpisodeTask

SUPPORTED_SCRIPT_EXTS = {".md", ".txt"}
MASTER_SCRIPT_EXTS = {".docx"}
_IGNORED_SCRIPT_STEMS = {"readme", "index", "summary", "notes", "changelog", "license"}

_EPISODE_NUM_PATTERNS = [
    re.compile(r"第\s*(\d+)\s*[集话回期]"),
    re.compile(r"(\d+)\s*[集话回期]"),
    re.compile(r"(?:^|[^A-Za-z0-9])(?:episode|ep)[_\-\s]*(\d+)(?!\d)", re.IGNORECASE),
    re.compile(r"(?:^|[^A-Za-z0-9])(?:s\d+[_\-\s]*)?e[_\-\s]*(\d+)(?=[^A-Za-z0-9]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[_\-\s])(\d{1,4})(?:[_\-\s]|$)"),
]

_NOISE_SUFFIXES = [
    "粗剪", "精剪", "成片", "原片", "视频", "字幕", "剪映", "导出版",
    "台词提取", "台词稿", "台词", "文稿", "剧本", "final", "rough", "sub", "srt",
]


def extract_episode_number(stem: str) -> int | None:
    """Extract numeric episode index if present in filename stem."""
    for pat in _EPISODE_NUM_PATTERNS:
        m = pat.search(stem)
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                pass
    return None


def format_episode_label(stem: str, fallback_idx: int) -> str:
    """Build clean display label such as '第01集'."""
    ep_num = extract_episode_number(stem)
    if ep_num is not None:
        return f"第{ep_num:02d}集"
    cleaned = stem.strip()
    return cleaned if cleaned else f"第{fallback_idx:02d}集"


def normalize_match_key(stem: str) -> str:
    """Normalize a filename stem for fuzzy video <-> SRT pairing."""
    key = stem.lower()
    for word in _NOISE_SUFFIXES:
        key = re.sub(re.escape(word), "", key, flags=re.IGNORECASE)
    key = re.sub(r"[\s_\-\.\(\)\[\]【】]+", "", key)
    return key


def _is_valid_script_file(path: Path) -> bool:
    """Return True if path looks like an episode dialogue script (.md/.txt), skipping repo docs/readme."""
    if path.suffix.lower() not in SUPPORTED_SCRIPT_EXTS:
        return False
    stem_lower = path.stem.lower().strip()
    if not stem_lower or stem_lower.startswith((".", "~$")):
        return False
    if stem_lower in _IGNORED_SCRIPT_STEMS:
        return False
    return True


def _dedup_paths(items: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    uniq: list[Path] = []
    for item in items:
        rp = item.resolve()
        if rp not in seen:
            seen.add(rp)
            uniq.append(item)
    return uniq


def _scan_dropped_paths(paths: list[str | Path]) -> tuple[list[Path], list[Path], list[Path]]:
    """Collect deduplicated video, SRT, and dialogue script paths from files/folders."""
    videos: list[Path] = []
    srts: list[Path] = []
    scripts: list[Path] = []

    def _classify_file(f: Path) -> None:
        ext = f.suffix.lower()
        if ext in SUPPORTED_VIDEO_EXTS:
            videos.append(f)
        elif ext in SUPPORTED_SUBTITLE_EXTS:
            srts.append(f)
        elif _is_valid_script_file(f):
            scripts.append(f)

    for p_raw in paths:
        p = Path(p_raw)
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if not child.is_file():
                    continue
                if any(part.startswith(".") or part == "智能修正输出" for part in child.relative_to(p).parts[:-1]):
                    continue
                _classify_file(child)
        elif p.is_file():
            _classify_file(p)

    return _dedup_paths(videos), _dedup_paths(srts), _dedup_paths(scripts)


def episode_conflict(video: str | Path, sidecar: str | Path) -> bool:
    """A single file or a selected queue row is never evidence against two explicit numbers."""
    video_no = extract_episode_number(Path(video).stem)
    sidecar_no = extract_episode_number(Path(sidecar).stem)
    return video_no is not None and sidecar_no is not None and video_no != sidecar_no


def _match_rank(task: EpisodeTask, candidate: Path, *, single: bool) -> int:
    video = Path(task.video_path)
    if episode_conflict(video, candidate):
        return 0
    same_dir = video.parent == candidate.parent
    if video.stem.casefold() == candidate.stem.casefold():
        return 8 if same_dir else 7
    key = normalize_match_key(video.stem)
    if key and key == normalize_match_key(candidate.stem):
        return 6 if same_dir else 5
    number = extract_episode_number(video.stem)
    if number is None:
        number = extract_episode_number(task.episode_label)
    other = extract_episode_number(candidate.stem)
    if number is not None and other is not None:
        return (4 if same_dir else 3) if number == other else 0
    if candidate.suffix.lower() in SUPPORTED_SCRIPT_EXTS and task.srt_path:
        if Path(task.srt_path).stem.casefold() == candidate.stem.casefold():
            return 2
    return 1 if single else 0


def _unique_matches(tasks: list[EpisodeTask], paths: list[Path]) -> dict[str, Path]:
    """Match both sides at their strongest rank, leaving ambiguous takes for manual binding."""
    if not paths or not tasks:
        return {}
    ranks: dict[int, list[tuple[str, Path]]] = {}
    single = len(tasks) == len(paths) == 1
    for task in tasks:
        for path in paths:
            rank = _match_rank(task, path, single=single)
            if rank:
                ranks.setdefault(rank, []).append((task.task_id, path))

    matches: dict[str, Path] = {}
    reserved_ids: set[str] = set()
    reserved_paths: set[Path] = set()
    for rank in sorted(ranks, reverse=True):
        by_task: dict[str, list[Path]] = {}
        by_path: dict[Path, list[str]] = {}
        for tid, path in ranks[rank]:
            if tid in reserved_ids or path in reserved_paths:
                continue
            by_task.setdefault(tid, []).append(path)
            by_path.setdefault(path, []).append(tid)
        for tid, options in by_task.items():
            if len(options) == 1 and len(by_path[options[0]]) == 1:
                matches[tid] = options[0]
        # A tie must not turn into a weaker match later in the same drop.
        reserved_ids.update(by_task)
        reserved_paths.update(by_path)
    return matches


@dataclass
class MediaImport:
    video_count: int
    added: list[EpisodeTask]
    changed: set[str]
    unmatched_srts: list[Path]
    unmatched_scripts: list[Path]
    subtitle_count: int
    script_count: int


def import_media(tasks: list[EpisodeTask], paths: list[str | Path]) -> MediaImport:
    """Apply a single scan to the whole queue, independent of selection and drop order."""
    videos, srts, scripts = _scan_dropped_paths(paths)
    existing = {Path(t.video_path).resolve() for t in tasks}
    added = [
        EpisodeTask(uuid.uuid4().hex[:10], format_episode_label(v.stem, idx), str(v))
        for idx, v in enumerate(videos, start=1)
        if v.resolve() not in existing
    ]
    added.sort(key=lambda t: (
        extract_episode_number(Path(t.video_path).stem) is None,
        extract_episode_number(Path(t.video_path).stem) or 0,
        t.episode_label,
    ))
    tasks.extend(added)
    if added:
        disambiguate_episode_labels(tasks)
    changed: set[str] = set()
    explicit = {Path(p).resolve() for p in paths if Path(p).is_file()}

    def bind(candidates: list[Path], attribute: str) -> tuple[list[Path], int]:
        matches = _unique_matches(tasks, candidates)
        used: set[Path] = set()
        for task in tasks:
            match = matches.get(task.task_id)
            if match is None:
                continue
            previous = getattr(task, attribute)
            if previous and Path(previous).resolve() != match.resolve():
                # Folder rescans must not replace a deliberate selection with another take.
                if match.resolve() not in explicit and not episode_conflict(task.video_path, previous):
                    continue
            used.add(match)
            if previous != str(match):
                setattr(task, attribute, str(match))
                changed.add(task.task_id)
                if attribute == "srt_path":
                    task.confirmed_srt_path = ""
                else:
                    task.confirmed_script_path = ""
        return [p for p in candidates if p not in used], len(used)

    unmatched_srts, srt_count = bind(srts, "srt_path")
    unmatched_scripts, script_count = bind(scripts, "script_path")
    changed.difference_update(t.task_id for t in added)
    return MediaImport(len(videos), added, changed, unmatched_srts, unmatched_scripts, srt_count, script_count)


def assign_script_files_to_tasks(tasks: list[EpisodeTask], paths: list[str | Path]) -> int:
    """Bind script-only drops and automatically extracted project scripts with the same rules."""
    _, _, scripts = _scan_dropped_paths(paths)
    matches = _unique_matches(tasks, scripts)
    for task in tasks:
        if task.task_id in matches:
            task.script_path = str(matches[task.task_id])
            task.confirmed_script_path = ""
    return len(matches)


def pair_media_files(paths: list[str | Path]) -> tuple[list[EpisodeTask], list[str]]:
    """Pair a new batch using the same matcher as late-added subtitles and scripts."""
    tasks: list[EpisodeTask] = []
    result = import_media(tasks, paths)
    return tasks, [str(p) for p in result.unmatched_srts]


def disambiguate_episode_labels(tasks: list[EpisodeTask]) -> None:
    """Ensure every task in a batch has a unique `episode_label` so exports never collide."""
    counts: dict[str, int] = {}
    for t in tasks:
        counts[t.episode_label] = counts.get(t.episode_label, 0) + 1
    if all(v <= 1 for v in counts.values()):
        return

    used: set[str] = set()
    for t in tasks:
        lbl = t.episode_label
        if counts.get(lbl, 0) <= 1 and lbl not in used:
            used.add(lbl)
            continue
        stem = Path(t.video_path).stem
        parent_name = Path(t.video_path).parent.name
        candidate = f"{lbl}_{stem}" if stem and stem != lbl else f"{lbl}_{parent_name}"
        if not candidate or candidate in used:
            idx = 2
            while f"{lbl}_{idx}" in used:
                idx += 1
            candidate = f"{lbl}_{idx}"
        t.episode_label = candidate
        used.add(candidate)


def plan_script_batch(tasks: list[EpisodeTask], episode_dir: Path) -> tuple[dict[str, str], list[str]]:
    """Resolve a deliberate switch to scripts without changing any live bindings.

    Only use an unambiguous episode file from this project's top level. Its
    subdirectories can contain old revisions and alternative extractions.
    """
    bound: dict[str, str] = {}
    missing: list[str] = []
    unbound = [t for t in tasks if not t.script_path]
    files = [
        p for p in episode_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".md", ".txt"}
        and extract_episode_number(p.stem) is not None
    ] if unbound and episode_dir.is_dir() else []
    matches = _unique_matches(unbound, files)
    for task in tasks:
        path = Path(task.script_path) if task.script_path else matches.get(task.task_id)
        if path and not task.script_path:
            # A generated row number or an unmatched single file is not proof of identity.
            number = extract_episode_number(Path(task.video_path).stem)
            if number is None or number != extract_episode_number(path.stem):
                path = None
        if (not path or not path.is_file()
                or (episode_conflict(task.video_path, path)
                    and task.confirmed_script_path != str(path))):
            missing.append(task.episode_label)
            continue
        bound[task.task_id] = str(path)
    return bound, missing
