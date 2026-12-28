"""Episode input identity and lightweight checks shared by GUI and unattended jobs."""

from __future__ import annotations

import hashlib
from pathlib import Path

from drama_studio.media.pairing import episode_conflict
from drama_studio.models import EpisodeTask, SubtitleCue, TaskMode
from drama_studio.nlp.srt_io import load_srt


def source_stamp(task: EpisodeTask) -> str:
    """Detect replacement in place without reading video/audio data on the UI thread."""
    digest = hashlib.sha256()
    for value in (task.video_path, task.srt_path, task.script_path):
        path = Path(value)
        try:
            stat = path.stat() if value else None
        except OSError:
            stat = None
        identity = (value, stat.st_size, stat.st_mtime_ns) if stat else (value, None)
        digest.update(repr(identity).encode("utf-8"))
    return digest.hexdigest()[:24]


def check_episode_inputs(task: EpisodeTask, duration_ms: int) -> list[SubtitleCue]:
    """Reject incompatible sources before audio extraction, inference or export."""
    mode = task.resolve_effective_mode()
    if mode == TaskMode.SCRIPT_MATCH:
        if not task.script_path or not Path(task.script_path).is_file():
            raise ValueError("文稿匹配缺少有效文稿，请重新绑定本集文稿。")
        script = Path(task.script_path)
        if (
            script.suffix.lower() in {".md", ".txt"}
            and episode_conflict(task.video_path, script)
            and task.confirmed_script_path != task.script_path
        ):
            raise ValueError(
                f"集号不一致：{Path(task.video_path).name} 配到了 {script.name}。"
                "请重新绑定本集文稿，或手动确认使用这份文稿。"
            )
    if mode != TaskMode.SRT_FIX:
        return []
    srt = Path(task.srt_path)
    if not task.srt_path or not srt.is_file():
        raise ValueError(f"找不到字幕文件 {srt.name}，请重新绑定本集 SRT。")
    if (
        episode_conflict(task.video_path, srt)
        and task.confirmed_srt_path != task.srt_path
    ):
        raise ValueError(
            f"集号不一致：{Path(task.video_path).name} 配到了 {srt.name}。"
            "请拖入同集字幕，或通过「绑定/切换 SRT」确认。"
        )
    cues = load_srt(srt)
    if not cues:
        raise ValueError(f"{srt.name} 没有可读取的字幕，请核对文件格式和时间码。")
    # Even the full global offset search (6 s + a 200 ms fine pass) cannot
    # bring these cues back inside the video. Small end rounding is normal.
    if duration_ms > 0 and any(c.start_ms >= duration_ms + 6200 for c in cues):
        tail_ms = max(c.end_ms for c in cues)
        raise ValueError(
            f"{srt.name} 的末条字幕超出视频 {(tail_ms - duration_ms) / 1000:.1f} 秒，"
            "请核对集号和粗剪版本。"
        )
    return cues
