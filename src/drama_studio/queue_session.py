"""Restorable desktop import queue. Stage artifacts remain in the normal pipeline cache."""

import json
from dataclasses import asdict
from pathlib import Path

from drama_studio.models import (
    AudioLevelingConfig,
    EpisodeTask,
    GainRange,
    ManualGainPoint,
    SubtitleTemplate,
)
from drama_studio.storage import write_json


def save_session(base, project_id, tasks, current):
    rows = []
    for task in tasks:
        row = {
            key: getattr(task, key)
            for key in (
                "task_id",
                "episode_label",
                "video_path",
                "srt_path",
                "script_path",
                "task_mode",
                "language_override",
                "selected_audio_index",
                "status",
                "progress",
                "status_message",
                "error_message",
            )
        }
        row.update(
            local_manual_points=(
                [asdict(p) for p in task.local_manual_points]
                if task.local_manual_points is not None
                else None
            ),
            gain_ranges=[asdict(r) for r in task.gain_ranges],
            template_override=task.template_override.to_dict()
            if task.template_override
            else None,
            audio_config_override=task.audio_config_override.to_dict()
            if task.audio_config_override
            else None,
        )
        rows.append(row)
    write_json(
        Path(base) / "sessions" / (project_id + ".json"),
        {"version": 1, "tasks": rows, "current": current},
    )


def load_session(base, project_id):
    path = Path(base) / "sessions" / (project_id + ".json")
    if not path.exists():
        return [], ""
    doc = json.loads(path.read_text(encoding="utf8"))
    if doc.get("version") != 1 or not isinstance(doc.get("tasks"), list):
        raise ValueError("无法读取此版本的工作队列")
    tasks = []
    for row in doc["tasks"]:
        row = dict(row)
        if row.get("local_manual_points") is not None:
            row["local_manual_points"] = [
                ManualGainPoint(**p) for p in row["local_manual_points"]
            ]
        row["gain_ranges"] = [GainRange(**r) for r in row.get("gain_ranges", [])]
        if row.get("template_override"):
            row["template_override"] = SubtitleTemplate.from_dict(
                row["template_override"]
            )
        if row.get("audio_config_override"):
            row["audio_config_override"] = AudioLevelingConfig.from_dict(
                row["audio_config_override"]
            )
        if row.get("status") == "running":
            row.update(
                status="pending",
                progress=0,
                status_message="上次处理中断，可复用阶段缓存",
            )
        tasks.append(EpisodeTask(**row))
    return tasks, doc.get("current", "")


def result_directory(base, project_id, task_id):
    import hashlib

    key = hashlib.sha256((project_id + "\0" + task_id).encode("utf8")).hexdigest()
    return Path(base) / "sessions" / "edits" / key


def _task_inputs(task):
    from drama_studio.cache import compute_file_hash, compute_media_fingerprint

    return [
        str(Path(task.video_path).resolve()),
        compute_media_fingerprint(task.video_path),
        compute_file_hash(task.script_path),
        compute_file_hash(task.srt_path),
        task.selected_audio_index,
    ]


def save_edit_state(base, project, task, result):
    data = asdict(result)
    # Enums used here derive from str; all payloads remain plain, reviewable JSON.
    write_json(
        result_directory(base, project, task.task_id) / "edit.json",
        {"version": 1, "inputs": _task_inputs(task), "data": data},
    )


def load_edit_state(base, project, task):
    from drama_studio.cache import _cue_from_dict, _anomaly_from_dict
    from drama_studio.models import (
        AudioAnalysisReport,
        AudioTrackInfo,
        MediaInfo,
        Orientation,
        PipelineResult,
    )

    path = result_directory(base, project, task.task_id) / "edit.json"
    if not path.is_file() or not Path(task.video_path).is_file():
        return None
    doc = json.loads(path.read_text(encoding="utf8"))
    if doc.get("version") != 1 or doc.get("inputs") != _task_inputs(task):
        return None
    data = doc["data"]
    media = data["media_info"]
    media["orientation"] = Orientation(media["orientation"])
    media["audio_tracks"] = [AudioTrackInfo(**track) for track in media["audio_tracks"]]
    data["media_info"] = MediaInfo(**media)
    data["audio_report"] = AudioAnalysisReport(**data["audio_report"])
    data["anomalies"] = [_anomaly_from_dict(r) for r in data["anomalies"]]
    for name in ("raw_cues", "processed_cues"):
        data[name] = [_cue_from_dict(r) for r in data[name]]
    data["vad_spans_ms"] = [tuple(r) for r in data["vad_spans_ms"]]
    return PipelineResult(**data)
