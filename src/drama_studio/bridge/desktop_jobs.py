"""Create a deterministic background job from one desktop task, without Qt dependencies."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from drama_studio.bridge.xiaolu_bridge import resolve_output_directory
from drama_studio.cache import compute_media_fingerprint, compute_file_hash
from drama_studio.media.pairing import extract_episode_number
from drama_studio.models import EpisodeTask, ProjectConfig, SubtitleTemplate


def build_desktop_job(
    task: EpisodeTask, proj: ProjectConfig, template: SubtitleTemplate, *, store=None
) -> dict:
    ep = extract_episode_number(Path(task.video_path).stem)
    if ep is None:
        raise ValueError(f"{Path(task.video_path).name} 缺少可验证集号")
    tpl = template
    if not proj.batch_use_unified_template:
        if task.template_override:
            tpl = task.template_override
        elif template.is_builtin and task.media_info:
            aspect = "16:9" if task.media_info.width >= task.media_info.height else "9:16"
            if aspect != template.aspect_preset:
                tpl = (store.for_language(proj, template.language, aspect) if store
                       else SubtitleTemplate.for_layout(template.language, aspect))
    audio = (task.audio_config_override or proj.audio_config).to_dict()

    audio["gain_ranges"] = [asdict(r) for r in task.gain_ranges]
    if task.local_manual_points is not None:
        audio["manual_points"] = [asdict(p) for p in task.local_manual_points]
    output = proj.export_config.output_dir or str(
        Path(task.video_path).parent / "智能修正输出"
    )
    body = {
        "protocol": 2,
        "project_id": proj.project_id,
        "project_name": proj.project_name,
        "resolve_project_id": proj.resolve_project_id,
        "episode": ep,
        "timeline_id": task.episode_label,
        "video": str(Path(task.video_path).resolve()),
        "mode": task.task_mode,
        "language": task.language_override
        if task.language_override != "auto"
        else proj.alignment_config.language,
        "script": task.script_path,
        "srt": task.srt_path,
        "audio_track": task.selected_audio_index,
        "output_dir": str(
            resolve_output_directory(Path(output).resolve(), proj.resolve_project_id)
        ),
        "subtitle_template": tpl.to_dict(),
        "audio_template": audio,
        "alignment": asdict(proj.alignment_config),
        "export": asdict(proj.export_config),
    }
    fingerprint = [
        compute_media_fingerprint(task.video_path),
        compute_file_hash(task.script_path),
        compute_file_hash(task.srt_path),
    ]
    slug = hashlib.sha256(
        json.dumps([body, fingerprint], ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()[:12]
    body["job_id"] = f"ep{ep}-{slug}"
    return body
