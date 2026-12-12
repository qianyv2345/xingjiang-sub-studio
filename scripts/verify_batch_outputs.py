"""Verify local batch deliveries against the original queue, without running inference."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from statistics import median

import soundfile as sf

from drama_studio.cache import compute_media_fingerprint
from drama_studio.nlp.srt_io import load_srt
from drama_studio.storage import write_json


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(directory):
    directory = directory.resolve()
    db_path = directory / "state" / "jobs.sqlite3"
    progress = json.loads((directory / "progress.json").read_text(encoding="utf8"))
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            "SELECT id,body,inputs,state,result FROM jobs ORDER BY id"
        ).fetchall()
    findings = []
    counts = {
        name: Counter()
        for name in ("language", "mode", "project", "qc", "issues", "files")
    }
    seen = set()
    cues = total_duration = output_size = 0
    max_sync_ms = 0.0
    peak_vram = 0
    completed = 0
    for job_id, body, inputs, state, result in rows:
        if state != "done":
            findings.append([job_id, state])
            continue
        request, submitted, result = map(json.loads, (body, inputs, result))
        try:
            for key, expected in submitted.items():
                source = Path(request[key])
                actual = (
                    compute_media_fingerprint(source)
                    if key == "video"
                    else digest(source)
                )
                if actual != expected:
                    raise ValueError(f"{key} 输入发生变化")
            delivery = Path(request["output_dir"]) / job_id
            package = json.loads((delivery / "result.json").read_text(encoding="utf8"))
            if any(
                package[k] != result[k]
                for k in ("job_id", "binding", "files", "sha256", "qc")
            ):
                raise ValueError("磁盘交付清单与任务记录不一致")
            files = {key: Path(name).resolve() for key, name in result["files"].items()}
            if set(files) != set(result["sha256"]):
                raise ValueError("交付文件与摘要清单不一致")
            for key, path in files.items():
                if (
                    path.parent != delivery.resolve()
                    or digest(path) != result["sha256"][key]
                ):
                    raise ValueError(f"{key} 交付位置或 SHA-256 不匹配")
            report = json.loads(files["report"].read_text(encoding="utf8"))
            if (
                Path(report["source_video"]).resolve()
                != Path(request["video"]).resolve()
            ):
                raise ValueError("交付报告对应其他输入")
            if any(
                request[k] != result[k]
                for k in ("episode", "project_id", "timeline_id")
            ):
                raise ValueError("集数或项目时间线不匹配")
            if (
                not report["sync_check"]["sync_verified"]
                or not report["alignment"]["text_integrity_ok"]
            ):
                raise ValueError("报告记录了音画同步或文字顺序错误")
            duration = report["video_info"]["duration_ms"]
            if "wav" in files:
                wave = sf.info(files["wav"])
                difference = abs(wave.frames / wave.samplerate * 1000 - duration)
                if difference > 2:
                    raise ValueError(f"WAV 与视频长度差为 {difference:.3f} ms")
                max_sync_ms = max(max_sync_ms, difference)
            if "srt" in files:
                captured = load_srt(files["srt"])
                if len(captured) != len(report["cues"]):
                    raise ValueError("SRT 与报告的字幕条数不一致")
                cues += len(captured)
            counts["language"][request.get("language", "auto")] += 1
            counts["mode"][report["workflow"]["task_mode_used"]] += 1
            counts["project"][request["project_id"]] += 1
            counts["qc"][result["qc"]["status"]] += 1
            counts["issues"].update(item["level"] for item in result["qc"]["issues"])
            counts["files"].update(files.keys())
            total_duration += duration
            output_size += sum(
                path.stat().st_size
                for path in [*files.values(), delivery / "result.json"]
            )
            peak_vram = max(
                peak_vram, report["resource_usage"].get("vram_peak_allocated_mb", 0)
            )
            seen.add((request["project_id"], submitted["video"]))
            completed += 1
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            findings.append([job_id, str(exc)])
    times = [
        r["seconds"]
        for r in progress["jobs"]
        if isinstance(r.get("seconds"), (int, float))
    ]
    rss = [
        r["rss_mib"]
        for r in progress["jobs"]
        if isinstance(r.get("rss_mib"), (int, float))
    ]
    return {
        "jobs": len(rows),
        "verified": completed,
        "distinct_sources": len(seen),
        "counts": counts,
        "srt_cues": cues,
        "duration_ms": total_duration,
        "max_wav_length_difference_ms": round(max_sync_ms, 3),
        "queue_elapsed_s": progress["elapsed_seconds"],
        "job_seconds_min_median_max": [min(times), median(times), max(times)]
        if times
        else [],
        "jobs_with_stage_hits": sum(bool(r["cache_hits"]) for r in progress["jobs"]),
        "rss_mib_min_max_last": [min(rss), max(rss), rss[-1]] if rss else [],
        "process_peak_pytorch_vram_mib": peak_vram,
        "published_mib": round(output_size / 1024**2, 1),
        "findings": findings,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    metrics = verify(args.directory)
    write_json(args.out, metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    raise SystemExit(int(bool(metrics["findings"]) or not metrics["jobs"]))
