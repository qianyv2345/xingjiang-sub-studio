"""Delivery checks independent of ASR and segmentation, run on the written artifacts."""

from pathlib import Path
import soundfile as sf

from drama_studio.nlp.srt_io import load_srt
from drama_studio.media.ffmpeg_wrapper import probe_media


def inspect_source_audio(signal, sample_rate, vad_spans, report):
    import numpy as np
    from drama_studio.models import AnomalyItem, AnomalySeverity, AnomalyType

    data = np.asarray(signal)
    if data.ndim == 1:
        data = data[:, None]
    issues = []
    last = {}
    for offset in range(0, len(data), sample_rate):
        chunk = data[max(0, offset - 2) : offset + sample_rate]
        if len(chunk) < 3:
            continue
        full = np.abs(chunk) >= 0.999
        clipped = np.any(full[2:] & full[1:-1] & full[:-2], axis=1)
        jump = chunk[1:-1] - (chunk[:-2] + chunk[2:]) * 0.5
        impulse = np.any(
            (np.abs(jump) > 0.65) & (np.abs(chunk[:-2] - chunk[2:]) < 0.12), axis=1
        )
        for mask, typ, message in (
            (
                clipped,
                AnomalyType.AUDIO_CLIPPING,
                "源音频同声道连续采样达到数字满刻度附近，疑似削波。",
            ),
            (
                impulse,
                AnomalyType.AUDIO_TRANSIENT,
                "源音频出现孤立的高幅瞬态，可能为爆音或原有音效。",
            ),
        ):
            if (
                mask.any()
                and offset - last.get(typ, -5 * sample_rate) >= 5 * sample_rate
            ):
                frame = max(0, offset - 2) + int(mask.argmax()) + 1
                ms = round(frame * 1000 / sample_rate)
                issues.append(
                    AnomalyItem(
                        typ,
                        AnomalySeverity.WARNING,
                        ms,
                        min(report.duration_ms, ms + 100),
                        None,
                        message,
                        "跳到对应位置对比试听原声与处理声。",
                    )
                )
                last[typ] = offset
    if vad_spans and report.after_lufs < -32:
        issues.append(
            AnomalyItem(
                AnomalyType.AUDIO_LOW,
                AnomalySeverity.WARNING,
                0,
                report.duration_ms,
                None,
                f"检测到语音区间，处理后整集响度仍为 {report.after_lufs:.1f} LUFS。",
                "请核对所选音轨、轻声表演和响度模板。",
            )
        )
    return issues


def verify_delivery(result, exported, config):
    issues = []

    def issue(level, code, message, ms=0):
        issues.append(
            {"level": level, "code": code, "message": message, "start_ms": ms}
        )

    duration = result.media_info.duration_ms
    if not result.text_integrity_ok:
        issue("block", "text_integrity", "排版后的对白与输入对白序列不一致")
    if not result.sync_verified:
        issue("block", "duration", "输出音频未通过同步检查")
    for key, requested in (
        ("srt", config.export_srt),
        ("wav", config.export_wav),
        ("mp4", config.export_muxed_mp4),
    ):
        if not requested:
            continue
        path = Path(exported.get(key, ""))
        if not path.is_file() or not path.stat().st_size:
            issue("block", "missing_" + key, f"缺少请求的 {key.upper()} 文件")
            continue
        try:
            if key == "wav":
                with sf.SoundFile(path) as stream:
                    if (
                        abs(stream.frames / stream.samplerate * 1000 - duration) > 2
                        or stream.samplerate != config.wav_sample_rate
                    ):
                        issue(
                            "block", "wav_duration", "WAV 长度或采样率与视频时基不一致"
                        )
                    stream.seek(max(0, stream.frames - 1))
                    if not len(stream.read(1)):
                        issue("block", "wav_truncated", "WAV 尾部不可读")
            elif key == "srt":
                import re

                stamp = r"(\d{2,}):([0-5]\d):([0-5]\d),(\d{3})"
                rows = path.read_text(encoding="utf-8-sig").splitlines()
                clocks = [
                    re.fullmatch(stamp + r" --> " + stamp, line)
                    for line in rows
                    if " --> " in line
                ]

                def ms(fields):
                    h, m, s, millis = map(int, fields)
                    return ((h * 60 + m) * 60 + s) * 1000 + millis

                if len(clocks) != len(result.processed_cues) or any(
                    match is None or ms(match.groups()[:4]) >= ms(match.groups()[4:])
                    for match in clocks
                ):
                    issue("block", "srt_clock", "SRT 中存在无效时间码或缺失时间行")
                cues = load_srt(path)
                if not cues or len(cues) != len(result.processed_cues):
                    issue("block", "cue_count", "导出 SRT 的条数与编辑结果不一致")
                prev = 0
                for i, cue in enumerate(cues):
                    if (
                        cue.start_ms < prev
                        or cue.end_ms <= cue.start_ms
                        or cue.end_ms > duration + 1
                    ):
                        issue(
                            "block",
                            "srt_bounds",
                            f"第 {i + 1} 条时间冲突或越界",
                            cue.start_ms,
                        )
                    if (
                        i < len(result.processed_cues)
                        and cue.raw_text.strip()
                        != result.processed_cues[i].effective_text.strip()
                    ):
                        issue(
                            "block",
                            "srt_text",
                            f"第 {i + 1} 条导出文字与编辑结果不同",
                            cue.start_ms,
                        )
                    if i < len(result.processed_cues):
                        intended = result.processed_cues[i]
                        change_ms = max(
                            abs(cue.start_ms - intended.start_ms),
                            abs(cue.end_ms - intended.end_ms),
                        )
                        if change_ms:
                            frame_ms = 1000 / max(1, result.media_info.fps or 25)
                            level = "auto_fix" if change_ms <= frame_ms else "review"
                            issue(
                                level,
                                "srt_spacing",
                                f"第 {i + 1} 条为满足导出时间间隔调整了 {change_ms} ms。",
                                cue.start_ms,
                            )
                    prev = cue.end_ms
            else:
                info = probe_media(path)
                if (
                    info.audio_tracks
                    and abs(
                        info.audio_tracks[0].start_time_ms - info.video_start_time_ms
                    )
                    > 30
                ):
                    issue("block", "mux_origin", "合成文件的音视频首帧时基不一致")

                if (
                    not info.audio_tracks
                    or abs(info.duration_ms - duration) > 100
                    or not info.width
                ):
                    issue("block", "mux_stream", "封装输出缺失媒体流或长度异常")
        except (OSError, ValueError, RuntimeError) as exc:
            issue("block", key + "_unreadable", str(exc))
    for a in result.anomalies:
        issue(
            "review" if a.severity.value != "info" else "info",
            a.anomaly_type.value,
            a.message,
            a.start_ms,
        )
    return {
        "status": "blocked"
        if any(i["level"] == "block" for i in issues)
        else "review"
        if any(i["level"] == "review" for i in issues)
        else "pass",
        "issues": issues,
    }


def workbench_issues(result):
    """Show file checks alongside cue/model findings without duplicating report entries."""
    from drama_studio.models import AnomalyItem, AnomalySeverity, AnomalyType

    report = getattr(result, "script_match_report", {}) or {}
    covered = {
        (r["start_ms"], r["end_ms"])
        for r in report.get("differences", ())
        if r.get("action") == "captioned"
    }
    rows = [a for a in result.anomalies if not (
        a.anomaly_type == AnomalyType.SCRIPT_EXTRA_AUDIO and (a.start_ms, a.end_ms) in covered
    )]
    for item in result.delivery_qc.get("issues", []):
        if item["level"] != "block" and item["code"] != "srt_spacing":
            continue
        severity = {
            "block": AnomalySeverity.ERROR,
            "review": AnomalySeverity.WARNING,
        }.get(item["level"], AnomalySeverity.INFO)
        start = item.get("start_ms", 0)
        rows.append(
            AnomalyItem(
                AnomalyType.DELIVERY_ISSUE,
                severity,
                start,
                start,
                None,
                item["message"],
                "更正后重新导出并检查交付文件。",
            )
        )
    return rows
