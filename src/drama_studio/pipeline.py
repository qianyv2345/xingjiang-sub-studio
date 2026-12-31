"""Unified three-stage episode pipeline with deterministic stage caching and step-level re-execution."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
import threading
import time
from typing import Callable, Literal

import soundfile as sf

from drama_studio.align.asr_engine import review_speech_windows, run_asr_transcription, select_asr_model_id
from drama_studio.align.base import ASRSegment
from drama_studio.align.script_projection import project_script_timeline
from drama_studio.align.engine import (
    AlignmentEngineResult,
    ForcedAlignmentStageResult,
    run_forced_alignment_only,
    segment_aligned_windows_to_cues,
)
from drama_studio.align.runtime import MODEL_POOL, snapshot_resource_usage
from drama_studio.audio.leveler import LevelingOutput, process_voice_leveling
from drama_studio.audio.vad import detect_speech_segments, to_16k_mono
from drama_studio.cache import (
    atomic_replace_file,
    atomic_write_json,
    compute_file_hash,
    compute_media_fingerprint,
    model_revision,
    get_episode_cache_dir,
    load_asr_cache,
    load_forced_align_cache,
    load_layout_cache,
    load_leveling_meta_cache,
    load_script_match_cache,
    load_vad_cache,
    valid_cached_wav,
    prune_stage_cache,
    read_json_safe,
    save_asr_cache,
    save_forced_align_cache,
    save_layout_cache,
    save_leveling_meta_cache,
    save_script_match_cache,
    stable_param_hash,
)
from drama_studio.exporters.exporter import export_episode_outputs
from drama_studio.media.ffmpeg_wrapper import extract_audio_to_wav, probe_media
from drama_studio.models import (
    AlignmentConfig,
    AnomalyItem,
    AnomalySeverity,
    AnomalyType,
    AudioAnalysisReport,
    AudioLevelingConfig,
    EpisodeTask,
    ExportConfig,
    Orientation,
    PipelineResult,
    SubtitleCue,
    SubtitleTemplate,
    TaskMode,
)
from drama_studio.nlp.punctuation import detect_text_language
from drama_studio.nlp.review_store import PARSER_VERSION
from drama_studio.nlp.script_io import parse_dialogue_script
from drama_studio.nlp.script_matcher import ScriptMatchResult, match_asr_to_script
from drama_studio.nlp.transcript_review import bind_review_timeline
from drama_studio.nlp.script_timing import letters, script_first_match
from drama_studio.nlp.spoken_comments import match_spoken_comments, review_comment_laughs
from drama_studio.media.inputs import check_episode_inputs, source_stamp
from drama_studio.media.pairing import extract_episode_number
from drama_studio.nlp.segmenter import verify_text_integrity

StageAction = Literal[
    "full",
    "asr_only",
    "script_match_only",
    "align_only",
    "relayout_only",
    "relevel_only",
]


class CancellationToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise InterruptedError("任务已被用户取消")


def _select_template_for_language(
    base_template: SubtitleTemplate,
    detected_lang: str,
    task: EpisodeTask,
    media_info,
    templates_by_lang: dict[str, SubtitleTemplate] | None,
) -> SubtitleTemplate:
    if task.template_override is not None:
        return deepcopy(task.template_override)
    if base_template.language == detected_lang:
        return deepcopy(base_template)
    target = (templates_by_lang or {}).get(detected_lang)
    aspect = base_template.aspect_preset
    if aspect not in {"9:16", "16:9"}:
        aspect = "9:16" if media_info and media_info.orientation == Orientation.PORTRAIT else "16:9"
    if target and (not target.is_builtin or target.aspect_preset == aspect):
        return deepcopy(target)
    preset = SubtitleTemplate.for_layout(detected_lang, aspect)
    return deepcopy((templates_by_lang or {}).get(preset.template_id, preset))


def _asr_segments_to_coarse_cues(segments: list[ASRSegment]) -> list[SubtitleCue]:
    cues: list[SubtitleCue] = []
    for idx, seg in enumerate(segments, start=1):
        cues.append(
            SubtitleCue(
                index=idx,
                start_ms=seg.start_ms,
                end_ms=seg.end_ms,
                raw_text=seg.text,
                display_text=seg.text,
                orig_start_ms=seg.start_ms,
                orig_end_ms=seg.end_ms,
                confidence=seg.confidence,
                turn_id=idx,
                src_win_start_ms=seg.src_win_start_ms if seg.src_win_start_ms >= 0 else seg.start_ms,
                src_win_end_ms=seg.src_win_end_ms if seg.src_win_end_ms >= 0 else seg.end_ms,
            )
        )
    return cues


def _build_empty_audio_report(sr: int, channels: int, duration_ms: int) -> AudioAnalysisReport:
    return AudioAnalysisReport(
        sample_rate=sr,
        channels=channels,
        duration_ms=duration_ms,
        speech_ratio=0.0,
        before_lufs=-24.0,
        after_lufs=-24.0,
        before_short_term_min_lufs=-30.0,
        before_short_term_max_lufs=-18.0,
        after_short_term_min_lufs=-30.0,
        after_short_term_max_lufs=-18.0,
        before_lra_lu=0.0,
        after_lra_lu=0.0,
        before_peak_dbfs=-6.0,
        after_peak_dbfs=-6.0,
        before_true_peak_dbtp=-6.0,
        after_true_peak_dbtp=-6.0,
        noise_floor_dbfs=-60.0,
        estimated_snr_db=20.0,
        max_applied_gain_db=0.0,
        min_applied_gain_db=0.0,
    )


def process_single_episode(
    task: EpisodeTask,
    template: SubtitleTemplate,
    audio_cfg: AudioLevelingConfig,
    alignment_cfg: AlignmentConfig,
    export_cfg: ExportConfig,
    cache_dir: Path,
    work_dir: Path,
    *,
    stage_action: StageAction = "full",
    force_recompute: bool = False,
    templates_by_lang: dict[str, SubtitleTemplate] | None = None,
    cache_max_size_mb: int = 4096,
    cancel_token: CancellationToken | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> PipelineResult:
    from contextlib import ExitStack
    from tempfile import gettempdir
    from filelock import FileLock, Timeout
    from drama_studio.align.runtime import RESOURCE_MODE
    work_dir.mkdir(parents=True, exist_ok=True)
    locks = [work_dir / "processing.lock"]
    if alignment_cfg.device != "cpu":
        locks.insert(0, Path(gettempdir()) / "xingjiang-gpu-inference.lock")
    with ExitStack() as held:
        for path in locks:
            lock = FileLock(str(path))
            next_notice = 0.0
            while True:
                if cancel_token:
                    cancel_token.check()
                try:
                    lock.acquire(timeout=.25)
                    held.callback(lock.release)
                    break
                except Timeout:
                    if progress_cb and time.monotonic() >= next_notice:
                        progress_cb(0.01, "等待本机其他推理或阶段缓存任务完成…")
                        next_notice = time.monotonic() + 2
        token = RESOURCE_MODE.set(alignment_cfg.resource_mode)
        try:
            return _process_episode(task, template, audio_cfg, alignment_cfg, export_cfg, cache_dir, work_dir,
                                    stage_action=stage_action, force_recompute=force_recompute, templates_by_lang=templates_by_lang,
                                    cache_max_size_mb=cache_max_size_mb, cancel_token=cancel_token, progress_cb=progress_cb)
        finally:
            try:
                MODEL_POOL.unload_all()
            finally:
                RESOURCE_MODE.reset(token)


def _process_episode(
    task: EpisodeTask,
    template: SubtitleTemplate,
    audio_cfg: AudioLevelingConfig,
    alignment_cfg: AlignmentConfig,
    export_cfg: ExportConfig,
    cache_dir: Path,
    work_dir: Path,
    *,
    stage_action: StageAction = "full",
    force_recompute: bool = False,
    templates_by_lang: dict[str, SubtitleTemplate] | None = None,
    cache_max_size_mb: int = 4096,
    cancel_token: CancellationToken | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> PipelineResult:
    """Run complete or stage-scoped episode processing with verifiable stage caching."""
    token = cancel_token or CancellationToken()
    work_dir.mkdir(parents=True, exist_ok=True)
    t_start_all = time.perf_counter()
    stage_timings: dict[str, int] = {}
    cache_hits: list[str] = []

    def _p(frac: float, msg: str) -> None:
        token.check()
        if progress_cb:
            progress_cb(frac, msg)

    # ---- Stage 1: Probe & Audio Extraction ----
    t0 = time.perf_counter()
    _p(0.04, "阶段 1/3 · 检测视频编码、帧率、音轨与文件指纹...")
    stamp = source_stamp(task)
    changed = task.source_stamp and task.source_stamp != stamp
    media_info = probe_media(task.video_path) if changed or not task.media_info else deepcopy(task.media_info)
    media_info.selected_audio_index = task.selected_audio_index
    if not media_info.audio_tracks:
        raise RuntimeError(f"视频文件 {media_info.file_name} 不包含音轨，无法处理。")

    if stage_action in {"asr_only", "script_match_only"}:
        # Advanced previews explicitly select their source, even with an SRT attached.
        task = replace(task, task_mode="asr_generate" if stage_action == "asr_only" else "script_match")
    eff_mode = task.resolve_effective_mode()
    raw_cues = check_episode_inputs(task, media_info.duration_ms)
    if not 0 <= task.selected_audio_index < len(media_info.audio_tracks):
        raise ValueError(f"视频没有第 {task.selected_audio_index + 1} 条音轨，请重新选择目标音轨。")
    track_idx = task.selected_audio_index
    sel_track = media_info.audio_tracks[track_idx]
    track_offset_ms = round(sel_track.start_time_ms - media_info.video_start_time_ms, 2)

    media_fp = compute_media_fingerprint(task.video_path)
    ep_cache = get_episode_cache_dir(work_dir, task.video_path, media_fp)

    audio_key = stable_param_hash(
        {
            "fp": media_fp,
            "track": track_idx,
            "sr": export_cfg.wav_sample_rate,
            "bits": export_cfg.wav_bit_depth,
            "offset": track_offset_ms,
            "v_start": media_info.video_start_time_ms,
            "dur": media_info.duration_ms,
            "algo_v": 3,
        }
    )
    raw_wav_path = ep_cache / f"extracted_{audio_key}.wav"
    audio_meta_path = ep_cache / f"extracted_{audio_key}.meta.json"

    force_audio = force_recompute and stage_action == "full"
    expected_meta = {"audio_key": audio_key, "duration_ms": media_info.duration_ms}
    if (not force_audio and read_json_safe(audio_meta_path) == expected_meta and
            valid_cached_wav(raw_wav_path, export_cfg.wav_sample_rate, export_cfg.wav_bit_depth,
                             duration_ms=media_info.duration_ms)):
        cache_hits.append("audio_extract")
        _p(0.12, "命中阶段缓存：复用已提取的 48kHz 原始音轨")
    else:
        _p(0.12, f"使用 FFmpeg 提取音轨 #{track_idx + 1} ({export_cfg.wav_sample_rate}Hz)...")
        tmp_wav = ep_cache / f".tmp_extracted_{audio_key}.wav"
        try:
            extract_audio_to_wav(
                task.video_path,
                tmp_wav,
                audio_stream_index=track_idx,
                sample_rate=export_cfg.wav_sample_rate,
                bit_depth=export_cfg.wav_bit_depth,
                sync_offset_ms=track_offset_ms,
                target_duration_ms=media_info.duration_ms,
                video_start_time_ms=media_info.video_start_time_ms,
            )
            atomic_replace_file(tmp_wav, raw_wav_path)
        except Exception:
            tmp_wav.unlink(missing_ok=True)
            raise
        atomic_write_json(audio_meta_path, expected_meta)
    stage_timings["stage1_extract_ms"] = int((time.perf_counter() - t0) * 1000)

    # Load 48k WAV & build 16k mono + VAD (with cache)
    t_vad = time.perf_counter()
    sig_full, sr_full = sf.read(str(raw_wav_path), dtype="float32", always_2d=False)
    channels_full = 1 if sig_full.ndim == 1 else sig_full.shape[1]
    audio_16k = to_16k_mono(sig_full, sr_full)
    duration_ms = media_info.duration_ms or int(round(len(sig_full) * 1000.0 / sr_full))

    vad_cache_path = ep_cache / f"vad_{audio_key}.json"
    vad_cached = None if force_audio else load_vad_cache(vad_cache_path, duration_ms)
    if vad_cached is not None:
        vad_spans = vad_cached
        cache_hits.append("vad")
    else:
        _p(0.18, "执行 Silero VAD 语音活动检测...")
        vad_spans, _, _ = detect_speech_segments(audio_16k, 16000)
        atomic_write_json(vad_cache_path, {"vad_spans": [list(sp) for sp in vad_spans]})
    stage_timings["stage1_vad_ms"] = int((time.perf_counter() - t_vad) * 1000)

    # ---- Resolve Mode & Language ----
    req_lang = (
        task.language_override
        if task.language_override in {"zh", "en"}
        else alignment_cfg.language
    )

    script_episode = extract_episode_number(task.episode_label) or extract_episode_number(Path(task.video_path).stem)

    # ---- Stage 2: ASR Recognition / Script Matching / Existing SRT ----
    t2 = time.perf_counter()
    asr_model_used = ""
    asr_segments: list[ASRSegment] = []
    script_match_res: ScriptMatchResult | None = None
    spoken_comments = []
    stage2_anomalies: list[AnomalyItem] = []
    detected_lang = req_lang if req_lang in {"zh", "en"} else "zh"
    source_key = ""
    strict_script = eff_mode == TaskMode.SCRIPT_MATCH and alignment_cfg.script_text_policy != "balanced"

    if eff_mode in {TaskMode.ASR_GENERATE, TaskMode.SCRIPT_MATCH}:
        resolved_asr_id, sel_warns = select_asr_model_id(alignment_cfg.asr_model, req_lang, cache_dir)
        asr_key = stable_param_hash(
            {
                "audio_key": audio_key,
                "asr_model": resolved_asr_id,
                "model_revision": model_revision(cache_dir, resolved_asr_id),
                "profile": alignment_cfg.resource_mode,
                "lang": req_lang,
                "enhance": alignment_cfg.enhance_quiet_speech_for_asr,
                "vad": vad_spans,
                "algo_v": 3,
            }
        )
        asr_cache_path = ep_cache / f"asr_{asr_key}.json"
        force_asr = force_recompute and stage_action in {"full", "asr_only"}
        cached_asr = None if force_asr else load_asr_cache(asr_cache_path)

        if cached_asr is not None and (
            not cached_asr.segments
            or any(s.start_ms < 0 or s.end_ms <= s.start_ms or s.end_ms > duration_ms + 1
                   or not s.text.strip() for s in cached_asr.segments)
            or any(a.start_ms > b.start_ms for a, b in zip(cached_asr.segments, cached_asr.segments[1:]))
        ):
            cached_asr = None
        if cached_asr is not None:
            asr_res = cached_asr
            cache_hits.append("asr")
            _p(0.32, f"命中阶段缓存：复用语音识别结果 ({asr_res.model_used})")
        else:
            _p(0.24, f"阶段 2/3 · 运行语音识别 ({resolved_asr_id})...")
            asr_res = run_asr_transcription(
                audio_16k,
                vad_spans,
                duration_ms,
                cache_dir=cache_dir,
                asr_pref=alignment_cfg.asr_model,
                language_pref=req_lang,
                device=alignment_cfg.device,
                enhance_quiet_speech=alignment_cfg.enhance_quiet_speech_for_asr,
                allow_vram_downgrade=alignment_cfg.allow_vram_auto_downgrade,
                unload_after=eff_mode != TaskMode.SCRIPT_MATCH,
                progress_cb=lambda f, m: _p(0.24 + 0.16 * f, m),
            )
            asr_res.warnings = sel_warns + asr_res.warnings
            if asr_res.segments:
                save_asr_cache(asr_cache_path, asr_res)

        asr_segments = asr_res.segments
        if not asr_segments and not strict_script:
            raise ValueError("这条音轨没有识别出对白。请确认所选音轨包含人声，或绑定同集 SRT 后重试。")
        # A forced preview can change the transcript while the media and model stay unchanged.
        transcript_hash = stable_param_hash([asdict(s) for s in asr_segments])
        asr_model_used = asr_res.model_used
        detected_lang = req_lang if req_lang in {"zh", "en"} else asr_res.detected_language
        for w_msg in asr_res.warnings:
            stage2_anomalies.append(
                AnomalyItem(
                    anomaly_type=AnomalyType.LOW_CONFIDENCE,
                    severity=AnomalySeverity.INFO,
                    start_ms=0,
                    end_ms=duration_ms,
                    cue_index=None,
                    message=w_msg,
                    suggestion="",
                )
            )

        if eff_mode == TaskMode.SCRIPT_MATCH:
            script_hash = compute_file_hash(task.script_path)
            script_doc = parse_dialogue_script(task.script_path, language=req_lang, episode=script_episode)
            if req_lang == "auto" and script_doc.turns:
                detected_lang = script_doc.language
            sm_key = stable_param_hash({
                "asr_key": asr_key, "transcript": transcript_hash, "script_hash": script_hash,
                "threshold": alignment_cfg.min_script_match_confidence, "episode": script_episode,
                "language": req_lang, "parser_version": PARSER_VERSION, "algo_v": 16,
                "wording": alignment_cfg.script_text_policy,
            })
            sm_cache_path = ep_cache / f"script_match_{sm_key}.json"
            force_sm = force_recompute and stage_action in {"full", "script_match_only"}
            cached_sm = None if force_sm else load_script_match_cache(sm_cache_path)

            review_failed = False

            def _listen(windows: list[tuple[int, int]]) -> dict[tuple[int, int], str]:
                nonlocal review_failed
                _p(0.415, f"局部复听 {len(windows)} 处疑似漏字或重叠对白…")
                try:
                    return review_speech_windows(
                        audio_16k, vad_spans, windows,
                        cache_dir=cache_dir, model_id=resolved_asr_id, device=alignment_cfg.device,
                        language=script_doc.language,
                        enhance_quiet_speech=alignment_cfg.enhance_quiet_speech_for_asr,
                        allow_vram_downgrade=alignment_cfg.allow_vram_auto_downgrade,
                        progress_cb=lambda f, m: _p(0.415 + 0.03 * f, f"局部复听 · {m}"),
                    )
                except InterruptedError:
                    raise
                except Exception as exc:
                    review_failed = True
                    _p(0.445, f"局部复听失败，保留初次识别结果 · {exc}")
                    stage2_anomalies.append(AnomalyItem(
                        AnomalyType.LOW_CONFIDENCE, AnomalySeverity.WARNING, 0, duration_ms, None,
                        "局部复听未完成，保留初次识别结果。", f"请核对文稿差异或重试。{exc}",
                    ))
                    return {}

            can_review = resolved_asr_id.startswith("qwen3_asr_") and asr_model_used.startswith("Qwen3-ASR")

            match_segments = asr_segments
            comment_checks = []
            if strict_script and script_doc.comments:
                base_doc = script_doc
                script_doc, spoken_comments = match_spoken_comments(base_doc, asr_segments)
                if can_review and spoken_comments:
                    if cached_sm is not None:
                        # Only replay evidence belonging to this ASR, source file and model.
                        checked = {(a, b): text for a, b, text in cached_sm.comment_checks}
                        match_segments, comment_checks = review_comment_laughs(
                            asr_segments, spoken_comments, lambda _: checked
                        )
                    else:
                        match_segments, comment_checks = review_comment_laughs(asr_segments, spoken_comments, _listen)
                    if match_segments is not asr_segments:
                        script_doc, spoken_comments = match_spoken_comments(base_doc, match_segments)
                _p(0.41, f"按原声匹配到 {len(spoken_comments)} / {len(base_doc.comments)} 条有声弹幕")
                if not script_doc.turns:
                    raise ValueError("仅有弹幕候选，未匹配到足够的原声。请核对音轨或使用纯视频识别。")

            if cached_sm is not None and (
                cached_sm.total_asr_segments != len(asr_segments) or not cached_sm.cues
                or (cached_sm.timing_cues is not None) != strict_script
                or (strict_script and (
                    letters("".join(c.raw_text for c in cached_sm.cues)) != letters("".join(t.raw_line for t in script_doc.turns))
                    or len(cached_sm.script_anchors) != sum(len(letters(c.raw_text)) for c in cached_sm.cues)
                ))
                or any(not c.raw_text.strip() or c.start_ms < 0 or c.end_ms <= c.start_ms
                       or c.end_ms > duration_ms + 1 for c in cached_sm.cues)
            ):
                cached_sm = None
            if cached_sm is not None:
                script_match_res = cached_sm
                cache_hits.append("script_match")
                _p(0.42, "命中阶段缓存：复用 ASR-文稿匹配结果")
            else:
                _p(0.41, "阶段 2/3 · 解析剧本文稿并执行局部序列匹配...")
                if strict_script:
                    script_match_res = script_first_match(
                        match_segments, script_doc, duration_ms, listen=_listen if can_review else None,
                        min_confidence=alignment_cfg.min_script_match_confidence,
                    )
                    script_match_res.comment_checks = comment_checks
                    project_script_timeline(script_match_res, duration_ms)
                else:
                    script_match_res = match_asr_to_script(
                        asr_segments, script_doc, min_match_confidence=alignment_cfg.min_script_match_confidence,
                        listen=_listen if can_review else None,
                    )
                if not review_failed:
                    save_script_match_cache(sm_cache_path, script_match_res)

            MODEL_POOL.unload_role("asr")
            raw_cues = deepcopy(script_match_res.cues)
            stage2_anomalies.extend(script_match_res.anomalies)
            source_key = f"sm_{sm_key}"
        else:
            from drama_studio.nlp.asr_corrections import apply_corrections
            corrected, changes = apply_corrections(asr_segments, alignment_cfg.asr_corrections)
            raw_cues = _asr_segments_to_coarse_cues(corrected)
            for start, end, original, revised in changes:
                stage2_anomalies.append(AnomalyItem(AnomalyType.APPROVED_SPELLING, AnomalySeverity.INFO,
                    start, end, None, f"项目纠错词表 · {original} → {revised}", "可对照原始识别或在字幕编辑中修改。"))
            source_key = (stable_param_hash([asr_key, alignment_cfg.asr_corrections])
                          if alignment_cfg.asr_corrections else f"asr_{asr_key}")
    else:
        _p(0.26, "阶段 2/3 · 解析已有 SRT 字幕...")
        if req_lang == "auto" and raw_cues:
            detected_lang = detect_text_language(" ".join(c.raw_text for c in raw_cues))
        srt_hash = compute_file_hash(task.srt_path)
        scr_hash = compute_file_hash(task.script_path) if task.script_path else "none"
        source_key = stable_param_hash(
            {"srt": srt_hash, "scr": scr_hash, "offset_flag": alignment_cfg.detect_global_offset,
             **({"parser_version": PARSER_VERSION} if task.script_path else {})}
        )

    stage_timings["stage2_recognize_match_ms"] = int((time.perf_counter() - t2) * 1000)

    # Resolve language-appropriate template automatically when language="auto"
    eff_template = _select_template_for_language(
        template,
        detected_lang,
        task,
        media_info,
        templates_by_lang,
    )

    match_report = script_match_res.to_report_dict() if script_match_res else {}
    if spoken_comments:
        match_report["spoken_comments"] = spoken_comments
    # Early exit if user requested ASR-only or Script-Match-only inspection
    if stage_action in {"asr_only", "script_match_only"}:
        preview_cues = deepcopy(raw_cues)
        for idx_c, c in enumerate(preview_cues, start=1):
            c.index = idx_c
        bind_review_timeline(match_report, preview_cues, stage2_anomalies)
        empty_report = _build_empty_audio_report(sr_full, channels_full, duration_ms)
        _p(1.0, f"已完成阶段 2（{eff_mode.label_zh}）：共 {len(preview_cues)} 条候选对白，可继续微调或进入精修导出。")
        return PipelineResult(
            episode_label=task.episode_label,
            media_info=media_info,
            raw_cues=raw_cues,
            processed_cues=preview_cues,
            anomalies=stage2_anomalies,
            audio_report=empty_report,
            extracted_wav_path=str(raw_wav_path),
            processed_wav_path="",
            vad_spans_ms=vad_spans,
            aligner_used="待执行强制对齐",
            nlp_used=alignment_cfg.nlp_backend,
            text_integrity_ok=True,
            task_mode_used=eff_mode.value,
            detected_language=detected_lang,
            asr_model_used=asr_model_used,
            asr_segments=[asdict(s) for s in asr_segments],
            script_match_report=match_report,
            delivery_qc={"status": "preview", "issues": []},
            input_stamp=stamp,
            cache_hits=cache_hits,
            stage_timings_ms=stage_timings,
            resource_usage=snapshot_resource_usage(cache_dir, work_dir),
        )

    # ---- Stage 3A & 3B: Forced Alignment + DP Semantic Layout ----
    t3_align = time.perf_counter()
    # Align only words heard in the recording. Missing lines get provisional
    # times later, so they cannot take acoustic timestamps away from a neighbour.
    acoustic_cues = raw_cues
    if script_match_res is not None and script_match_res.timing_cues is not None:
        acoustic_cues = script_match_res.timing_cues
    align_key = stable_param_hash(
        {
            "src": "spoken_timing" if strict_script else source_key,
            "cues": [asdict(c) for c in acoustic_cues],
            "vad": vad_spans,
            "audio": audio_key,
            "fallback": alignment_cfg.allow_vad_fallback,
            "global_offset": alignment_cfg.detect_global_offset,
            "terms": alignment_cfg.protected_terms,
            "backend": alignment_cfg.backend,
            "profile": alignment_cfg.resource_mode,
            "script_episode": script_episode,
            "align_models": [model_revision(cache_dir, k) for k in ("qwen3_aligner", "funasr_fa")],
            "lang": detected_lang,
            "algo_v": 7,
        }
    )
    align_cache_path = ep_cache / f"align_{align_key}.json"
    force_align = force_recompute and stage_action in {"full", "align_only"}
    cached_align = None if force_align else load_forced_align_cache(align_cache_path)

    if cached_align is not None:
        restored = [(c.index, c.raw_text) for w in cached_align.aligned_windows for c in w.cues_snapshot]
        expected = [(c.index, c.raw_text) for c in acoustic_cues]
        if (restored != expected or any(
                w.window_end_ms > duration_ms + 1 or any(ct.end_ms > duration_ms + 1 for ct in w.char_timings)
                for w in cached_align.aligned_windows)):
            cached_align = None
    if cached_align is not None:
        align_stage: ForcedAlignmentStageResult = cached_align
        cache_hits.append("forced_align")
        _p(0.55, f"命中阶段缓存：复用强制对齐结果 ({align_stage.aligner_used})")
    else:
        _p(0.46, f"阶段 3/3 · 执行强制对齐 ({detected_lang.upper()})...")
        align_stage = run_forced_alignment_only(
            raw_cues=acoustic_cues,
            audio_16k=audio_16k,
            vad_spans=vad_spans,
            duration_ms=duration_ms,
            alignment_cfg=alignment_cfg,
            cache_dir=cache_dir,
            script_path=task.script_path or None,
            script_episode=script_episode,
            language=detected_lang,
            apply_script_turns=(eff_mode == TaskMode.SRT_FIX),
            skip_global_offset=(eff_mode != TaskMode.SRT_FIX),
            prefer_qwen=strict_script,
            unload_after=True,
            progress_cb=lambda f, m: _p(f, m),
        )
        if align_stage.cacheable:
            save_forced_align_cache(align_cache_path, align_stage)
    if strict_script and script_match_res is not None:
        _p(0.62, "按分集文稿原文及顺序生成字幕，核对缺音与调序…")
        projected = project_script_timeline(script_match_res, duration_ms, align_stage)
        assert projected is not None
        align_stage = projected
        raw_cues = deepcopy(script_match_res.cues)
    stage_timings["stage3_align_ms"] = int((time.perf_counter() - t3_align) * 1000)

    t3_layout = time.perf_counter()
    tpl_hash = stable_param_hash(eff_template.to_dict())
    layout_key = stable_param_hash(
        {
            "align_key": align_key,
            "alignment": stable_param_hash(asdict(align_stage)),
            "source": source_key,
            "tpl": tpl_hash,
            "nlp": alignment_cfg.nlp_backend,
            "fps": media_info.fps_str or media_info.fps,
            "qc_threshold": alignment_cfg.low_confidence_threshold,
            "layout_algo_v": 7,
        }
    )
    layout_cache_path = ep_cache / f"layout_{layout_key}.json"
    force_layout = force_recompute and stage_action in {"full", "align_only", "relayout_only"}
    cached_layout = None if force_layout else load_layout_cache(layout_cache_path)

    if cached_layout is not None and (
        not cached_layout.text_integrity_ok
        or not verify_text_integrity(raw_cues, cached_layout.cues)[0]
        or any(c.start_ms < 0 or c.start_ms >= c.end_ms or c.end_ms > duration_ms + 1 for c in cached_layout.cues)
        or any(a.end_ms > b.start_ms for a, b in zip(cached_layout.cues, cached_layout.cues[1:]))
    ):
        cached_layout = None
    if cached_layout is not None:
        align_res: AlignmentEngineResult = cached_layout
        cache_hits.append("layout")
        _p(0.68, "命中阶段缓存：复用智能断句与排版结果")
    else:
        _p(0.64, "阶段 3/3 · 执行智能断句、单双行排版与质量检查...")
        align_res = segment_aligned_windows_to_cues(
            raw_cues=raw_cues,
            align_stage=align_stage,
            audio_16k=audio_16k,
            vad_spans=vad_spans,
            duration_ms=duration_ms,
            template=eff_template,
            alignment_cfg=alignment_cfg,
            video_fps=media_info.fps or 25.0,
        )
        if align_res.text_integrity_ok:
            save_layout_cache(layout_cache_path, align_res)
    stage_timings["stage3_layout_ms"] = int((time.perf_counter() - t3_layout) * 1000)

    # ---- Stage 3C: Voice Loudness Leveling (48kHz) ----
    t3_lvl = time.perf_counter()
    cues_win_hash = (
        stable_param_hash([(c.start_ms, c.end_ms, c.confidence) for c in align_res.cues])
        if audio_cfg.use_subtitle_windows
        else "no_cues"
    )
    audio_cfg_hash = stable_param_hash(audio_cfg.to_dict())
    level_key = stable_param_hash(
        {
            "audio_key": audio_key,
            "cues": cues_win_hash,
            "vad": vad_spans,
            "cfg": audio_cfg_hash,
            "bits": export_cfg.wav_bit_depth,
        }
    )
    processed_wav_path = ep_cache / f"processed_{level_key}.wav"
    level_meta_path = ep_cache / f"processed_{level_key}.meta.json"
    force_level = force_recompute and stage_action in {"full", "relevel_only"}
    cached_level = (
        None
        if force_level or not valid_cached_wav(processed_wav_path, sr_full, export_cfg.wav_bit_depth, frames=len(sig_full))
        else load_leveling_meta_cache(level_meta_path)
    )

    if cached_level is not None:
        cache_hits.append("audio_level")
        _p(0.80, "命中阶段缓存：复用 48kHz 智能音量均衡音频")
        level_report: AudioAnalysisReport = cached_level["report_obj"]
        level_vad_spans = cached_level["vad_spans_ms"]
        wf_times = cached_level["waveform_times_ms"]
        wf_before = cached_level["waveform_before_peaks"]
        wf_after = cached_level["waveform_after_peaks"]
        gain_times = cached_level["gain_curve_times_ms"]
        gain_db = cached_level["gain_curve_db"]
    else:
        _p(0.74, "阶段 3/3 · 执行智能人声音量均衡 (VAD + 字幕窗 + 动态增益 + 真峰值限制)...")
        tmp_proc_wav = ep_cache / f".tmp_processed_{level_key}.wav"
        try:
            level_out: LevelingOutput = process_voice_leveling(
                raw_wav_path,
                tmp_proc_wav,
                audio_cfg,
                cues=align_res.cues,
                bit_depth=export_cfg.wav_bit_depth,
                precomputed_vad_spans=vad_spans,
            )
            atomic_replace_file(tmp_proc_wav, processed_wav_path)
        except Exception:
            tmp_proc_wav.unlink(missing_ok=True)
            raise
        save_leveling_meta_cache(level_meta_path, level_out)
        level_report = level_out.report
        level_vad_spans = level_out.vad_spans_ms
        wf_times = level_out.waveform_times_ms
        wf_before = level_out.waveform_before_peaks
        wf_after = level_out.waveform_after_peaks
        gain_times = level_out.gain_curve_times_ms
        gain_db = level_out.gain_curve_db
    stage_timings["stage3_level_ms"] = int((time.perf_counter() - t3_lvl) * 1000)

    # ---- Stage 3D: Audio-Video Duration & Sync Verification ----
    proc_info = sf.info(str(processed_wav_path))
    proc_frames = int(proc_info.frames)
    proc_sr = int(proc_info.samplerate)
    proc_dur_ms = (proc_frames * 1000.0) / max(1, proc_sr)
    sync_diff_ms = round(proc_dur_ms - duration_ms, 2) if duration_ms > 0 else 0.0
    sample_exact = (proc_frames == len(sig_full))
    sync_verified = sample_exact and (duration_ms <= 0 or abs(sync_diff_ms) <= 80.0)

    # Merge anomalies cleanly
    bind_review_timeline(match_report, align_res.cues, stage2_anomalies)
    all_anomalies: list[AnomalyItem] = list(stage2_anomalies) + list(align_res.anomalies)
    if not sync_verified:
        all_anomalies.insert(
            0,
            AnomalyItem(
                anomaly_type=AnomalyType.SYNC_CHECK_WARNING,
                severity=AnomalySeverity.WARNING,
                start_ms=0,
                end_ms=duration_ms,
                cue_index=None,
                message=f"音频同步检查提示：导出 WAV 时长与原视频存在 {sync_diff_ms:+.1f} ms 偏差（样本一致={sample_exact}）。",
                suggestion="请在剪辑软件中核对音轨头尾帧对齐位置。",
            ),
        )
    if abs(track_offset_ms) >= 15.0:
        all_anomalies.insert(
            0,
            AnomalyItem(
                anomaly_type=AnomalyType.AV_OFFSET_WARNING,
                severity=AnomalySeverity.INFO,
                start_ms=0,
                end_ms=min(duration_ms, 2000),
                cue_index=None,
                message=f"原视频音画起始时间存在 {track_offset_ms:+.1f} ms 偏移，导出 WAV 已自动对齐视频时间零点。",
                suggestion="导回达芬奇时间线起点 00:00:00:00 即可音画同步。",
            ),
        )
    from drama_studio.qc import inspect_source_audio
    all_anomalies.extend(inspect_source_audio(sig_full, sr_full, vad_spans, level_report))
    if level_report.bgm_or_sfx_risk:
        all_anomalies.insert(
            0,
            AnomalyItem(
                anomaly_type=AnomalyType.HIGH_BGM_RISK,
                severity=AnomalySeverity.WARNING,
                start_ms=0,
                end_ms=duration_ms,
                cue_index=None,
                message=level_report.risk_messages[0] if level_report.risk_messages else "检测到较高背景音/BGM 混音风险",
                suggestion="建议对比 A/B 试听，如背景起伏偏大可切换「轻度」模式。",
            ),
        )
    if level_report.over_compressed_risk:
        all_anomalies.insert(
            0,
            AnomalyItem(
                anomaly_type=AnomalyType.OVER_COMPRESSED_RISK,
                severity=AnomalySeverity.WARNING,
                start_ms=0,
                end_ms=duration_ms,
                cue_index=None,
                message=next(
                    (m for m in level_report.risk_messages if "压缩" in m),
                    "检测到原音频动态范围偏小（可能已经过重度压缩）",
                ),
                suggestion="建议适当降低「最大提升」或使用「轻度」模式。",
            ),
        )

    stage_timings["total_ms"] = int((time.perf_counter() - t_start_all) * 1000)
    res_snap = snapshot_resource_usage(cache_dir, work_dir)

    result = PipelineResult(
        episode_label=task.episode_label,
        media_info=media_info,
        raw_cues=raw_cues,
        processed_cues=align_res.cues,
        anomalies=all_anomalies,
        audio_report=level_report,
        extracted_wav_path=str(raw_wav_path),
        processed_wav_path=str(processed_wav_path),
        waveform_times_ms=wf_times,
        waveform_before_peaks=wf_before,
        waveform_after_peaks=wf_after,
        gain_curve_times_ms=gain_times,
        gain_curve_db=gain_db,
        vad_spans_ms=level_vad_spans,
        global_offset_ms=align_res.global_offset_ms,
        aligner_used=align_res.aligner_used,
        nlp_used=align_res.nlp_used,
        text_integrity_ok=align_res.text_integrity_ok,
        task_mode_used=eff_mode.value,
        detected_language=detected_lang,
        asr_model_used=asr_model_used,
        asr_segments=[asdict(s) for s in asr_segments],
        script_match_report=match_report,
        input_stamp=stamp,
        sync_verified=sync_verified,
        sync_diff_ms=sync_diff_ms,
        cache_hits=cache_hits,
        stage_timings_ms=stage_timings,
        resource_usage=res_snap,
    )

    # ---- Stage 3E: Export Deliverables ----
    _p(0.88, "阶段 3/3 · 正在导出达芬奇可用文件...")
    if source_stamp(task) != stamp:
        raise RuntimeError("处理期间源文件已更新，已停止导出。请等待粗剪和字幕写入完成后重试。")
    eff_export = deepcopy(export_cfg)
    if not eff_export.output_dir:
        eff_export.output_dir = str(Path(task.video_path).parent / "智能修正输出")
    export_episode_outputs(result, eff_export, progress_cb=lambda m: _p(0.94, m))

    # Enforce LRU cache quota protecting current episode cache dir
    prune_stage_cache(work_dir, max_size_mb=cache_max_size_mb, protect_dir=ep_cache)
    if progress_cb:
        status = {"blocked": "交付检查未通过", "awaiting_confirmation": "待核对文稿，暂未导出"}.get(
            result.delivery_qc.get("status"), "处理完成"
        )
        progress_cb(1.0, f"{status} · {len(result.processed_cues)} 条字幕，提示 {len(result.anomalies)} 项。")
    return result
