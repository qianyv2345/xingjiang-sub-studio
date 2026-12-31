"""Deterministic, episode-isolated stage cache with atomic writes and LRU disk quota pruning."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

from drama_studio.storage import atomic_replace_file
from drama_studio.align.asr_engine import ASRRunResult
from drama_studio.align.base import ASRSegment
from drama_studio.align.engine import (
    AlignedUtteranceData,
    AlignmentEngineResult,
    ForcedAlignmentStageResult,
)
from drama_studio.audio.leveler import LevelingOutput
from drama_studio.models import (
    AnomalyItem,
    AnomalySeverity,
    AnomalyType,
    AudioAnalysisReport,
    CharTimestamp,
    SubtitleCue,
)
from drama_studio.nlp.script_matcher import ScriptMatchResult


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def stable_param_hash(payload: Any) -> str:
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return _sha256_text(serialized)


def model_revision(cache_dir: Path, model_id: str) -> str:
    model = cache_dir / model_id
    entries = []
    for file in sorted(model.rglob("*")):
        if file.is_file() and file.suffix.lower() in {".json", ".yaml", ".txt", ".pt", ".bin", ".onnx", ".safetensors", ".model"} and not file.name.startswith("."):
            st = file.stat()
            entries.append((file.relative_to(model).as_posix(), st.st_size, st.st_mtime_ns))
    return stable_param_hash(entries)


def compute_media_fingerprint(video_path: str | Path) -> str:
    """Fast, content-grounded fingerprint combining size, mtime, and head/tail SHA-256."""
    p = Path(video_path)
    st = p.stat()
    h = hashlib.sha256()
    h.update(p.name.encode("utf-8", errors="ignore"))
    h.update(f"|{st.st_size}|{st.st_mtime_ns}|".encode("ascii"))
    try:
        with open(p, "rb") as f:
            h.update(f.read(65536))
            if st.st_size > 131072:
                f.seek(max(0, st.st_size - 65536))
                h.update(f.read(65536))
    except OSError:
        pass
    return h.hexdigest()[:16]


def compute_file_hash(path: str | Path | None) -> str:
    if not path:
        return "none"
    p = Path(path)
    if not p.is_file():
        return "missing"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:16]


def _safe_slug(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff._-]+", "_", name).strip("._-")
    return cleaned[:40] or "episode"


def get_episode_cache_dir(cache_root: Path, video_path: str | Path, media_fp: str) -> Path:
    stem = _safe_slug(Path(video_path).stem)
    ep_dir = cache_root / f"{stem}_{media_fp[:12]}"
    ep_dir.mkdir(parents=True, exist_ok=True)
    # Touch mtime for LRU tracking
    try:
        os.utime(ep_dir, None)
    except OSError:
        pass
    return ep_dir


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        atomic_replace_file(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def read_json_safe(path: Path) -> Any | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


_EPISODE_FOLDER = re.compile(r".+_[0-9a-f]{12}$")
_STAGE_FILE = re.compile(r"(?:align|asr|extracted|layout|processed|script_match|vad)_[0-9a-f]{16}(?:\.meta)?\.(?:json|wav)$")


def _stage_groups(root):
    root = root.resolve()
    if not root.is_dir():
        return
    for folder in root.iterdir():
        if not _EPISODE_FOLDER.fullmatch(folder.name) or not folder.is_dir() or folder.resolve().parent != root:
            continue
        files = [f for f in folder.iterdir() if _STAGE_FILE.fullmatch(f.name) and f.is_file()
                 and not f.is_symlink() and f.resolve().parent == folder.resolve()]
        if files:
            yield folder, files


def get_stage_cache_size_mb(cache_root: Path) -> float:
    return round(sum(f.stat().st_size for _, files in _stage_groups(cache_root) for f in files) / (1024 ** 2), 1)


def _remove_stage_files(folder, files):
    freed = 0
    for path in files:
        try:
            size = path.stat().st_size
            path.unlink()
            freed += size
        except OSError:
            continue
    try:
        folder.rmdir()  # succeeds only if the directory is empty
    except OSError:
        pass
    return freed


def clear_stage_cache(cache_root: Path) -> float:
    from filelock import FileLock, Timeout
    if not cache_root.is_dir():
        return 0.0
    try:
        with FileLock(str(cache_root / "processing.lock"), timeout=0):
            return round(sum(_remove_stage_files(d, files) for d, files in _stage_groups(cache_root)) / (1024 ** 2), 1)
    except Timeout as exc:
        raise RuntimeError("当前缓存正在处理任务，任务完成后可清理。") from exc


def prune_stage_cache(cache_root: Path, max_size_mb: int = 4096, *, protect_dir: Path | None = None) -> int:
    if max_size_mb <= 0:
        return 0
    groups = [(folder.stat().st_mtime, folder, files, sum(f.stat().st_size for f in files))
              for folder, files in _stage_groups(cache_root)]
    total = sum(size for _, _, _, size in groups)
    limit = max_size_mb * 1024 ** 2
    if total <= limit:
        return 0
    removed = 0
    for _, folder, files, size in sorted(groups, key=lambda entry: entry[0]):
        if protect_dir is not None and folder.resolve() == protect_dir.resolve():
            continue
        total -= _remove_stage_files(folder, files)
        removed += int(not folder.exists())
        if total <= limit * 0.85:
            break
    return removed


# ---- Serialization Helpers for Stage Artifacts ----

def _cue_to_dict(c: SubtitleCue) -> dict[str, Any]:
    return {
        "index": c.index,
        "start_ms": c.start_ms,
        "end_ms": c.end_ms,
        "raw_text": c.raw_text,
        "display_text": c.display_text,
        "orig_start_ms": c.orig_start_ms,
        "orig_end_ms": c.orig_end_ms,
        "confidence": c.confidence,
        "char_timings": [asdict(ct) for ct in c.char_timings],
        "anomaly_flags": list(c.anomaly_flags),
        "source_cue_indices": list(c.source_cue_indices),
        "locked": c.locked,
        "turn_id": c.turn_id,
        "src_win_start_ms": c.src_win_start_ms,
        "src_win_end_ms": c.src_win_end_ms,
    }


def _cue_from_dict(d: dict[str, Any]) -> SubtitleCue:
    return SubtitleCue(
        index=int(d["index"]),
        start_ms=int(d["start_ms"]),
        end_ms=int(d["end_ms"]),
        raw_text=str(d["raw_text"]),
        display_text=str(d.get("display_text", "")),
        orig_start_ms=d.get("orig_start_ms"),
        orig_end_ms=d.get("orig_end_ms"),
        confidence=float(d.get("confidence", 1.0)),
        char_timings=[CharTimestamp(**ct) for ct in d.get("char_timings", [])],
        anomaly_flags=list(d.get("anomaly_flags", [])),
        source_cue_indices=list(d.get("source_cue_indices", [])),
        locked=bool(d.get("locked", False)),
        turn_id=int(d.get("turn_id", 0)),
        src_win_start_ms=int(d.get("src_win_start_ms", -1)),
        src_win_end_ms=int(d.get("src_win_end_ms", -1)),
    )


def _anomaly_to_dict(a: AnomalyItem) -> dict[str, Any]:
    return a.to_dict()


def _anomaly_from_dict(d: dict[str, Any]) -> AnomalyItem:
    return AnomalyItem(
        anomaly_type=AnomalyType(d["anomaly_type"]),
        severity=AnomalySeverity(d["severity"]),
        start_ms=int(d["start_ms"]),
        end_ms=int(d["end_ms"]),
        cue_index=d.get("cue_index"),
        message=str(d["message"]),
        suggestion=str(d.get("suggestion", "")),
    )


def save_asr_cache(path: Path, res: ASRRunResult) -> None:
    payload = {
        "detected_language": res.detected_language,
        "model_used": res.model_used,
        "warnings": list(res.warnings),
        "segments": [
            {
                "start_ms": s.start_ms,
                "end_ms": s.end_ms,
                "text": s.text,
                "language": s.language,
                "confidence": s.confidence,
                "model_used": s.model_used,
                "raw_char_timings": [asdict(ct) for ct in s.raw_char_timings],
                "src_win_start_ms": s.src_win_start_ms,
                "src_win_end_ms": s.src_win_end_ms,
            }
            for s in res.segments
        ],
    }
    atomic_write_json(path, payload)


def load_asr_cache(path: Path) -> ASRRunResult | None:
    d = read_json_safe(path)
    if not isinstance(d, dict) or "segments" not in d:
        return None
    try:
        segs = [
            ASRSegment(
                start_ms=int(s["start_ms"]),
                end_ms=int(s["end_ms"]),
                text=str(s["text"]),
                language=str(s.get("language", "zh")),
                confidence=float(s.get("confidence", 0.85)),
                model_used=str(s.get("model_used", "")),
                raw_char_timings=[CharTimestamp(**ct) for ct in s.get("raw_char_timings", [])],
                src_win_start_ms=int(s.get("src_win_start_ms", -1)),
                src_win_end_ms=int(s.get("src_win_end_ms", -1)),
            )
            for s in d["segments"]
        ]
        return ASRRunResult(
            segments=segs,
            detected_language=str(d.get("detected_language", "zh")),
            model_used=str(d.get("model_used", "")),
            warnings=list(d.get("warnings", [])),
        )
    except Exception:
        return None


def save_script_match_cache(path: Path, res: ScriptMatchResult) -> None:
    payload = {
        "cues": [_cue_to_dict(c) for c in res.cues],
        "anomalies": [_anomaly_to_dict(a) for a in res.anomalies],
        "overall_confidence": res.overall_confidence,
        "matched_count": res.matched_count,
        "total_asr_segments": res.total_asr_segments,
        "matched_script_unit_indices": res.matched_script_unit_indices,
        "skipped_script_turns": res.skipped_script_turns,
        "extra_audio_segments": res.extra_audio_segments,
        "duplicate_lines": res.duplicate_lines,
        "details": res.details,
        # UI confirmation is specific to a reviewed result, never a reusable model prediction.
        "differences": [{**row, "confirmed": False} if "confirmed" in row else row for row in res.differences],
        "timing_cues": None if res.timing_cues is None else [_cue_to_dict(c) for c in res.timing_cues],
        "script_anchors": res.script_anchors,
        "comment_checks": res.comment_checks,
    }
    payload["checksum"] = stable_param_hash(payload)
    atomic_write_json(path, payload)


def load_script_match_cache(path: Path) -> ScriptMatchResult | None:
    d = read_json_safe(path)
    if not isinstance(d, dict) or "cues" not in d:
        return None
    try:
        if d.pop("checksum", None) != stable_param_hash(d):
            return None
        if d.get("timing_cues") is not None:
            anchors = d["script_anchors"]
            count = sum(ch.isalnum() for c in d["timing_cues"] for ch in c["raw_text"])
            known = [i for i in anchors if i >= 0]
            if (any(type(i) is not int or i < -1 or i >= count for i in anchors)
                    or any(a > b for a, b in zip(known, known[1:]))):
                return None
            gaps = extras = 0
            for row in d["differences"]:
                if row["confirmed"] or not 0 <= row["offset"] <= len(anchors):
                    return None
                gaps += bool(row["needs_confirmation"])
                if row.get("observed_offsets"):
                    lo, hi = row["observed_offsets"]
                    if not 0 <= lo < hi <= count:
                        return None
                    extras += 1
                if row.get("audition_offsets"):
                    lo, hi = row["audition_offsets"]
                    if not 0 <= lo < hi <= len(anchors):
                        return None
            if extras != len(d["extra_audio_segments"]) or gaps + extras != len(d["anomalies"]):
                return None
        return ScriptMatchResult(
            cues=[_cue_from_dict(c) for c in d["cues"]],
            anomalies=[_anomaly_from_dict(a) for a in d.get("anomalies", [])],
            overall_confidence=float(d["overall_confidence"]),
            matched_count=int(d["matched_count"]),
            total_asr_segments=int(d["total_asr_segments"]),
            matched_script_unit_indices=list(d.get("matched_script_unit_indices", [])),
            skipped_script_turns=list(d.get("skipped_script_turns", [])),
            extra_audio_segments=list(d.get("extra_audio_segments", [])),
            duplicate_lines=list(d.get("duplicate_lines", [])),
            details=list(d.get("details", [])),
            differences=list(d.get("differences", [])),
            timing_cues=None if d.get("timing_cues") is None else [_cue_from_dict(c) for c in d["timing_cues"]],
            script_anchors=[int(i) for i in d.get("script_anchors", [])],
            comment_checks=[(int(a), int(b), str(text)) for a, b, text in d.get("comment_checks", [])],
        )
    except Exception:
        return None


def save_forced_align_cache(path: Path, stage: ForcedAlignmentStageResult) -> None:
    payload = {
        "global_offset_ms": stage.global_offset_ms,
        "aligner_used": stage.aligner_used,
        "effective_language": stage.effective_language,
        "extra_phrases": stage.extra_phrases,
        "pre_warnings": [_anomaly_to_dict(a) for a in stage.pre_warnings],
        "script_mismatch_ratio": stage.script_mismatch_ratio,
        "aligned_windows": [
            {
                "clean_text": w.clean_text,
                "window_start_ms": w.window_start_ms,
                "window_end_ms": w.window_end_ms,
                "char_timings": [asdict(ct) for ct in w.char_timings],
                "win_char_turns": w.win_char_turns,
                "win_char_hints": w.win_char_hints,
                "per_cue_turn": w.per_cue_turn,
                "cues_snapshot": [_cue_to_dict(c) for c in w.cues_snapshot],
                "max_local_turn": w.max_local_turn,
            }
            for w in stage.aligned_windows
        ],
    }
    payload["checksum"] = stable_param_hash(payload)
    atomic_write_json(path, payload)


def load_forced_align_cache(path: Path) -> ForcedAlignmentStageResult | None:
    d = read_json_safe(path)
    if not isinstance(d, dict) or "aligned_windows" not in d:
        return None
    try:
        if d.pop("checksum", None) != stable_param_hash(d):
            return None
        windows = [
            AlignedUtteranceData(
                clean_text=str(w["clean_text"]),
                window_start_ms=int(w["window_start_ms"]),
                window_end_ms=int(w["window_end_ms"]),
                char_timings=[CharTimestamp(**ct) for ct in w["char_timings"]],
                win_char_turns=list(w["win_char_turns"]),
                win_char_hints=list(w["win_char_hints"]),
                per_cue_turn=list(w["per_cue_turn"]),
                cues_snapshot=[_cue_from_dict(c) for c in w["cues_snapshot"]],
                max_local_turn=int(w["max_local_turn"]),
            )
            for w in d["aligned_windows"]
        ]
        if any(not w.cues_snapshot or w.window_start_ms < 0 or w.window_end_ms <= w.window_start_ms
               or any(c.start_ms < 0 or c.end_ms <= c.start_ms or not c.char for c in w.char_timings)
               for w in windows):
            return None
        return ForcedAlignmentStageResult(
            aligned_windows=windows,
            global_offset_ms=int(d.get("global_offset_ms", 0)),
            aligner_used=str(d.get("aligner_used", "")),
            effective_language=str(d.get("effective_language", "zh")),
            extra_phrases=list(d.get("extra_phrases", [])),
            pre_warnings=[_anomaly_from_dict(a) for a in d.get("pre_warnings", [])],
            script_mismatch_ratio=d.get("script_mismatch_ratio"),
        )
    except Exception:
        return None


def save_layout_cache(path: Path, res: AlignmentEngineResult) -> None:
    payload = {
        "cues": [_cue_to_dict(c) for c in res.cues],
        "anomalies": [_anomaly_to_dict(a) for a in res.anomalies],
        "global_offset_ms": res.global_offset_ms,
        "aligner_used": res.aligner_used,
        "nlp_used": res.nlp_used,
        "text_integrity_ok": res.text_integrity_ok,
    }
    atomic_write_json(path, payload)


def load_layout_cache(path: Path) -> AlignmentEngineResult | None:
    d = read_json_safe(path)
    if not isinstance(d, dict) or "cues" not in d:
        return None
    try:
        return AlignmentEngineResult(
            cues=[_cue_from_dict(c) for c in d["cues"]],
            anomalies=[_anomaly_from_dict(a) for a in d.get("anomalies", [])],
            global_offset_ms=int(d.get("global_offset_ms", 0)),
            aligner_used=str(d.get("aligner_used", "")),
            nlp_used=str(d.get("nlp_used", "")),
            text_integrity_ok=bool(d.get("text_integrity_ok", True)),
        )
    except Exception:
        return None


def valid_cached_wav(path: Path, rate: int, bits: int, *, duration_ms: int = 0, frames: int = 0) -> bool:
    """A cancelled or truncated WAV must not repeatedly poison later attempts."""
    import soundfile as sf

    if not path.is_file():
        return False
    try:
        with sf.SoundFile(path) as stream:
            if stream.samplerate != rate or stream.subtype != f"PCM_{bits}" or stream.frames < 1:
                return False
            if frames and stream.frames != frames:
                return False
            if duration_ms and abs(stream.frames * 1000 / rate - duration_ms) > 2:
                return False
            stream.seek(stream.frames - 1)
            return len(stream.read(1)) == 1
    except (OSError, RuntimeError, ValueError):
        return False


def load_vad_cache(path: Path, duration_ms: int) -> list[tuple[int, int]] | None:
    data = read_json_safe(path)
    if not isinstance(data, dict) or not isinstance(data.get("vad_spans"), list):
        return None
    try:
        spans = [(int(s), int(e)) for s, e in data["vad_spans"]]
    except (TypeError, ValueError, OverflowError):
        return None
    if any(s < 0 or e <= s or e > duration_ms + 1 for s, e in spans):
        return None
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        return None
    return spans


def save_leveling_meta_cache(path: Path, out: LevelingOutput) -> None:
    payload = {
        "report": asdict(out.report),
        "vad_spans_ms": [list(sp) for sp in out.vad_spans_ms],
        "gain_curve_times_ms": out.gain_curve_times_ms,
        "gain_curve_db": out.gain_curve_db,
        "waveform_times_ms": out.waveform_times_ms,
        "waveform_before_peaks": out.waveform_before_peaks,
        "waveform_after_peaks": out.waveform_after_peaks,
    }
    atomic_write_json(path, payload)


def load_leveling_meta_cache(path: Path) -> dict[str, Any] | None:
    d = read_json_safe(path)
    if not isinstance(d, dict) or "report" not in d:
        return None
    try:
        for x, y in (("gain_curve_times_ms", "gain_curve_db"),
                     ("waveform_times_ms", "waveform_before_peaks"),
                     ("waveform_times_ms", "waveform_after_peaks")):
            if not isinstance(d.get(x), list) or not isinstance(d.get(y), list) or len(d[x]) != len(d[y]):
                return None
        d["report_obj"] = AudioAnalysisReport(**d["report"])
        d["vad_spans_ms"] = [(int(s), int(e)) for s, e in d.get("vad_spans_ms", [])]
        return d
    except Exception:
        return None
