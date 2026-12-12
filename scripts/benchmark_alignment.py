"""Compare SRT boundaries with local labelled utterances, binding by text and order."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
from statistics import median
import unicodedata

from drama_studio.nlp.srt_io import load_srt


def canonical(text):
    return "".join(
        ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum()
    )


def reference_from_waveforms(reference, source_dir, mixed_wav):
    """Locate isolated utterances in a calibration mix, then measure their audible edges."""
    import numpy as np
    import soundfile as sf
    from scipy import signal

    mixed, rate = sf.read(mixed_wav, always_2d=True)
    mixed = mixed.mean(axis=1)
    measured = []
    for row in reference:
        audio, native_rate = sf.read(source_dir / (row["id"] + ".wav"), always_2d=True)
        ratio = Fraction(rate, native_rate)
        voice = signal.resample_poly(
            audio.mean(axis=1), ratio.numerator, ratio.denominator
        )
        correlation = signal.correlate(mixed, voice, mode="full", method="fft")
        lags = signal.correlation_lags(len(mixed), len(voice))
        prior = row["start_ms"] * rate / 1000
        radius = 1.7 * rate
        indices = np.flatnonzero(
            (lags >= max(0, prior - radius))
            & (lags <= min(len(mixed) - len(voice), prior + radius))
        )
        if not len(indices):
            raise ValueError(f"混音中找不到参考片段 {row['id']}")
        peak = indices[np.argmax(correlation[indices])]
        lag = lags[peak]
        norm = np.linalg.norm(voice) * np.linalg.norm(mixed[lag : lag + len(voice)])
        confidence = float(correlation[peak] / norm) if norm else 0.0
        active = np.flatnonzero(np.abs(voice) >= 0.003)
        if not len(active) or confidence < 0.85:
            raise ValueError(f"参考片段 {row['id']} 的波形匹配不足，无法标记起止")
        measured.append(
            {
                **row,
                "start_ms": round((lag + active[0]) * 1000 / rate),
                "end_ms": round((lag + active[-1] + 1) * 1000 / rate),
                "correlation": confidence,
            }
        )
    return measured


def score(reference, srt, fps):
    cues = load_srt(srt)
    parts = [canonical(cue.raw_text) for cue in cues]
    cursor = 0
    rows = []
    for item in reference:
        start = cursor
        target = canonical(item["text"])
        actual = ""
        while cursor < len(parts) and len(actual) < len(target):
            actual += parts[cursor]
            cursor += 1
        if not target or actual != target:
            raise ValueError(f"字幕与参考文本无法按顺序精确配对，位置 {item['id']}。")
        rows.append(
            {
                "id": item["id"],
                "start_error_ms": cues[start].start_ms - item["start_ms"],
                "end_error_ms": cues[cursor - 1].end_ms - item["end_ms"],
            }
        )
    if cursor != len(cues):
        raise ValueError("输出包含未与参考配对的字幕")
    window = 2000 / float(Fraction(fps))
    return {
        "utterances": rows,
        "fps": fps,
        "count": len(rows),
        "within_two_frames": sum(abs(row["start_error_ms"]) <= window for row in rows),
        "median_absolute_start_ms": median(abs(row["start_error_ms"]) for row in rows),
    }


def transcript_error(reference, hypothesis, language):
    import re

    def units(s):
        text = unicodedata.normalize("NFKC", s).casefold()
        if language == "en":
            return re.findall(r"[^\W_]+(?:['’][^\W_]+)*", text)
        return list(canonical(text))

    expected = units(" ".join(r["text"] for r in reference))
    actual = units(" ".join(hypothesis))
    prev = list(range(len(actual) + 1))
    for i, a in enumerate(expected, 1):
        row = [i]
        for j, b in enumerate(actual, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + int(a != b)))
        prev = row
    if not expected:
        raise ValueError("参考稿没有可评分的对白")
    return {
        "metric": "WER" if language == "en" else "CER",
        "errors": prev[-1],
        "reference_units": len(expected),
        "rate": prev[-1] / len(expected),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("srt", type=Path)
    parser.add_argument("--fps", default="30")
    parser.add_argument(
        "--calibration-mix",
        type=Path,
        help="用已知混音及参考 JSON 同目录的各段 ID.wav 重新定位可测发音边界",
    )
    parser.add_argument("--text-only", choices=["en", "zh"])
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf8"))
    if args.calibration_mix:
        reference = reference_from_waveforms(
            reference, args.reference.parent, args.calibration_mix
        )
    if args.text_only:
        result = transcript_error(
            reference, [cue.raw_text for cue in load_srt(args.srt)], args.text_only
        )
    else:
        result = score(reference, args.srt, args.fps)
    print(json.dumps(result, ensure_ascii=False, indent=2))
