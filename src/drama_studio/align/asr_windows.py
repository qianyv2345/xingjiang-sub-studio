"""Build disjoint recognition windows without changing the mixer's speech mask."""

from __future__ import annotations

import numpy as np

from drama_studio.audio.vad import detect_speech_segments

Span = tuple[int, int]


def _split_long_span(audio: np.ndarray, start: int, end: int, limit: int) -> list[Span]:
    """For continuous speech, cut near a quiet 32 ms frame instead of through a syllable."""
    pieces = []
    while end - start > limit:
        hi = min(start + limit, end - min(700, limit // 3))
        lo = max(start + limit // 2, hi - 1600)
        frame = audio[lo * 16 : hi * 16]
        count = len(frame) // 512
        if count:
            powers = np.mean(
                np.square(frame[: count * 512].reshape(count, 512)), axis=1
            )
            cut = lo + int(np.argmin(powers)) * 32 + 16
        else:
            cut = hi
        pieces.append((start, cut))
        start = cut
    pieces.append((start, end))
    return pieces


def build_asr_speech_windows(
    audio_16k: np.ndarray,
    vad_spans: list[Span],
    duration_ms: int,
    *,
    merge_gap_ms: int = 560,
    max_window_ms: int = 11000,
    min_speech_ms: int = 120,
    pad_ms: int = 390,
) -> list[Span]:
    """Keep neighbouring turns in context. Each gap belongs to at most one window per side."""
    duration_ms = min(duration_ms, len(audio_16k) // 16)
    if not vad_spans or duration_ms <= 0:
        return []
    if max_window_ms < min_speech_ms or min_speech_ms < 1 or pad_ms < 0:
        raise ValueError("语音识别的窗口长度或留白无效。")

    noise = float(np.percentile(np.abs(audio_16k[::8]), 20))
    merged: list[Span] = []
    for s, e in sorted(vad_spans):
        s, e = max(0, s), min(duration_ms, e)
        if e - s < min_speech_ms:
            continue
        rms = float(np.sqrt(np.mean(np.square(audio_16k[s * 16 : e * 16]))))
        if rms < max(1e-7, min(noise * 1.33, 10 ** (-52 / 20))):
            continue
        if merged:
            ps, pe = merged[-1]
            if s <= pe or (s - pe <= merge_gap_ms and e - ps <= max_window_ms):
                merged[-1] = (ps, max(e, pe))
                continue
        merged.append((s, e))

    windows: list[Span] = []
    for i, (s, e) in enumerate(merged):
        left = (merged[i - 1][1] + s) // 2 if i else 0
        right = (e + merged[i + 1][0]) // 2 if i + 1 < len(merged) else duration_ms
        head = min(s - left, pad_ms)
        tail = min(right - e, round(pad_ms * 2 / 3))
        # Do not create a separate, very short window just to accommodate padding.
        room = max(0, max_window_ms - (e - s))
        if head + tail > room:
            head = round(room * head / (head + tail))
            tail = room - head
        windows.extend(_split_long_span(audio_16k, s - head, e + tail, max_window_ms))
    return windows


def probe_edge_speech(
    audio: np.ndarray, windows: list[Span], duration_ms: int
) -> list[Span]:
    """Recheck a skipped opening/ending at lower VAD sensitivity thresholds.

    A brief impact or a sustained music bed should not by itself open a window.
    Keep this pass local, separate from the normal windows and from audio levelling.
    """
    if not windows:
        return []
    duration_ms = min(duration_ms, len(audio) // 16)
    edges = (
        (0, min(6500, windows[0][0] - 120)),
        (max(windows[-1][1] + 120, duration_ms - 6500), duration_ms),
    )
    probes = []
    for start, end in edges:
        if end - start < 1200:
            continue
        signal = audio[start * 16 : end * 16]
        if np.max(np.abs(signal)) < 0.012:
            continue
        spans, _, _ = detect_speech_segments(
            signal, 16000, threshold=0.06, neg_threshold=0.025
        )
        active = [
            (a, b)
            for a, b in spans
            if b > a and np.mean(np.square(signal[a * 16 : b * 16])) > 0.0001
        ]
        if active:
            probes.append(
                (
                    max(start, start + active[0][0] - 700),
                    min(end, start + active[-1][1] + 800),
                )
            )
    return probes
