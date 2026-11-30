"""Sample-synchronous gain edits and optional voice processing."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt


def range_gain_db(length, sample_rate, ranges):
    gain = np.zeros(length, dtype=np.float32)
    for item in ranges:
        start = max(0, round(item.start_ms * sample_rate / 1000))
        end = min(length, round(item.end_ms * sample_rate / 1000))
        if end <= start:
            continue
        n = end - start
        fade = min(n // 2, max(1, round(item.fade_ms * sample_rate / 1000)))
        shape = np.full(n, item.gain_db, dtype=np.float32)
        if fade:
            ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
            shape[:fade] *= ramp
            shape[-fade:] *= ramp[::-1]
        gain[start:end] += shape
    return gain


def enhance_voice(signal, sample_rate, speech_mask, *, denoise=False, presence=False):
    """Gentle expansion of measured quiet beds and a VAD-gated presence band."""
    if len(signal) < 64 or not np.any(speech_mask):
        return signal
    window = max(1, int(0.022 * sample_rate))
    mono = signal if signal.ndim == 1 else signal.mean(axis=1)
    envelope = np.sqrt(np.maximum(1e-12, uniform_filter1d(mono**2, window)))
    gate = uniform_filter1d(speech_mask.astype(float), 2 * window)
    shape = slice(None) if signal.ndim == 1 else (slice(None), None)
    out = signal.copy()
    if denoise and np.count_nonzero(~speech_mask) > sample_rate // 5:
        noise = np.percentile(envelope[~speech_mask], 50)
        # At most 6 dB of downward expansion outside speech; smooth around edges.
        quiet = 1 - np.clip(envelope / max(noise * 3, 1e-6), 0, 1)
        gain = 1 - 0.50 * (1 - gate) * uniform_filter1d(quiet, window)
        out *= gain[shape]
    if presence:
        band = butter(
            2,
            [700, min(3400, sample_rate * 0.45)],
            btype="bandpass",
            fs=sample_rate,
            output="sos",
        )
        out += 0.17 * gate[shape] * sosfiltfilt(band, signal, axis=0)
    return out
