from __future__ import annotations

import math
import os
import tempfile
from contextlib import suppress
from pathlib import Path

import numpy as np
import soundfile as sf

from dubcore.models import AudioQuality

EPSILON = 1e-10


def read_audio_mono(path: Path, target_sample_rate: int | None = None) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = np.mean(audio, axis=1, dtype=np.float32)
    if target_sample_rate is not None and target_sample_rate != sample_rate:
        from scipy.signal import resample_poly

        divisor = math.gcd(sample_rate, target_sample_rate)
        mono = resample_poly(mono, target_sample_rate // divisor, sample_rate // divisor).astype(
            np.float32
        )
        sample_rate = target_sample_rate
    return mono, sample_rate


def write_audio_atomic(
    path: Path, audio: np.ndarray, sample_rate: int, subtype: str = "FLOAT"
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    try:
        sf.write(temp_name, np.asarray(audio, dtype=np.float32), sample_rate, subtype=subtype)
        os.replace(temp_name, path)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(temp_name)
        raise


def duration_ms(path: Path) -> int:
    info = sf.info(path)
    return round(info.frames / info.samplerate * 1000)


def audio_content_similarity(left: Path, right: Path) -> float:
    """Compare normalized waveforms to catch copied or losslessly transcoded references."""

    left_audio, _ = read_audio_mono(left, target_sample_rate=16000)
    right_audio, _ = read_audio_mono(right, target_sample_rate=16000)

    def trim_silence(values: np.ndarray) -> np.ndarray:
        if values.size == 0:
            return values
        threshold = max(1e-4, float(np.max(np.abs(values))) * 0.01)
        active = np.flatnonzero(np.abs(values) >= threshold)
        return values[active[0] : active[-1] + 1] if active.size else values

    left_audio = trim_silence(left_audio)
    right_audio = trim_silence(right_audio)
    if abs(len(left_audio) - len(right_audio)) > 800:
        return 0.0
    common = min(len(left_audio), len(right_audio))
    if common < 1600:
        return 0.0
    left_values = left_audio[:common].astype(np.float64)
    right_values = right_audio[:common].astype(np.float64)
    left_values -= np.mean(left_values)
    right_values -= np.mean(right_values)
    denominator = float(np.linalg.norm(left_values) * np.linalg.norm(right_values))
    if denominator <= EPSILON:
        return 0.0
    return float(abs(np.dot(left_values, right_values) / denominator))


def analyze_audio_quality(path: Path) -> AudioQuality:
    audio, sample_rate = read_audio_mono(path)
    if audio.size == 0:
        raise ValueError("audio file is empty")
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(np.square(audio), dtype=np.float64)))
    dc_offset = float(np.mean(audio))
    clipped_ratio = float(np.mean(np.abs(audio) >= 0.999))

    frame_length = max(1, round(sample_rate * 0.02))
    frame_count = max(1, math.ceil(len(audio) / frame_length))
    padded = np.pad(audio, (0, frame_count * frame_length - len(audio)))
    frames = padded.reshape(frame_count, frame_length)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + EPSILON)
    frame_db = 20 * np.log10(frame_rms + EPSILON)
    silence_ratio = float(np.mean(frame_db < -50))
    quiet = frame_rms[frame_db < np.percentile(frame_db, 25)]
    signal = frame_rms[frame_db >= np.percentile(frame_db, 50)]
    noise_rms = float(np.median(quiet)) if quiet.size else EPSILON
    signal_rms = float(np.median(signal)) if signal.size else rms
    snr = float(20 * np.log10((signal_rms + EPSILON) / (noise_rms + EPSILON)))

    issues: list[str] = []
    clip_duration_ms = round(len(audio) / sample_rate * 1000)
    if clipped_ratio > 0.0001:
        issues.append("clipping")
    if abs(dc_offset) > 0.02:
        issues.append("dc_offset")
    if silence_ratio > 0.45:
        issues.append("excessive_silence")
    if rms < 10 ** (-45 / 20):
        issues.append("very_low_level")
    if audio.size > 1 and float(np.max(np.abs(np.diff(audio)))) > 0.85:
        issues.append("sudden_discontinuity")
    if clip_duration_ms < 500:
        issues.append("too_short")

    def db(value: float) -> float:
        return float(20 * np.log10(max(value, EPSILON)))

    return AudioQuality(
        duration_ms=clip_duration_ms,
        peak_dbfs=db(peak),
        rms_dbfs=db(rms),
        dc_offset=dc_offset,
        clipped_sample_ratio=clipped_ratio,
        silence_ratio=silence_ratio,
        snr_estimate_db=snr,
        issues=issues,
    )
