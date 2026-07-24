from __future__ import annotations

import os
import subprocess
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from dubcore.audio import duration_ms, read_audio_mono, write_audio_atomic
from dubcore.models import Pause


class TimingAction(StrEnum):
    ACCEPT = "accept"
    STRETCH = "stretch"
    REGENERATE = "regenerate"
    REWRITE = "rewrite"


@dataclass(frozen=True)
class TimingDecision:
    raw_duration_ms: int
    target_duration_ms: int
    ratio: float
    error_percent: float
    action: TimingAction


def decide_timing(raw_duration_ms: int, target_duration_ms: int) -> TimingDecision:
    if raw_duration_ms <= 0 or target_duration_ms <= 0:
        raise ValueError("durations must be positive")
    ratio = raw_duration_ms / target_duration_ms
    error_percent = abs(ratio - 1) * 100
    error_delta = abs(raw_duration_ms - target_duration_ms)
    if error_delta * 100 <= target_duration_ms:
        action = TimingAction.ACCEPT
    elif error_delta * 100 <= target_duration_ms * 8:
        action = TimingAction.STRETCH
    elif error_delta * 100 <= target_duration_ms * 15:
        action = TimingAction.REGENERATE
    else:
        action = TimingAction.REWRITE
    return TimingDecision(raw_duration_ms, target_duration_ms, ratio, error_percent, action)


def atempo_chain(ratio: float) -> str:
    if ratio <= 0:
        raise ValueError("tempo ratio must be positive")
    factors: list[float] = []
    while ratio > 2:
        factors.append(2.0)
        ratio /= 2
    while ratio < 0.5:
        factors.append(0.5)
        ratio /= 0.5
    factors.append(ratio)
    return ",".join(f"atempo={factor:.8f}" for factor in factors)


def fit_audio_duration(
    source: Path,
    destination: Path,
    target_duration_ms: int,
    *,
    ffmpeg: str = "ffmpeg",
    allow_outside_policy: bool = False,
) -> TimingDecision:
    raw_duration = duration_ms(source)
    decision = decide_timing(raw_duration, target_duration_ms)
    if (
        decision.action in {TimingAction.REGENERATE, TimingAction.REWRITE}
        and not allow_outside_policy
    ):
        raise ValueError(
            f"generated duration differs by {decision.error_percent:.1f}%: {decision.action.value} translation"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if decision.action == TimingAction.ACCEPT and raw_duration == target_duration_ms:
        import shutil

        shutil.copy2(source, destination)
        return decision
    fd, temporary_name = tempfile.mkstemp(prefix=".aligned-", suffix=".wav", dir=destination.parent)
    os.close(fd)
    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-af",
        f"{atempo_chain(decision.ratio)},apad,atrim=duration={target_duration_ms / 1000:.6f}",
        "-c:a",
        "pcm_f32le",
        temporary_name,
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=120, check=False
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or "ffmpeg timing correction failed")
        os.replace(temporary_name, destination)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(temporary_name)
        raise
    return decision


def _find_generated_pause(
    source: Path,
    expected_start_ms: int,
    expected_duration_ms: int,
) -> tuple[int, int] | None:
    audio, sample_rate = read_audio_mono(source)
    hop = max(1, round(sample_rate * 0.01))
    frame = max(hop, round(sample_rate * 0.03))
    if len(audio) < frame:
        return None
    starts = np.arange(0, len(audio) - frame + 1, hop)
    rms = np.array(
        [np.sqrt(np.mean(np.square(audio[start : start + frame])) + 1e-10) for start in starts]
    )
    db = 20 * np.log10(rms + 1e-10)
    quiet = db < max(-48, float(np.median(db) - 14))
    padded = np.pad(quiet.astype(np.int8), (1, 1))
    changes = np.diff(padded)
    regions = [
        (round(start * hop / sample_rate * 1000), round(end * hop / sample_rate * 1000))
        for start, end in zip(
            np.flatnonzero(changes == 1),
            np.flatnonzero(changes == -1),
            strict=True,
        )
        if (end - start) * hop / sample_rate * 1000 >= min(70, expected_duration_ms * 0.6)
    ]
    if not regions:
        return None
    expected_midpoint = expected_start_ms + expected_duration_ms / 2
    return min(regions, key=lambda region: abs(sum(region) / 2 - expected_midpoint))


def fit_audio_preserving_pauses(
    source: Path,
    destination: Path,
    target_duration_ms: int,
    pauses: list[Pause],
    *,
    ffmpeg: str = "ffmpeg",
) -> TimingDecision:
    """Fit speaking windows independently while preserving one dramatic pause."""

    decision = decide_timing(duration_ms(source), target_duration_ms)
    meaningful = [
        pause
        for pause in pauses
        if pause.duration_ms >= 90
        and pause.start_ms >= 150
        and pause.start_ms + pause.duration_ms <= target_duration_ms - 150
    ]
    if not meaningful:
        return fit_audio_duration(source, destination, target_duration_ms, ffmpeg=ffmpeg)
    pause = max(meaningful, key=lambda value: value.duration_ms)
    raw_duration = duration_ms(source)
    generated_region = _find_generated_pause(
        source,
        round(pause.start_ms * raw_duration / target_duration_ms),
        round(pause.duration_ms * raw_duration / target_duration_ms),
    )
    if generated_region is None:
        return fit_audio_duration(source, destination, target_duration_ms, ffmpeg=ffmpeg)
    generated_start_ms, generated_end_ms = generated_region
    target_before_ms = pause.start_ms
    target_after_ms = target_duration_ms - pause.start_ms - pause.duration_ms
    audio, sample_rate = read_audio_mono(source)
    start_sample = round(generated_start_ms * sample_rate / 1000)
    end_sample = round(generated_end_ms * sample_rate / 1000)
    if start_sample <= 0 or end_sample >= len(audio) or end_sample <= start_sample:
        return fit_audio_duration(source, destination, target_duration_ms, ffmpeg=ffmpeg)
    with tempfile.TemporaryDirectory(prefix="dub-clauses-") as temporary:
        directory = Path(temporary)
        raw_before = directory / "before.wav"
        raw_after = directory / "after.wav"
        fitted_before = directory / "before-fitted.wav"
        fitted_after = directory / "after-fitted.wav"
        write_audio_atomic(raw_before, audio[:start_sample], sample_rate)
        write_audio_atomic(raw_after, audio[end_sample:], sample_rate)
        fit_audio_duration(raw_before, fitted_before, target_before_ms, ffmpeg=ffmpeg)
        fit_audio_duration(raw_after, fitted_after, target_after_ms, ffmpeg=ffmpeg)
        before, output_rate = read_audio_mono(fitted_before)
        after, after_rate = read_audio_mono(fitted_after, target_sample_rate=output_rate)
        if after_rate != output_rate:
            raise RuntimeError("clause sample-rate mismatch")
        fade_samples = min(round(output_rate * 0.015), len(before), len(after))
        if fade_samples:
            before[-fade_samples:] *= np.linspace(1, 0, fade_samples, dtype=np.float32)
            after[:fade_samples] *= np.linspace(0, 1, fade_samples, dtype=np.float32)
        silence = np.zeros(round(pause.duration_ms * output_rate / 1000), dtype=np.float32)
        combined = np.concatenate([before, silence, after])
        expected_samples = round(target_duration_ms * output_rate / 1000)
        if len(combined) < expected_samples:
            combined = np.pad(combined, (0, expected_samples - len(combined)))
        else:
            combined = combined[:expected_samples]
        write_audio_atomic(destination, combined, output_rate)
    return decision
