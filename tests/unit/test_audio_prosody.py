from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dubcore.audio import (
    analyze_audio_quality,
    audio_content_similarity,
    duration_ms,
    read_audio_mono,
    write_audio_atomic,
)
from dubcore.models import Transcript, WordTimestamp
from dubcore.prosody import analyze_performance, build_performance_instruction


def test_performance_extracts_relative_contours_pause_and_instruction(audio_factory) -> None:
    source: Path = audio_factory("performance.wav", duration_seconds=2.0)
    transcript = Transcript(
        text="hold the line",
        language="en",
        words=[
            WordTimestamp(text="hold", start_ms=80, end_ms=600, confidence=1),
            WordTimestamp(text="the", start_ms=980, end_ms=1250, confidence=1),
            WordTimestamp(text="line", start_ms=1300, end_ms=1850, confidence=1),
        ],
    )
    profile = analyze_performance(source, transcript, prefer_neural=False)

    assert profile.duration_ms == 2000
    assert len(profile.relative_f0_st) == len(profile.relative_energy_db)
    assert 0 < profile.voiced_ratio < 1
    assert any(pause.duration_ms >= 90 for pause in profile.pauses)
    instruction = build_performance_instruction(profile, "Hold the line.")
    assert "Deliver exactly this text" in instruction
    assert profile.terminal_contour in instruction


def test_audio_quality_reports_clean_synthetic_clip(audio_factory) -> None:
    source = audio_factory("clean.wav", pause=None)
    quality = analyze_audio_quality(source)
    assert quality.duration_ms == 2000
    assert quality.clipped_sample_ratio == 0
    assert "clipping" not in quality.issues


def test_audio_similarity_ignores_appended_silence(audio_factory, tmp_path: Path) -> None:
    source = audio_factory("identity.wav", pause=None)
    audio, sample_rate = read_audio_mono(source)
    padded = tmp_path / "identity-padded.wav"
    write_audio_atomic(padded, np.pad(audio, (0, round(sample_rate * 0.2))), sample_rate)

    assert audio_content_similarity(source, padded) > 0.995


def test_corrected_cjk_transcripts_use_language_specific_pacing_units(
    audio_factory,
) -> None:
    source = audio_factory("cjk.wav", pause=None)
    korean = analyze_performance(
        source,
        Transcript(text="기다려 주세요", language="ko", corrected_by_user=True),
        prefer_neural=False,
    )
    japanese = analyze_performance(
        source,
        Transcript(text="待ってください", language="ja", corrected_by_user=True),
        prefer_neural=False,
    )

    assert korean.speech_rate > 0
    assert korean.speech_rate_unit == "hangul_syllables_per_second"
    assert japanese.speech_rate > 0
    assert japanese.speech_rate_unit == "japanese_morae_per_second"


def test_audio_read_resamples_and_downmixes_stereo(audio_factory) -> None:
    source = audio_factory(
        "stereo.wav",
        duration_seconds=0.25,
        sample_rate=8000,
        channels=2,
        pause=None,
    )

    audio, sample_rate = read_audio_mono(source, target_sample_rate=16000)

    assert sample_rate == 16000
    assert audio.ndim == 1
    assert len(audio) == 4000


def test_audio_similarity_rejects_length_short_and_silent_inputs(
    audio_factory, tmp_path: Path
) -> None:
    long_clip = audio_factory("long.wav", duration_seconds=0.25, pause=None)
    longer_clip = audio_factory("longer.wav", duration_seconds=0.5, pause=None)
    short_left = audio_factory("short-left.wav", duration_seconds=0.05, pause=None)
    short_right = audio_factory("short-right.wav", duration_seconds=0.05, pause=None)
    silent_left = tmp_path / "silent-left.wav"
    silent_right = tmp_path / "silent-right.wav"
    write_audio_atomic(silent_left, np.zeros(2000, dtype=np.float32), 16000)
    write_audio_atomic(silent_right, np.zeros(2000, dtype=np.float32), 16000)

    assert audio_content_similarity(long_clip, longer_clip) == 0
    assert audio_content_similarity(short_left, short_right) == 0
    assert audio_content_similarity(silent_left, silent_right) == 0


def test_audio_quality_reports_all_signal_failures(monkeypatch, tmp_path: Path) -> None:
    source = tmp_path / "problem.wav"
    samples = np.zeros(4000, dtype=np.float32)
    samples[0] = 1.0
    samples[1] = -1.0
    samples[2400:] = 0.06
    write_audio_atomic(source, samples, 16000)

    quality = analyze_audio_quality(source)

    assert quality.duration_ms == 250
    assert {
        "clipping",
        "dc_offset",
        "excessive_silence",
        "sudden_discontinuity",
        "too_short",
    }.issubset(quality.issues)

    monkeypatch.setattr(
        "dubcore.audio.read_audio_mono",
        lambda _path: (np.array([], dtype=np.float32), 16000),
    )
    with pytest.raises(ValueError, match="empty"):
        analyze_audio_quality(source)


def test_atomic_audio_write_removes_temporary_file_on_failure(monkeypatch, tmp_path: Path) -> None:
    destination = tmp_path / "failed.wav"

    def fail_write(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("dubcore.audio.sf.write", fail_write)

    with pytest.raises(OSError, match="disk full"):
        write_audio_atomic(destination, np.zeros(10), 16000)

    assert not destination.exists()
    assert not list(tmp_path.glob(".failed.*.wav"))


def test_duration_rounds_fractional_milliseconds(audio_factory) -> None:
    source = audio_factory("duration.wav", duration_seconds=0.1234, pause=None)
    assert duration_ms(source) == 123
