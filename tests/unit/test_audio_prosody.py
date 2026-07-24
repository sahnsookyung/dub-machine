from __future__ import annotations

from pathlib import Path

import numpy as np

from dubcore.audio import (
    analyze_audio_quality,
    audio_content_similarity,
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
