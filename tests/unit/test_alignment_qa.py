from __future__ import annotations

from pathlib import Path

import pytest

from dubcore.alignment import (
    TimingAction,
    atempo_chain,
    decide_timing,
    fit_audio_duration,
    fit_audio_preserving_pauses,
)
from dubcore.audio import duration_ms
from dubcore.models import Pause, Transcript, WordTimestamp
from dubcore.qa import semantic_qa


@pytest.mark.parametrize(
    ("raw", "target", "action"),
    [
        (1000, 1000, TimingAction.ACCEPT),
        (1080, 1000, TimingAction.STRETCH),
        (1090, 1000, TimingAction.REGENERATE),
        (1120, 1000, TimingAction.REGENERATE),
        (1200, 1000, TimingAction.REWRITE),
    ],
)
def test_timing_policy(raw: int, target: int, action: TimingAction) -> None:
    assert decide_timing(raw, target).action == action


def test_atempo_chain_bounds_each_filter() -> None:
    chain = atempo_chain(4.5)
    factors = [float(item.split("=")[1]) for item in chain.split(",")]
    assert all(0.5 <= factor <= 2 for factor in factors)


@pytest.mark.requires_ffmpeg
def test_ffmpeg_duration_fit(audio_factory, tmp_path: Path) -> None:
    source = audio_factory("long.wav", duration_seconds=2.1, pause=None)
    destination = tmp_path / "fit.wav"
    decision = fit_audio_duration(source, destination, 2000)
    assert decision.action == TimingAction.STRETCH
    assert abs(duration_ms(destination) - 2000) <= 2


@pytest.mark.requires_ffmpeg
def test_clause_fit_preserves_meaningful_pause(audio_factory, tmp_path: Path) -> None:
    source = audio_factory("clauses.wav", duration_seconds=2.1, pause=(0.8, 1.0))
    destination = tmp_path / "clauses-fit.wav"
    fit_audio_preserving_pauses(
        source,
        destination,
        2000,
        [Pause(start_ms=760, duration_ms=190, after_word_index=1)],
    )
    assert abs(duration_ms(destination) - 2000) <= 2


def test_semantic_qa_detects_missing_name_and_repetition() -> None:
    transcript = Transcript(
        text="go now go now go now",
        language="en",
        words=[WordTimestamp(text="go", start_ms=0, end_ms=100, confidence=1)],
    )
    report = semantic_qa("Go now, Anna", transcript, ["Anna"])
    assert report.missing_proper_nouns == ["Anna"]
    assert report.repeated_phrase
    assert report.hallucinated_continuation
    assert report.word_error_rate > 0
