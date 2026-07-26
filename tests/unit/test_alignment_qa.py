from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import dubcore.alignment as alignment_module
from dubcore.alignment import (
    TimingAction,
    _find_generated_pause,
    atempo_chain,
    decide_timing,
    fit_audio_duration,
    fit_audio_preserving_pauses,
)
from dubcore.audio import duration_ms
from dubcore.models import (
    AlignmentAnchor,
    AudioQuality,
    Emphasis,
    Pause,
    PerformanceProfile,
    Transcript,
    WordTimestamp,
)
from dubcore.qa import build_qa_report, prosody_qa, semantic_qa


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


@pytest.mark.parametrize("raw,target", [(0, 1000), (1000, 0), (-1, 1000)])
def test_timing_rejects_non_positive_durations(raw: int, target: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        decide_timing(raw, target)


def test_atempo_chain_rejects_non_positive_ratio() -> None:
    with pytest.raises(ValueError, match="positive"):
        atempo_chain(0)
    factors = [float(value.split("=")[1]) for value in atempo_chain(0.1).split(",")]
    assert all(0.5 <= factor <= 2 for factor in factors)


def test_duration_fit_copies_exact_audio(audio_factory, tmp_path: Path) -> None:
    source = audio_factory("exact.wav", duration_seconds=1.0, pause=None)
    destination = tmp_path / "copy.wav"

    decision = fit_audio_duration(source, destination, 1000)

    assert decision.action == TimingAction.ACCEPT
    assert destination.read_bytes() == source.read_bytes()


def test_duration_fit_enforces_policy_and_cleans_failed_ffmpeg(
    audio_factory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = audio_factory("too-long.wav", duration_seconds=1.3, pause=None)
    destination = tmp_path / "failed.wav"
    with pytest.raises(ValueError, match="rewrite"):
        fit_audio_duration(source, destination, 1000)

    monkeypatch.setattr(
        alignment_module.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=1, stderr="codec error"),
    )
    with pytest.raises(RuntimeError, match="codec error"):
        fit_audio_duration(source, destination, 1000, allow_outside_policy=True)

    assert not destination.exists()
    assert not list(tmp_path.glob(".aligned-*.wav"))


def test_pause_detection_handles_short_and_non_silent_audio(audio_factory) -> None:
    short = audio_factory("short.wav", duration_seconds=0.01, pause=None)
    tone = audio_factory("tone.wav", duration_seconds=0.3, pause=None)

    assert _find_generated_pause(short, 0, 100) is None
    assert _find_generated_pause(tone, 100, 100) is None


def test_pause_preserving_fit_delegates_for_invalid_or_missing_pause(
    audio_factory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = audio_factory("generated.wav", duration_seconds=1.05, pause=None)
    destination = tmp_path / "fitted.wav"
    calls: list[int] = []

    def fake_fit(
        _source: Path,
        _destination: Path,
        target_duration_ms: int,
        **_kwargs,
    ):
        calls.append(target_duration_ms)
        return decide_timing(1050, target_duration_ms)

    monkeypatch.setattr(alignment_module, "fit_audio_duration", fake_fit)
    result = fit_audio_preserving_pauses(
        source,
        destination,
        1000,
        [Pause(start_ms=50, duration_ms=50)],
    )
    assert result.action == TimingAction.STRETCH

    monkeypatch.setattr(alignment_module, "_find_generated_pause", lambda *_args: None)
    fit_audio_preserving_pauses(
        source,
        destination,
        1000,
        [Pause(start_ms=300, duration_ms=100)],
    )
    assert calls == [1000, 1000]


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


def _profile(
    *,
    f0: list[float | None] | None = None,
    energy: list[float] | None = None,
    pauses: list[Pause] | None = None,
    emphasis: list[Emphasis] | None = None,
    contour: str = "falling",
) -> PerformanceProfile:
    resolved_f0 = f0 if f0 is not None else [0.0, 1.0, 2.0, 1.0]
    resolved_energy = energy if energy is not None else [-2.0, -1.0, 0.0, -1.0]
    return PerformanceProfile(
        duration_ms=1000,
        relative_f0_st=resolved_f0,
        relative_energy_db=resolved_energy,
        pauses=pauses or [],
        emphasis=emphasis or [],
        voiced_ratio=0.8,
        speech_rate=2.0,
        intensity=0.5,
        terminal_contour=contour,
        delivery_label="neutral",
    )


def test_prosody_qa_handles_sparse_long_and_translated_emphasis() -> None:
    source = _profile(
        f0=[None, *[float(index % 5) for index in range(400)]],
        energy=[float(index % 7) for index in range(401)],
        pauses=[Pause(start_ms=200, duration_ms=100)],
        emphasis=[Emphasis(word_index=0, strength=0.9, source_concept="wait")],
        contour="rising",
    )
    output = _profile(
        f0=[None, *[float(index % 5) for index in range(360)]],
        energy=[float(index % 7) for index in range(361)],
        pauses=[Pause(start_ms=250, duration_ms=80)],
        emphasis=[Emphasis(word_index=1, strength=0.8, source_concept="matte")],
    )
    round_trip = Transcript(
        text="please wait",
        language="en",
        words=[
            WordTimestamp(text="please", start_ms=0, end_ms=300),
            WordTimestamp(text="wait!", start_ms=300, end_ms=700),
        ],
    )

    report = prosody_qa(source, output, round_trip, ["wait"])

    assert report.f0_correlation is not None
    assert report.energy_correlation is not None
    assert report.pause_position_error_ms == 50
    assert report.emphasis_agreement == 1
    assert not report.terminal_contour_agreement


def test_prosody_qa_handles_empty_and_constant_contours() -> None:
    source = _profile(f0=[None, None, None], energy=[1.0, 1.0, 1.0])
    output = _profile(f0=[None, None, None], energy=[2.0, 2.0, 2.0])
    source = source.model_copy(
        update={"emphasis": [Emphasis(word_index=0, strength=0.7, source_concept="name")]}
    )
    output = output.model_copy(
        update={"emphasis": [Emphasis(word_index=0, strength=0.7, source_concept="other")]}
    )

    report = prosody_qa(source, output)

    assert report.f0_correlation is None
    assert report.energy_correlation is None
    assert report.pause_position_error_ms is None
    assert report.emphasis_agreement == 0


class _SpeakerVerifier:
    model_id = "speaker.test"

    def __init__(self, similarities: dict[str, float] | None = None, *, fail: bool = False):
        self.similarities = similarities or {}
        self.fail = fail

    def similarity(self, _output: Path, reference: Path) -> float:
        if self.fail:
            raise RuntimeError("worker unavailable")
        return self.similarities[reference.name]


def test_build_qa_report_classifies_independent_hard_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    output = tmp_path / "output.wav"
    actor = tmp_path / "actor.wav"
    source = tmp_path / "source.wav"
    for path in (output, actor, source):
        path.touch()
    qualities = {
        output: AudioQuality(
            duration_ms=1300,
            peak_dbfs=0,
            rms_dbfs=-10,
            dc_offset=0,
            clipped_sample_ratio=0.1,
            silence_ratio=0,
            snr_estimate_db=10,
            issues=["clipping", "dc_offset"],
        ),
        actor: AudioQuality(
            duration_ms=1000,
            peak_dbfs=-1,
            rms_dbfs=-12,
            dc_offset=0,
            clipped_sample_ratio=0,
            silence_ratio=0,
            snr_estimate_db=20,
        ),
    }
    monkeypatch.setattr("dubcore.qa.analyze_audio_quality", qualities.__getitem__)
    verifier = _SpeakerVerifier({"actor.wav": 0.2, "source.wav": 0.9})
    transcript = Transcript(
        text="wrong wrong wrong wrong wrong wrong",
        language="en",
        words=[WordTimestamp(text="wrong", start_ms=250, end_ms=1300)],
    )

    report = build_qa_report(
        output,
        "안나 기다려",
        transcript,
        _profile(),
        _profile(),
        1000,
        1300,
        proper_nouns=["안나"],
        actor_reference_path=actor,
        source_audio_path=source,
        speaker_verifier=verifier,
        alignment_anchors=[
            AlignmentAnchor(
                text="안나",
                start_ms=0,
                end_ms=800,
                source="qwen3-forced-aligner",
            )
        ],
    )

    assert not report.passed
    assert {
        "clipping",
        "missing_proper_nouns",
        "wrong_language",
        "hallucinated_continuation",
        "duration_mismatch",
        "severe_source_identity_leakage",
    }.issubset(report.hard_failures)
    assert report.duration.alignment_source == "qwen3-forced-aligner"
    assert "dc_offset" in report.advisories
    assert "semantic_mismatch" in report.advisories
    assert "possible_reference_noise_transfer" in report.advisories
    assert "low_target_actor_similarity" in report.advisories


def test_build_qa_report_falls_back_when_speaker_worker_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    output = tmp_path / "output.wav"
    actor = tmp_path / "actor.wav"
    source = tmp_path / "source.wav"
    for path in (output, actor, source):
        path.touch()
    quality = AudioQuality(
        duration_ms=1000,
        peak_dbfs=-3,
        rms_dbfs=-15,
        dc_offset=0,
        clipped_sample_ratio=0,
        silence_ratio=0,
        snr_estimate_db=25,
    )
    monkeypatch.setattr("dubcore.qa.analyze_audio_quality", lambda _path: quality)
    monkeypatch.setattr(
        "dubcore.qa.audio_content_similarity",
        lambda _output, reference: 0.999 if reference == source else 0.5,
    )

    report = build_qa_report(
        output,
        "hello",
        Transcript(text="hello", language="en"),
        _profile(),
        _profile(),
        1000,
        1000,
        actor_reference_path=actor,
        source_audio_path=source,
        speaker_verifier=_SpeakerVerifier(fail=True),
    )

    assert "speaker_verifier_unavailable" in report.advisories
    assert "severe_source_identity_leakage" in report.hard_failures
    assert report.speaker_identity.verifier == "acoustic-fallback-v1"
