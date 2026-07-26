from __future__ import annotations

from datetime import UTC, datetime

import pytest

import dubcore.actor_references as references_module
from dubcore.actor_references import create_reference, select_reference
from dubcore.models import (
    Actor,
    ActorConsent,
    AudioQuality,
    PerformanceProfile,
    Transcript,
    WordTimestamp,
)


def _actor(granted: bool = True) -> Actor:
    return Actor(
        name="Anna",
        consent=ActorConsent(
            granted=granted,
            granted_by="Anna",
            granted_at=datetime.now(UTC),
            permitted_uses=["voice_synthesis"],
        ),
    )


def test_reference_requires_consent(audio_factory, tmp_path) -> None:
    reference = audio_factory("actor.wav", duration_seconds=6, pause=None)
    with pytest.raises(PermissionError):
        create_reference(
            _actor(False),
            reference,
            tmp_path / "actor",
            language="en",
            styles=["neutral"],
            transcript=Transcript(text="reference voice", language="en"),
            prefer_neural_analysis=False,
        )


def test_reference_creation_and_selection(audio_factory, tmp_path) -> None:
    actor = _actor()
    source = audio_factory("actor.wav", duration_seconds=6, pause=None)
    reference = create_reference(
        actor,
        source,
        tmp_path / "actor",
        language="en",
        styles=["neutral"],
        transcript=Transcript(text="reference voice", language="en"),
        prefer_neural_analysis=False,
    )
    target = PerformanceProfile(
        duration_ms=1000,
        relative_f0_st=[0.0, 1.0],
        relative_energy_db=[0.0, 1.0],
        voiced_ratio=reference.voiced_ratio,
        speech_rate=reference.speech_rate,
        intensity=reference.intensity,
        terminal_contour="level",
        delivery_label="neutral",
    )
    assert select_reference([reference], "en", target).id == reference.id
    unmatched_style = reference.model_copy(update={"style": ["urgent"]})
    assert select_reference([unmatched_style], "en", target).id == unmatched_style.id

    second = create_reference(
        actor,
        source,
        tmp_path / "actor",
        language="en",
        styles=["neutral"],
        transcript=Transcript(text="reference voice", language="en"),
        clip_id=reference.clip_id,
        prefer_neural_analysis=False,
    )
    assert second.id != reference.id
    assert second.path != reference.path
    assert reference.path.is_file() and second.path.is_file()


def test_reference_validation_and_selection_errors(audio_factory, tmp_path) -> None:
    actor = _actor()
    source = audio_factory("actor.wav", duration_seconds=6, pause=None)
    arguments = {
        "actor": actor,
        "source_path": source,
        "actor_dir": tmp_path / "actor",
        "language": "en",
        "styles": ["neutral"],
        "transcript": Transcript(text="reference voice", language="en"),
        "prefer_neural_analysis": False,
    }
    with pytest.raises(FileNotFoundError):
        create_reference(**{**arguments, "source_path": tmp_path / "missing.wav"})
    with pytest.raises(ValueError, match="language must match"):
        create_reference(**{**arguments, "transcript": Transcript(text="voice", language="ko")})
    with pytest.raises(ValueError, match="must not be empty"):
        create_reference(**{**arguments, "transcript": Transcript(text=" ", language="en")})
    short = audio_factory("short.wav", duration_seconds=1, pause=None)
    with pytest.raises(ValueError, match="between 5 and 15"):
        create_reference(**{**arguments, "source_path": short})
    with pytest.raises(ValueError, match="timestamps exceed"):
        create_reference(
            **{
                **arguments,
                "transcript": Transcript(
                    text="voice",
                    language="en",
                    words=[WordTimestamp(text="voice", start_ms=0, end_ms=7000)],
                ),
            }
        )

    target = PerformanceProfile(
        duration_ms=1000,
        relative_f0_st=[None],
        relative_energy_db=[0.0],
        voiced_ratio=0.5,
        speech_rate=2.0,
        intensity=0.5,
        terminal_contour="level",
        delivery_label="neutral",
    )
    with pytest.raises(LookupError, match="target language"):
        select_reference([], "en", target)


def test_reference_rejects_blocking_quality_and_cleans_failed_staging(
    audio_factory,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    actor = _actor()
    source = audio_factory("actor.wav", duration_seconds=6, pause=None)
    actor_dir = tmp_path / "actor"
    transcript = Transcript(text="reference voice", language="en")
    bad_quality = AudioQuality(
        duration_ms=6000,
        peak_dbfs=0,
        rms_dbfs=-10,
        dc_offset=0,
        clipped_sample_ratio=0.1,
        silence_ratio=0,
        snr_estimate_db=20,
        issues=["clipping"],
    )
    monkeypatch.setattr(references_module, "analyze_audio_quality", lambda _path: bad_quality)
    with pytest.raises(ValueError, match="quality checks"):
        create_reference(
            actor,
            source,
            actor_dir,
            language="en",
            styles=[],
            transcript=transcript,
            prefer_neural_analysis=False,
        )

    clean_quality = bad_quality.model_copy(update={"clipped_sample_ratio": 0, "issues": []})
    monkeypatch.setattr(references_module, "analyze_audio_quality", lambda _path: clean_quality)
    monkeypatch.setattr(
        references_module,
        "analyze_performance",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("analysis failed")),
    )
    with pytest.raises(RuntimeError, match="analysis failed"):
        create_reference(
            actor,
            source,
            actor_dir,
            language="en",
            styles=[],
            transcript=transcript,
            prefer_neural_analysis=False,
        )
    assert not list((actor_dir / "references").iterdir())
