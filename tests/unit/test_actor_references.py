from __future__ import annotations

from datetime import UTC, datetime

import pytest

from dubcore.actor_references import create_reference, select_reference
from dubcore.models import Actor, ActorConsent, PerformanceProfile, Transcript, WordTimestamp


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
