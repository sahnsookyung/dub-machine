from __future__ import annotations

from datetime import UTC, datetime

import pytest

from dubcore.actor_references import create_reference, select_reference
from dubcore.models import Actor, ActorConsent, PerformanceProfile, Transcript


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
    )
    assert second.id != reference.id
    assert second.path != reference.path
    assert reference.path.is_file() and second.path.is_file()
