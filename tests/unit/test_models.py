from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from dubcore.models import (
    ActorConsent,
    PerformanceProfile,
    Segment,
    Transcript,
    TranslationCandidate,
    WordTimestamp,
)


def test_performance_profile_requires_aligned_frame_series() -> None:
    with pytest.raises(ValidationError, match="same length"):
        PerformanceProfile(
            duration_ms=1000,
            relative_f0_st=[0.0],
            relative_energy_db=[0.0, 1.0],
            voiced_ratio=1,
            speech_rate=2,
            intensity=0.5,
            terminal_contour="level",
            delivery_label="neutral",
        )


def test_segment_duration_must_match_window() -> None:
    with pytest.raises(ValidationError, match="target duration"):
        Segment(
            project_id="project_1",
            start_ms=100,
            end_ms=900,
            source_language="ko",
            target_language="en",
            target_duration_ms=900,
        )


def test_actor_consent_checks_use_and_expiry() -> None:
    now = datetime.now(UTC)
    consent = ActorConsent(
        granted=True,
        granted_by="producer",
        granted_at=now,
        permitted_uses=["voice_synthesis"],
        expires_at=now + timedelta(days=1),
    )
    assert consent.permits("voice_synthesis", now)
    assert not consent.permits("advertising", now)
    assert not consent.permits("voice_synthesis", now + timedelta(days=2))


def test_translation_candidate_serializes_public_register_contract() -> None:
    candidate = TranslationCandidate(
        text="Stay.", register="terse", estimated_duration_ms=500, meaning_risk="low"
    )
    assert candidate.model_dump(mode="json")["register"] == "terse"
    assert "register_label" not in candidate.model_dump(mode="json")


def test_transcript_rejects_overlapping_words_and_invalid_confidence() -> None:
    with pytest.raises(ValidationError, match="non-overlapping"):
        Transcript(
            text="two words",
            language="en",
            words=[
                WordTimestamp(text="two", start_ms=0, end_ms=200),
                WordTimestamp(text="words", start_ms=150, end_ms=300),
            ],
        )
    with pytest.raises(ValidationError):
        Transcript(text="bad", language="en", average_confidence=1.2)


def test_actor_consent_requires_timezone() -> None:
    with pytest.raises(ValidationError, match="timezone"):
        ActorConsent(
            granted=True,
            granted_by="producer",
            granted_at=datetime(2026, 1, 1),
            permitted_uses=["voice_synthesis"],
        )
