from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np

from dubcore.audio import analyze_audio_quality, read_audio_mono
from dubcore.models import (
    Actor,
    ActorReference,
    LanguageCode,
    PerformanceProfile,
    Transcript,
    WordTimestamp,
    new_id,
)
from dubcore.prosody import analyze_performance
from dubcore.storage import safe_component


def create_reference(
    actor: Actor,
    source_path: Path,
    actor_dir: Path,
    *,
    language: LanguageCode,
    styles: list[str],
    transcript: Transcript,
    clip_id: str | None = None,
    prefer_neural_analysis: bool = True,
) -> ActorReference:
    if not actor.consent.permits("voice_synthesis"):
        raise PermissionError("actor consent does not permit voice_synthesis")
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if transcript.language != language:
        raise ValueError("reference transcript language must match the reference language")
    if not transcript.text.strip():
        raise ValueError("reference transcript must not be empty")
    quality = analyze_audio_quality(source_path)
    blocking_issues = {
        "clipping",
        "dc_offset",
        "excessive_silence",
        "sudden_discontinuity",
        "too_short",
        "very_low_level",
    } & set(quality.issues)
    if blocking_issues:
        raise ValueError(f"reference failed quality checks: {', '.join(sorted(blocking_issues))}")
    if not 5_000 <= quality.duration_ms <= 15_000:
        raise ValueError("actor references must be between 5 and 15 seconds")
    if transcript.words and transcript.words[-1].end_ms > quality.duration_ms:
        raise ValueError("reference transcript timestamps exceed the audio duration")
    if not transcript.words:
        tokens = transcript.text.split()
        window = max(1, quality.duration_ms // len(tokens))
        transcript = transcript.model_copy(
            update={
                "words": [
                    WordTimestamp(
                        text=token,
                        start_ms=index * window,
                        end_ms=(
                            quality.duration_ms
                            if index == len(tokens) - 1
                            else (index + 1) * window
                        ),
                    )
                    for index, token in enumerate(tokens)
                ]
            }
        )
    reference_id = new_id("reference")
    references_dir = actor_dir / "references"
    references_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{reference_id}-", dir=references_dir))
    destination_dir = references_dir / reference_id
    normalized_clip_id = safe_component(
        clip_id or f"{styles[0] if styles else 'neutral'}_{source_path.stem}"
    )
    staged_destination = staging / f"{normalized_clip_id}{source_path.suffix.lower()}"
    try:
        shutil.copy2(source_path, staged_destination)
        performance = analyze_performance(
            staged_destination,
            transcript,
            prefer_neural=prefer_neural_analysis,
        )
        audio, sample_rate = read_audio_mono(staged_destination)
        try:
            import librosa

            f0, voiced, _ = librosa.pyin(audio, fmin=65, fmax=500, sr=sample_rate)
            voiced_f0 = f0[np.asarray(voiced, dtype=bool)]
        except (ImportError, ValueError):
            voiced_f0 = np.array([], dtype=np.float64)
        staging.replace(destination_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    destination = destination_dir / staged_destination.name
    median_f0 = float(np.median(voiced_f0)) if voiced_f0.size else None
    variability = (
        float(np.std(12 * np.log2(voiced_f0 / np.median(voiced_f0)))) if voiced_f0.size else 0.0
    )
    return ActorReference(
        id=reference_id,
        actor_id=actor.id,
        clip_id=normalized_clip_id,
        path=destination,
        language=language,
        style=styles,
        duration_ms=quality.duration_ms,
        median_f0_hz=median_f0,
        pitch_variability_st=variability,
        speech_rate=performance.speech_rate,
        voiced_ratio=performance.voiced_ratio,
        intensity=performance.intensity,
        snr_estimate_db=quality.snr_estimate_db,
        transcript=transcript.text,
        quality=quality,
    )


def select_reference(
    references: list[ActorReference],
    target_language: LanguageCode,
    target: PerformanceProfile,
) -> ActorReference:
    candidates = [reference for reference in references if reference.language == target_language]
    if not candidates:
        raise LookupError("no actor reference exists in the target language")
    styled = [reference for reference in candidates if target.delivery_label in reference.style]
    if styled:
        candidates = styled

    def score(reference: ActorReference) -> float:
        return (
            abs(reference.intensity - target.intensity) * 2.0
            + abs(reference.speech_rate - target.speech_rate) / 5
            + abs(reference.voiced_ratio - target.voiced_ratio)
            + abs(reference.pitch_variability_st - _profile_pitch_variability(target)) / 8
            - min(reference.snr_estimate_db, 40) / 200
        )

    return min(candidates, key=score)


def _profile_pitch_variability(profile: PerformanceProfile) -> float:
    values = [value for value in profile.relative_f0_st if value is not None]
    return float(np.std(values)) if values else 0.0
