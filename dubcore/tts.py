from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol
from uuid import uuid4

import numpy as np

from dubcore.audio import write_audio_atomic
from dubcore.models import LanguageCode, Pause, PerformanceProfile
from dubcore.worker_protocol import ModelSpec, WorkerClient, WorkerRequest


class DonorSynthesizer(Protocol):
    def synthesize(
        self,
        text: str,
        language: LanguageCode,
        instruction: str,
        output_path: Path,
        *,
        seed: int,
        target_duration_ms: int,
        profile: PerformanceProfile,
    ) -> None: ...


class DirectSynthesizer(Protocol):
    def synthesize(
        self,
        text: str,
        language: LanguageCode,
        actor_reference: Path,
        output_path: Path,
        *,
        seed: int,
        target_duration_ms: int | None = None,
        pauses: list[Pause] | None = None,
    ) -> None: ...


class DemoDonorSynthesizer:
    """Deterministic speech-like signal for integration tests and UI evaluation."""

    sample_rate = 24000

    def synthesize(
        self,
        text: str,
        language: LanguageCode,
        instruction: str,
        output_path: Path,
        *,
        seed: int,
        target_duration_ms: int,
        profile: PerformanceProfile,
    ) -> None:
        sample_count = max(1, round(target_duration_ms * self.sample_rate / 1000))
        time = np.arange(sample_count, dtype=np.float64) / self.sample_rate
        digest = hashlib.sha256(f"{text}|{language}|{seed}".encode()).digest()
        base_frequency = 125 + digest[0]
        profile_contour = np.array(
            [value if value is not None else 0.0 for value in profile.relative_f0_st],
            dtype=np.float64,
        )
        if profile_contour.size == 0:
            profile_contour = np.zeros(1, dtype=np.float64)
        contour = np.interp(
            np.linspace(0, max(1, len(profile.relative_f0_st) - 1), sample_count),
            np.arange(len(profile_contour)),
            profile_contour,
        )
        frequency = base_frequency * np.power(2.0, contour / 12)
        phase = 2 * np.pi * np.cumsum(frequency) / self.sample_rate
        audio = 0.15 * (np.sin(phase) + 0.35 * np.sin(2 * phase))
        envelope = np.minimum(1, time * 30) * np.minimum(1, (target_duration_ms / 1000 - time) * 30)
        for pause in profile.pauses:
            start = max(0, round(pause.start_ms * self.sample_rate / 1000))
            end = min(sample_count, start + round(pause.duration_ms * self.sample_rate / 1000))
            envelope[start:end] *= 0.02
        audio *= np.clip(envelope, 0, 1)
        write_audio_atomic(output_path, audio.astype(np.float32), self.sample_rate)


class QwenVoiceDesignSynthesizer:
    def __init__(self, worker: WorkerClient, model: ModelSpec, *, offline: bool = True) -> None:
        self.worker = worker
        self.model = model
        self.offline = offline

    def synthesize(
        self,
        text: str,
        language: LanguageCode,
        instruction: str,
        output_path: Path,
        *,
        seed: int,
        target_duration_ms: int,
        profile: PerformanceProfile,
    ) -> None:
        self.worker.run(
            WorkerRequest(
                request_id=uuid4().hex,
                stage="donor_tts",
                model=self.model,
                output_path=output_path,
                offline=self.offline,
                payload={
                    "text": text,
                    "language": {"en": "English", "ko": "Korean", "ja": "Japanese"}[language],
                    "instruction": instruction,
                    "seed": seed,
                },
            )
        )


class ChatterboxDirectSynthesizer:
    def __init__(self, worker: WorkerClient, model: ModelSpec, *, offline: bool = True) -> None:
        self.worker = worker
        self.model = model
        self.offline = offline

    def synthesize(
        self,
        text: str,
        language: LanguageCode,
        actor_reference: Path,
        output_path: Path,
        *,
        seed: int,
        target_duration_ms: int | None = None,
        pauses: list[Pause] | None = None,
    ) -> None:
        self.worker.run(
            WorkerRequest(
                request_id=uuid4().hex,
                stage="direct_tts",
                model=self.model,
                output_path=output_path,
                offline=self.offline,
                payload={
                    "text": text,
                    "language": language,
                    "actor_reference": str(actor_reference),
                    "seed": seed,
                },
            )
        )


class MossDirectSynthesizer:
    def __init__(self, worker: WorkerClient, model: ModelSpec, *, offline: bool = True) -> None:
        self.worker = worker
        self.model = model
        self.offline = offline

    def synthesize(
        self,
        text: str,
        language: LanguageCode,
        actor_reference: Path,
        output_path: Path,
        *,
        seed: int,
        target_duration_ms: int | None = None,
        pauses: list[Pause] | None = None,
    ) -> None:
        self.worker.run(
            WorkerRequest(
                request_id=uuid4().hex,
                stage="moss_tts",
                model=self.model,
                output_path=output_path,
                offline=self.offline,
                payload={
                    "text": text,
                    "language": language,
                    "actor_reference": str(actor_reference),
                    "seed": seed,
                    "target_duration_ms": target_duration_ms,
                    "pauses": [[pause.start_ms, pause.duration_ms] for pause in pauses or []],
                },
            )
        )
