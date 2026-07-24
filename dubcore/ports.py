from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from dubcore.models import (
    AlignmentAnchor,
    DeliveryProfile,
    Emphasis,
    LanguageCode,
    PerformanceProfile,
    Transcript,
    TranslationBundle,
)


class WorkerClient(Protocol):
    def run(self, request: Any) -> Any: ...

    def close(self) -> None: ...


class VoiceActivityDetector(Protocol):
    def probabilities(self, audio_path: Path, *, frame_hop_ms: int = 10) -> list[float]: ...


class SpeechRecognizer(Protocol):
    def transcribe(
        self,
        audio_path: Path,
        language: LanguageCode,
        *,
        hint: str = "",
    ) -> Transcript: ...


class ForcedAligner(Protocol):
    def align(
        self,
        audio_path: Path,
        text: str,
        language: LanguageCode,
    ) -> list[AlignmentAnchor]: ...


class ProsodyExtractor(Protocol):
    def analyze(self, audio_path: Path, transcript: Transcript) -> PerformanceProfile: ...


class LiteralTranslator(Protocol):
    def translate_literal(
        self,
        source_text: str,
        source_language: LanguageCode,
        target_language: LanguageCode,
        *,
        context: Any,
    ) -> str: ...


class DubbingAdapter(Protocol):
    def adapt(
        self,
        literal_translation: str,
        source_text: str,
        source_language: LanguageCode,
        target_language: LanguageCode,
        target_duration_ms: int,
        emphasis: list[Emphasis],
        *,
        context: Any,
    ) -> TranslationBundle: ...


class TranslationEvaluator(Protocol):
    def evaluate(
        self,
        bundle: TranslationBundle,
        source_text: str,
        source_language: LanguageCode,
        target_language: LanguageCode,
        *,
        context: Any,
    ) -> TranslationBundle: ...


class SpeakerVerifier(Protocol):
    model_id: str

    def embed(self, audio_path: Path) -> list[float]: ...

    def similarity(self, left: Path, right: Path) -> float: ...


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
        pauses: list[tuple[int, int]] | None = None,
    ) -> None: ...


class VoiceConverter(Protocol):
    watermark_present: bool

    def convert(
        self,
        donor_audio: Path,
        actor_reference: Path,
        output_path: Path,
        *,
        seed: int,
    ) -> None: ...


class SourceSeparator(Protocol):
    def separate(
        self,
        source_audio: Path,
        target_path: Path,
        residual_path: Path,
        *,
        description: str,
    ) -> None: ...


class RenderQualityAssessor(Protocol):
    def assess(self, **inputs: Any) -> Any: ...


class DialogueMixer(Protocol):
    def mix(
        self,
        background: Path,
        placements: list[Any],
        destination: Path,
        profile: DeliveryProfile,
    ) -> dict[str, Any]: ...
