from __future__ import annotations

from pathlib import Path
from typing import Protocol
from uuid import uuid4

from dubcore.audio import duration_ms
from dubcore.models import AlignmentAnchor, LanguageCode, Transcript, WordTimestamp
from dubcore.worker_protocol import ModelSpec, WorkerClient, WorkerRequest


class SpeechRecognizer(Protocol):
    def transcribe(
        self, audio_path: Path, language: LanguageCode, *, hint: str = ""
    ) -> Transcript: ...


class DemoSpeechRecognizer:
    """Sidecar/hint recognizer used to exercise the application without model downloads."""

    def transcribe(self, audio_path: Path, language: LanguageCode, *, hint: str = "") -> Transcript:
        sidecar = audio_path.with_suffix(".txt")
        text = hint.strip() or (
            sidecar.read_text(encoding="utf-8").strip() if sidecar.is_file() else ""
        )
        if not text:
            return Transcript(
                text="",
                language=language,
                words=[],
                average_confidence=0.0,
                no_speech_probability=1.0,
            )
        tokens = text.split()
        clip_duration = duration_ms(audio_path)
        window = max(1, clip_duration // len(tokens))
        words = [
            WordTimestamp(
                text=token,
                start_ms=index * window,
                end_ms=clip_duration if index == len(tokens) - 1 else (index + 1) * window,
                confidence=1.0,
            )
            for index, token in enumerate(tokens)
        ]
        return Transcript(
            text=text,
            language=language,
            words=words,
            average_confidence=1.0,
            no_speech_probability=0.0,
        )


class MlxWhisperRecognizer:
    def __init__(self, worker: WorkerClient, model: ModelSpec, *, offline: bool = True) -> None:
        self.worker = worker
        self.model = model
        self.offline = offline

    def transcribe(self, audio_path: Path, language: LanguageCode, *, hint: str = "") -> Transcript:
        response = self.worker.run(
            WorkerRequest(
                request_id=uuid4().hex,
                stage="asr",
                model=self.model,
                offline=self.offline,
                payload={
                    "audio_path": str(audio_path),
                    "language": language,
                    "word_timestamps": True,
                    "no_speech_threshold": 0.6,
                    "hint": hint,
                },
            )
        )
        transcript = Transcript.model_validate(response.result)
        if transcript.no_speech_probability is not None and transcript.no_speech_probability > 0.8:
            raise ValueError("ASR rejected the segment as probable non-speech")
        if transcript.average_confidence is not None and transcript.average_confidence < 0.25:
            raise ValueError("ASR confidence is too low; correct or replace the segment")
        return transcript


class Qwen3SpeechRecognizer(MlxWhisperRecognizer):
    """Qwen3-ASR adapter; the worker selects the implementation from the manifest."""


class ForcedAligner(Protocol):
    def align(
        self,
        audio_path: Path,
        text: str,
        language: LanguageCode,
        *,
        unit: str = "word",
    ) -> list[AlignmentAnchor]: ...


class TranscriptForcedAligner:
    """Compatibility aligner using independently obtained transcript timestamps."""

    def __init__(self, recognizer: SpeechRecognizer) -> None:
        self.recognizer = recognizer

    def align(
        self,
        audio_path: Path,
        text: str,
        language: LanguageCode,
        *,
        unit: str = "word",
    ) -> list[AlignmentAnchor]:
        transcript = self.recognizer.transcribe(audio_path, language, hint=text)
        return [
            AlignmentAnchor(
                text=word.text,
                start_ms=word.start_ms,
                end_ms=word.end_ms,
                unit=unit,
                confidence=word.confidence,
                source="transcript-word-timestamps",
            )
            for word in transcript.words
        ]


class MlxForcedAligner:
    def __init__(self, worker: WorkerClient, model: ModelSpec, *, offline: bool = True) -> None:
        self.worker = worker
        self.model = model
        self.offline = offline

    def align(
        self,
        audio_path: Path,
        text: str,
        language: LanguageCode,
        *,
        unit: str = "word",
    ) -> list[AlignmentAnchor]:
        response = self.worker.run(
            WorkerRequest(
                request_id=uuid4().hex,
                stage="forced_alignment",
                model=self.model,
                offline=self.offline,
                payload={
                    "audio_path": str(audio_path),
                    "text": text,
                    "language": language,
                    "unit": unit,
                },
            )
        )
        return [
            AlignmentAnchor.model_validate(anchor) for anchor in response.result.get("anchors", [])
        ]
