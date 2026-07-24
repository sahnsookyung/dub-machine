from __future__ import annotations

from pathlib import Path

import pytest

from dubcore.asr import MlxForcedAligner, MlxWhisperRecognizer, Qwen3SpeechRecognizer
from dubcore.worker_protocol import ModelSpec, WorkerResponse

MODEL = ModelSpec(
    repository="example/asr",
    revision="a" * 40,
    license="MIT",
    adapter="mlx_whisper",
    runtime="mlx",
)


class Worker:
    def __init__(self, result):
        self.result = result
        self.request = None

    def run(self, request):
        self.request = request
        return WorkerResponse(request_id=request.request_id, ok=True, result=self.result)

    def close(self):
        pass


def test_mlx_recognizer_validates_confidence_and_speech_probability() -> None:
    result = {
        "text": "hello",
        "language": "en",
        "words": [{"text": "hello", "start_ms": 0, "end_ms": 500, "confidence": 0.9}],
        "average_confidence": 0.9,
        "no_speech_probability": 0.1,
    }
    worker = Worker(result)
    recognizer = MlxWhisperRecognizer(worker, MODEL, offline=True)
    transcript = recognizer.transcribe(Path("audio.wav"), "en", hint="hello")
    assert transcript.text == "hello"
    assert worker.request.payload["hint"] == "hello"
    assert worker.request.offline is True
    assert isinstance(Qwen3SpeechRecognizer(worker, MODEL), MlxWhisperRecognizer)

    worker.result = {**result, "no_speech_probability": 0.9}
    with pytest.raises(ValueError, match="probable non-speech"):
        recognizer.transcribe(Path("audio.wav"), "en")
    worker.result = {**result, "average_confidence": 0.1}
    with pytest.raises(ValueError, match="confidence is too low"):
        recognizer.transcribe(Path("audio.wav"), "en")


def test_mlx_forced_aligner_maps_worker_anchors() -> None:
    worker = Worker(
        {
            "anchors": [
                {
                    "text": "hello",
                    "start_ms": 10,
                    "end_ms": 500,
                    "unit": "word",
                    "confidence": 0.8,
                    "source": "forced-aligner",
                }
            ]
        }
    )
    anchors = MlxForcedAligner(worker, MODEL, offline=False).align(Path("audio.wav"), "hello", "en")
    assert anchors[0].text == "hello"
    assert worker.request.stage == "forced_alignment"
    assert worker.request.offline is False
