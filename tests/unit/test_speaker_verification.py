from __future__ import annotations

from pathlib import Path

import pytest

from dubcore.speaker_verification import WorkerSpeakerVerifier
from dubcore.worker_protocol import ModelSpec, WorkerResponse

MODEL = ModelSpec(
    repository="example/speaker",
    revision="a" * 40,
    license="MIT",
    adapter="speaker",
    runtime="evaluation",
)


class Worker:
    def __init__(self, responses):
        self.responses = iter(responses)

    def run(self, request):
        value = next(self.responses)
        if isinstance(value, WorkerResponse):
            return value.model_copy(update={"request_id": request.request_id})
        return WorkerResponse(request_id=request.request_id, **value)

    def close(self):
        pass


def test_speaker_embedding_and_similarity() -> None:
    verifier = WorkerSpeakerVerifier(
        Worker(
            [
                {"ok": True, "result": {"embedding": [1, 0]}},
                {"ok": True, "result": {"embedding": [1, 0]}},
            ]
        ),
        MODEL,
    )
    assert verifier.similarity(Path("left.wav"), Path("right.wav")) == pytest.approx(1.0)
    assert verifier.model_id.endswith("@" + "a" * 40)


def test_speaker_worker_errors_and_invalid_embeddings() -> None:
    failed = WorkerSpeakerVerifier(
        Worker([{"ok": False, "error": "model failed"}]),
        MODEL,
    )
    with pytest.raises(RuntimeError, match="model failed"):
        failed.embed(Path("audio.wav"))

    missing = WorkerSpeakerVerifier(Worker([{"ok": True, "result": {}}]), MODEL)
    with pytest.raises(ValueError, match="no embedding"):
        missing.embed(Path("audio.wav"))

    dimensions = WorkerSpeakerVerifier(
        Worker(
            [
                {"ok": True, "result": {"embedding": [1, 0]}},
                {"ok": True, "result": {"embedding": [1, 0, 0]}},
            ]
        ),
        MODEL,
    )
    with pytest.raises(ValueError, match="dimensions"):
        dimensions.similarity(Path("left.wav"), Path("right.wav"))

    zero = WorkerSpeakerVerifier(
        Worker(
            [
                {"ok": True, "result": {"embedding": [0, 0]}},
                {"ok": True, "result": {"embedding": [0, 0]}},
            ]
        ),
        MODEL,
    )
    with pytest.raises(ValueError, match="zero norm"):
        zero.similarity(Path("left.wav"), Path("right.wav"))
