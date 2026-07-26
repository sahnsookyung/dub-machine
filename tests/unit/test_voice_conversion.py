from __future__ import annotations

from pathlib import Path

import pytest

from dubcore.voice_conversion import ChatterboxVoiceConverter, PassthroughVoiceConverter
from dubcore.worker_protocol import ModelSpec, WorkerRequest, WorkerResponse


class _Worker:
    def __init__(self) -> None:
        self.requests: list[WorkerRequest] = []

    def run(self, request: WorkerRequest) -> WorkerResponse:
        self.requests.append(request)
        return WorkerResponse(request_id=request.request_id, ok=True)

    def close(self) -> None:
        return None


def test_passthrough_voice_conversion_copies_donor_and_rejects_identity(
    tmp_path: Path,
) -> None:
    donor = tmp_path / "donor.wav"
    actor = tmp_path / "actor.wav"
    output = tmp_path / "nested" / "output.wav"
    donor.write_bytes(b"donor")
    actor.write_bytes(b"actor")
    converter = PassthroughVoiceConverter()

    converter.convert(donor, actor, output, seed=1)

    assert output.read_bytes() == b"donor"
    with pytest.raises(ValueError, match="different"):
        converter.convert(donor, donor, output, seed=1)


def test_chatterbox_voice_conversion_builds_offline_worker_request(tmp_path: Path) -> None:
    donor = tmp_path / "donor.wav"
    actor = tmp_path / "actor.wav"
    output = tmp_path / "output.wav"
    donor.touch()
    actor.touch()
    worker = _Worker()
    model = ModelSpec(
        repository="example/chatterbox",
        revision="1" * 40,
        license="MIT",
    )
    converter = ChatterboxVoiceConverter(worker, model)

    converter.convert(donor, actor, output, seed=42)

    request = worker.requests[0]
    assert request.stage == "voice_conversion"
    assert request.output_path == output
    assert request.offline
    assert request.payload == {
        "donor_audio": str(donor),
        "actor_reference": str(actor),
        "seed": 42,
    }
    with pytest.raises(ValueError, match="different"):
        converter.convert(actor, actor, output, seed=42)
