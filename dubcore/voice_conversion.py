from __future__ import annotations

import shutil
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from dubcore.worker_protocol import ModelSpec, WorkerClient, WorkerRequest


class VoiceConverter(Protocol):
    watermark_present: bool

    def convert(
        self, donor_audio: Path, actor_reference: Path, output_path: Path, *, seed: int
    ) -> None: ...


class PassthroughVoiceConverter:
    watermark_present = False

    def convert(
        self, donor_audio: Path, actor_reference: Path, output_path: Path, *, seed: int
    ) -> None:
        if donor_audio.resolve() == actor_reference.resolve():
            raise ValueError("donor audio and actor reference must be different files")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(donor_audio, output_path)


class ChatterboxVoiceConverter:
    watermark_present = True

    def __init__(self, worker: WorkerClient, model: ModelSpec, *, offline: bool = True) -> None:
        self.worker = worker
        self.model = model
        self.offline = offline

    def convert(
        self, donor_audio: Path, actor_reference: Path, output_path: Path, *, seed: int
    ) -> None:
        if donor_audio.resolve() == actor_reference.resolve():
            raise ValueError("donor audio and actor reference must be different files")
        self.worker.run(
            WorkerRequest(
                request_id=uuid4().hex,
                stage="voice_conversion",
                model=self.model,
                output_path=output_path,
                offline=self.offline,
                payload={
                    "donor_audio": str(donor_audio),
                    "actor_reference": str(actor_reference),
                    "seed": seed,
                },
            )
        )
