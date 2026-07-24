from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import numpy as np

from dubcore.worker_protocol import ModelSpec, WorkerClient, WorkerRequest


class WorkerSpeakerVerifier:
    """Independent 3D-Speaker embedding adapter used only for QA and reference analysis."""

    def __init__(
        self,
        worker: WorkerClient,
        model: ModelSpec,
        *,
        offline: bool = True,
    ) -> None:
        self.worker = worker
        self.model = model
        self.offline = offline
        self.model_id = f"{model.repository}@{model.revision}"

    def embed(self, audio_path: Path) -> list[float]:
        response = self.worker.run(
            WorkerRequest(
                request_id=uuid4().hex,
                stage="speaker_embedding",
                model=self.model,
                payload={"audio_path": str(audio_path)},
                offline=self.offline,
            )
        )
        if not response.ok:
            raise RuntimeError(response.error or "speaker embedding worker failed")
        values = response.result.get("embedding")
        if not isinstance(values, list) or not values:
            raise ValueError("speaker embedding worker returned no embedding")
        return [float(value) for value in values]

    def similarity(self, left: Path, right: Path) -> float:
        left_embedding = np.asarray(self.embed(left), dtype=np.float64)
        right_embedding = np.asarray(self.embed(right), dtype=np.float64)
        if left_embedding.shape != right_embedding.shape:
            raise ValueError("speaker embedding dimensions do not match")
        denominator = float(np.linalg.norm(left_embedding) * np.linalg.norm(right_embedding))
        if denominator <= 0:
            raise ValueError("speaker embedding has zero norm")
        return float(np.dot(left_embedding, right_embedding) / denominator)
