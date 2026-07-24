from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from dubcore.models import Artifact
from dubcore.storage import ensure_within, file_sha256


def canonical_json_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_artifact(
    path: Path,
    *,
    managed_root: Path,
    kind: str,
    producer: str,
    parameters: dict[str, Any] | None = None,
    model_id: str | None = None,
    model_revision: str | None = None,
    input_artifact_ids: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    failure: dict[str, Any] | None = None,
) -> Artifact:
    managed_path = ensure_within(managed_root, path)
    if not managed_path.is_file():
        raise FileNotFoundError(managed_path)
    sha256 = file_sha256(managed_path)
    parameters_hash = canonical_json_hash(parameters or {})
    lineage = {
        "kind": kind,
        "sha256": sha256,
        "path": str(managed_path.relative_to(managed_root.resolve())),
        "producer": producer,
        "parameters_hash": parameters_hash,
        "model_id": model_id,
        "model_revision": model_revision,
        "inputs": sorted(input_artifact_ids or []),
    }
    artifact_id = f"artifact_{canonical_json_hash(lineage)}"
    return Artifact(
        id=artifact_id,
        kind=kind,
        sha256=sha256,
        path=managed_path,
        producer=producer,
        parameters_hash=parameters_hash,
        model_id=model_id,
        model_revision=model_revision,
        input_artifact_ids=input_artifact_ids or [],
        metadata=metadata or {},
        failure=failure,
    )
