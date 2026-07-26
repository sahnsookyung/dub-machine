from __future__ import annotations

import os
from pathlib import Path

import pytest

from dubcore.benchmark import run_benchmark
from dubcore.config import Settings
from dubcore.model_cache import verify_snapshot_inventory
from dubcore.storage import file_sha256, read_json
from dubcore.worker_protocol import component_catalog

pytestmark = pytest.mark.model


def _required_path(environment_name: str) -> Path:
    value = os.environ.get(environment_name)
    if not value:
        pytest.skip(f"{environment_name} is required for the real-model qualification lane")
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        pytest.skip(f"{environment_name} does not identify a file: {path}")
    return path


def test_cached_core_snapshots_match_complete_hash_inventory() -> None:
    inventory_path = _required_path("DUB_MODEL_CACHE_INVENTORY")
    document = read_json(inventory_path)
    manifest_path = Path("models/manifest.lock.json").resolve()
    assert document["manifest_hash"] == file_sha256(manifest_path)
    snapshots = document.get("snapshots")
    assert isinstance(snapshots, dict)

    _manifest, catalog, ownership = component_catalog(manifest_path)
    identities = {
        f"{model.repository}@{model.revision}"
        for component_id, model in catalog.items()
        if ownership[component_id] == "core"
        and model.enabled
        and not model.repository.startswith("local/")
    }
    assert identities <= set(snapshots)
    for identity in sorted(identities):
        expected = snapshots[identity]
        assert isinstance(expected, dict)
        snapshot_path = Path(str(expected["snapshot_path"]))
        assert verify_snapshot_inventory(snapshot_path, expected) == []


def test_real_model_smoke_corpus_completes_offline(tmp_path: Path) -> None:
    corpus_path = _required_path("DUB_MODEL_TEST_CORPUS")
    settings = Settings(model_backend="local", offline=True)
    settings.prepare()

    report = run_benchmark(
        corpus_path,
        tmp_path / "real-model-smoke",
        settings,
        tier="smoke",
    )

    assert report["tier_corpus_validated"] is True
    assert report["model_backend"] == "local"
    assert report["results"]
    assert all(row["status"] == "complete" for row in report["results"])
