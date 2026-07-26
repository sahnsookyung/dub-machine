from __future__ import annotations

from pathlib import Path

import pytest

from dubcore.model_cache import (
    cache_inventory_document,
    snapshot_inventory,
    verify_snapshot_inventory,
)


def test_snapshot_inventory_hashes_every_file_and_detects_changes(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    weights = snapshot / "weights"
    weights.mkdir()
    (weights / "model.bin").write_bytes(b"weights")

    inventory = snapshot_inventory(snapshot, "example/model", "1" * 40)
    assert inventory["file_count"] == 2
    assert [item["path"] for item in inventory["files"]] == [
        "config.json",
        "weights/model.bin",
    ]
    assert verify_snapshot_inventory(snapshot, inventory) == []

    (weights / "model.bin").write_bytes(b"changed")
    errors = verify_snapshot_inventory(snapshot, inventory)
    assert any("snapshot_digest mismatch" in error for error in errors)


def test_cache_inventory_document_is_stably_ordered() -> None:
    document = cache_inventory_document(
        {"z": {"revision": "z"}, "a": {"revision": "a"}},
        manifest_hash="2" * 64,
    )
    assert list(document["snapshots"]) == ["a", "z"]


def test_snapshot_inventory_rejects_empty_snapshot_and_missing_identity(
    tmp_path: Path,
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no files"):
        snapshot_inventory(empty, "example/model", "1" * 40)

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "model.bin").write_bytes(b"weights")
    assert verify_snapshot_inventory(snapshot, {}) == [
        "inventory is missing repository or revision"
    ]


def test_snapshot_inventory_reports_each_identity_mismatch(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "model.bin").write_bytes(b"weights")
    expected = snapshot_inventory(snapshot, "example/model", "1" * 40)
    expected.update(
        {
            "repository": "other/model",
            "revision": "2" * 40,
            "file_count": 99,
            "snapshot_digest": "0" * 64,
            "snapshot_path": str(tmp_path / "different"),
        }
    )

    errors = verify_snapshot_inventory(snapshot, expected)

    assert len(errors) == 3
    assert any("snapshot_path mismatch" in error for error in errors)
    assert any("snapshot_digest mismatch" in error for error in errors)
    assert any("file_count mismatch" in error for error in errors)
