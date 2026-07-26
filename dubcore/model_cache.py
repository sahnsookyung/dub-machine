from __future__ import annotations

from pathlib import Path
from typing import Any

from dubcore.provenance import canonical_json_hash
from dubcore.storage import file_sha256

INVENTORY_SCHEMA_VERSION = 1
INVENTORY_FILENAME = ".dub-machine-inventory.json"


def snapshot_inventory(path: Path, repository: str, revision: str) -> dict[str, Any]:
    snapshot = path.resolve(strict=True)
    files = []
    for candidate in sorted(snapshot.rglob("*"), key=lambda item: item.as_posix()):
        if not candidate.is_file() or candidate.name == INVENTORY_FILENAME:
            continue
        relative = candidate.relative_to(snapshot).as_posix()
        files.append(
            {
                "path": relative,
                "size": candidate.stat().st_size,
                "sha256": file_sha256(candidate),
            }
        )
    if not files:
        raise ValueError(f"model snapshot contains no files: {snapshot}")
    digest = canonical_json_hash(files)
    return {
        "repository": repository,
        "revision": revision,
        "snapshot_path": str(snapshot),
        "snapshot_digest": digest,
        "file_count": len(files),
        "files": files,
    }


def verify_snapshot_inventory(path: Path, expected: dict[str, Any]) -> list[str]:
    repository = str(expected.get("repository", ""))
    revision = str(expected.get("revision", ""))
    if not repository or not revision:
        return ["inventory is missing repository or revision"]
    actual = snapshot_inventory(path, repository, revision)
    errors = []
    for field in ("snapshot_path", "snapshot_digest", "file_count"):
        if actual[field] != expected.get(field):
            errors.append(
                f"{field} mismatch: expected {expected.get(field)!r}, got {actual[field]!r}"
            )
    return errors


def cache_inventory_document(
    snapshots: dict[str, dict[str, Any]],
    *,
    manifest_hash: str,
) -> dict[str, Any]:
    return {
        "schema_version": INVENTORY_SCHEMA_VERSION,
        "manifest_hash": manifest_hash,
        "snapshots": dict(sorted(snapshots.items())),
    }
