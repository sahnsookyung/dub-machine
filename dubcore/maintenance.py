from __future__ import annotations

import re
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from dubcore.storage import ensure_within

ABANDONED_RENDER_DIRECTORY = re.compile(r"^\.render_[A-Za-z0-9._-]+-")


def _is_cleanup_name(path: Path) -> bool:
    return path.name.startswith(".") and (
        path.name.endswith(".tmp")
        or ".incomplete-" in path.name
        or bool(ABANDONED_RENDER_DIRECTORY.match(path.name))
    )


def _path_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(
        candidate.stat().st_size
        for candidate in path.rglob("*")
        if candidate.is_file() and not candidate.is_symlink()
    )


def find_abandoned_temporary_paths(
    data_root: Path,
    *,
    registered_paths: set[Path],
    older_than: timedelta,
    now: datetime | None = None,
    max_items: int = 1_000,
) -> list[dict[str, Any]]:
    root = data_root.resolve(strict=True)
    reference_time = now or datetime.now(UTC)
    cutoff = reference_time.timestamp() - older_than.total_seconds()
    registered = {path.resolve() for path in registered_paths}
    candidates = []
    for path in root.rglob(".*"):
        if len(candidates) >= max_items:
            break
        if path.is_symlink() or not _is_cleanup_name(path):
            continue
        managed = ensure_within(root, path)
        try:
            modified = managed.stat().st_mtime
        except FileNotFoundError:
            continue
        if modified > cutoff:
            continue
        if any(
            registered_path == managed or registered_path.is_relative_to(managed)
            for registered_path in registered
        ):
            continue
        candidates.append(
            {
                "path": str(managed),
                "relative_path": str(managed.relative_to(root)),
                "kind": "directory" if managed.is_dir() else "file",
                "size_bytes": _path_size(managed),
                "modified_at": datetime.fromtimestamp(modified, UTC).isoformat(),
            }
        )
    return sorted(candidates, key=lambda item: str(item["relative_path"]))


def remove_abandoned_temporary_paths(
    data_root: Path,
    candidates: list[dict[str, Any]],
) -> list[str]:
    root = data_root.resolve(strict=True)
    removed = []
    for candidate in candidates:
        requested_path = Path(str(candidate["path"]))
        if requested_path.is_symlink():
            raise ValueError(f"refusing to remove an unsafe maintenance path: {requested_path}")
        path = ensure_within(root, requested_path)
        if not _is_cleanup_name(path):
            raise ValueError(f"refusing to remove an unsafe maintenance path: {path}")
        if not path.exists():
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        removed.append(str(path.relative_to(root)))
    return removed
