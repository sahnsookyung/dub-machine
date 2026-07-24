from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Any

SAFE_COMPONENT = re.compile(r"[^A-Za-z0-9._-]+")


def safe_component(value: str, fallback: str = "file") -> str:
    sanitized = SAFE_COMPONENT.sub("_", Path(value).name).strip("._")
    return sanitized[:160] or fallback


def ensure_within(root: Path, candidate: Path) -> Path:
    root = root.resolve()
    candidate = candidate.resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"path escapes managed storage: {candidate}")
    return candidate


def validated_worker_paths(request_path: Path, response_path: Path) -> tuple[Path, Path]:
    """Validate one-shot worker IPC files against their private request directory."""
    request = request_path.expanduser().resolve(strict=True)
    if not request.is_file():
        raise ValueError(f"worker request is not a file: {request}")
    configured_root = os.environ.get("DUB_WORKER_ROOT")
    root = (
        Path(configured_root).expanduser().resolve(strict=True)
        if configured_root
        else request.parent
    )
    request = ensure_within(root, request)
    response = ensure_within(root, response_path.expanduser())
    if response == request:
        raise ValueError("worker response path must differ from the request path")
    if not response.parent.is_dir():
        raise ValueError(f"worker response directory does not exist: {response.parent}")
    return request, response


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n"
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(temp_name)
        raise


def atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(temp_name)
        raise


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def files_identical(left: Path, right: Path) -> bool:
    if left.resolve() == right.resolve():
        return True
    left_stat = left.stat()
    right_stat = right.stat()
    return left_stat.st_size == right_stat.st_size and file_sha256(left) == file_sha256(right)


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value
