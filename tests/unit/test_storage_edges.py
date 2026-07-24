from __future__ import annotations

from pathlib import Path

import pytest

import dubcore.storage as storage


def test_storage_path_and_json_contracts(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    inside = root / "file.json"
    storage.atomic_write_json(inside, {"value": 1})
    assert storage.ensure_within(root, inside) == inside
    with pytest.raises(ValueError, match="escapes"):
        storage.ensure_within(root, tmp_path / "outside")

    array = root / "array.json"
    array.write_text("[1, 2]")
    with pytest.raises(ValueError, match="JSON object"):
        storage.read_json(array)
    assert storage.safe_component("..") == "file"
    assert storage.safe_component("unsafe name.wav") == "unsafe_name.wav"
    request = root / "request.json"
    request.write_text("{}")
    assert storage.validated_worker_paths(request, root / "response.json") == (
        request,
        root / "response.json",
    )
    with pytest.raises(ValueError, match="must differ"):
        storage.validated_worker_paths(request, request)
    with pytest.raises(ValueError, match="escapes"):
        storage.validated_worker_paths(request, tmp_path / "response.json")

    copy = root / "copy.json"
    copy.write_bytes(inside.read_bytes())
    assert storage.files_identical(inside, copy)
    assert storage.files_identical(inside, inside)


def test_atomic_writes_remove_temporary_file_on_failure(tmp_path: Path, monkeypatch) -> None:
    destination = tmp_path / "value.txt"

    def fail_replace(_source, _destination):
        raise OSError("replace failed")

    monkeypatch.setattr(storage.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        storage.atomic_write_text(destination, "text")
    with pytest.raises(OSError, match="replace failed"):
        storage.atomic_write_json(tmp_path / "value.json", {"value": 1})
    assert list(tmp_path.glob("*.tmp")) == []
