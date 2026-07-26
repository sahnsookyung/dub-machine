from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from dubcore.maintenance import (
    find_abandoned_temporary_paths,
    remove_abandoned_temporary_paths,
)


def _make_old(path: Path, now: datetime) -> None:
    timestamp = (now - timedelta(days=2)).timestamp()
    os.utime(path, (timestamp, timestamp))


def test_storage_cleanup_only_returns_old_unregistered_managed_temporary_paths(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 7, 25, tzinfo=UTC)
    old_temporary = tmp_path / ".render_attempt-staging"
    old_temporary.mkdir()
    (old_temporary / "audio.wav").write_bytes(b"audio")
    _make_old(old_temporary / "audio.wav", now)
    _make_old(old_temporary, now)
    registered = tmp_path / ".render_registered-staging"
    registered.mkdir()
    registered_audio = registered / "audio.wav"
    registered_audio.write_bytes(b"registered")
    _make_old(registered_audio, now)
    _make_old(registered, now)
    ordinary = tmp_path / "project.json"
    ordinary.write_text("{}", encoding="utf-8")
    _make_old(ordinary, now)
    recent = tmp_path / ".render_recent-staging"
    recent.mkdir()

    candidates = find_abandoned_temporary_paths(
        tmp_path,
        registered_paths={registered_audio},
        older_than=timedelta(hours=24),
        now=now,
    )

    assert [item["relative_path"] for item in candidates] == [old_temporary.name]
    assert candidates[0]["size_bytes"] == 5
    assert remove_abandoned_temporary_paths(tmp_path, candidates) == [old_temporary.name]
    assert not old_temporary.exists()
    assert registered.exists() and ordinary.exists() and recent.exists()


def test_storage_cleanup_refuses_unclassified_or_external_paths(tmp_path: Path) -> None:
    ordinary = tmp_path / "ordinary"
    ordinary.mkdir()
    with pytest.raises(ValueError, match="unsafe maintenance path"):
        remove_abandoned_temporary_paths(
            tmp_path,
            [{"path": str(ordinary)}],
        )
    with pytest.raises(ValueError, match="escapes managed storage"):
        remove_abandoned_temporary_paths(
            tmp_path,
            [{"path": str(tmp_path.parent / ".render_external-staging")}],
        )


def test_storage_cleanup_handles_files_limits_symlinks_and_disappeared_paths(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 7, 25, tzinfo=UTC)
    first = tmp_path / ".cache.tmp"
    first.write_bytes(b"123")
    second = tmp_path / ".weights.incomplete-download"
    second.write_bytes(b"4567")
    link = tmp_path / ".linked.tmp"
    link.symlink_to(first)
    for path in (first, second):
        _make_old(path, now)

    limited = find_abandoned_temporary_paths(
        tmp_path,
        registered_paths=set(),
        older_than=timedelta(hours=24),
        now=now,
        max_items=1,
    )
    assert len(limited) == 1
    assert limited[0]["kind"] == "file"
    assert limited[0]["size_bytes"] in {3, 4}
    assert limited[0]["relative_path"] != link.name

    candidates = find_abandoned_temporary_paths(
        tmp_path,
        registered_paths=set(),
        older_than=timedelta(hours=24),
        now=now,
    )
    first.unlink()
    removed = remove_abandoned_temporary_paths(tmp_path, candidates)
    assert removed == [second.name]

    with pytest.raises(ValueError, match="unsafe maintenance path"):
        remove_abandoned_temporary_paths(tmp_path, [{"path": str(link)}])
