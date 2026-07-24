from __future__ import annotations

from pathlib import Path

import apps.api.jobs.handlers as handlers_module
from apps.api.database.store import Store
from apps.api.jobs.handlers import JobHandlers
from dubcore.config import Settings
from dubcore.storage import atomic_write_json, read_json


class FakeDependencies:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_job_dependencies_follow_each_project_model_lock(tmp_path: Path) -> None:
    manifest = read_json(Path("models/manifest.lock.json"))
    projects = tmp_path / "projects"
    first_dir = projects / "project_1"
    second_dir = projects / "project_2"
    first_dir.mkdir(parents=True)
    second_dir.mkdir(parents=True)
    atomic_write_json(first_dir / "model-manifest.lock.json", manifest)
    changed = {
        **manifest,
        "translation": {
            **manifest["translation"],
            "revision": "a" * 40,
        },
    }
    atomic_write_json(second_dir / "model-manifest.lock.json", changed)
    settings = Settings(
        data_root=projects,
        database_path=tmp_path / "db.sqlite3",
        model_manifest=Path("models/manifest.lock.json"),
        model_backend="demo",
    )
    handlers = JobHandlers(
        settings,
        Store(settings.database_path),
        lambda project_id: projects / project_id,
        lambda segment: projects / segment.project_id / "segments" / segment.id,
    )

    first = handlers._dependencies_for_project("project_1")
    second = handlers._dependencies_for_project("project_2")

    assert first.manifest.translation.revision == manifest["translation"]["revision"]
    assert second.manifest.translation.revision == "a" * 40
    assert handlers._dependencies_for_project("project_1") is first


def test_manifest_rotation_closes_stale_project_workers(tmp_path: Path, monkeypatch) -> None:
    project_dir = tmp_path / "projects" / "project_1"
    project_dir.mkdir(parents=True)
    manifest_path = project_dir / "model-manifest.lock.json"
    manifest = read_json(Path("models/manifest.lock.json"))
    atomic_write_json(manifest_path, manifest)
    created: list[FakeDependencies] = []

    def build_fake_dependencies(*_args, **_kwargs):
        dependencies = FakeDependencies()
        created.append(dependencies)
        return dependencies

    monkeypatch.setattr(handlers_module, "build_dependencies", build_fake_dependencies)
    settings = Settings(
        data_root=tmp_path / "projects",
        database_path=tmp_path / "db.sqlite3",
        model_manifest=Path("models/manifest.lock.json"),
    )
    handlers = JobHandlers(
        settings,
        Store(settings.database_path),
        lambda project_id: settings.data_root / project_id,
        lambda segment: settings.data_root / segment.project_id / "segments" / segment.id,
    )

    first = handlers._dependencies_for_project("project_1")
    atomic_write_json(
        manifest_path,
        {
            **manifest,
            "translation": {**manifest["translation"], "revision": "b" * 40},
        },
    )
    second = handlers._dependencies_for_project("project_1")

    assert first is created[0]
    assert second is created[1]
    assert first.closed is True
    assert second.closed is False
    handlers.close()
    assert second.closed is True
