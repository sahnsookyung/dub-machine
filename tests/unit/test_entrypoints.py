from __future__ import annotations

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

import apps.api.jobs.runner as runner
import apps.api.main as api_main
from workers.chatterbox_worker import main as chatterbox_main
from workers.evaluation_worker import main as evaluation_main
from workers.mlx_worker import main as mlx_main
from workers.moss_worker import main as moss_main


@pytest.mark.asyncio
async def test_external_worker_entrypoint_lifecycle(tmp_path: Path, monkeypatch) -> None:
    events: list[str] = []
    settings = SimpleNamespace(
        database_path=tmp_path / "db.sqlite3",
        job_poll_seconds=0.1,
        job_lease_seconds=30,
        max_job_attempts=2,
    )

    class Store:
        def __init__(self, path):
            assert path == settings.database_path

        async def initialize(self):
            events.append("store.initialize")

    class Service:
        def __init__(self, _settings, _store):
            events.append("service.create")

        def close(self):
            events.append("service.close")

    class Worker:
        def __init__(self, _store, _service, poll, **kwargs):
            assert poll == 0.1
            assert kwargs == {"lease_seconds": 30, "max_attempts": 2}

        async def run(self):
            events.append("worker.run")

        def stop(self):
            events.append("worker.stop")

    monkeypatch.setattr(runner, "get_settings", lambda: settings)
    monkeypatch.setattr(runner, "Store", Store)
    monkeypatch.setattr(runner, "WorkstationService", Service)
    monkeypatch.setattr(runner, "LocalWorker", Worker)
    await runner._main()
    assert events == [
        "store.initialize",
        "service.create",
        "worker.run",
        "worker.stop",
        "service.close",
    ]


def test_entrypoint_run_functions(tmp_path: Path, monkeypatch) -> None:
    ran: list[object] = []

    async def fake_main():
        ran.append("worker")

    monkeypatch.setattr(runner, "_main", fake_main)
    runner.run()
    assert ran == ["worker"]

    settings = SimpleNamespace(api_host="127.0.0.1", api_port=9123)
    monkeypatch.setattr(api_main, "get_settings", lambda: settings)
    monkeypatch.setattr(api_main.uvicorn, "run", lambda *args, **kwargs: ran.append((args, kwargs)))
    api_main.run()
    args, kwargs = ran[-1]
    assert args == ("apps.api.main:app",)
    assert kwargs["port"] == 9123


@pytest.mark.parametrize(
    ("module_name", "worker_module"),
    [
        ("workers.chatterbox_worker.__main__", chatterbox_main),
        ("workers.evaluation_worker.__main__", evaluation_main),
        ("workers.mlx_worker.__main__", mlx_main),
        ("workers.moss_worker.__main__", moss_main),
    ],
)
def test_worker_module_entrypoints(module_name, worker_module, monkeypatch) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(worker_module, "main", lambda: calls.append(True))
    runpy.run_module(module_name, run_name="__main__")
    assert calls == [True]
