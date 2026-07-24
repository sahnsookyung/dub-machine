from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from dubcore.worker_protocol import (
    PersistentSubprocessWorker,
    ResilientWorker,
    SubprocessWorker,
    WorkerExecutionError,
    WorkerRequest,
)


class CloseTrackingWorker:
    def __init__(self) -> None:
        self.close_count = 0

    def close(self) -> None:
        self.close_count += 1


@pytest.mark.parametrize("method", ["cancel", "close"])
def test_resilient_worker_stops_persistent_and_disposable_workers(method: str) -> None:
    persistent = CloseTrackingWorker()
    disposable = CloseTrackingWorker()
    resilient = ResilientWorker(persistent, disposable)  # type: ignore[arg-type]

    getattr(resilient, method)()

    assert persistent.close_count == 1
    assert disposable.close_count == 1


def test_persistent_worker_handshake_inference_unload_and_shutdown() -> None:
    worker = PersistentSubprocessWorker(
        Path(sys.executable),
        "tests.fixtures.protocol_worker",
        timeout_seconds=5,
    )
    try:
        response = worker.run(
            WorkerRequest(request_id="request-1", stage="echo", payload={"value": 4})
        )
        assert response.result == {"echo": {"value": 4}, "stage": "echo"}
        assert [event.state for event in response.progress] == ["started", "completed"]
        assert "echo" in worker.capabilities
        worker.unload()
    finally:
        worker.close()


def test_expired_deadline_is_typed_failure_and_worker_recovers() -> None:
    worker = PersistentSubprocessWorker(
        Path(sys.executable),
        "tests.fixtures.protocol_worker",
        timeout_seconds=5,
    )
    try:
        with pytest.raises(WorkerExecutionError, match="deadline"):
            worker.run(
                WorkerRequest(
                    request_id="expired",
                    stage="echo",
                    deadline_unix_ms=round(time.time() * 1000) - 1,
                )
            )
        response = worker.run(
            WorkerRequest(request_id="after-error", stage="echo", payload={"ok": True})
        )
        assert response.result["echo"] == {"ok": True}
    finally:
        worker.close()


def test_resilient_worker_reports_process_death_after_disposable_fallback() -> None:
    resilient = ResilientWorker(
        PersistentSubprocessWorker(
            Path(sys.executable),
            "tests.fixtures.dead_worker",
            timeout_seconds=2,
        ),
        SubprocessWorker(
            Path(sys.executable),
            "tests.fixtures.dead_worker",
            timeout_seconds=2,
        ),
    )
    with pytest.raises(WorkerExecutionError, match="worker failed"):
        resilient.run(WorkerRequest(request_id="dead", stage="echo"))
    resilient.close()
