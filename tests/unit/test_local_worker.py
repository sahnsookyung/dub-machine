from __future__ import annotations

import asyncio
from collections.abc import Callable

import pytest

from apps.api.jobs.worker import LocalWorker
from dubcore.models import Job, JobCancelledError, JobStatus


class _Store:
    def __init__(
        self,
        job: Job | None,
        *,
        cancel_requested: bool = False,
        committed: bool = True,
    ) -> None:
        self.job = job
        self.cancel_requested = cancel_requested
        self.committed = committed
        self.finished: list[tuple[JobStatus, dict[str, object]]] = []
        self.heartbeats = 0

    async def claim_next_job(self, **_kwargs) -> Job | None:
        job, self.job = self.job, None
        return job

    async def is_cancel_requested(self, _job_id: str) -> bool:
        return self.cancel_requested

    async def finish_job(self, _job_id: str, status: JobStatus, **kwargs) -> bool:
        self.finished.append((status, kwargs))
        return self.committed

    async def heartbeat_job(self, _job_id: str, **_kwargs) -> bool:
        self.heartbeats += 1
        return False


class _Service:
    def __init__(
        self,
        worker: LocalWorker | None,
        action: Callable[[], dict[str, object]],
    ) -> None:
        self.worker = worker
        self.action = action

    async def handle_job(self, _job: Job) -> dict[str, object]:
        if self.worker is not None:
            self.worker.stop()
        return self.action()


def _job() -> Job:
    return Job(id="job_1", kind="render", entity_id="segment_1", attempt_count=1)


def _worker(
    store: _Store,
    action: Callable[[], dict[str, object]],
) -> LocalWorker:
    worker = LocalWorker(store, None, poll_seconds=0.001)  # type: ignore[arg-type]
    worker.service = _Service(worker, action)  # type: ignore[assignment]
    return worker


@pytest.mark.asyncio
@pytest.mark.parametrize("committed", [True, False])
async def test_local_worker_completes_and_fences_stale_attempts(committed: bool) -> None:
    store = _Store(_job(), committed=committed)
    worker = _worker(store, lambda: {"ok": True})

    await worker.run()

    assert store.finished == [
        (
            JobStatus.COMPLETE,
            {
                "result": {"ok": True},
                "expected_attempt_count": 1,
            },
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("committed", [True, False])
async def test_local_worker_handles_explicit_and_post_run_cancellation(
    committed: bool,
) -> None:
    def cancel() -> dict[str, object]:
        raise JobCancelledError("cancelled by user")

    store = _Store(_job(), committed=committed)
    await _worker(store, cancel).run()
    assert store.finished[0][0] == JobStatus.CANCELLED

    post_run_store = _Store(_job(), cancel_requested=True, committed=committed)
    await _worker(post_run_store, lambda: {"ok": True}).run()
    assert post_run_store.finished[0][0] == JobStatus.CANCELLED


@pytest.mark.asyncio
@pytest.mark.parametrize("committed", [True, False])
async def test_local_worker_records_failures(committed: bool) -> None:
    def fail() -> dict[str, object]:
        raise ValueError("bad job")

    store = _Store(_job(), committed=committed)
    await _worker(store, fail).run()

    status, details = store.finished[0]
    assert status == JobStatus.FAILED
    assert details["error"] == "ValueError: bad job"


@pytest.mark.asyncio
async def test_local_worker_propagates_task_cancellation() -> None:
    def cancel_task() -> dict[str, object]:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await _worker(_Store(_job()), cancel_task).run()


@pytest.mark.asyncio
async def test_local_worker_idle_stop_and_heartbeat_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _Store(None)
    worker = LocalWorker(store, None, poll_seconds=0.001)  # type: ignore[arg-type]
    task = asyncio.create_task(worker.run())
    await asyncio.sleep(0.005)
    worker.stop()
    await task

    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("apps.api.jobs.worker.asyncio.sleep", no_sleep)
    await worker._heartbeat("job_1", 1)
    assert store.heartbeats == 1


@pytest.mark.asyncio
async def test_local_worker_wakes_immediately_for_in_process_enqueue() -> None:
    store = _Store(None)
    worker = _worker(store, lambda: {"ok": True})
    worker.poll_seconds = 30
    task = asyncio.create_task(worker.run())
    await asyncio.sleep(0)

    store.job = _job()
    worker.wake()

    await asyncio.wait_for(task, timeout=0.5)
    assert store.finished[0][0] == JobStatus.COMPLETE
