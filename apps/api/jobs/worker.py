from __future__ import annotations

import asyncio
import logging
import time

from apps.api.database.store import Store
from apps.api.services import WorkstationService
from dubcore.models import JobCancelledError, JobStatus

logger = logging.getLogger(__name__)


class LocalWorker:
    """One cooperative worker; SQLite claiming prevents duplicate heavy operations."""

    def __init__(
        self,
        store: Store,
        service: WorkstationService,
        poll_seconds: float,
        *,
        lease_seconds: float = 60,
        max_attempts: int = 2,
    ) -> None:
        self.store = store
        self.service = service
        self.poll_seconds = poll_seconds
        self.lease_seconds = lease_seconds
        self.max_attempts = max_attempts
        self._stop = asyncio.Event()

    def stop(self) -> None:
        self._stop.set()

    async def run(self) -> None:
        while not self._stop.is_set():
            job = await self.store.claim_next_job(
                lease_timeout_seconds=self.lease_seconds,
                max_attempts=self.max_attempts,
            )
            if job is None:
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=self.poll_seconds)
                except TimeoutError:
                    continue
                continue
            heartbeat = asyncio.create_task(
                self._heartbeat(job.id, job.attempt_count),
                name=f"job-heartbeat-{job.id}",
            )
            started = time.monotonic()
            logger.info("Job %s started (%s, attempt %d)", job.id, job.kind, job.attempt_count)
            try:
                result = await self.service.handle_job(job)
                if await self.store.is_cancel_requested(job.id):
                    raise JobCancelledError("job cancellation requested")
            except JobCancelledError as exc:
                committed = await self.store.finish_job(
                    job.id,
                    JobStatus.CANCELLED,
                    error=str(exc),
                    expected_attempt_count=job.attempt_count,
                )
                if committed:
                    logger.info("Job %s cancelled after %.2fs", job.id, time.monotonic() - started)
                else:
                    logger.warning("Ignored cancellation from stale job attempt %s", job.id)
            except asyncio.CancelledError:
                logger.warning("Worker stopped during job %s; its lease will be recovered", job.id)
                raise
            except Exception as exc:
                logger.exception("Job %s failed", job.id)
                committed = await self.store.finish_job(
                    job.id,
                    JobStatus.FAILED,
                    error=f"{type(exc).__name__}: {exc}",
                    expected_attempt_count=job.attempt_count,
                )
                if not committed:
                    logger.warning("Ignored failure from stale job attempt %s", job.id)
            else:
                committed = await self.store.finish_job(
                    job.id,
                    JobStatus.COMPLETE,
                    result=result,
                    expected_attempt_count=job.attempt_count,
                )
                if committed:
                    logger.info("Job %s completed after %.2fs", job.id, time.monotonic() - started)
                else:
                    logger.warning("Ignored completion from stale job attempt %s", job.id)
            finally:
                heartbeat.cancel()
                await asyncio.gather(heartbeat, return_exceptions=True)

    async def _heartbeat(self, job_id: str, attempt_count: int) -> None:
        interval = max(5.0, self.lease_seconds / 3)
        while True:
            await asyncio.sleep(interval)
            if not await self.store.heartbeat_job(job_id, expected_attempt_count=attempt_count):
                return
