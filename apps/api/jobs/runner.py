from __future__ import annotations

import asyncio
import logging

from apps.api.database.store import Store
from apps.api.jobs.worker import LocalWorker
from apps.api.services import WorkstationService
from dubcore.config import get_settings


async def _main() -> None:
    settings = get_settings()
    store = Store(settings.database_path)
    await store.initialize()
    service = WorkstationService(settings, store)
    worker = LocalWorker(
        store,
        service,
        settings.job_poll_seconds,
        lease_seconds=settings.job_lease_seconds,
        max_attempts=settings.max_job_attempts,
    )
    try:
        await worker.run()
    finally:
        worker.stop()
        service.close()


def run() -> None:
    logging.basicConfig(level=logging.INFO)
    asyncio.run(_main())
