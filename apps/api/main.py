from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from apps.api.database.store import Store
from apps.api.jobs.worker import LocalWorker
from apps.api.routes.workstation import router
from apps.api.services import WorkstationService
from dubcore.config import Settings, get_settings
from dubcore.models import StaleRevisionError
from dubcore.security import valid_bearer_token

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, *, start_worker: bool = True) -> FastAPI:
    runtime = settings or get_settings()
    runtime.prepare()
    store = Store(runtime.database_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await store.initialize()
        service = WorkstationService(runtime, store)
        app.state.service = service
        worker = LocalWorker(
            store,
            service,
            runtime.job_poll_seconds,
            lease_seconds=runtime.job_lease_seconds,
            max_attempts=runtime.max_job_attempts,
        )
        service.set_job_notifier(worker.wake if start_worker else None)
        task = (
            asyncio.create_task(worker.run(), name="dub-machine-worker") if start_worker else None
        )
        try:
            yield
        finally:
            worker.stop()
            if task:
                try:
                    await asyncio.wait_for(task, timeout=10)
                except TimeoutError:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
            service.close()

    app = FastAPI(
        title="Dub Machine",
        summary="Local segment-based expressive dubbing workstation",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = runtime
    app.state.store = store
    app.add_middleware(
        CORSMiddleware,
        allow_origins=runtime.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.middleware("http")
    async def require_local_token(request: Request, call_next):
        cors_preflight = (
            request.method == "OPTIONS"
            and "origin" in request.headers
            and "access-control-request-method" in request.headers
        )
        if (
            request.url.path.startswith("/api")
            and not cors_preflight
            and not valid_bearer_token(runtime, request.headers.get("authorization"))
        ):
            return JSONResponse(
                status_code=401,
                content={
                    "detail": {
                        "code": "invalid_api_token",
                        "message": "A valid per-launch bearer token is required.",
                    }
                },
                headers={"WWW-Authenticate": "Bearer"},
            )
        return await call_next(request)

    app.include_router(router, prefix="/api")

    @app.exception_handler(LookupError)
    async def lookup_error(_request: Request, exc: LookupError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(StaleRevisionError)
    async def stale_revision_error(_request: Request, exc: StaleRevisionError) -> JSONResponse:
        return JSONResponse(
            status_code=409,
            content={"detail": {"code": "stale_revision", "message": str(exc)}},
        )

    @app.exception_handler(ValueError)
    async def value_error(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(PermissionError)
    async def permission_error(_request: Request, exc: PermissionError) -> JSONResponse:
        return JSONResponse(status_code=403, content={"detail": str(exc)})

    return app


app = create_app()


def run() -> None:
    settings = get_settings()
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(
        "apps.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )


if __name__ == "__main__":
    run()
