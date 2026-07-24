from __future__ import annotations

from dubcore.worker_protocol import WorkerRequest, serve_worker


def echo(request: WorkerRequest):
    return {"echo": request.payload, "stage": request.stage}


if __name__ == "__main__":
    raise SystemExit(
        serve_worker({"echo": echo}, capabilities=["echo", "unload"], unload=lambda: None)
    )
