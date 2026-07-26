from __future__ import annotations

import argparse
import os
import select
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, TextIO

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dubcore.storage import atomic_write_json, read_json, validated_worker_paths


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    repository: str
    revision: str
    license: str
    adapter: str = "legacy"
    runtime: Literal["mlx", "chatterbox", "moss", "evaluation", "app"] = "mlx"
    quantization: str | None = None
    terms_url: str | None = None
    terms_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    requires_acceptance: bool = False
    supported_languages: list[str] = Field(default_factory=list)
    capabilities: list[str] = Field(default_factory=list)
    estimated_peak_memory_gb: float | None = Field(default=None, gt=0)
    enabled: bool = True

    @field_validator("revision")
    @classmethod
    def exact_revision(cls, value: str) -> str:
        if len(value) != 40 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("model revision must be an exact 40-character git commit")
        return value


class RouteProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    components: dict[str, str]
    experimental: bool = False
    promoted: bool = False
    supported_language_pairs: list[str] = Field(default_factory=list)
    estimated_peak_memory_gb: float | None = Field(default=None, gt=0)


class ModelManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1, 2] = 1
    resolved_at: str
    asr: ModelSpec
    translation: ModelSpec
    donor_tts: ModelSpec
    voice_conversion: ModelSpec
    components: dict[str, ModelSpec] = Field(default_factory=dict)
    routes: dict[str, RouteProfile] = Field(default_factory=dict)
    default_route: str = "expressive_vc"

    @model_validator(mode="after")
    def validate_routes(self) -> ModelManifest:
        if self.schema_version == 2:
            unknown = {
                component_id
                for route in self.routes.values()
                for component_id in route.components.values()
                if component_id not in self.components
            }
            if unknown:
                raise ValueError(
                    "route profiles reference unknown components: " + ", ".join(sorted(unknown))
                )
            for component_id, spec in self.components.items():
                if spec.requires_acceptance and not spec.terms_digest:
                    raise ValueError(
                        f"component {component_id} requires acceptance but has no terms digest"
                    )
        return self

    @classmethod
    def load(cls, path: Path) -> ModelManifest:
        return cls.model_validate(read_json(path))

    def component(self, component_id: str) -> ModelSpec:
        if component_id in self.components:
            return self.components[component_id]
        legacy = {
            "asr.whisper": self.asr,
            "translation.legacy": self.translation,
            "tts.qwen_voice_design": self.donor_tts,
            "vc.chatterbox": self.voice_conversion,
            "tts.chatterbox_direct": self.voice_conversion,
        }
        try:
            return legacy[component_id]
        except KeyError as exc:
            raise LookupError(f"model component is not configured: {component_id}") from exc

    def enabled_components(self, runtime: str | None = None) -> dict[str, ModelSpec]:
        values = self.components or {
            "asr.whisper": self.asr,
            "translation.legacy": self.translation,
            "tts.qwen_voice_design": self.donor_tts,
            "vc.chatterbox": self.voice_conversion,
        }
        return {
            key: value
            for key, value in values.items()
            if value.enabled and (runtime is None or value.runtime == runtime)
        }


class ModelPackManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[2] = 2
    pack_id: str
    title: str
    description: str
    components: dict[str, ModelSpec]

    @classmethod
    def load(cls, path: Path) -> ModelPackManifest:
        return cls.model_validate(read_json(path))


def load_model_packs(manifest_path: Path) -> dict[str, ModelPackManifest]:
    pack_directory = manifest_path.parent / "packs"
    if not pack_directory.is_dir():
        return {}
    packs: dict[str, ModelPackManifest] = {}
    for path in sorted(pack_directory.glob("*.json")):
        pack = ModelPackManifest.load(path)
        if pack.pack_id in packs:
            raise ValueError(f"duplicate model pack id: {pack.pack_id}")
        packs[pack.pack_id] = pack
    return packs


def component_catalog(
    manifest_path: Path,
) -> tuple[ModelManifest, dict[str, ModelSpec], dict[str, str]]:
    manifest = ModelManifest.load(manifest_path)
    components = dict(manifest.components)
    ownership = {component_id: "core" for component_id in components}
    for pack_id, pack in load_model_packs(manifest_path).items():
        collisions = set(components) & set(pack.components)
        if collisions:
            raise ValueError(
                f"model pack {pack_id} duplicates component ids: " + ", ".join(sorted(collisions))
            )
        components.update(pack.components)
        ownership.update(dict.fromkeys(pack.components, pack_id))
    return manifest, components, ownership


class WorkerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    protocol_version: Literal[1, 2] = 2
    request_id: str
    stage: str
    command: Literal["infer", "handshake", "unload", "cancel", "shutdown"] = "infer"
    model: ModelSpec | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    output_path: Path | None = None
    offline: bool = True
    deadline_unix_ms: int | None = Field(default=None, gt=0)
    input_artifact_ids: list[str] = Field(default_factory=list)


class WorkerProgress(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: str
    state: Literal["started", "completed"]
    completed: int = Field(ge=0)
    total: int = Field(gt=0)
    message: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class WorkerResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    protocol_version: Literal[1, 2] = 2
    request_id: str
    ok: bool
    result: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    error_type: str | None = None
    retryable: bool = False
    capabilities: list[str] = Field(default_factory=list)
    progress: list[WorkerProgress] = Field(default_factory=list)


class WorkerExecutionError(RuntimeError):
    pass


class WorkerClient(Protocol):
    def run(self, request: WorkerRequest) -> WorkerResponse: ...

    def close(self) -> None: ...


class SubprocessWorker:
    """Run one heavyweight stage in a disposable Python process."""

    def __init__(self, python: Path, module: str, *, timeout_seconds: int = 1800) -> None:
        self.python = python
        self.module = module
        self.timeout_seconds = timeout_seconds
        self._process: subprocess.Popen[str] | None = None
        self._process_lock = threading.Lock()

    def run(self, request: WorkerRequest) -> WorkerResponse:
        if not self.python.is_file():
            raise WorkerExecutionError(
                f"worker interpreter does not exist: {self.python}; run scripts/setup-local.sh"
            )
        with tempfile.TemporaryDirectory(prefix="dub-worker-") as temporary:
            temp_dir = Path(temporary)
            request_path = temp_dir / "request.json"
            response_path = temp_dir / "response.json"
            atomic_write_json(request_path, request.model_dump(mode="json"))
            environment = os.environ.copy()
            environment["DUB_WORKER_ROOT"] = str(temp_dir.resolve())
            if request.offline:
                environment["HF_HUB_OFFLINE"] = "1"
                environment["TRANSFORMERS_OFFLINE"] = "1"
            process = subprocess.Popen(
                [
                    str(self.python),
                    "-m",
                    self.module,
                    "--request",
                    str(request_path),
                    "--response",
                    str(response_path),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=environment,
            )
            with self._process_lock:
                self._process = process
            try:
                stdout, stderr = process.communicate(timeout=self.timeout_seconds)
            except subprocess.TimeoutExpired as exc:
                process.kill()
                process.communicate()
                raise WorkerExecutionError(
                    f"{request.stage} exceeded {self.timeout_seconds} seconds"
                ) from exc
            finally:
                with self._process_lock:
                    if self._process is process:
                        self._process = None
            if not response_path.is_file():
                detail = (stderr or stdout or "worker exited without a response").strip()
                raise WorkerExecutionError(f"{request.stage} worker failed: {detail}")
            response = WorkerResponse.model_validate(read_json(response_path))
            if response.request_id != request.request_id:
                raise WorkerExecutionError(
                    f"{request.stage} worker returned a mismatched request id"
                )
            if not response.ok:
                raise WorkerExecutionError(response.error or f"{request.stage} worker failed")
            if process.returncode != 0:
                raise WorkerExecutionError(
                    f"{request.stage} worker exited with status {process.returncode}"
                )
            return response

    def close(self) -> None:
        with self._process_lock:
            process = self._process
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)


class PersistentSubprocessWorker:
    """Single-flight JSON-lines worker with bounded waits and explicit teardown."""

    def __init__(
        self,
        python: Path,
        module: str,
        *,
        timeout_seconds: int = 1800,
        offline: bool = True,
    ) -> None:
        self.python = python
        self.module = module
        self.timeout_seconds = timeout_seconds
        self.offline = offline
        self._process: subprocess.Popen[str] | None = None
        self._stderr: TextIO | None = None
        self._lock = threading.Lock()
        self.capabilities: list[str] = []

    def _start(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        if not self.python.is_file():
            raise WorkerExecutionError(
                f"worker interpreter does not exist: {self.python}; run scripts/setup-local.sh"
            )
        self.close()
        environment = os.environ.copy()
        if self.offline:
            environment["HF_HUB_OFFLINE"] = "1"
            environment["TRANSFORMERS_OFFLINE"] = "1"
        self._stderr = tempfile.TemporaryFile(  # noqa: SIM115 - owned until worker shutdown
            mode="w+", encoding="utf-8"
        )
        self._process = subprocess.Popen(
            [str(self.python), "-m", self.module, "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            text=True,
            bufsize=1,
            env=environment,
        )
        response = self._exchange(
            WorkerRequest(
                request_id=f"handshake-{os.getpid()}-{time.monotonic_ns()}",
                stage="handshake",
                command="handshake",
                offline=self.offline,
            ),
            timeout_seconds=min(30, self.timeout_seconds),
        )
        self.capabilities = response.capabilities

    def _exchange(
        self, request: WorkerRequest, *, timeout_seconds: float | None = None
    ) -> WorkerResponse:
        process = self._process
        if process is None or process.stdin is None or process.stdout is None:
            raise WorkerExecutionError("persistent worker is not running")
        process.stdin.write(request.model_dump_json() + "\n")
        process.stdin.flush()
        timeout = timeout_seconds or self.timeout_seconds
        if request.deadline_unix_ms is not None:
            remaining = request.deadline_unix_ms / 1000 - time.time()
            timeout = max(0.001, min(timeout, remaining))
        readable, _, _ = select.select([process.stdout], [], [], timeout)
        if not readable:
            self.close()
            raise WorkerExecutionError(f"{request.stage} exceeded {timeout:g} seconds")
        line = process.stdout.readline()
        if not line:
            detail = self._stderr_text() or "worker exited without a response"
            self.close()
            raise WorkerExecutionError(f"{request.stage} worker failed: {detail}")
        response = WorkerResponse.model_validate_json(line)
        if response.request_id != request.request_id:
            self.close()
            raise WorkerExecutionError(f"{request.stage} worker returned a mismatched request id")
        if not response.ok:
            raise WorkerExecutionError(response.error or f"{request.stage} worker failed")
        return response

    def run(self, request: WorkerRequest) -> WorkerResponse:
        with self._lock:
            self._start()
            return self._exchange(request)

    def unload(self) -> None:
        with self._lock:
            if self._process is None or self._process.poll() is not None:
                return
            self._exchange(
                WorkerRequest(
                    request_id=f"unload-{time.monotonic_ns()}",
                    stage="unload",
                    command="unload",
                    offline=self.offline,
                ),
                timeout_seconds=30,
            )

    def close(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            if process.poll() is None and process.stdin is not None:
                try:
                    request = WorkerRequest(
                        request_id=f"shutdown-{time.monotonic_ns()}",
                        stage="shutdown",
                        command="shutdown",
                        offline=self.offline,
                    )
                    process.stdin.write(request.model_dump_json() + "\n")
                    process.stdin.flush()
                    process.wait(timeout=3)
                except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=3)
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    stream.close()
        if self._stderr is not None:
            self._stderr.close()
            self._stderr = None

    def _stderr_text(self) -> str:
        if self._stderr is None:
            return ""
        self._stderr.flush()
        self._stderr.seek(0)
        return self._stderr.read().strip()[-4000:]


class ResilientWorker:
    """Prefer a persistent worker and retry once in a disposable process."""

    def __init__(
        self,
        persistent: PersistentSubprocessWorker,
        disposable: SubprocessWorker,
    ) -> None:
        self.persistent = persistent
        self.disposable = disposable
        self._cancelled = False

    def run(self, request: WorkerRequest) -> WorkerResponse:
        if self._cancelled:
            raise WorkerExecutionError(f"{request.stage} was cancelled")
        try:
            return self.persistent.run(request)
        except WorkerExecutionError as exc:
            self.persistent.close()
            if self._cancelled:
                raise WorkerExecutionError(f"{request.stage} was cancelled") from exc
            return self.disposable.run(request)

    def cancel(self) -> None:
        self._cancelled = True
        self.persistent.close()
        self.disposable.close()

    def close(self) -> None:
        self.persistent.close()
        self.disposable.close()


def _inference_response(
    request: WorkerRequest,
    handlers: Mapping[str, Callable[[WorkerRequest], dict[str, Any]]],
) -> WorkerResponse:
    if request.deadline_unix_ms is not None and (
        request.deadline_unix_ms <= round(time.time() * 1000)
    ):
        raise TimeoutError("request deadline expired before execution")
    handler = handlers.get(request.stage)
    if handler is None:
        raise ValueError(f"unsupported worker stage: {request.stage}")
    started_at = datetime.now(UTC)
    result = handler(request)
    return WorkerResponse(
        request_id=request.request_id,
        ok=True,
        result=result,
        progress=[
            WorkerProgress(
                stage=request.stage,
                state="started",
                completed=0,
                total=1,
                timestamp=started_at,
            ),
            WorkerProgress(
                stage=request.stage,
                state="completed",
                completed=1,
                total=1,
            ),
        ],
    )


def _protocol_response(
    request: WorkerRequest,
    handlers: Mapping[str, Callable[[WorkerRequest], dict[str, Any]]],
    capabilities: list[str],
    unload: Callable[[], None] | None,
) -> tuple[WorkerResponse, bool]:
    if request.command == "handshake":
        return (
            WorkerResponse(
                request_id=request.request_id,
                ok=True,
                capabilities=capabilities,
                result={
                    "pid": os.getpid(),
                    "protocol_version": 2,
                    "started_at": datetime.now(UTC).isoformat(),
                },
            ),
            False,
        )
    if request.command in {"shutdown", "unload"}:
        if unload is not None:
            unload()
        return (
            WorkerResponse(request_id=request.request_id, ok=True),
            request.command == "shutdown",
        )
    if request.command == "cancel":
        return (
            WorkerResponse(
                request_id=request.request_id,
                ok=False,
                error=(
                    "the active single-flight request must be cancelled by terminating the worker"
                ),
                error_type="CancellationRequiresRestart",
                retryable=True,
            ),
            False,
        )
    return _inference_response(request, handlers), False


def _protocol_error_response(
    request: WorkerRequest | None,
    error: Exception,
) -> WorkerResponse:
    return WorkerResponse(
        request_id=request.request_id if request is not None else "invalid",
        ok=False,
        error=f"{type(error).__name__}: {error}",
        error_type=type(error).__name__,
        retryable=isinstance(error, (TimeoutError, OSError)),
    )


def serve_worker(
    handlers: Mapping[str, Callable[[WorkerRequest], dict[str, Any]]],
    *,
    capabilities: list[str],
    unload: Callable[[], None] | None = None,
) -> None:
    """Serve protocol-v2 requests on stdio without writing non-protocol output."""

    for line in sys.stdin:
        if not line.strip():
            continue
        request: WorkerRequest | None = None
        should_shutdown = False
        try:
            request = WorkerRequest.model_validate_json(line)
            response, should_shutdown = _protocol_response(
                request,
                handlers,
                capabilities,
                unload,
            )
        except Exception as exc:
            response = _protocol_error_response(request, exc)
        print(response.model_dump_json(), flush=True)
        if should_shutdown:
            return


def execute_worker_request(
    request_path: Path,
    response_path: Path,
    handlers: Mapping[str, Callable[[WorkerRequest], dict[str, Any]]],
    *,
    worker_name: str,
) -> int:
    """Execute one validated file-protocol request with consistent typed errors."""
    request = WorkerRequest.model_validate(read_json(request_path))
    try:
        handler = handlers.get(request.stage)
        if handler is None:
            raise ValueError(f"unsupported {worker_name} stage: {request.stage}")
        response = WorkerResponse(request_id=request.request_id, ok=True, result=handler(request))
        exit_code = 0
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        response = WorkerResponse(
            request_id=request.request_id,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            error_type=type(exc).__name__,
        )
        exit_code = 1
    atomic_write_json(response_path, response.model_dump(mode="json"))
    return exit_code


def run_worker_cli(
    handlers: Mapping[str, Callable[[WorkerRequest], dict[str, Any]]],
    execute: Callable[[Path, Path], int],
    *,
    serve: Callable[..., object] = serve_worker,
    unload: Callable[[], None] | None = None,
) -> None:
    """Dispatch a worker's persistent or validated one-shot protocol mode."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path)
    parser.add_argument("--response", type=Path)
    parser.add_argument("--serve", action="store_true")
    arguments = parser.parse_args()
    if arguments.serve:
        serve(handlers, capabilities=sorted(handlers), unload=unload)
        return
    if arguments.request is None or arguments.response is None:
        parser.error("--request and --response are required without --serve")
        return
    request_path, response_path = validated_worker_paths(arguments.request, arguments.response)
    raise SystemExit(execute(request_path, response_path))
