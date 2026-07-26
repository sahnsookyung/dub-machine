from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

import dubcore.worker_protocol as protocol
from dubcore.storage import atomic_write_json
from dubcore.worker_protocol import (
    ModelManifest,
    ModelPackManifest,
    ModelSpec,
    PersistentSubprocessWorker,
    ResilientWorker,
    SubprocessWorker,
    WorkerExecutionError,
    WorkerRequest,
    component_catalog,
    load_model_packs,
    serve_worker,
)


def test_manifest_validation_lookup_and_enabled_components(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="exact 40-character"):
        ModelSpec(repository="model", revision="latest", license="MIT")

    manifest = ModelManifest.load(Path("models/manifest.lock.json"))
    assert manifest.component("asr.whisper").repository
    with pytest.raises(LookupError, match="not configured"):
        manifest.component("missing")
    assert all(item.enabled for item in manifest.enabled_components("mlx").values())

    with pytest.raises(ValidationError, match="unknown components"):
        ModelManifest.model_validate(
            {
                **manifest.model_dump(mode="json"),
                "routes": {"bad": {"components": {"asr": "missing"}}},
            }
        )
    accepted = manifest.components["vad.energy"].model_copy(
        update={"requires_acceptance": True, "terms_digest": None}
    )
    with pytest.raises(ValidationError, match="has no terms digest"):
        ModelManifest.model_validate(
            {
                **manifest.model_dump(mode="json"),
                "components": {**manifest.components, "vad.energy": accepted},
            }
        )

    missing_packs = tmp_path / "manifest.json"
    atomic_write_json(missing_packs, manifest.model_dump(mode="json"))
    assert load_model_packs(missing_packs) == {}


def test_model_pack_duplicate_and_catalog_collision(tmp_path: Path) -> None:
    manifest = ModelManifest.load(Path("models/manifest.lock.json"))
    manifest_path = tmp_path / "manifest.json"
    atomic_write_json(manifest_path, manifest.model_dump(mode="json"))
    packs = tmp_path / "packs"
    packs.mkdir()
    component = manifest.asr.model_dump(mode="json")
    pack = {
        "schema_version": 2,
        "pack_id": "duplicate",
        "title": "Duplicate",
        "description": "Duplicate",
        "components": {"optional.component": component},
    }
    atomic_write_json(packs / "one.json", pack)
    atomic_write_json(packs / "two.json", pack)
    with pytest.raises(ValueError, match="duplicate model pack"):
        load_model_packs(manifest_path)

    (packs / "two.json").unlink()
    pack["components"] = {"vad.energy": component}
    atomic_write_json(packs / "one.json", pack)
    with pytest.raises(ValueError, match="duplicates component ids"):
        component_catalog(manifest_path)
    assert ModelPackManifest.load(packs / "one.json").pack_id == "duplicate"


def test_disposable_and_persistent_workers_validate_runtime(tmp_path: Path) -> None:
    missing = tmp_path / "missing-python"
    request = WorkerRequest(request_id="request", stage="echo")
    with pytest.raises(WorkerExecutionError, match="does not exist"):
        SubprocessWorker(missing, "worker").run(request)
    persistent = PersistentSubprocessWorker(missing, "worker")
    with pytest.raises(WorkerExecutionError, match="does not exist"):
        persistent.run(request)
    with pytest.raises(WorkerExecutionError, match="not running"):
        persistent._exchange(request)
    persistent.unload()
    persistent.close()

    dead = SubprocessWorker(Path(sys.executable), "tests.fixtures.dead_worker", timeout_seconds=2)
    with pytest.raises(WorkerExecutionError, match="worker failed"):
        dead.run(request)
    dead.close()


def test_resilient_worker_cancelled_before_and_during_fallback() -> None:
    class Failing:
        def run(self, _request):
            raise WorkerExecutionError("failed")

        def close(self):
            resilient._cancelled = True

    class Disposable:
        def run(self, _request):
            raise AssertionError("fallback must not run")

        def close(self):
            pass

    resilient = ResilientWorker(Failing(), Disposable())  # type: ignore[arg-type]
    with pytest.raises(WorkerExecutionError, match="cancelled"):
        resilient.run(WorkerRequest(request_id="one", stage="echo"))
    with pytest.raises(WorkerExecutionError, match="cancelled"):
        resilient.run(WorkerRequest(request_id="two", stage="echo"))


def test_serve_worker_malformed_cancel_error_and_eof(monkeypatch, capsys) -> None:
    unloads: list[bool] = []
    lines = [
        "\n",
        "not-json\n",
        WorkerRequest(
            request_id="cancel",
            stage="cancel",
            command="cancel",
        ).model_dump_json()
        + "\n",
        WorkerRequest(request_id="missing", stage="missing").model_dump_json() + "\n",
        WorkerRequest(request_id="error", stage="error").model_dump_json() + "\n",
        WorkerRequest(
            request_id="shutdown",
            stage="shutdown",
            command="shutdown",
        ).model_dump_json()
        + "\n",
    ]
    monkeypatch.setattr(sys, "stdin", io.StringIO("".join(lines)))

    def fail(_request):
        raise OSError("worker IO")

    assert (
        serve_worker(
            {"error": fail},
            capabilities=["error"],
            unload=lambda: unloads.append(True),
        )
        is None
    )
    responses = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert responses[0]["request_id"] == "invalid"
    assert responses[1]["error_type"] == "CancellationRequiresRestart"
    assert responses[2]["error_type"] == "ValueError"
    assert responses[3]["retryable"] is True
    assert responses[4]["ok"] is True
    assert unloads == [True]


def test_subprocess_worker_rejects_mismatched_response(tmp_path: Path, monkeypatch) -> None:
    interpreter = tmp_path / "python"
    interpreter.touch()

    class Process:
        returncode = 0

        def communicate(self, timeout=None):
            response_path = Path(self.arguments[-1])
            atomic_write_json(
                response_path,
                {
                    "request_id": "different",
                    "ok": True,
                },
            )
            return "", ""

        def poll(self):
            return self.returncode

    def popen(arguments, **_kwargs):
        value = Process()
        value.arguments = arguments
        return value

    monkeypatch.setattr(protocol.subprocess, "Popen", popen)
    worker = SubprocessWorker(interpreter, "worker")
    with pytest.raises(WorkerExecutionError, match="mismatched"):
        worker.run(WorkerRequest(request_id="expected", stage="echo"))
