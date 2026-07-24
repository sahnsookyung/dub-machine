from __future__ import annotations

import argparse
import gc
import inspect
import random
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from dubcore.storage import atomic_write_json, read_json, validated_worker_paths
from dubcore.worker_protocol import WorkerRequest, WorkerResponse, serve_worker

_MODEL_CACHE: dict[str, Any] = {}


def _model_path(request: WorkerRequest) -> str:
    if request.model is None:
        raise ValueError("MOSS TTS requires a pinned model")
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=request.model.repository,
        revision=request.model.revision,
        local_files_only=request.offline,
    )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import mlx.core as mx

        mx.random.seed(seed)
    except (ImportError, AttributeError):
        pass


def _moss_tts(request: WorkerRequest) -> dict[str, Any]:
    import soundfile as sf
    from mlx_audio.tts.utils import load_model

    if request.output_path is None:
        raise ValueError("MOSS TTS requires output_path")
    _set_seed(int(request.payload.get("seed", 0)))
    model_path = _model_path(request)
    model = _MODEL_CACHE.get(model_path)
    if model is None:
        model = load_model(model_path)
        _MODEL_CACHE[model_path] = model
    parameters: dict[str, Any] = {
        "text": str(request.payload["text"]),
        "ref_audio": str(request.payload["actor_reference"]),
        "language": str(request.payload["language"]),
    }
    target_duration_ms = request.payload.get("target_duration_ms")
    if target_duration_ms:
        parameters["duration_tokens"] = max(1, round(float(target_duration_ms) / 80))
        parameters["enable_duration_control"] = True
    pauses = request.payload.get("pauses") or []
    text = parameters["text"]
    for pause in pauses:
        marker = f"[pause {float(pause[1]) / 1000:.1f}s]"
        if marker not in text:
            text += f" {marker}"
    parameters["text"] = text
    signature = inspect.signature(model.generate)
    supported = {key: value for key, value in parameters.items() if key in signature.parameters}
    results = list(model.generate(**supported))
    if not results:
        raise RuntimeError("MOSS TTS returned no audio")
    chunks = [np.asarray(result.audio, dtype=np.float32) for result in results]
    audio = np.concatenate(chunks, axis=-1)
    sample_rate = int(getattr(model, "sample_rate", getattr(model, "sr", 24000)))
    request.output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        request.output_path, audio.T if audio.ndim == 2 else audio, sample_rate, subtype="FLOAT"
    )
    return {
        "output_path": str(request.output_path),
        "sample_rate": sample_rate,
        "samples": int(audio.shape[-1]),
        "watermark": False,
    }


HANDLERS = {"moss_tts": _moss_tts}


def _unload() -> None:
    _MODEL_CACHE.clear()
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except (ImportError, AttributeError):
        pass


def execute(request_path: Path, response_path: Path) -> int:
    request = WorkerRequest.model_validate(read_json(request_path))
    try:
        handler = HANDLERS.get(request.stage)
        if handler is None:
            raise ValueError(f"unsupported MOSS stage: {request.stage}")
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path)
    parser.add_argument("--response", type=Path)
    parser.add_argument("--serve", action="store_true")
    arguments = parser.parse_args()
    if arguments.serve:
        raise SystemExit(serve_worker(HANDLERS, capabilities=sorted(HANDLERS), unload=_unload))
    if arguments.request is None or arguments.response is None:
        parser.error("--request and --response are required without --serve")
        return
    request_path, response_path = validated_worker_paths(arguments.request, arguments.response)
    raise SystemExit(execute(request_path, response_path))
