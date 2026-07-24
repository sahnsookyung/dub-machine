from __future__ import annotations

import argparse
import gc
import random
import sys
import traceback
from pathlib import Path
from typing import Any

from dubcore.storage import atomic_write_json, read_json, validated_worker_paths
from dubcore.worker_protocol import WorkerRequest, WorkerResponse, serve_worker

_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def _checkpoint_dir(request: WorkerRequest, patterns: list[str]) -> Path:
    if request.model is None:
        raise ValueError("stage requires a pinned model")
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=request.model.repository,
            revision=request.model.revision,
            allow_patterns=patterns,
            local_files_only=request.offline,
        )
    )


def _device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def _voice_conversion(request: WorkerRequest) -> dict[str, object]:
    import torchaudio as ta
    from chatterbox.vc import ChatterboxVC

    if request.output_path is None:
        raise ValueError("voice conversion requires output_path")
    _set_seed(int(request.payload.get("seed", 0)))
    checkpoint = _checkpoint_dir(request, ["s3gen.safetensors", "conds.pt"])
    cache_key = ("voice_conversion", str(checkpoint))
    model = _MODEL_CACHE.get(cache_key)
    if model is None:
        model = ChatterboxVC.from_local(checkpoint, _device())
        _MODEL_CACHE[cache_key] = model
    waveform = model.generate(
        audio=request.payload["donor_audio"],
        target_voice_path=request.payload["actor_reference"],
    )
    request.output_path.parent.mkdir(parents=True, exist_ok=True)
    ta.save(str(request.output_path), waveform, model.sr)
    return {"output_path": str(request.output_path), "sample_rate": model.sr, "watermark": True}


def _direct_tts(request: WorkerRequest) -> dict[str, object]:
    import torchaudio as ta
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    if request.output_path is None:
        raise ValueError("direct TTS requires output_path")
    _set_seed(int(request.payload.get("seed", 0)))
    patterns = [
        "ve.pt",
        "t3_mtl23ls_v3.safetensors",
        "s3gen.pt",
        "grapheme_mtl_merged_expanded_v1.json",
        "conds.pt",
        "Cangjie5_TC.json",
    ]
    checkpoint = _checkpoint_dir(request, patterns)
    cache_key = ("direct_tts", str(checkpoint))
    model = _MODEL_CACHE.get(cache_key)
    if model is None:
        model = ChatterboxMultilingualTTS.from_local(checkpoint, _device(), t3_model="v3")
        _MODEL_CACHE[cache_key] = model
    waveform = model.generate(
        str(request.payload["text"]),
        language_id=str(request.payload["language"]),
        audio_prompt_path=str(request.payload["actor_reference"]),
    )
    request.output_path.parent.mkdir(parents=True, exist_ok=True)
    ta.save(str(request.output_path), waveform, model.sr)
    return {"output_path": str(request.output_path), "sample_rate": model.sr, "watermark": True}


HANDLERS = {"voice_conversion": _voice_conversion, "direct_tts": _direct_tts}


def _unload() -> None:
    _MODEL_CACHE.clear()
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except ImportError:
        pass


def execute(request_path: Path, response_path: Path) -> int:
    request = WorkerRequest.model_validate(read_json(request_path))
    try:
        handler = HANDLERS.get(request.stage)
        if handler is None:
            raise ValueError(f"unsupported Chatterbox stage: {request.stage}")
        response = WorkerResponse(request_id=request.request_id, ok=True, result=handler(request))
        exit_code = 0
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        response = WorkerResponse(
            request_id=request.request_id,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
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
