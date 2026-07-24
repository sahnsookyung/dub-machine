from __future__ import annotations

import argparse
import gc
import math
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from dubcore.storage import atomic_write_json, file_sha256, read_json, validated_worker_paths
from dubcore.worker_protocol import WorkerRequest, WorkerResponse, serve_worker

_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def _model_path(request: WorkerRequest, *, allow_patterns: list[str] | None = None) -> Path:
    if request.model is None:
        raise ValueError("evaluation stage requires a pinned model")
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=request.model.repository,
            revision=request.model.revision,
            local_files_only=request.offline,
            allow_patterns=allow_patterns,
        )
    )


def _speaker_embedding(request: WorkerRequest) -> dict[str, Any]:
    import sherpa_onnx

    if request.model is None:
        raise ValueError("speaker embedding requires a pinned model")
    model_file = str(getattr(request.model, "model_file", "speaker_embedding_v2.onnx"))
    snapshot = _model_path(request, allow_patterns=[model_file])
    model_path = snapshot / model_file
    expected_hash = getattr(request.model, "file_sha256", None)
    if expected_hash and file_sha256(model_path) != expected_hash:
        raise ValueError("speaker model file does not match the pinned SHA-256")
    cache_key = ("speaker_embedding", str(model_path))
    extractor = _MODEL_CACHE.get(cache_key)
    if extractor is None:
        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model_path),
            num_threads=int(request.payload.get("num_threads", 2)),
            debug=False,
            provider=str(request.payload.get("provider", "cpu")),
        )
        if not config.validate():
            raise ValueError(f"invalid speaker embedding configuration: {config}")
        extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        _MODEL_CACHE[cache_key] = extractor
    samples, sample_rate = sf.read(
        str(request.payload["audio_path"]),
        always_2d=True,
        dtype="float32",
    )
    mono = np.ascontiguousarray(np.mean(samples, axis=1))
    stream = extractor.create_stream()
    stream.accept_waveform(sample_rate=sample_rate, waveform=mono)
    stream.input_finished()
    if not extractor.is_ready(stream):
        raise ValueError("speaker clip is too short for embedding extraction")
    embedding = np.asarray(extractor.compute(stream), dtype=np.float32)
    norm = float(np.linalg.norm(embedding))
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("speaker embedding is not finite")
    normalized = embedding / norm
    return {
        "embedding": normalized.tolist(),
        "dimension": int(normalized.size),
        "model_file_sha256": file_sha256(model_path),
    }


def _diarize(request: WorkerRequest) -> dict[str, Any]:
    from pyannote.audio import Pipeline

    model_path = _model_path(request)
    cache_key = ("diarization", str(model_path))
    pipeline = _MODEL_CACHE.get(cache_key)
    if pipeline is None:
        pipeline = Pipeline.from_pretrained(str(model_path))
        _MODEL_CACHE[cache_key] = pipeline
    output = pipeline(str(request.payload["audio_path"]))
    annotation = getattr(output, "exclusive_speaker_diarization", None)
    if annotation is None:
        annotation = getattr(output, "speaker_diarization", output)
    turns: list[dict[str, Any]] = []
    if hasattr(annotation, "itertracks"):
        values = annotation.itertracks(yield_label=True)
        for turn, _track, speaker in values:
            turns.append(
                {
                    "start_ms": max(0, round(float(turn.start) * 1000)),
                    "end_ms": max(1, round(float(turn.end) * 1000)),
                    "speaker_label": str(speaker),
                    "confidence": None,
                    "overlap": False,
                }
            )
    else:
        for item in annotation:
            turn, speaker = item
            turns.append(
                {
                    "start_ms": max(0, round(float(turn.start) * 1000)),
                    "end_ms": max(1, round(float(turn.end) * 1000)),
                    "speaker_label": str(speaker),
                    "confidence": None,
                    "overlap": False,
                }
            )
    return {"turns": turns}


def _translation_evaluate(request: WorkerRequest) -> dict[str, Any]:
    from comet import load_from_checkpoint

    model_path = _model_path(request)
    checkpoints = sorted(model_path.rglob("*.ckpt"))
    if not checkpoints:
        raise FileNotFoundError("COMET checkpoint is missing from the pinned snapshot")
    cache_key = ("comet", str(checkpoints[0]))
    model = _MODEL_CACHE.get(cache_key)
    if model is None:
        model = load_from_checkpoint(str(checkpoints[0]))
        _MODEL_CACHE[cache_key] = model
    candidates = request.payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("translation evaluation requires candidate texts")
    source = str(request.payload["source_text"])
    reference = request.payload.get("reference_text")
    rows = [{"src": source, "mt": str(candidate)} for candidate in candidates]
    if reference:
        for row in rows:
            row["ref"] = str(reference)
    prediction = model.predict(
        rows,
        batch_size=int(request.payload.get("batch_size", 4)),
        gpus=0,
    )
    scores = [float(value) for value in prediction.scores]
    metadata = getattr(prediction, "metadata", None)
    return {
        "scores": scores,
        "system_score": float(prediction.system_score),
        "metadata": _jsonable(metadata),
    }


def _literal_translate(request: WorkerRequest) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_path = _model_path(request)
    cache_key = ("translategemma", str(model_path))
    cached = _MODEL_CACHE.get(cache_key)
    if cached is None:
        processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
        try:
            model = AutoModelForImageTextToText.from_pretrained(
                str(model_path),
                local_files_only=True,
                dtype=torch.bfloat16,
            )
        except TypeError:
            model = AutoModelForImageTextToText.from_pretrained(
                str(model_path),
                local_files_only=True,
                torch_dtype=torch.bfloat16,
            )
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model.to(device)
        model.eval()
        cached = (processor, model, device)
        _MODEL_CACHE[cache_key] = cached
    processor, model, device = cached
    source_text = str(request.payload.get("source_text", "")).strip()
    source_language = str(request.payload.get("source_language", "")).strip()
    target_language = str(request.payload.get("target_language", "")).strip()
    if not source_text or not source_language or not target_language:
        raise ValueError("literal translation requires source text and language codes")
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "source_lang_code": source_language,
                    "target_lang_code": target_language,
                    "text": source_text,
                }
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    input_length = int(inputs["input_ids"].shape[-1])
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=int(request.payload.get("max_new_tokens", 512)),
        )
    literal = processor.decode(
        generated[0][input_length:],
        skip_special_tokens=True,
    ).strip()
    if not literal:
        raise ValueError("TranslateGemma returned an empty translation")
    return {"literal_translation": literal}


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    return str(value)


def _unload() -> None:
    _MODEL_CACHE.clear()
    gc.collect()


HANDLERS = {
    "speaker_embedding": _speaker_embedding,
    "diarize": _diarize,
    "literal_translate": _literal_translate,
    "translation_evaluate": _translation_evaluate,
}


def execute(request_path: Path, response_path: Path) -> int:
    request = WorkerRequest.model_validate(read_json(request_path))
    try:
        handler = HANDLERS.get(request.stage)
        if handler is None:
            raise ValueError(f"unsupported evaluation stage: {request.stage}")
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


if __name__ == "__main__":
    main()
