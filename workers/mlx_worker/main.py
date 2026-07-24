from __future__ import annotations

import argparse
import gc
import json
import random
import re
import sys
import traceback
from pathlib import Path
from typing import Any

from dubcore.storage import atomic_write_json, read_json, validated_worker_paths
from dubcore.worker_protocol import WorkerRequest, WorkerResponse, serve_worker

_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def _model_path(request: WorkerRequest) -> str:
    if request.model is None:
        raise ValueError("stage requires a pinned model")
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=request.model.repository,
        revision=request.model.revision,
        local_files_only=request.offline,
    )


def _asr(request: WorkerRequest) -> dict[str, Any]:
    if request.model is not None and request.model.adapter == "mlx_qwen3_asr":
        return _qwen3_asr(request)
    import mlx_whisper

    payload = request.payload
    result = mlx_whisper.transcribe(
        payload["audio_path"],
        path_or_hf_repo=_model_path(request),
        word_timestamps=True,
        language=payload["language"],
        no_speech_threshold=float(payload.get("no_speech_threshold", 0.6)),
        condition_on_previous_text=False,
    )
    words: list[dict[str, Any]] = []
    probabilities: list[float] = []
    no_speech: list[float] = []
    for segment in result.get("segments", []):
        if segment.get("no_speech_prob") is not None:
            no_speech.append(float(segment["no_speech_prob"]))
        for word in segment.get("words", []):
            probability = word.get("probability")
            if probability is not None:
                probabilities.append(float(probability))
            words.append(
                {
                    "text": str(word.get("word", "")).strip(),
                    "start_ms": max(0, round(float(word.get("start", 0)) * 1000)),
                    "end_ms": max(0, round(float(word.get("end", 0)) * 1000)),
                    "confidence": probability,
                }
            )
    return {
        "text": str(result.get("text", "")).strip(),
        "language": payload["language"],
        "words": words,
        "average_confidence": sum(probabilities) / len(probabilities) if probabilities else None,
        "no_speech_probability": sum(no_speech) / len(no_speech) if no_speech else None,
    }


def _language_name(language: str) -> str:
    return {"en": "English", "ko": "Korean", "ja": "Japanese"}.get(language, language)


def _qwen3_asr(request: WorkerRequest) -> dict[str, Any]:
    from mlx_audio.stt import load

    model_path = _model_path(request)
    cache_key = ("qwen3_asr", model_path)
    model = _MODEL_CACHE.get(cache_key)
    if model is None:
        model = load(model_path)
        _MODEL_CACHE[cache_key] = model
    result = model.generate(
        str(request.payload["audio_path"]),
        language=_language_name(str(request.payload["language"])),
    )
    text = str(getattr(result, "text", "")).strip()
    timestamps = getattr(result, "time_stamps", None) or getattr(result, "timestamps", None) or []
    words = []
    for item in timestamps:
        if isinstance(item, dict):
            item_text = item.get("text", "")
            start = item.get("start_time", item.get("start", 0))
            end = item.get("end_time", item.get("end", 0))
        else:
            item_text = getattr(item, "text", "")
            start = getattr(item, "start_time", getattr(item, "start", 0))
            end = getattr(item, "end_time", getattr(item, "end", 0))
        words.append(
            {
                "text": str(item_text).strip(),
                "start_ms": max(0, round(float(start) * 1000)),
                "end_ms": max(0, round(float(end) * 1000)),
                "confidence": None,
            }
        )
    return {
        "text": text,
        "language": request.payload["language"],
        "words": words,
        "average_confidence": None,
        "no_speech_probability": 0.0 if text else 1.0,
    }


def _forced_alignment(request: WorkerRequest) -> dict[str, Any]:
    from mlx_audio.stt import load

    model_path = _model_path(request)
    cache_key = ("forced_alignment", model_path)
    model = _MODEL_CACHE.get(cache_key)
    if model is None:
        model = load(model_path)
        _MODEL_CACHE[cache_key] = model
    result = model.generate(
        str(request.payload["audio_path"]),
        text=str(request.payload["text"]),
        language=_language_name(str(request.payload["language"])),
    )
    anchors = []
    for item in result:
        if isinstance(item, dict):
            text = str(item.get("text", ""))
            start = float(item.get("start_time", item.get("start", 0)))
            end = float(item.get("end_time", item.get("end", 0)))
        else:
            text = str(getattr(item, "text", ""))
            start = float(getattr(item, "start_time", getattr(item, "start", 0)))
            end = float(getattr(item, "end_time", getattr(item, "end", 0)))
        anchors.append(
            {
                "text": text,
                "start_ms": max(0, round(start * 1000)),
                "end_ms": max(0, round(end * 1000)),
                "unit": request.payload.get("unit", "word"),
                "confidence": None,
                "source": request.model.repository if request.model else "qwen3-forced-aligner",
            }
        )
    return {"anchors": anchors}


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.MULTILINE)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("translation model did not return a JSON object")
    value = json.loads(cleaned[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("translation response must be a JSON object")
    return value


def _translation(request: WorkerRequest) -> dict[str, Any]:
    _set_seed(int(request.payload.get("seed", 0)))
    prompt = str(request.payload["prompt"])
    model_path = _model_path(request)
    if request.model is not None and request.model.adapter == "mlx_vlm":
        from mlx_vlm import generate, load
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.utils import load_config

        cache_key = ("mlx_vlm", model_path)
        cached = _MODEL_CACHE.get(cache_key)
        if cached is None:
            cached = (*load(model_path), load_config(model_path))
            _MODEL_CACHE[cache_key] = cached
        model, processor, config = cached
        formatted = apply_chat_template(processor, config, prompt, num_images=0)
        result = generate(
            model,
            processor,
            formatted,
            max_tokens=int(request.payload.get("max_tokens", 1200)),
            temperature=float(request.payload.get("temperature", 0.0)),
        )
    else:
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler

        cache_key = ("mlx_lm", model_path)
        cached = _MODEL_CACHE.get(cache_key)
        if cached is None:
            cached = load(model_path)
            _MODEL_CACHE[cache_key] = cached
        model, tokenizer = cached
        if hasattr(tokenizer, "apply_chat_template"):
            prompt = tokenizer.apply_chat_template(
                [
                    {
                        "role": "system",
                        "content": "You are a precise dialogue translation adapter.",
                    },
                    {"role": "user", "content": prompt},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        result = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=int(request.payload.get("max_tokens", 1200)),
            sampler=make_sampler(temp=float(request.payload.get("temperature", 0.0))),
            verbose=False,
        )
    text = getattr(result, "text", result)
    return _extract_json(str(text))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import mlx.core as mx

        mx.random.seed(seed)
    except (ImportError, AttributeError):
        pass


def _donor_tts(request: WorkerRequest) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf
    from mlx_audio.tts.utils import load_model

    if request.output_path is None:
        raise ValueError("donor_tts requires output_path")
    _set_seed(int(request.payload.get("seed", 0)))
    model_path = _model_path(request)
    cache_key = ("donor_tts", model_path)
    model = _MODEL_CACHE.get(cache_key)
    if model is None:
        model = load_model(model_path)
        _MODEL_CACHE[cache_key] = model
    results = list(
        model.generate_voice_design(
            text=str(request.payload["text"]),
            language=str(request.payload["language"]),
            instruct=str(request.payload["instruction"]),
        )
    )
    if not results:
        raise RuntimeError("TTS returned no audio")
    audio = np.concatenate([np.asarray(result.audio, dtype=np.float32) for result in results])
    sample_rate = int(getattr(model, "sample_rate", getattr(model, "sr", 24000)))
    request.output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(request.output_path, audio, sample_rate, subtype="FLOAT")
    return {
        "output_path": str(request.output_path),
        "sample_rate": sample_rate,
        "samples": len(audio),
    }


def _cleanup(request: WorkerRequest) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf
    from mlx_audio.sts.models.deepfilternet import DeepFilterNetModel
    from scipy.signal import resample_poly

    if request.output_path is None:
        raise ValueError("cleanup requires output_path")
    source_path = Path(str(request.payload["audio_path"]))
    model_path = _model_path(request)
    cache_key = ("deepfilternet", model_path)
    model = _MODEL_CACHE.get(cache_key)
    if model is None:
        model = DeepFilterNetModel.from_pretrained(model_path, subfolder="v3")
        _MODEL_CACHE[cache_key] = model
    audio, sample_rate = sf.read(source_path, always_2d=False, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    target_sample_rate = int(getattr(model.config, "sample_rate", 48_000))
    if sample_rate != target_sample_rate:
        divisor = int(np.gcd(sample_rate, target_sample_rate))
        audio = resample_poly(
            audio,
            target_sample_rate // divisor,
            sample_rate // divisor,
        ).astype(np.float32)
    enhanced = np.asarray(model.enhance_array(audio), dtype=np.float32)
    request.output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(request.output_path, enhanced, target_sample_rate, subtype="FLOAT")
    residual_path = request.payload.get("residual_path")
    if residual_path:
        residual = np.asarray(audio[: len(enhanced)], dtype=np.float32) - enhanced
        sf.write(str(residual_path), residual, target_sample_rate, subtype="FLOAT")
    return {
        "output_path": str(request.output_path),
        "residual_path": str(residual_path) if residual_path else None,
        "sample_rate": target_sample_rate,
    }


def _separate(request: WorkerRequest) -> dict[str, Any]:
    from mlx_audio.sts import SAMAudio, SAMAudioProcessor, save_audio

    if request.output_path is None:
        raise ValueError("separation requires output_path")
    model_path = _model_path(request)
    cache_key = ("sam_audio", model_path)
    cached = _MODEL_CACHE.get(cache_key)
    if cached is None:
        cached = (
            SAMAudioProcessor.from_pretrained(model_path),
            SAMAudio.from_pretrained(model_path),
        )
        _MODEL_CACHE[cache_key] = cached
    processor, model = cached
    batch = processor(
        descriptions=[str(request.payload.get("description", "speech"))],
        audios=[str(request.payload["audio_path"])],
    )
    result = model.separate_long(
        audios=batch.audios,
        descriptions=batch.descriptions,
        chunk_seconds=float(request.payload.get("chunk_seconds", 10.0)),
        overlap_seconds=float(request.payload.get("overlap_seconds", 3.0)),
        anchor_ids=batch.anchor_ids,
        anchor_alignment=batch.anchor_alignment,
        ode_decode_chunk_size=int(request.payload.get("ode_decode_chunk_size", 50)),
    )
    request.output_path.parent.mkdir(parents=True, exist_ok=True)
    save_audio(result.target[0], request.output_path, sample_rate=model.sample_rate)
    residual_path = Path(str(request.payload["residual_path"]))
    save_audio(result.residual[0], residual_path, sample_rate=model.sample_rate)
    return {
        "output_path": str(request.output_path),
        "residual_path": str(residual_path),
        "sample_rate": int(model.sample_rate),
        "peak_memory_gb": float(result.peak_memory),
    }


def _unload() -> None:
    _MODEL_CACHE.clear()
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except (ImportError, AttributeError):
        pass


HANDLERS = {
    "asr": _asr,
    "forced_alignment": _forced_alignment,
    "translation": _translation,
    "literal_translation": _translation,
    "dubbing_adaptation": _translation,
    "donor_tts": _donor_tts,
    "cleanup": _cleanup,
    "separate": _separate,
}


def execute(request_path: Path, response_path: Path) -> int:
    request = WorkerRequest.model_validate(read_json(request_path))
    try:
        handler = HANDLERS.get(request.stage)
        if handler is None:
            raise ValueError(f"unsupported MLX stage: {request.stage}")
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
