from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from dubcore.storage import atomic_write_json, read_json
from dubcore.worker_protocol import ModelSpec, WorkerRequest
from workers.chatterbox_worker import main as chatterbox
from workers.evaluation_worker import main as evaluation
from workers.mlx_worker import main as mlx
from workers.moss_worker import main as moss

REVISION = "a" * 40


def _module(name: str, **attributes) -> ModuleType:
    value = ModuleType(name)
    for key, item in attributes.items():
        setattr(value, key, item)
    return value


def _install(monkeypatch: pytest.MonkeyPatch, name: str, **attributes) -> ModuleType:
    parts = name.split(".")
    for index in range(1, len(parts)):
        parent_name = ".".join(parts[:index])
        if parent_name not in sys.modules:
            monkeypatch.setitem(sys.modules, parent_name, _module(parent_name))
    value = _module(name, **attributes)
    monkeypatch.setitem(sys.modules, name, value)
    if len(parts) > 1:
        setattr(sys.modules[".".join(parts[:-1])], parts[-1], value)
    return value


def _model(
    *,
    adapter: str = "test",
    runtime: str = "mlx",
    **extra,
) -> ModelSpec:
    return ModelSpec(
        repository="example/model",
        revision=REVISION,
        license="MIT",
        adapter=adapter,
        runtime=runtime,
        **extra,
    )


def _request(
    stage: str,
    tmp_path: Path,
    *,
    payload: dict | None = None,
    model: ModelSpec | None = None,
    output: bool = False,
) -> WorkerRequest:
    return WorkerRequest(
        request_id=f"{stage}-request",
        stage=stage,
        model=model,
        payload=payload or {},
        output_path=tmp_path / f"{stage}.wav" if output else None,
    )


@pytest.mark.parametrize("worker", [mlx, evaluation, chatterbox, moss])
def test_worker_execute_success_and_failure(worker, tmp_path: Path, monkeypatch) -> None:
    request_path = tmp_path / "request.json"
    response_path = tmp_path / "response.json"
    request = _request("covered", tmp_path)
    atomic_write_json(request_path, request.model_dump(mode="json"))
    monkeypatch.setattr(worker, "HANDLERS", {"covered": lambda _request: {"ok": "yes"}})

    assert worker.execute(request_path, response_path) == 0
    assert read_json(response_path)["result"] == {"ok": "yes"}

    atomic_write_json(
        request_path,
        request.model_copy(update={"stage": "missing"}).model_dump(mode="json"),
    )
    assert worker.execute(request_path, response_path) == 1
    response = read_json(response_path)
    assert response["ok"] is False
    assert response["request_id"] == request.request_id


@pytest.mark.parametrize("worker", [mlx, evaluation, chatterbox, moss])
def test_worker_main_dispatches_file_and_server_modes(worker, tmp_path: Path, monkeypatch) -> None:
    request_path = tmp_path / "request.json"
    response_path = tmp_path / "response.json"
    request_path.write_text("{}")
    monkeypatch.setattr(worker, "execute", lambda request, response: int(request == request_path))
    monkeypatch.setattr(
        sys, "argv", ["worker", "--request", str(request_path), "--response", str(response_path)]
    )
    with pytest.raises(SystemExit, match="1"):
        worker.main()

    monkeypatch.setattr(worker, "serve_worker", lambda *args, **kwargs: 7)
    monkeypatch.setattr(sys, "argv", ["worker", "--serve"])
    with pytest.raises(SystemExit, match="7"):
        worker.main()

    monkeypatch.setattr(sys, "argv", ["worker"])
    with pytest.raises(SystemExit) as missing_paths:
        worker.main()
    assert missing_paths.value.code == 2


def test_mlx_asr_adapters_and_alignment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(mlx, "_model_path", lambda _request: "/models/test")
    _install(
        monkeypatch,
        "mlx_whisper",
        transcribe=lambda *args, **kwargs: {
            "text": " hello ",
            "segments": [
                {
                    "no_speech_prob": 0.2,
                    "words": [
                        {"word": " hello ", "start": 0.1, "end": 0.4, "probability": 0.8},
                        {"word": "world", "start": 0.4, "end": 0.8},
                    ],
                }
            ],
        },
    )
    whisper = _request(
        "asr",
        tmp_path,
        payload={"audio_path": "audio.wav", "language": "en"},
        model=_model(adapter="mlx_whisper"),
    )
    result = mlx._asr(whisper)
    assert result["text"] == "hello"
    assert result["average_confidence"] == pytest.approx(0.8)
    assert result["words"][0]["start_ms"] == 100

    generated = SimpleNamespace(
        text="안녕",
        time_stamps=[
            {"text": "안", "start_time": 0.0, "end_time": 0.1},
            SimpleNamespace(text="녕", start=0.1, end=0.2),
        ],
    )
    model = SimpleNamespace(generate=lambda *args, **kwargs: generated)
    _install(monkeypatch, "mlx_audio.stt", load=lambda _path: model)
    qwen = whisper.model_copy(
        update={
            "model": _model(adapter="mlx_qwen3_asr"),
            "payload": {**whisper.payload, "language": "ko"},
        }
    )
    qwen_result = mlx._asr(qwen)
    assert qwen_result["language"] == "ko"
    assert [word["text"] for word in qwen_result["words"]] == ["안", "녕"]
    assert mlx._qwen3_asr(qwen)["text"] == "안녕"  # cached-model path

    alignment_model = SimpleNamespace(
        generate=lambda *args, **kwargs: [
            {"text": "a", "start": 0.0, "end": 0.2},
            SimpleNamespace(text="b", start_time=0.2, end_time=0.5),
        ]
    )
    sys.modules["mlx_audio.stt"].load = lambda _path: alignment_model
    aligned = mlx._forced_alignment(
        _request(
            "forced_alignment",
            tmp_path,
            payload={
                "audio_path": "audio.wav",
                "text": "ab",
                "language": "en",
                "unit": "character",
            },
            model=_model(adapter="mlx_qwen3_forced_aligner"),
        )
    )
    assert aligned["anchors"][1]["end_ms"] == 500
    assert aligned["anchors"][0]["unit"] == "character"
    assert mlx._language_name("xx") == "xx"


def test_mlx_translation_json_and_tts(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(mlx, "_model_path", lambda _request: "/models/test")
    mlx._MODEL_CACHE.clear()
    tokenizer = SimpleNamespace(
        apply_chat_template=lambda *args, **kwargs: "formatted prompt",
    )
    _install(
        monkeypatch,
        "mlx_lm",
        load=lambda _path: ("model", tokenizer),
        generate=lambda *args, **kwargs: '```json\n{"literal": "hello"}\n```',
    )
    _install(monkeypatch, "mlx_lm.sample_utils", make_sampler=lambda **kwargs: kwargs)
    request = _request(
        "translation",
        tmp_path,
        payload={"prompt": "translate", "seed": 3, "temperature": 0.1},
        model=_model(adapter="mlx_lm"),
    )
    assert mlx._translation(request) == {"literal": "hello"}
    assert mlx._extract_json('prefix {"a": 1} suffix') == {"a": 1}
    with pytest.raises(ValueError, match="JSON object"):
        mlx._extract_json("not json")
    monkeypatch.setattr(mlx.json, "loads", lambda _value: [1, 2])
    with pytest.raises(ValueError, match="must be a JSON object"):
        mlx._extract_json('{"not": "used"}')
    monkeypatch.undo()
    monkeypatch.setattr(mlx, "_model_path", lambda _request: "/models/test")

    result = SimpleNamespace(audio=np.array([0.1, -0.1], dtype=np.float32))
    voice_model = SimpleNamespace(
        sample_rate=16000,
        generate_voice_design=lambda **kwargs: iter([result, result]),
    )
    _install(monkeypatch, "mlx_audio.tts.utils", load_model=lambda _path: voice_model)
    tts_request = _request(
        "donor_tts",
        tmp_path,
        payload={"text": "hello", "language": "en", "instruction": "warm", "seed": 9},
        model=_model(adapter="mlx_qwen_voice_design"),
        output=True,
    )
    generated = mlx._donor_tts(tts_request)
    assert generated["samples"] == 4
    assert Path(generated["output_path"]).is_file()
    with pytest.raises(ValueError, match="output_path"):
        mlx._donor_tts(tts_request.model_copy(update={"output_path": None}))

    mlx._MODEL_CACHE[("test", "value")] = object()
    mlx._unload()
    assert mlx._MODEL_CACHE == {}


def test_mlx_cleanup_and_separation(tmp_path: Path, audio_factory, monkeypatch) -> None:
    source = audio_factory("cleanup-source.wav", duration_seconds=0.1, sample_rate=8000)
    monkeypatch.setattr(mlx, "_model_path", lambda _request: "/models/test")
    mlx._MODEL_CACHE.clear()

    cleanup_model = SimpleNamespace(
        config=SimpleNamespace(sample_rate=16000),
        enhance_array=lambda audio: audio * 0.5,
    )
    _install(
        monkeypatch,
        "mlx_audio.sts.models.deepfilternet",
        DeepFilterNetModel=SimpleNamespace(from_pretrained=lambda *args, **kwargs: cleanup_model),
    )
    residual = tmp_path / "residual.wav"
    request = _request(
        "cleanup",
        tmp_path,
        payload={"audio_path": str(source), "residual_path": str(residual)},
        model=_model(adapter="mlx_deepfilternet"),
        output=True,
    )
    cleaned = mlx._cleanup(request)
    assert cleaned["sample_rate"] == 16000
    assert residual.is_file()

    batch = SimpleNamespace(
        audios=["audio"],
        descriptions=["speech"],
        anchor_ids=[1],
        anchor_alignment=[1],
    )
    separated = SimpleNamespace(
        target=[np.array([0.1], dtype=np.float32)],
        residual=[np.array([0.0], dtype=np.float32)],
        peak_memory=1.25,
    )
    sam_model = SimpleNamespace(
        sample_rate=24000,
        separate_long=lambda **kwargs: separated,
    )
    saved: list[Path] = []
    _install(
        monkeypatch,
        "mlx_audio.sts",
        SAMAudio=SimpleNamespace(from_pretrained=lambda _path: sam_model),
        SAMAudioProcessor=SimpleNamespace(from_pretrained=lambda _path: lambda **kwargs: batch),
        save_audio=lambda _audio, path, **kwargs: saved.append(Path(path)),
    )
    separation = mlx._separate(
        _request(
            "separate",
            tmp_path,
            payload={"audio_path": str(source), "residual_path": str(residual)},
            model=_model(adapter="sam_audio"),
            output=True,
        )
    )
    assert separation["peak_memory_gb"] == 1.25
    assert saved == [tmp_path / "separate.wav", residual]


def test_chatterbox_voice_routes(tmp_path: Path, monkeypatch) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    monkeypatch.setattr(chatterbox, "_checkpoint_dir", lambda request, patterns: checkpoint)
    monkeypatch.setattr(chatterbox, "_device", lambda: "cpu")
    chatterbox._MODEL_CACHE.clear()
    saved: list[tuple[str, int]] = []
    _install(
        monkeypatch,
        "torchaudio",
        save=lambda path, waveform, sample_rate: saved.append((path, sample_rate)),
    )
    vc_model = SimpleNamespace(
        sr=24000,
        generate=lambda **kwargs: np.array([[0.1]], dtype=np.float32),
    )
    _install(
        monkeypatch,
        "chatterbox.vc",
        ChatterboxVC=SimpleNamespace(from_local=lambda *args: vc_model),
    )
    reference = tmp_path / "actor.wav"
    request = _request(
        "voice_conversion",
        tmp_path,
        payload={"donor_audio": "donor.wav", "actor_reference": str(reference), "seed": 4},
        model=_model(runtime="chatterbox"),
        output=True,
    )
    assert chatterbox._voice_conversion(request)["watermark"] is True

    tts_model = SimpleNamespace(
        sr=22050,
        generate=lambda *args, **kwargs: np.array([[0.2]], dtype=np.float32),
    )
    _install(
        monkeypatch,
        "chatterbox.mtl_tts",
        ChatterboxMultilingualTTS=SimpleNamespace(from_local=lambda *args, **kwargs: tts_model),
    )
    direct = request.model_copy(
        update={
            "stage": "direct_tts",
            "payload": {"text": "hello", "language": "en", "actor_reference": str(reference)},
        }
    )
    assert chatterbox._direct_tts(direct)["sample_rate"] == 22050
    assert [sample_rate for _, sample_rate in saved] == [24000, 22050]

    with pytest.raises(ValueError, match="output_path"):
        chatterbox._voice_conversion(request.model_copy(update={"output_path": None}))
    with pytest.raises(ValueError, match="output_path"):
        chatterbox._direct_tts(direct.model_copy(update={"output_path": None}))
    chatterbox._unload()


def test_moss_tts_duration_pauses_and_cache(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(moss, "_model_path", lambda _request: "/models/moss")
    moss._MODEL_CACHE.clear()

    def generate(text, ref_audio, language, duration_tokens=None, enable_duration_control=None):
        assert "[pause 0.3s]" in text
        assert duration_tokens == 25
        assert enable_duration_control is True
        return iter(
            [
                SimpleNamespace(audio=np.array([[0.1, 0.2]], dtype=np.float32)),
                SimpleNamespace(audio=np.array([[0.3]], dtype=np.float32)),
            ]
        )

    model = SimpleNamespace(generate=generate, sr=16000)
    _install(monkeypatch, "mlx_audio.tts.utils", load_model=lambda _path: model)
    request = _request(
        "moss_tts",
        tmp_path,
        payload={
            "text": "hello",
            "actor_reference": "actor.wav",
            "language": "en",
            "target_duration_ms": 2000,
            "pauses": [[100, 300]],
        },
        model=_model(runtime="moss"),
        output=True,
    )
    assert moss._moss_tts(request)["samples"] == 3
    assert moss._moss_tts(request)["sample_rate"] == 16000
    with pytest.raises(ValueError, match="output_path"):
        moss._moss_tts(request.model_copy(update={"output_path": None}))
    moss._unload()


def test_evaluation_speaker_diarization_and_comet(
    tmp_path: Path, audio_factory, monkeypatch
) -> None:
    audio = audio_factory("speaker.wav", duration_seconds=0.1, sample_rate=16000)
    model_file = tmp_path / "speaker.onnx"
    model_file.write_bytes(b"model")
    monkeypatch.setattr(
        evaluation,
        "_model_path",
        lambda request, allow_patterns=None: tmp_path,
    )
    evaluation._MODEL_CACHE.clear()

    class Config:
        def __init__(self, **kwargs):
            self.values = kwargs

        def validate(self):
            return True

    class Extractor:
        def __init__(self, _config):
            pass

        def create_stream(self):
            return SimpleNamespace(
                accept_waveform=lambda **kwargs: None,
                input_finished=lambda: None,
            )

        def is_ready(self, _stream):
            return True

        def compute(self, _stream):
            return [3.0, 4.0]

    _install(
        monkeypatch,
        "sherpa_onnx",
        SpeakerEmbeddingExtractorConfig=Config,
        SpeakerEmbeddingExtractor=Extractor,
    )
    speaker_request = _request(
        "speaker_embedding",
        tmp_path,
        payload={"audio_path": str(audio)},
        model=_model(
            runtime="evaluation",
            model_file=model_file.name,
        ),
    )
    embedding = evaluation._speaker_embedding(speaker_request)
    assert embedding["embedding"] == pytest.approx([0.6, 0.8])

    turn = SimpleNamespace(start=0.1, end=0.7)
    annotation = SimpleNamespace(
        itertracks=lambda yield_label: iter([(turn, "track", "speaker_1")])
    )

    def pipeline(_path):
        return SimpleNamespace(exclusive_speaker_diarization=annotation)

    _install(
        monkeypatch,
        "pyannote.audio",
        Pipeline=SimpleNamespace(from_pretrained=lambda _path: pipeline),
    )
    diarized = evaluation._diarize(
        _request(
            "diarize",
            tmp_path,
            payload={"audio_path": str(audio)},
            model=_model(runtime="evaluation"),
        )
    )
    assert diarized["turns"][0]["speaker_label"] == "speaker_1"

    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_text("checkpoint")
    prediction = SimpleNamespace(scores=[0.7, 0.8], system_score=0.75, metadata=np.array([1, 2]))
    comet_model = SimpleNamespace(predict=lambda *args, **kwargs: prediction)
    _install(monkeypatch, "comet", load_from_checkpoint=lambda _path: comet_model)
    scored = evaluation._translation_evaluate(
        _request(
            "translation_evaluate",
            tmp_path,
            payload={
                "source_text": "hello",
                "reference_text": "안녕",
                "candidates": ["안녕", "여보세요"],
            },
            model=_model(runtime="evaluation"),
        )
    )
    assert scored["scores"] == [0.7, 0.8]
    assert scored["metadata"] == [1, 2]
    assert evaluation._jsonable(SimpleNamespace(value=1)).startswith("namespace")
    evaluation._unload()


def test_model_path_requirements_and_downloads(tmp_path: Path, monkeypatch) -> None:
    _install(monkeypatch, "huggingface_hub", snapshot_download=lambda **kwargs: str(tmp_path))
    for function in (
        mlx._model_path,
        moss._model_path,
    ):
        request = _request("stage", tmp_path, model=_model())
        assert function(request) == str(tmp_path)
        with pytest.raises(ValueError, match=r"pinned model|requires a pinned model"):
            function(request.model_copy(update={"model": None}))

    request = _request("stage", tmp_path, model=_model(runtime="evaluation"))
    assert evaluation._model_path(request) == tmp_path
    with pytest.raises(ValueError, match="pinned model"):
        evaluation._model_path(request.model_copy(update={"model": None}))
    assert (
        chatterbox._checkpoint_dir(
            _request("stage", tmp_path, model=_model(runtime="chatterbox")), ["*.pt"]
        )
        == tmp_path
    )
    with pytest.raises(ValueError, match="pinned model"):
        chatterbox._checkpoint_dir(_request("stage", tmp_path), ["*.pt"])


def test_runtime_helpers_cover_error_paths(monkeypatch) -> None:
    fake_torch = SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        manual_seed=lambda seed: None,
    )
    _install(monkeypatch, "torch", **fake_torch.__dict__)
    assert chatterbox._device() == "cpu"
    chatterbox._set_seed(1)
    moss._set_seed(1)
    mlx._set_seed(1)

    assert inspect.isfunction(mlx.HANDLERS["translation"])
    assert json.loads('{"ok": true}')["ok"] is True


def test_translategemma_literal_adapter(tmp_path: Path, monkeypatch) -> None:
    evaluation._MODEL_CACHE.clear()
    monkeypatch.setattr(evaluation, "_model_path", lambda _request: tmp_path)

    class Inputs(dict):
        def to(self, device):
            assert device == "cpu"
            return self

    processor = SimpleNamespace(
        apply_chat_template=lambda *args, **kwargs: Inputs(
            {"input_ids": SimpleNamespace(shape=(1, 3))}
        ),
        decode=lambda values, **kwargs: " translated ",
    )

    class Model:
        def to(self, device):
            assert device == "cpu"

        def eval(self):
            pass

        def generate(self, **kwargs):
            return [[0, 1, 2, 3, 4]]

    attempts: list[dict] = []

    def load_model(*args, **kwargs):
        attempts.append(kwargs)
        if "dtype" in kwargs:
            raise TypeError("old transformers")
        return Model()

    transformers = _install(
        monkeypatch,
        "transformers",
        AutoModelForImageTextToText=SimpleNamespace(from_pretrained=load_model),
        AutoProcessor=SimpleNamespace(from_pretrained=lambda *args, **kwargs: processor),
    )

    class InferenceMode:
        def __enter__(self):
            return None

        def __exit__(self, *_args):
            return False

    torch = _install(
        monkeypatch,
        "torch",
        bfloat16="bfloat16",
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        inference_mode=InferenceMode,
    )
    request = _request(
        "literal_translate",
        tmp_path,
        payload={
            "source_text": "안녕",
            "source_language": "ko",
            "target_language": "en",
        },
        model=_model(runtime="evaluation"),
    )
    assert evaluation._literal_translate(request) == {"literal_translation": "translated"}
    assert "torch_dtype" in attempts[-1]
    assert transformers is not None and torch is not None
    with pytest.raises(ValueError, match="requires source text"):
        evaluation._literal_translate(
            request.model_copy(update={"payload": {"source_text": "", "source_language": "ko"}})
        )


def test_evaluation_adapter_error_paths(tmp_path: Path, audio_factory, monkeypatch) -> None:
    audio = audio_factory("errors.wav", duration_seconds=0.1, sample_rate=16000)
    checkpoint_dir = tmp_path / "models"
    checkpoint_dir.mkdir()
    monkeypatch.setattr(
        evaluation,
        "_model_path",
        lambda request, allow_patterns=None: checkpoint_dir,
    )
    evaluation._MODEL_CACHE.clear()
    speaker_request = _request(
        "speaker_embedding",
        tmp_path,
        payload={"audio_path": str(audio)},
        model=_model(runtime="evaluation", model_file="speaker.onnx"),
    )

    class InvalidConfig:
        def __init__(self, **kwargs):
            pass

        def validate(self):
            return False

    _install(
        monkeypatch,
        "sherpa_onnx",
        SpeakerEmbeddingExtractorConfig=InvalidConfig,
        SpeakerEmbeddingExtractor=lambda _config: None,
    )
    with pytest.raises(ValueError, match="invalid speaker"):
        evaluation._speaker_embedding(speaker_request)

    class ShortExtractor:
        def __init__(self, _config):
            pass

        def create_stream(self):
            return SimpleNamespace(
                accept_waveform=lambda **kwargs: None,
                input_finished=lambda: None,
            )

        def is_ready(self, _stream):
            return False

    class ValidConfig:
        def __init__(self, **kwargs):
            pass

        def validate(self):
            return True

    sys.modules["sherpa_onnx"].SpeakerEmbeddingExtractorConfig = ValidConfig
    sys.modules["sherpa_onnx"].SpeakerEmbeddingExtractor = ShortExtractor
    with pytest.raises(ValueError, match="too short"):
        evaluation._speaker_embedding(speaker_request)

    comet_request = _request(
        "translation_evaluate",
        tmp_path,
        payload={"source_text": "hello", "candidates": ["안녕"]},
        model=_model(runtime="evaluation"),
    )
    _install(monkeypatch, "comet", load_from_checkpoint=lambda _path: None)
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        evaluation._translation_evaluate(comet_request)

    (checkpoint_dir / "model.ckpt").touch()
    model = SimpleNamespace(
        predict=lambda *args, **kwargs: SimpleNamespace(
            scores=[1.0], system_score=1.0, metadata=None
        )
    )
    sys.modules["comet"].load_from_checkpoint = lambda _path: model
    with pytest.raises(ValueError, match="candidate texts"):
        evaluation._translation_evaluate(
            comet_request.model_copy(update={"payload": {"source_text": "hello", "candidates": []}})
        )
