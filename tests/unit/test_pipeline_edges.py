from __future__ import annotations

from pathlib import Path

import pytest

import dubcore.pipeline as pipeline_module
from dubcore.config import Settings
from dubcore.models import Transcript, TranslationCandidate, TranslationSet
from dubcore.pipeline import (
    DubbingPipeline,
    LineDubbingRequest,
    PipelineDependencies,
    build_dependencies,
)
from dubcore.translation import DemoTranslator


def _settings(tmp_path: Path, *, backend: str = "demo", persistent: bool = True) -> Settings:
    interpreter = tmp_path / "python"
    interpreter.touch()
    return Settings(
        data_root=tmp_path / "data",
        database_path=tmp_path / "db.sqlite3",
        model_manifest=Path("models/manifest.lock.json"),
        model_backend=backend,
        mlx_python=interpreter,
        vc_python=interpreter,
        moss_python=interpreter,
        evaluation_python=interpreter,
        persistent_workers=persistent,
    )


def _request(tmp_path: Path, source: Path, actor: Path, **updates) -> LineDubbingRequest:
    values = {
        "source_audio": source,
        "source_language": "ko",
        "target_language": "en",
        "actor_reference_id": "actor-reference",
        "actor_reference": actor,
        "output_directory": tmp_path / "renders",
        "source_transcript": Transcript(text="기다려", language="ko"),
        "target_text": "Wait.",
        "target_duration_ms": 1000,
    }
    values.update(updates)
    return LineDubbingRequest(**values)


def test_build_local_dependencies_for_persistent_and_disposable_workers(
    tmp_path: Path, monkeypatch
) -> None:
    created: list[tuple[str, str]] = []

    class Worker:
        def __init__(self, python, module, **_kwargs):
            created.append((str(python), module))
            self.module = module

        def run(self, _request):
            raise AssertionError("not called")

        def close(self):
            pass

    class Resilient:
        def __init__(self, persistent, disposable):
            self.persistent = persistent
            self.disposable = disposable

        def close(self):
            pass

    monkeypatch.setattr(pipeline_module, "SubprocessWorker", Worker)
    monkeypatch.setattr(pipeline_module, "PersistentSubprocessWorker", Worker)
    monkeypatch.setattr(pipeline_module, "ResilientWorker", Resilient)

    persistent = build_dependencies(_settings(tmp_path, backend="local", persistent=True))
    assert persistent.backend == "local"
    assert len(persistent.workers) == 4
    assert persistent.speaker_verifier is not None
    assert set(persistent.direct_synthesizers) == {
        "direct_chatterbox",
        "direct_moss_local",
        "direct_moss_8b",
    }

    disposable = build_dependencies(_settings(tmp_path, backend="local", persistent=False))
    assert len(disposable.workers) == 4
    assert any(module == "workers.mlx_worker" for _, module in created)

    promoted = build_dependencies(
        _settings(tmp_path, backend="local", persistent=False),
        component_overrides={
            "asr": "asr.qwen3",
            "translation": "translation.qwen3_5_9b",
        },
    )
    assert promoted.asr.model.repository.endswith("Qwen3-ASR-1.7B-8bit")
    assert promoted.translator.model.repository.endswith("Qwen3.5-9B-4bit")

    source = tmp_path / "source.wav"
    actor = tmp_path / "actor.wav"
    expressive_receipt = DubbingPipeline(persistent)._model_receipt(
        _request(tmp_path, source, actor, route="expressive_vc")
    )
    assert set(expressive_receipt) == {"asr", "donor_tts", "voice_conversion"}
    direct_receipt = DubbingPipeline(promoted)._model_receipt(
        _request(
            tmp_path,
            source,
            actor,
            route="direct_moss_local",
            target_text="",
        )
    )
    assert set(direct_receipt) == {"asr", "translation", "direct_tts"}
    assert direct_receipt["translation"]["repository"].endswith("Qwen3.5-9B-4bit")


def test_pipeline_dependency_close_and_cancel_deduplicate_workers(tmp_path: Path) -> None:
    calls: list[str] = []

    class Worker:
        def close(self):
            calls.append("close")

        def cancel(self):
            calls.append("cancel")

    class CloseOnly:
        def close(self):
            calls.append("close-only")

    worker = Worker()
    dependencies = build_dependencies(_settings(tmp_path))
    custom = PipelineDependencies(
        **{
            **dependencies.__dict__,
            "workers": (worker, worker, CloseOnly()),
        }
    )
    custom.close()
    assert calls == ["close", "close-only"]
    calls.clear()
    custom.cancel()
    assert calls == ["cancel", "cancel", "close-only"]


def test_prepare_translation_paths(audio_factory, tmp_path: Path) -> None:
    source = audio_factory("source.wav", duration_seconds=1)
    actor = audio_factory("actor.wav", duration_seconds=1, frequency=260)
    pipeline = DubbingPipeline(build_dependencies(_settings(tmp_path)))
    supplied = TranslationSet(
        literal_translation="Wait.",
        candidates=[
            TranslationCandidate(text="Wait.", register="neutral", estimated_duration_ms=1000)
        ],
    )
    request = _request(
        tmp_path,
        source,
        actor,
        target_text="",
        translation_set=supplied,
    )
    transcript, translations = pipeline.prepare_translation(request)
    assert transcript.text == "기다려"
    assert translations is supplied

    translated_request = request.model_copy(
        update={
            "translation_set": None,
            "target_emphasis_words": ["Wait"],
        }
    )
    _, generated = pipeline.prepare_translation(translated_request)
    assert generated.candidates[0].emphasis_words == ["Wait"]

    empty = translated_request.model_copy(
        update={
            "source_transcript": Transcript(text="", language="ko"),
        }
    )
    with pytest.raises(ValueError, match="source transcript is empty"):
        pipeline.prepare_translation(empty)


def test_render_failure_paths_write_generation_receipt(audio_factory, tmp_path: Path) -> None:
    source = audio_factory("source.wav", duration_seconds=1)
    actor = audio_factory("actor.wav", duration_seconds=1, frequency=260)
    pipeline = DubbingPipeline(build_dependencies(_settings(tmp_path)))

    with pytest.raises(FileNotFoundError):
        pipeline.render(_request(tmp_path, tmp_path / "missing.wav", actor))
    with pytest.raises(FileNotFoundError):
        pipeline.render(_request(tmp_path, source, tmp_path / "missing-actor.wav"))

    direct = _request(tmp_path, source, actor, route="direct")
    with pytest.raises(ValueError, match="no synthesis candidate"):
        pipeline.render(direct)
    receipt = direct.output_directory / f"{direct.attempt_id}.failed-generations.json"
    assert receipt.is_file()
    assert "direct TTS is unavailable" in receipt.read_text()

    rejected = _request(
        tmp_path,
        source,
        actor,
        attempt_id="rejected",
        candidate_hard_failures={"Wait.": ["wrong_language"]},
    )
    with pytest.raises(ValueError, match="translation QA hard failures"):
        pipeline.render(rejected)


def test_demo_build_dependencies_contract(tmp_path: Path) -> None:
    dependencies = build_dependencies(_settings(tmp_path))
    assert isinstance(dependencies.translator, DemoTranslator)
    assert dependencies.direct_tts is None
    assert dependencies.workers == ()
