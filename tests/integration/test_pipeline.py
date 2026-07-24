from __future__ import annotations

import shutil
from pathlib import Path

from dubcore.config import Settings
from dubcore.models import Transcript
from dubcore.pipeline import DubbingPipeline, LineDubbingRequest, build_dependencies
from dubcore.storage import read_json


def test_demo_pipeline_produces_immutable_attempt_and_qa(audio_factory, tmp_path: Path) -> None:
    source = audio_factory("source.wav", duration_seconds=2)
    actor = audio_factory("actor.wav", duration_seconds=6, frequency=240, pause=None)
    settings = Settings(
        data_root=tmp_path / "projects",
        database_path=tmp_path / "db.sqlite3",
        model_manifest=Path("models/manifest.lock.json"),
        model_backend="demo",
    )
    pipeline = DubbingPipeline(build_dependencies(settings))
    statuses: list[str] = []
    request = LineDubbingRequest(
        source_audio=source,
        source_language="ko",
        target_language="en",
        actor_reference_id="reference_anna",
        actor_reference=actor,
        output_directory=tmp_path / "renders",
        target_duration_ms=2000,
        source_text="기다려",
        source_transcript=Transcript(text="기다려", language="ko"),
        target_text="Wait for me.",
        target_emphasis_words=["Wait"],
        seed=17,
    )
    render = pipeline.render(request, statuses.append)

    assert render.output_path.is_file()
    assert render.final_duration_ms == 2000
    assert render.route == "demo"
    assert render.actor_reference_path == actor
    assert "RUNNING_VOICE_CONVERSION" in statuses
    assert "RUNNING_ASR" not in statuses
    assert statuses[-1] == "RUNNING_QA"
    assert render.generations[0].accepted
    assert render.translation_candidate.emphasis_words == ["Wait"]
    assert pipeline.render(request).id == render.id
    assert len(list((tmp_path / "renders").glob("render_*"))) == 1
    qa = read_json(render.qa_report_path)
    assert qa["duration"]["passes"]
    assert qa["semantic"]["word_error_rate"] == 0


def test_pipeline_rejects_source_as_actor_reference(audio_factory, tmp_path: Path) -> None:
    source = audio_factory("source.wav")
    settings = Settings(
        data_root=tmp_path / "projects",
        database_path=tmp_path / "db.sqlite3",
        model_manifest=Path("models/manifest.lock.json"),
    )
    pipeline = DubbingPipeline(build_dependencies(settings))
    request = LineDubbingRequest(
        source_audio=source,
        source_language="en",
        target_language="en",
        actor_reference_id="bad",
        actor_reference=source,
        output_directory=tmp_path / "renders",
        source_text="No",
        target_text="No",
    )
    import pytest

    with pytest.raises(ValueError, match="source actor"):
        pipeline.render(request)


def test_pipeline_rejects_content_identical_reference_copy(audio_factory, tmp_path: Path) -> None:
    source = audio_factory("source.wav")
    copied_reference = tmp_path / "copied-reference.wav"
    shutil.copy2(source, copied_reference)
    settings = Settings(
        data_root=tmp_path / "projects",
        database_path=tmp_path / "db.sqlite3",
        model_manifest=Path("models/manifest.lock.json"),
    )
    pipeline = DubbingPipeline(build_dependencies(settings))
    request = LineDubbingRequest(
        source_audio=source,
        source_language="en",
        target_language="en",
        actor_reference_id="copied",
        actor_reference=copied_reference,
        output_directory=tmp_path / "renders",
        source_text="No",
        target_text="No",
    )

    import pytest

    with pytest.raises(ValueError, match="source actor"):
        pipeline.render(request)
