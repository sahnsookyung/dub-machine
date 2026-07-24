from __future__ import annotations

from pathlib import Path

import pytest

import apps.api.services as services_module
from apps.api.database.store import Store
from apps.api.schemas import (
    ActorCreate,
    ProjectCreate,
    ReferenceCreate,
    SegmentCreate,
    SegmentUpdate,
)
from apps.api.services import WorkstationService
from dubcore.config import Settings
from dubcore.models import MediaAsset, MediaProbe, Transcript
from dubcore.storage import atomic_write_json


async def _service(tmp_path: Path) -> WorkstationService:
    settings = Settings(
        data_root=tmp_path / "data",
        database_path=tmp_path / "data" / "db.sqlite3",
        model_manifest=Path("models/manifest.lock.json").resolve(),
        model_backend="demo",
        require_api_token=False,
        allowed_input_roots=str(tmp_path),
    )
    settings.prepare()
    store = Store(settings.database_path)
    await store.initialize()
    return WorkstationService(settings, store)


def _actor_payload(name: str = "Actor") -> ActorCreate:
    return ActorCreate(
        name=name,
        consent_granted=True,
        consent_granted_by=name,
        consent_granted_at="2026-07-23T00:00:00Z",
        permitted_uses=["voice_synthesis"],
    )


@pytest.mark.asyncio
async def test_segment_creation_and_update_validation(tmp_path: Path) -> None:
    service = await _service(tmp_path)
    project = await service.create_project(
        ProjectCreate(name="Project", source_language="ko", target_language="en")
    )
    with pytest.raises(LookupError, match="media not found"):
        await service.create_segment(
            project,
            SegmentCreate(start_ms=0, end_ms=1000, media_id="missing"),
        )
    with pytest.raises(ValueError, match="may not exceed"):
        await service.create_segment(project, SegmentCreate(start_ms=0, end_ms=16_000))
    with pytest.raises(LookupError, match="target actor"):
        await service.create_segment(
            project,
            SegmentCreate(start_ms=0, end_ms=1000, target_actor_id="missing"),
        )

    media_path = tmp_path / "media.wav"
    media_path.touch()
    media = MediaAsset(
        project_id=project.id,
        original_path=media_path,
        master_audio_path=media_path,
        analysis_audio_path=media_path,
        dialogue_source="downmix",
        probe=MediaProbe(
            duration_ms=2000,
            audio_stream_index=0,
            sample_rate=16000,
            channels=1,
            channel_layout="mono",
            video_frame_rate=None,
            format_name="wav",
        ),
    )
    await service.store.create_media(media)
    with pytest.raises(ValueError, match="media duration"):
        await service.create_segment(
            project,
            SegmentCreate(start_ms=0, end_ms=2500, media_id=media.id),
        )

    segment = await service.create_segment(
        project,
        SegmentCreate(start_ms=0, end_ms=1000, media_id=media.id),
    )
    with pytest.raises(ValueError, match="overlapping"):
        await service.create_segment(
            project,
            SegmentCreate(start_ms=500, end_ms=1500, media_id=media.id),
        )
    with pytest.raises(ValueError, match="after start"):
        await service.update_segment_details(segment, SegmentUpdate(start_ms=1000))
    with pytest.raises(ValueError, match="may not exceed"):
        await service.update_segment_details(segment, SegmentUpdate(end_ms=16_000))
    with pytest.raises(LookupError, match="media not found"):
        await service.update_segment_details(segment, SegmentUpdate(media_id="missing"))
    with pytest.raises(ValueError, match="media duration"):
        await service.update_segment_details(segment, SegmentUpdate(end_ms=2500))

    assert (
        await service.update_segment_details(segment, SegmentUpdate(dialogue_pan=0.0))
    ) == segment
    artifact_dir = service.segment_dir(segment)
    artifact_dir.mkdir(parents=True)
    (artifact_dir / "source_16k.wav").touch()
    updated = await service.update_segment_details(segment, SegmentUpdate(end_ms=1200))
    assert updated.revision == 2
    assert (
        artifact_dir / "history" / f"revision_{segment.revision:04d}" / "source_16k.wav"
    ).is_file()
    service.close()


@pytest.mark.asyncio
async def test_actor_reference_embedding_and_assignment(
    audio_factory, tmp_path: Path, monkeypatch
) -> None:
    service = await _service(tmp_path)
    project = await service.create_project(
        ProjectCreate(name="Project", source_language="ko", target_language="en")
    )
    actor = await service.create_actor(_actor_payload())
    other_actor = await service.create_actor(_actor_payload("Other"))
    segment = await service.create_segment(
        project,
        SegmentCreate(start_ms=0, end_ms=1000, target_actor_id=actor.id),
    )
    source = audio_factory("reference.wav", duration_seconds=6, pause=None)
    reference = await service.create_actor_reference(
        actor,
        ReferenceCreate(
            source_path=source,
            language="en",
            styles=["neutral"],
            transcript=Transcript(text="hello", language="en"),
        ),
    )

    class Worker:
        def __init__(self, *_args, **_kwargs):
            pass

        def close(self):
            pass

    class Verifier:
        model_id = "speaker.test"

        def __init__(self, *_args, **_kwargs):
            pass

        def embed(self, _path):
            return [0.6, 0.8]

    monkeypatch.setattr(services_module, "SubprocessWorker", Worker)
    monkeypatch.setattr(services_module, "WorkerSpeakerVerifier", Verifier)
    embedding_path = reference.path.parent / "previous-embedding.json"
    atomic_write_json(embedding_path, {"embedding": [0.6, 0.8]})
    existing = reference.model_copy(
        update={"id": "existing", "speaker_embedding_path": embedding_path}
    )
    embedded = service._attach_speaker_embedding(reference, [existing])
    assert embedded.duplicate_of_reference_id == "existing"
    assert embedded.speaker_embedding_path.is_file()

    assert await service.update_segment_actor(segment, actor.id, None) == segment
    with pytest.raises(LookupError, match="actor not found"):
        await service.update_segment_actor(segment, "missing", None)

    async def wrong_actor_reference(_reference_id):
        return reference.model_copy(update={"actor_id": other_actor.id})

    monkeypatch.setattr(service.store, "get_reference", wrong_actor_reference)
    with pytest.raises(ValueError, match="does not belong"):
        await service.update_segment_actor(segment, actor.id, reference.id)

    async def wrong_language_reference(_reference_id):
        return reference.model_copy(update={"language": "ja"})

    monkeypatch.setattr(service.store, "get_reference", wrong_language_reference)
    with pytest.raises(ValueError, match="language"):
        await service.update_segment_actor(segment, actor.id, reference.id)

    async def valid_reference(_reference_id):
        return reference

    monkeypatch.setattr(service.store, "get_reference", valid_reference)
    assigned = await service.update_segment_actor(segment, actor.id, reference.id)
    assert assigned.selected_actor_reference_id == reference.id
    assert assigned.revision == 2
    service.close()


@pytest.mark.asyncio
async def test_project_and_actor_creation_cleanup_on_store_failure(
    tmp_path: Path, monkeypatch
) -> None:
    service = await _service(tmp_path)

    async def fail_create(_value, *_args):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(service.store, "create_project", fail_create)
    with pytest.raises(RuntimeError, match="database unavailable"):
        await service.create_project(
            ProjectCreate(name="Failed project", source_language="ko", target_language="en")
        )
    assert not any(path.name == "project.json" for path in service.settings.data_root.rglob("*"))

    monkeypatch.setattr(service.store, "create_actor_with_grant", fail_create)
    with pytest.raises(RuntimeError, match="database unavailable"):
        await service.create_actor(_actor_payload("Failed actor"))
    service.close()


def test_even_word_timestamp_and_archive_empty_paths(tmp_path: Path) -> None:
    assert WorkstationService._even_word_timestamps("", 1000) == []
    words = WorkstationService._even_word_timestamps("one two", 1001)
    assert words[0].end_ms == 500
    assert words[-1].end_ms == 1001
