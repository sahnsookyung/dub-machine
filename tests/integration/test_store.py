from __future__ import annotations

import asyncio
import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import aiosqlite
import pytest

import apps.api.database.store as store_module
from apps.api.database.store import (
    LATEST_SCHEMA_VERSION,
    MIGRATION_2,
    MIGRATION_3,
    SCHEMA_V1,
    Store,
)
from dubcore.models import (
    Actor,
    ActorConsent,
    ActorReference,
    Artifact,
    AssistedPreview,
    AssistedPreviewDecision,
    AudioQuality,
    ComponentPromotion,
    ConsentGrant,
    GlossaryEntry,
    Job,
    JobStatus,
    MediaAsset,
    MediaProbe,
    Project,
    RenderAttempt,
    RenderRatings,
    Segment,
    StageRun,
    Transcript,
    TranslationCandidate,
    TranslationMemoryEntry,
)
from dubcore.storage import file_sha256


@pytest.mark.asyncio
async def test_store_claims_job_once_and_render_metadata_is_immutable(tmp_path: Path) -> None:
    store = Store(tmp_path / "db.sqlite3")
    await store.initialize()
    project = await store.create_project(
        Project(name="Film", source_language="ko", target_language="en")
    )
    segment = await store.create_segment(
        Segment(
            project_id=project.id,
            start_ms=0,
            end_ms=1000,
            source_language="ko",
            target_language="en",
            target_duration_ms=1000,
        )
    )
    queued = await store.enqueue(Job(kind="render", entity_id=segment.id))
    second_queued = await store.enqueue(Job(kind="analyze", entity_id=segment.id))
    first, second = await asyncio.gather(store.claim_next_job(), store.claim_next_job())
    assert {first is None, second is None} == {False, True}
    claimed = first or second
    assert claimed and claimed.id == queued.id and claimed.status == JobStatus.RUNNING_TTS
    assert await store.get_job(second_queued.id) == second_queued

    cancelled = await store.request_job_cancellation(second_queued.id)
    assert cancelled.status == JobStatus.CANCELLED
    assert cancelled.cancel_requested

    output = tmp_path / "output.wav"
    output.touch()
    render = RenderAttempt(
        segment_id=segment.id,
        route="demo",
        models={},
        seed=1,
        translation_candidate=TranslationCandidate(
            text="Stay", register="neutral", estimated_duration_ms=1000
        ),
        performance_instruction="Stay calm",
        actor_reference_id="reference_1",
        actor_reference_path=tmp_path / "reference.wav",
        raw_duration_ms=1000,
        final_duration_ms=1000,
        round_trip_asr=Transcript(text="Stay", language="en"),
        qa_report_path=tmp_path / "qa.json",
        output_path=output,
        watermark_present=False,
    )
    await store.create_render(render)
    await store.create_render(render)
    await store.record_duration_observation(
        language="en",
        actor_id="actor_1",
        text="Stay",
        speech_rate=2.0,
        intensity=0.5,
        duration_ms=1000,
        render_id=render.id,
    )
    await store.record_duration_observation(
        language="en",
        actor_id="actor_1",
        text="Stay",
        speech_rate=2.0,
        intensity=0.5,
        duration_ms=1000,
        render_id=render.id,
    )
    assert len(await store.list_duration_observations("en", "actor_1")) == 1
    await store.rate_render(render.id, RenderRatings(meaning=5, performance=4))
    assert (await store.get_render_rating(render.id)).meaning == 5

    async with aiosqlite.connect(store.database_path) as connection:
        with pytest.raises(aiosqlite.IntegrityError, match="immutable"):
            await connection.execute(
                "UPDATE render_attempts SET data_json='{}' WHERE id=?", (render.id,)
            )

    async with aiosqlite.connect(store.database_path) as connection:
        version = (await (await connection.execute("PRAGMA user_version")).fetchone())[0]
    assert version == LATEST_SCHEMA_VERSION


@pytest.mark.asyncio
async def test_failed_migration_rolls_back_partial_schema(tmp_path: Path, monkeypatch) -> None:
    database = tmp_path / "migration-failure.sqlite3"
    async with aiosqlite.connect(database) as connection:
        await connection.executescript(SCHEMA_V1)
        await connection.execute("PRAGMA user_version=1")
        await connection.commit()
    monkeypatch.setattr(
        store_module,
        "MIGRATION_2",
        "CREATE TABLE partial_migration(id TEXT PRIMARY KEY);\nINVALID SQL;",
    )

    with pytest.raises(aiosqlite.OperationalError):
        await Store(database).initialize()

    async with aiosqlite.connect(database) as connection:
        version = int((await (await connection.execute("PRAGMA user_version")).fetchone())[0])
        partial = await (
            await connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='partial_migration'"
            )
        ).fetchone()
    assert version == 1
    assert partial is None


@pytest.mark.asyncio
async def test_store_recovers_expired_worker_lease_and_serializes_active_jobs(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "db.sqlite3")
    await store.initialize()
    first = await store.enqueue(Job(kind="render", entity_id="segment_1"))
    second = await store.enqueue(Job(kind="render", entity_id="segment_2"))

    claimed = await store.claim_next_job(lease_timeout_seconds=60)
    assert claimed and claimed.id == first.id
    assert await store.claim_next_job(lease_timeout_seconds=60) is None

    async with aiosqlite.connect(store.database_path) as connection:
        await connection.execute(
            "UPDATE jobs SET heartbeat_at='2000-01-01T00:00:00+00:00' WHERE id=?",
            (first.id,),
        )
        await connection.commit()

    recovered = await store.claim_next_job(lease_timeout_seconds=60, max_attempts=2)
    assert recovered and recovered.id == first.id
    assert recovered.attempt_count == 2
    assert (await store.get_job(second.id)).status == JobStatus.QUEUED

    await store.request_job_cancellation(first.id)
    async with aiosqlite.connect(store.database_path) as connection:
        await connection.execute(
            "UPDATE jobs SET heartbeat_at='2000-01-01T00:00:00+00:00' WHERE id=?",
            (first.id,),
        )
        await connection.commit()
    next_job = await store.claim_next_job(lease_timeout_seconds=60, max_attempts=3)
    assert next_job and next_job.id == second.id
    assert (await store.get_job(first.id)).status == JobStatus.CANCELLED


@pytest.mark.asyncio
async def test_recovered_job_attempt_fences_stale_worker_updates(tmp_path: Path) -> None:
    store = Store(tmp_path / "db.sqlite3")
    await store.initialize()
    queued = await store.enqueue(Job(kind="render", entity_id="segment_1"))
    first = await store.claim_next_job(lease_timeout_seconds=60)
    assert first and first.attempt_count == 1
    async with aiosqlite.connect(store.database_path) as connection:
        await connection.execute(
            "UPDATE jobs SET heartbeat_at='2000-01-01T00:00:00+00:00' WHERE id=?",
            (queued.id,),
        )
        await connection.commit()
    recovered = await store.claim_next_job(lease_timeout_seconds=60, max_attempts=2)
    assert recovered and recovered.attempt_count == 2

    assert not await store.heartbeat_job(queued.id, expected_attempt_count=1)
    assert not await store.finish_job(
        queued.id,
        JobStatus.COMPLETE,
        result={"worker": "stale"},
        expected_attempt_count=1,
    )
    with pytest.raises(LookupError, match="active job"):
        await store.set_job_status(
            queued.id,
            JobStatus.RUNNING_QA,
            expected_attempt_count=1,
        )
    active = await store.get_job(queued.id)
    assert active and active.attempt_count == 2
    assert active.status == JobStatus.RUNNING_TTS

    assert await store.finish_job(
        queued.id,
        JobStatus.COMPLETE,
        result={"worker": "current"},
        expected_attempt_count=2,
    )
    finished = await store.get_job(queued.id)
    assert finished and finished.status == JobStatus.COMPLETE
    assert finished.result == {"worker": "current"}


@pytest.mark.asyncio
async def test_store_atomically_deduplicates_concurrent_enqueue_requests(tmp_path: Path) -> None:
    store = Store(tmp_path / "db.sqlite3")
    await store.initialize()

    jobs = await asyncio.gather(
        *(
            store.enqueue_unique(
                Job(kind="render", entity_id="segment_1", payload={"seed": 7}),
                max_queued_jobs=10,
            )
            for _ in range(6)
        )
    )

    assert len({job.id for job in jobs}) == 1
    async with aiosqlite.connect(store.database_path) as connection:
        count = (await (await connection.execute("SELECT COUNT(*) FROM jobs")).fetchone())[0]
    assert count == 1


@pytest.mark.asyncio
async def test_store_migrates_v2_duration_history_for_idempotent_renders(
    tmp_path: Path,
) -> None:
    database = tmp_path / "v2.sqlite3"
    async with aiosqlite.connect(database) as connection:
        await connection.executescript(SCHEMA_V1)
        await connection.executescript(MIGRATION_2)
        await connection.execute("PRAGMA user_version=2")
        await connection.commit()

    store = Store(database)
    await store.initialize()

    async with aiosqlite.connect(database) as connection:
        version = (await (await connection.execute("PRAGMA user_version")).fetchone())[0]
        columns = {
            row[1]
            for row in await (
                await connection.execute("PRAGMA table_info(duration_observations)")
            ).fetchall()
        }
    assert version == LATEST_SCHEMA_VERSION
    assert "render_id" in columns


@pytest.mark.asyncio
async def test_schema_v3_backup_migration_and_rollback_preserve_historical_records(
    tmp_path: Path,
) -> None:
    database = tmp_path / "legacy.sqlite3"
    exported_archive = tmp_path / "legacy-export.zip"
    exported_archive.write_bytes(b"historical reproducible export")
    export_hash = file_sha256(exported_archive)
    project = Project(
        id="project_legacy",
        name="Legacy film",
        source_language="ko",
        target_language="en",
    )
    segment = Segment(
        id="segment_legacy",
        project_id=project.id,
        start_ms=0,
        end_ms=1_000,
        source_language="ko",
        target_language="en",
        source_text="기다려.",
        target_text="Wait.",
        target_duration_ms=1_000,
    )
    render = RenderAttempt(
        id="render_legacy",
        segment_id=segment.id,
        route="two_stage",
        models={},
        seed=7,
        translation_candidate=TranslationCandidate(
            text="Wait.",
            register="urgent",
            estimated_duration_ms=1_000,
        ),
        performance_instruction="urgent",
        actor_reference_id="reference_legacy",
        actor_reference_path=tmp_path / "reference.wav",
        raw_duration_ms=1_000,
        final_duration_ms=1_000,
        round_trip_asr=Transcript(text="Wait.", language="en"),
        qa_report_path=tmp_path / "qa.json",
        output_path=tmp_path / "render.wav",
        watermark_present=True,
    )
    ratings = RenderRatings(meaning=5, performance=4, voice_identity=4, audio_quality=5)

    async with aiosqlite.connect(database) as connection:
        await connection.executescript(SCHEMA_V1)
        await connection.executescript(MIGRATION_2)
        await connection.executescript(MIGRATION_3)
        await connection.execute("PRAGMA user_version=3")
        await connection.execute(
            "INSERT INTO projects(id, data_json, created_at) VALUES (?, ?, ?)",
            (project.id, project.model_dump_json(), project.created_at.isoformat()),
        )
        await connection.execute(
            """
            INSERT INTO segments(id, project_id, start_ms, end_ms, data_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                segment.id,
                project.id,
                segment.start_ms,
                segment.end_ms,
                segment.model_dump_json(),
                segment.updated_at.isoformat(),
            ),
        )
        await connection.execute(
            """
            INSERT INTO render_attempts(id, segment_id, data_json, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (render.id, segment.id, render.model_dump_json(), render.created_at.isoformat()),
        )
        await connection.execute(
            """
            INSERT INTO render_ratings(render_id, ratings_json, updated_at)
            VALUES (?, ?, ?)
            """,
            (
                render.id,
                json.dumps(ratings.model_dump(), separators=(",", ":")),
                datetime.now(UTC).isoformat(),
            ),
        )
        await connection.commit()

    store = Store(database)
    await store.initialize()

    backup = tmp_path / "legacy.sqlite3.schema-v3.backup"
    assert backup.is_file()
    assert await store.get_project(project.id) == project
    assert await store.get_segment(segment.id) == segment
    assert await store.get_render(render.id) == render
    assert await store.get_render_rating(render.id) == ratings
    assert file_sha256(exported_archive) == export_hash

    rollback = tmp_path / "rollback.sqlite3"
    shutil.copy2(backup, rollback)
    async with aiosqlite.connect(rollback) as connection:
        version = (await (await connection.execute("PRAGMA user_version")).fetchone())[0]
        project_count = (
            await (await connection.execute("SELECT COUNT(*) FROM projects")).fetchone()
        )[0]
        render_count = (
            await (await connection.execute("SELECT COUNT(*) FROM render_attempts")).fetchone()
        )[0]
    assert version == 3
    assert project_count == render_count == 1


@pytest.mark.asyncio
async def test_store_preserves_immutable_project_intelligence_and_preview_decisions(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "db.sqlite3")
    await store.initialize()
    project = await store.create_project(
        Project(name="Film", source_language="ko", target_language="en")
    )
    glossary = GlossaryEntry(
        project_id=project.id,
        source_language="ko",
        target_language="en",
        source_term="서울",
        target_term="Seoul",
        kind="required",
    )
    memory = TranslationMemoryEntry(
        project_id=project.id,
        source_language="ko",
        target_language="en",
        source_text="기다려.",
        target_text="Wait.",
        register="urgent",
        approved_by="reviewer",
    )
    await store.create_glossary_entry(glossary)
    await store.create_translation_memory_entry(memory)

    source = tmp_path / "source.wav"
    source.write_bytes(b"source")
    media = await store.create_media(
        MediaAsset(
            project_id=project.id,
            original_path=source,
            master_audio_path=source,
            analysis_audio_path=source,
            dialogue_source_path=source,
            dialogue_source="manual",
            probe=MediaProbe(
                duration_ms=1000,
                audio_stream_index=0,
                sample_rate=48_000,
                channels=1,
                channel_layout="mono",
                video_frame_rate=None,
                format_name="wav",
            ),
        )
    )
    preview = AssistedPreview(
        project_id=project.id,
        media_id=media.id,
        kind="cleanup",
        component_id="cleanup.deepfilter",
        source_path=source,
        source_sha256="0" * 64,
        preview_path=source,
        warnings=["preview requires listening approval"],
    )
    await store.create_assisted_preview(preview)
    first_decision = AssistedPreviewDecision(
        preview_id=preview.id,
        approved=False,
        decided_by="reviewer",
    )
    second_decision = AssistedPreviewDecision(
        preview_id=preview.id,
        approved=True,
        decided_by="reviewer",
    )
    await store.decide_assisted_preview(first_decision)
    await store.decide_assisted_preview(second_decision)

    assert await store.list_glossary_entries(project.id) == [glossary]
    assert await store.list_translation_memory(project.id) == [memory]
    assert await store.latest_assisted_preview_decision(preview.id) == second_decision
    async with aiosqlite.connect(store.database_path) as connection:
        with pytest.raises(aiosqlite.IntegrityError, match="immutable"):
            await connection.execute(
                "UPDATE glossary_entries SET data_json='{}' WHERE id=?", (glossary.id,)
            )


@pytest.mark.asyncio
async def test_artifact_retry_returns_original_creation_record(tmp_path: Path) -> None:
    store = Store(tmp_path / "db.sqlite3")
    await store.initialize()
    created_at = datetime(2026, 1, 1, tzinfo=UTC)
    artifact = Artifact(
        id="artifact_retry",
        kind="audio",
        sha256="1" * 64,
        path=tmp_path / "audio.wav",
        producer="test",
        parameters_hash="2" * 64,
        created_at=created_at,
    )
    assert await store.create_artifact(artifact) == artifact

    retried = artifact.model_copy(update={"created_at": created_at + timedelta(seconds=1)})
    stored = await store.create_artifact(retried)
    assert stored.created_at == created_at


@pytest.mark.asyncio
async def test_artifact_scope_filters_use_metadata_indexes(tmp_path: Path) -> None:
    store = Store(tmp_path / "db.sqlite3")
    await store.initialize()
    common = {
        "kind": "audio",
        "sha256": "1" * 64,
        "path": tmp_path / "audio.wav",
        "producer": "test",
        "parameters_hash": "2" * 64,
    }
    matching = Artifact(
        id="artifact_matching",
        metadata={"entity_id": "segment_1", "project_id": "project_1"},
        **common,
    )
    unrelated = Artifact(
        id="artifact_unrelated",
        metadata={"entity_id": "segment_2", "project_id": "project_2"},
        **common,
    )
    await store.create_artifact(matching)
    await store.create_artifact(unrelated)

    assert await store.list_artifacts(entity_id="segment_1") == [matching]
    assert await store.list_artifacts(project_id="project_2") == [unrelated]

    async with aiosqlite.connect(store.database_path) as connection:
        entity_plan = await (
            await connection.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT data_json FROM artifacts
                WHERE json_extract(data_json, '$.metadata.entity_id')=?
                """,
                ("segment_1",),
            )
        ).fetchall()
        project_plan = await (
            await connection.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT data_json FROM artifacts
                WHERE json_extract(data_json, '$.metadata.project_id')=?
                """,
                ("project_1",),
            )
        ).fetchall()
    assert "artifacts_entity_created" in " ".join(str(row) for row in entity_plan)
    assert "artifacts_project_created" in " ".join(str(row) for row in project_plan)


@pytest.mark.asyncio
async def test_store_batches_export_graph_reads(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(store_module, "SQLITE_BATCH_SIZE", 1)
    store = Store(tmp_path / "db.sqlite3")
    await store.initialize()
    project = await store.create_project(
        Project(name="Film", source_language="ko", target_language="en")
    )
    segment = await store.create_segment(
        Segment(
            project_id=project.id,
            start_ms=0,
            end_ms=1_000,
            source_language="ko",
            target_language="en",
            target_duration_ms=1_000,
        )
    )
    consent = ActorConsent(
        granted=True,
        granted_by="Actor",
        granted_at=datetime(2026, 1, 1, tzinfo=UTC),
        permitted_uses=["voice_synthesis"],
    )
    actor = Actor(name="Actor", consent=consent)
    grant = ConsentGrant(
        actor_id=actor.id,
        version=1,
        **consent.model_dump(),
    )
    actor = actor.model_copy(update={"active_consent_grant_id": grant.id})
    await store.create_actor_with_grant(actor, grant)
    reference = ActorReference(
        actor_id=actor.id,
        clip_id="clip_1",
        path=tmp_path / "reference.wav",
        language="en",
        style=["neutral"],
        duration_ms=1_000,
        median_f0_hz=200,
        pitch_variability_st=1,
        speech_rate=2,
        voiced_ratio=0.8,
        intensity=0.5,
        snr_estimate_db=30,
        transcript="Reference",
        quality=AudioQuality(
            duration_ms=1_000,
            peak_dbfs=-3,
            rms_dbfs=-18,
            dc_offset=0,
            clipped_sample_ratio=0,
            silence_ratio=0,
            snr_estimate_db=30,
        ),
    )
    await store.create_reference(reference)
    render = RenderAttempt(
        segment_id=segment.id,
        route="demo",
        models={},
        seed=1,
        translation_candidate=TranslationCandidate(
            text="Stay",
            register="neutral",
            estimated_duration_ms=1_000,
        ),
        performance_instruction="Stay calm",
        actor_reference_id=reference.id,
        actor_reference_path=reference.path,
        raw_duration_ms=1_000,
        final_duration_ms=1_000,
        round_trip_asr=None,
        qa_report_path=tmp_path / "qa.json",
        output_path=tmp_path / "render.wav",
        watermark_present=False,
        consent_grant_id=grant.id,
    )
    second_render = render.model_copy(
        update={
            "id": "render_second",
            "created_at": render.created_at + timedelta(seconds=1),
        }
    )
    await store.create_render(render)
    await store.create_render(second_render)
    first_run = StageRun(job_id="job_1", stage="render", request_hash="0" * 64)
    second_run = StageRun(
        job_id="job_2",
        stage="mix",
        request_hash="1" * 64,
        started_at=first_run.started_at + timedelta(seconds=1),
    )
    await store.create_stage_run(first_run)
    await store.create_stage_run(second_run)

    assert await store.get_actors([actor.id, actor.id, "missing"]) == {actor.id: actor}
    assert await store.get_references([reference.id, "missing"]) == {reference.id: reference}
    assert await store.get_consent_grants([grant.id, "missing"]) == {grant.id: grant}
    assert await store.get_renders([second_render.id, render.id]) == {
        render.id: render,
        second_render.id: second_render,
    }
    assert await store.list_renders_for_segments([segment.id, segment.id]) == [
        render,
        second_render,
    ]
    assert await store.list_stage_runs_for_jobs(["job_2", "job_1", "job_2"]) == [
        first_run,
        second_run,
    ]
    assert await store.get_renders([]) == {}
    assert await store.list_stage_runs_for_jobs([]) == []


@pytest.mark.asyncio
async def test_component_promotions_are_append_only_and_one_is_active_per_cell(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "db.sqlite3")
    await store.initialize()
    first = ComponentPromotion(
        source_language="ko",
        target_language="en",
        delivery_label="*",
        capability="asr",
        component_id="asr.whisper",
        manifest_hash="1" * 64,
        benchmark_id="asr-control",
    )
    second = first.model_copy(
        update={
            "id": "component-promotion_qwen",
            "component_id": "asr.qwen3",
            "benchmark_id": "asr-candidate",
            "created_at": first.created_at + timedelta(seconds=1),
        }
    )

    await store.promote_component(first)
    await store.promote_component(second)

    active = await store.list_component_promotions()
    history = await store.list_component_promotions(active_only=False)
    assert active == [second]
    assert [item.active for item in history] == [False, True]
