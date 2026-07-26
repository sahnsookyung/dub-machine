from __future__ import annotations

import asyncio
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from apps.api.database.store import Store
from apps.api.jobs.handlers import JobHandlers
from apps.api.schemas import (
    ActorConsentUpdate,
    ActorCreate,
    PerformanceUpdate,
    ProjectCreate,
    ReferenceCreate,
    SegmentCreate,
    SegmentUpdate,
    TranscriptUpdate,
    TranslationUpdate,
)
from dubcore.actor_references import create_reference
from dubcore.config import Settings
from dubcore.models import (
    Actor,
    ActorConsent,
    ConsentGrant,
    Job,
    Project,
    Segment,
    StaleRevisionError,
    Transcript,
    WordTimestamp,
    utc_now,
)
from dubcore.security import validate_input_path
from dubcore.speaker_verification import WorkerSpeakerVerifier
from dubcore.storage import atomic_write_json, read_json
from dubcore.worker_protocol import ModelManifest, SubprocessWorker


class WorkstationService:
    def __init__(self, settings: Settings, store: Store) -> None:
        self.settings = settings
        self.store = store
        self.jobs = JobHandlers(settings, store, self.project_dir, self.segment_dir)
        self._job_notifier: Callable[[], None] | None = None

    def set_job_notifier(self, notifier: Callable[[], None] | None) -> None:
        """Attach the optional in-process worker wake signal."""

        self._job_notifier = notifier

    def project_dir(self, project_id: str) -> Path:
        return self.settings.data_root / project_id

    def segment_dir(self, segment: Segment) -> Path:
        return self.project_dir(segment.project_id) / "segments" / segment.id

    async def create_project(self, payload: ProjectCreate) -> Project:
        project = Project(**payload.model_dump())
        directory = self.project_dir(project.id)
        directory.mkdir(parents=True, exist_ok=False)
        shutil.copy2(self.settings.model_manifest, directory / "model-manifest.lock.json")
        pack_source = self.settings.model_manifest.parent / "packs"
        if pack_source.is_dir():
            shutil.copytree(pack_source, directory / "packs")
        atomic_write_json(directory / "project.json", project.model_dump(mode="json"))
        try:
            await self.store.create_project(project)
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        return project

    async def create_segment(self, project: Project, payload: SegmentCreate) -> Segment:
        media_items = await self.store.list_media(project.id)
        media = await self.store.get_media(payload.media_id) if payload.media_id else None
        if payload.media_id and (media is None or media.project_id != project.id):
            raise LookupError("media not found for project")
        media = media or (media_items[-1] if media_items else None)
        segment = Segment(
            project_id=project.id,
            media_id=media.id if media else None,
            start_ms=payload.start_ms,
            end_ms=payload.end_ms,
            source_language=project.source_language,
            target_language=project.target_language,
            source_speaker_id=payload.source_speaker_id,
            target_actor_id=payload.target_actor_id,
            source_text=payload.source_text,
            target_text=payload.target_text,
            translation_brief=payload.translation_brief,
            target_emphasis_words=payload.target_emphasis_words,
            dialogue_pan=payload.dialogue_pan,
            target_duration_ms=payload.end_ms - payload.start_ms,
        )
        if segment.target_duration_ms > self.settings.max_clip_seconds * 1000:
            raise ValueError(f"segments may not exceed {self.settings.max_clip_seconds:g} seconds")
        if media and segment.end_ms > media.probe.duration_ms:
            raise ValueError("segment end exceeds the ingested media duration")
        if segment.target_actor_id and await self.store.get_actor(segment.target_actor_id) is None:
            raise LookupError("target actor not found")
        siblings = await self.store.list_segments(project.id)
        if any(
            sibling.start_ms < segment.end_ms and segment.start_ms < sibling.end_ms
            for sibling in siblings
        ):
            raise ValueError("overlapping speakers are outside the version-one segment scope")
        return await self.store.create_segment(segment)

    async def create_actor(self, payload: ActorCreate) -> Actor:
        consent = self._consent_from_payload(payload)
        actor = Actor(name=payload.name, consent=consent)
        grant = self._consent_grant(actor.id, 1, consent)
        actor = actor.model_copy(update={"active_consent_grant_id": grant.id})
        directory = self.settings.data_root / "actors" / actor.id
        directory.mkdir(parents=True, exist_ok=False)
        try:
            await self.store.create_actor_with_grant(actor, grant)
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        return actor

    async def update_actor_consent(self, actor: Actor, payload: ActorConsentUpdate) -> Actor:
        consent = self._consent_from_payload(payload)
        grants = await self.store.list_consent_grants(actor.id)
        grant = self._consent_grant(actor.id, len(grants) + 1, consent)
        updated = actor.model_copy(
            update={
                "consent": consent,
                "active_consent_grant_id": grant.id,
            }
        )
        return await self.store.update_actor_with_grant(updated, grant)

    @staticmethod
    def _consent_from_payload(payload: ActorCreate | ActorConsentUpdate) -> ActorConsent:
        return ActorConsent(
            granted=payload.consent_granted,
            granted_by=payload.consent_granted_by,
            granted_at=payload.consent_granted_at,
            permitted_uses=payload.permitted_uses,
            expires_at=payload.consent_expires_at,
            evidence_uri=payload.evidence_uri,
        )

    @staticmethod
    def _consent_grant(actor_id: str, version: int, consent: ActorConsent) -> ConsentGrant:
        return ConsentGrant(
            actor_id=actor_id,
            version=version,
            **consent.model_dump(),
        )

    async def create_actor_reference(self, actor: Actor, payload: ReferenceCreate):
        source_path = validate_input_path(self.settings, payload.source_path)
        reference = await asyncio.to_thread(
            create_reference,
            actor,
            source_path,
            self.settings.data_root / "actors" / actor.id,
            language=payload.language,
            styles=payload.styles,
            transcript=payload.transcript,
            clip_id=payload.clip_id,
            prefer_neural_analysis=self.settings.model_backend != "demo",
        )
        if self.settings.model_backend == "local" and self.settings.evaluation_python.is_file():
            existing_references = await self.store.list_references(actor.id)
            reference = await asyncio.to_thread(
                self._attach_speaker_embedding,
                reference,
                existing_references,
            )
        try:
            return await self.store.create_reference(reference)
        except BaseException:
            shutil.rmtree(reference.path.parent, ignore_errors=True)
            raise

    def _attach_speaker_embedding(self, reference, existing_references):
        manifest = ModelManifest.load(self.settings.model_manifest)
        model = manifest.component("speaker.eres2netv2")
        worker = SubprocessWorker(
            self.settings.evaluation_python,
            "workers.evaluation_worker",
            timeout_seconds=self.settings.stage_timeout_seconds,
        )
        verifier = WorkerSpeakerVerifier(worker, model, offline=self.settings.offline)
        try:
            embedding = verifier.embed(reference.path)
        finally:
            worker.close()
        embedding_path = reference.path.parent / "speaker-embedding.json"
        atomic_write_json(
            embedding_path,
            {
                "model_id": verifier.model_id,
                "embedding": embedding,
            },
        )
        duplicate_of = None
        for existing in existing_references:
            if not existing.speaker_embedding_path or not existing.speaker_embedding_path.is_file():
                continue
            saved = read_json(existing.speaker_embedding_path)
            candidate = np.asarray(saved.get("embedding", []), dtype=np.float64)
            current = np.asarray(embedding, dtype=np.float64)
            if candidate.shape != current.shape or candidate.size == 0:
                continue
            denominator = float(np.linalg.norm(candidate) * np.linalg.norm(current))
            similarity = float(np.dot(candidate, current) / denominator) if denominator else -1.0
            if similarity >= 0.97:
                duplicate_of = existing.id
                break
        return reference.model_copy(
            update={
                "speaker_embedding_model": verifier.model_id,
                "speaker_embedding_path": embedding_path,
                "duplicate_of_reference_id": duplicate_of,
            }
        )

    async def enqueue(self, kind: str, entity_id: str, payload: dict[str, Any]) -> Job:
        job = await self.store.enqueue_unique(
            Job(kind=kind, entity_id=entity_id, payload=payload),
            max_queued_jobs=self.settings.max_queued_jobs,
        )
        if self._job_notifier is not None:
            self._job_notifier()
        return job

    async def update_segment_details(self, segment: Segment, payload: SegmentUpdate) -> Segment:
        self._assert_expected_revision(segment, payload.expected_revision)
        start_ms = payload.start_ms if payload.start_ms is not None else segment.start_ms
        end_ms = payload.end_ms if payload.end_ms is not None else segment.end_ms
        if end_ms <= start_ms:
            raise ValueError("segment end must be after start")
        if end_ms - start_ms > self.settings.max_clip_seconds * 1000:
            raise ValueError(f"segments may not exceed {self.settings.max_clip_seconds:g} seconds")
        media_id = payload.media_id if payload.media_id is not None else segment.media_id
        media_items = await self.store.list_media(segment.project_id)
        media = await self.store.get_media(media_id) if media_id else None
        if media_id and (media is None or media.project_id != segment.project_id):
            raise LookupError("media not found for project")
        media = media or (media_items[-1] if media_items else None)
        if media and end_ms > media.probe.duration_ms:
            raise ValueError("segment end exceeds the ingested media duration")
        siblings = await self.store.list_segments(segment.project_id)
        if any(
            sibling.id != segment.id and sibling.start_ms < end_ms and start_ms < sibling.end_ms
            for sibling in siblings
        ):
            raise ValueError("overlapping speakers are outside the version-one segment scope")
        boundary_changed = start_ms != segment.start_ms or end_ms != segment.end_ms
        speaker_id = payload.source_speaker_id or segment.source_speaker_id
        render_fields_changed = any(
            (
                boundary_changed,
                media_id != segment.media_id,
                speaker_id != segment.source_speaker_id,
                payload.translation_brief is not None
                and payload.translation_brief != segment.translation_brief,
                payload.target_emphasis_words is not None
                and payload.target_emphasis_words != segment.target_emphasis_words,
            )
        )
        pan = payload.dialogue_pan if payload.dialogue_pan is not None else segment.dialogue_pan
        if not render_fields_changed and pan == segment.dialogue_pan:
            return segment
        if boundary_changed or media_id != segment.media_id:
            self._archive_artifacts(segment)
        elif payload.translation_brief is not None or payload.target_emphasis_words is not None:
            self._archive_artifacts(segment, names=("translations.json",))
        updated = segment.model_copy(
            update={
                "start_ms": start_ms,
                "end_ms": end_ms,
                "media_id": media_id,
                "target_duration_ms": end_ms - start_ms,
                "source_speaker_id": speaker_id,
                "translation_brief": payload.translation_brief
                if payload.translation_brief is not None
                else segment.translation_brief,
                "target_emphasis_words": payload.target_emphasis_words
                if payload.target_emphasis_words is not None
                else segment.target_emphasis_words,
                "dialogue_pan": pan,
                "performance_profile_path": None
                if boundary_changed or media_id != segment.media_id
                else segment.performance_profile_path,
                "selected_render_id": None if render_fields_changed else segment.selected_render_id,
                "revision": segment.revision + 1 if render_fields_changed else segment.revision,
                "updated_at": utc_now(),
            }
        )
        return await self.store.update_segment(updated, expected_revision=segment.revision)

    async def update_transcript(self, segment: Segment, payload: TranscriptUpdate) -> Segment:
        self._assert_expected_revision(segment, payload.expected_revision)
        if payload.source_text == segment.source_text:
            return segment
        self._archive_artifacts(
            segment, names=("transcript.json", "performance.json", "translations.json")
        )
        words = self._even_word_timestamps(payload.source_text, segment.target_duration_ms)
        transcript = Transcript(
            text=payload.source_text,
            language=segment.source_language,
            words=words,
            corrected_by_user=True,
        )
        directory = self.segment_dir(segment)
        directory.mkdir(parents=True, exist_ok=True)
        atomic_write_json(directory / "transcript.json", transcript.model_dump(mode="json"))
        updated = segment.model_copy(
            update={
                "source_text": payload.source_text,
                "target_text": "",
                "performance_profile_path": None,
                "selected_render_id": None,
                "revision": segment.revision + 1,
                "updated_at": utc_now(),
            }
        )
        return await self.store.update_segment(updated, expected_revision=segment.revision)

    async def update_translation_text(
        self, segment: Segment, payload: TranslationUpdate
    ) -> Segment:
        self._assert_expected_revision(segment, payload.expected_revision)
        target_text = payload.target_text
        emphasis_words = payload.emphasis_words
        if target_text == segment.target_text and emphasis_words == segment.target_emphasis_words:
            return segment
        updated = segment.model_copy(
            update={
                "target_text": target_text,
                "target_emphasis_words": emphasis_words,
                "selected_render_id": None,
                "revision": segment.revision + 1,
                "updated_at": utc_now(),
            }
        )
        return await self.store.update_segment(updated, expected_revision=segment.revision)

    async def update_performance(self, segment: Segment, payload: PerformanceUpdate) -> Segment:
        self._assert_expected_revision(segment, payload.expected_revision)
        path = self.segment_dir(segment) / "performance.json"
        if not path.is_file():
            raise LookupError("analyze the segment before correcting its performance")
        performance = self._load_performance(path)
        if (
            (payload.delivery_label is None or payload.delivery_label == performance.delivery_label)
            and (payload.intensity is None or payload.intensity == performance.intensity)
            and (payload.pauses is None or payload.pauses == performance.pauses)
            and (payload.emphasis is None or payload.emphasis == performance.emphasis)
        ):
            return segment
        self._archive_artifacts(segment, names=("performance.json", "translations.json"))
        performance = performance.model_copy(
            update={
                **(
                    {"delivery_label": payload.delivery_label}
                    if payload.delivery_label is not None
                    else {}
                ),
                **({"intensity": payload.intensity} if payload.intensity is not None else {}),
                **({"pauses": payload.pauses} if payload.pauses is not None else {}),
                **({"emphasis": payload.emphasis} if payload.emphasis is not None else {}),
            }
        )
        atomic_write_json(path, performance.model_dump(mode="json"))
        updated = segment.model_copy(
            update={
                "performance_profile_path": path,
                "selected_render_id": None,
                "revision": segment.revision + 1,
                "updated_at": utc_now(),
            }
        )
        return await self.store.update_segment(updated, expected_revision=segment.revision)

    @staticmethod
    def _load_performance(path: Path):
        from dubcore.models import PerformanceProfile

        return PerformanceProfile.model_validate(read_json(path))

    async def update_segment_actor(
        self,
        segment: Segment,
        actor_id: str,
        reference_id: str | None,
        expected_revision: int | None = None,
    ) -> Segment:
        self._assert_expected_revision(segment, expected_revision)
        actor = await self.store.get_actor(actor_id)
        if actor is None:
            raise LookupError("actor not found")
        if reference_id:
            reference = await self.store.get_reference(reference_id)
            if reference is None or reference.actor_id != actor.id:
                raise ValueError("reference does not belong to actor")
            if reference.language != segment.target_language:
                raise ValueError("reference language must match the segment target language")
        if (
            actor_id == segment.target_actor_id
            and reference_id == segment.selected_actor_reference_id
        ):
            return segment
        updated = segment.model_copy(
            update={
                "target_actor_id": actor.id,
                "selected_actor_reference_id": reference_id,
                "selected_render_id": None,
                "revision": segment.revision + 1,
                "updated_at": utc_now(),
            }
        )
        return await self.store.update_segment(updated, expected_revision=segment.revision)

    @staticmethod
    def _assert_expected_revision(segment: Segment, expected_revision: int | None) -> None:
        if expected_revision is not None and expected_revision != segment.revision:
            raise StaleRevisionError(
                f"stale segment revision: expected {expected_revision}, current {segment.revision}"
            )

    def _archive_artifacts(self, segment: Segment, *, names: tuple[str, ...] | None = None) -> None:
        directory = self.segment_dir(segment)
        if not directory.is_dir():
            return
        candidates = names or (
            "source_16k.wav",
            "source_48k.wav",
            "transcript.json",
            "performance.json",
            "translations.json",
        )
        existing = [directory / name for name in candidates if (directory / name).is_file()]
        if not existing:
            return
        history = directory / "history" / f"revision_{segment.revision:04d}"
        history.mkdir(parents=True, exist_ok=True)
        for path in existing:
            path.replace(history / path.name)

    @staticmethod
    def _even_word_timestamps(text: str, duration_ms: int) -> list[WordTimestamp]:
        tokens = text.split()
        if not tokens:
            return []
        window = max(1, duration_ms // len(tokens))
        return [
            WordTimestamp(
                text=token,
                start_ms=index * window,
                end_ms=duration_ms if index == len(tokens) - 1 else (index + 1) * window,
            )
            for index, token in enumerate(tokens)
        ]

    async def handle_job(self, job: Job) -> dict[str, Any]:
        return await self.jobs.handle(job)

    async def cancel_job(self, job: Job) -> Job:
        cancelled = await self.store.request_job_cancellation(job.id)
        await self.jobs.cancel(cancelled)
        return cancelled

    def close(self) -> None:
        self.jobs.close()
