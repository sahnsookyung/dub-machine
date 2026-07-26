from __future__ import annotations

import asyncio
import logging
import shutil
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from apps.api.database.store import Store
from apps.api.jobs.artifacts import JobArtifactRecorder
from apps.api.schemas import (
    ExportRequest,
    MediaIngestRequest,
    MixRequest,
    RenderRequest,
    SceneProcessRequest,
)
from dubcore.actor_references import select_reference
from dubcore.audio import duration_ms
from dubcore.config import Settings
from dubcore.export import create_reproducible_archive, write_render_manifest, write_srt
from dubcore.media import extract_segment, ingest_media, probe_media
from dubcore.mixing import DialoguePlacement, measure_loudness, mix_dialogue, mux_audio
from dubcore.models import (
    Actor,
    Artifact,
    AssistedPreview,
    ConsentGrant,
    DeliveryLabel,
    DeliveryProfile,
    DiarizationTurn,
    Job,
    JobCancelledError,
    JobStatus,
    MediaAsset,
    PerformanceProfile,
    Project,
    PromotionCapability,
    RenderAttempt,
    Segment,
    StageRun,
    StageRunStatus,
    Transcript,
    TranslationBundle,
    TranslationEvaluation,
    TranslationSet,
    utc_now,
)
from dubcore.observability import log_event
from dubcore.pipeline import (
    DubbingPipeline,
    LineDubbingRequest,
    PipelineDependencies,
    build_dependencies,
)
from dubcore.prosody import analyze_performance
from dubcore.provenance import build_artifact, canonical_json_hash
from dubcore.routing import ComponentRegistry, RouteRegistry
from dubcore.security import validate_input_path
from dubcore.storage import atomic_write_json, file_sha256, read_json, safe_component
from dubcore.translation import (
    DurationEstimator,
    TranslationContext,
    calibrate_candidate_durations,
)
from dubcore.translation_evaluation import (
    DeterministicTranslationEvaluator,
    candidate_evaluation_penalty,
)
from dubcore.worker_protocol import (
    SubprocessWorker,
    WorkerExecutionError,
    WorkerRequest,
    component_catalog,
)

logger = logging.getLogger(__name__)
LOUDNESS_CACHE_SIZE = 512


class JobHandlers:
    """Execute persistent job payloads against domain services and managed storage.

    HTTP-facing mutations remain in ``WorkstationService``. Keeping heavy, retryable
    operations here makes the process boundary explicit and lets the API and external
    worker share one dispatcher without coupling routes to model adapters.
    """

    def __init__(
        self,
        settings: Settings,
        store: Store,
        project_dir: Callable[[str], Path],
        segment_dir: Callable[[Segment], Path],
    ) -> None:
        self.settings = settings
        self.store = store
        self.project_dir = project_dir
        self.segment_dir = segment_dir
        self.artifacts = JobArtifactRecorder(store, settings.data_root)
        self._dependency_cache: dict[tuple[str, str, str], PipelineDependencies] = {}
        self._loudness_cache: OrderedDict[str, dict[str, float]] = OrderedDict()
        self._active_stage_run: StageRun | None = None
        self._active_aux_worker: SubprocessWorker | None = None

    def close(self) -> None:
        closed: set[int] = set()
        for dependencies in self._dependency_cache.values():
            if id(dependencies) in closed:
                continue
            dependencies.close()
            closed.add(id(dependencies))
        self._dependency_cache.clear()
        self._loudness_cache.clear()
        if self._active_aux_worker is not None:
            self._active_aux_worker.close()
            self._active_aux_worker = None

    async def cancel(self, job: Job) -> None:
        project_id = await self._project_id_for_job(job)
        matching = [key for key in self._dependency_cache if key[0] == project_id]
        for key in matching:
            dependencies = self._dependency_cache.pop(key)
            await asyncio.to_thread(dependencies.cancel)
        if self._active_aux_worker is not None:
            await asyncio.to_thread(self._active_aux_worker.close)

    def _dependencies_for_project(
        self,
        project_id: str,
        component_overrides: dict[str, str] | None = None,
    ) -> PipelineDependencies:
        manifest_path = self.project_dir(project_id) / "model-manifest.lock.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"project model lock is missing: {manifest_path}")
        manifest_hash = file_sha256(manifest_path)
        override_hash = canonical_json_hash(component_overrides or {})
        cache_key = (project_id, manifest_hash, override_hash)
        dependencies = self._dependency_cache.get(cache_key)
        if dependencies is None:
            dependencies = build_dependencies(
                self.settings,
                manifest_path,
                component_overrides=component_overrides,
            )
            stale_keys = [
                key
                for key in self._dependency_cache
                if key[0] == project_id and key[1] != manifest_hash
            ]
            for stale_key in stale_keys:
                self._dependency_cache.pop(stale_key).close()
            self._dependency_cache[cache_key] = dependencies
        return dependencies

    async def _dependencies_for_segment(
        self,
        segment: Segment,
        delivery_label: DeliveryLabel | Literal["*"] = "*",
    ) -> PipelineDependencies:
        manifest_path = self.project_dir(segment.project_id) / "model-manifest.lock.json"
        manifest_hash = file_sha256(manifest_path)
        promotions = [
            promotion
            for promotion in await self.store.list_component_promotions()
            if promotion.manifest_hash == manifest_hash
        ]
        registry = ComponentRegistry(promotions)
        fallbacks: dict[PromotionCapability, str] = {
            "asr": "asr.whisper",
            "alignment": "alignment.qwen3",
            "translation": "translation.qwen3_8b",
        }
        overrides = {
            capability: component_id
            for capability, fallback in fallbacks.items()
            if (
                component_id := registry.resolve(
                    capability,
                    fallback,
                    segment.source_language,
                    segment.target_language,
                    delivery_label,
                )
            )
            != fallback
        }
        return self._dependencies_for_project(segment.project_id, overrides)

    def _analyze_performance(self, path: Path, transcript: Transcript) -> PerformanceProfile:
        return analyze_performance(
            path,
            transcript,
            prefer_neural=self.settings.model_backend != "demo",
        )

    async def handle(self, job: Job) -> dict[str, Any]:
        if await self.store.is_cancel_requested(job.id):
            raise JobCancelledError("job cancellation requested")
        handlers = {
            "ingest": self._ingest,
            "transcribe": self._transcribe,
            "analyze": self._analyze,
            "translate": self._translate,
            "render": self._render,
            "align": self._align,
            "mix": self._mix,
            "export": self._export,
            "scene": self._scene,
            "assisted_preview": self._assisted_preview,
        }
        handler = handlers.get(job.kind)
        if handler is None:
            raise ValueError(f"unknown job kind: {job.kind}")
        stage_run = StageRun(
            job_id=job.id,
            stage=job.kind,
            request_hash=canonical_json_hash(
                {"kind": job.kind, "entity_id": job.entity_id, "payload": job.payload}
            ),
            input_artifact_ids=await self.artifacts.input_artifact_ids(job),
        )
        await self.store.create_stage_run(stage_run)
        self._active_stage_run = stage_run
        started = time.monotonic()
        log_event(
            logger,
            logging.INFO,
            "stage_started",
            job_id=job.id,
            stage=job.kind,
            attempt=job.attempt_count,
            stage_run_id=stage_run.id,
        )
        try:
            result = await handler(job)
            artifacts = await self.artifacts.record_result_artifacts(
                job,
                result,
                stage_run,
                project_id=await self._project_id_for_job(job),
            )
            await self.store.finish_stage_run(
                stage_run.id,
                StageRunStatus.COMPLETE,
                output_artifact_ids=[artifact.id for artifact in artifacts],
                metrics={
                    "duration_ms": round((time.monotonic() - started) * 1000),
                    "artifact_count": len(artifacts),
                    "attempt": job.attempt_count,
                },
            )
            log_event(
                logger,
                logging.INFO,
                "stage_completed",
                job_id=job.id,
                stage=job.kind,
                attempt=job.attempt_count,
                stage_run_id=stage_run.id,
                duration_ms=round((time.monotonic() - started) * 1000),
                artifact_count=len(artifacts),
            )
            return {
                **result,
                "stage_run_id": stage_run.id,
                "artifact_ids": [artifact.id for artifact in artifacts],
            }
        except JobCancelledError as exc:
            await self.store.finish_stage_run(
                stage_run.id,
                StageRunStatus.CANCELLED,
                metrics={
                    "duration_ms": round((time.monotonic() - started) * 1000),
                    "attempt": job.attempt_count,
                },
                error=str(exc),
            )
            log_event(
                logger,
                logging.WARNING,
                "stage_cancelled",
                job_id=job.id,
                stage=job.kind,
                attempt=job.attempt_count,
                stage_run_id=stage_run.id,
                duration_ms=round((time.monotonic() - started) * 1000),
            )
            raise
        except BaseException as exc:
            await self.store.finish_stage_run(
                stage_run.id,
                StageRunStatus.FAILED,
                metrics={
                    "duration_ms": round((time.monotonic() - started) * 1000),
                    "attempt": job.attempt_count,
                },
                error=f"{type(exc).__name__}: {exc}",
            )
            log_event(
                logger,
                logging.ERROR,
                "stage_failed",
                job_id=job.id,
                stage=job.kind,
                attempt=job.attempt_count,
                stage_run_id=stage_run.id,
                duration_ms=round((time.monotonic() - started) * 1000),
                error_type=type(exc).__name__,
            )
            raise
        finally:
            self._active_stage_run = None

    async def _project_id_for_job(self, job: Job) -> str:
        if job.kind in {"ingest", "mix", "export", "scene"}:
            return job.entity_id
        segment = await self.store.get_segment(job.entity_id)
        return segment.project_id if segment else ""

    async def _media_for_segment(self, segment: Segment, media_id: str | None):
        selected_media_id = media_id or segment.media_id
        media = await self.store.get_media(selected_media_id) if selected_media_id else None
        if media is None:
            media_items = await self.store.list_media(segment.project_id)
            media = media_items[-1] if media_items else None
        if media is None or media.project_id != segment.project_id:
            raise LookupError("no media is available for this segment")
        return media

    async def _segment_audio(
        self, segment: Segment, media_id: str | None, *, master: bool = False
    ) -> Path:
        media = await self._media_for_segment(segment, media_id)
        directory = self.segment_dir(segment)
        directory.mkdir(parents=True, exist_ok=True)
        output = directory / ("source_48k.wav" if master else "source_16k.wav")
        source = media.master_audio_path if master else media.analysis_audio_path
        await asyncio.to_thread(
            extract_segment,
            source,
            output,
            segment.start_ms,
            segment.end_ms,
            sample_rate=48000 if master else 16000,
            ffmpeg=self.settings.ffmpeg,
        )
        return output

    async def _assisted_preview(self, job: Job) -> dict[str, Any]:
        project = await self._require_project(job.entity_id)
        media_id = str(job.payload.get("media_id", ""))
        media = await self.store.get_media(media_id)
        if media is None or media.project_id != project.id:
            raise LookupError("media not found for assisted preview")
        preview_id = f"preview_{job.id.removeprefix('job_')}"
        existing = await self.store.get_assisted_preview(preview_id)
        if existing is not None:
            return {
                **existing.model_dump(mode="json"),
                "artifact_ids": existing.artifact_ids,
            }
        kind = str(job.payload.get("kind", ""))
        component_id = str(job.payload.get("component_id", ""))
        project_manifest = self.project_dir(project.id) / "model-manifest.lock.json"
        catalog_source = (
            project_manifest
            if (project_manifest.parent / "packs").is_dir()
            else self.settings.model_manifest
        )
        _manifest, catalog, _ownership = component_catalog(catalog_source)
        component = catalog.get(component_id)
        if component is None:
            raise LookupError(f"assisted component is not pinned: {component_id}")
        if (
            component.requires_acceptance
            and component.terms_digest
            and not await self.store.has_license_acceptance(component_id, component.terms_digest)
        ):
            raise PermissionError("model terms have not been accepted")
        runtime = {
            "mlx": (self.settings.mlx_python, "workers.mlx_worker"),
            "evaluation": (
                self.settings.diarization_python
                if component.adapter == "pyannote_pipeline"
                else self.settings.evaluation_python,
                "workers.evaluation_worker",
            ),
        }.get(component.runtime)
        if runtime is None:
            raise ValueError(f"unsupported assisted runtime: {component.runtime}")
        python, module = runtime
        source = media.dialogue_source_path or media.analysis_audio_path
        directory = self.project_dir(project.id) / "assisted" / preview_id
        directory.mkdir(parents=True, exist_ok=True)
        preview_audio = directory / "preview.wav"
        residual_path = directory / "residual.wav"
        stage = {
            "diarization": "diarize",
            "cleanup": "cleanup",
            "separation": "separate",
        }.get(kind)
        if stage is None:
            raise ValueError(f"unsupported assisted preview kind: {kind}")
        worker = SubprocessWorker(
            python,
            module,
            timeout_seconds=self.settings.stage_timeout_seconds,
        )
        self._active_aux_worker = worker
        request = WorkerRequest(
            request_id=uuid4().hex,
            stage=stage,
            model=component,
            payload={
                "audio_path": str(source),
                "description": "speech",
                "residual_path": str(residual_path),
            },
            output_path=None if kind == "diarization" else preview_audio,
            offline=self.settings.offline,
            input_artifact_ids=(
                self._active_stage_run.input_artifact_ids
                if self._active_stage_run is not None
                else []
            ),
        )
        try:
            response = await asyncio.to_thread(worker.run, request)
        except WorkerExecutionError as exc:
            if await self.store.is_cancel_requested(job.id):
                raise JobCancelledError("assisted preview was cancelled") from exc
            raise
        finally:
            worker.close()
            if self._active_aux_worker is worker:
                self._active_aux_worker = None
        turns = [
            DiarizationTurn.model_validate(value) for value in response.result.get("turns", [])
        ]
        warnings = ["preview_only_manual_confirmation_required"]
        if kind == "diarization":
            shutil.copy2(source, preview_audio)
            atomic_write_json(
                directory / "diarization.json",
                {"component_id": component_id, "turns": response.result.get("turns", [])},
            )
            if any(turn.overlap for turn in turns):
                warnings.append("overlapping_speech_requires_manual_resolution")
        else:
            warnings.append("assisted_audio_may_contain_separation_or_enhancement_artifacts")
        artifact_paths = [preview_audio, directory / "diarization.json"]
        if residual_path.is_file():
            artifact_paths.append(residual_path)
        stage_run = self._active_stage_run
        artifacts: list[Artifact] = []
        for path in artifact_paths:
            if not path.is_file():
                continue
            artifact = build_artifact(
                path,
                managed_root=self.settings.data_root,
                kind=f"assisted_{kind}",
                producer=f"model:{component_id}",
                parameters=dict(job.payload),
                model_id=component_id,
                model_revision=component.revision,
                input_artifact_ids=stage_run.input_artifact_ids if stage_run else [],
                metadata={
                    "entity_id": project.id,
                    "project_id": project.id,
                    "preview_id": preview_id,
                },
            )
            artifacts.append(await self.store.create_artifact(artifact))
        preview = AssistedPreview(
            id=preview_id,
            project_id=project.id,
            media_id=media.id,
            kind=kind,
            component_id=component_id,
            source_path=source,
            source_sha256=file_sha256(source),
            preview_path=preview_audio,
            residual_path=residual_path if residual_path.is_file() else None,
            turns=turns,
            warnings=warnings,
            artifact_ids=[artifact.id for artifact in artifacts],
        )
        atomic_write_json(directory / "preview.json", preview.model_dump(mode="json"))
        await self.store.create_assisted_preview(preview)
        return {
            **preview.model_dump(mode="json"),
            "artifact_ids": preview.artifact_ids,
        }

    async def _ingest(self, job: Job) -> dict[str, Any]:
        project = await self._require_project(job.entity_id)
        payload = MediaIngestRequest.model_validate(job.payload)
        source_path = validate_input_path(self.settings, payload.source_path)
        manual_dialogue_path = (
            validate_input_path(self.settings, payload.manual_dialogue_path)
            if payload.manual_dialogue_path is not None
            else None
        )
        media = await asyncio.to_thread(
            ingest_media,
            source_path,
            self.project_dir(project.id),
            project.id,
            dialogue_source=payload.dialogue_source,
            manual_dialogue_path=manual_dialogue_path,
            media_id=f"media_{job.id.removeprefix('job_')}",
            ffmpeg=self.settings.ffmpeg,
            ffprobe=self.settings.ffprobe,
        )
        await self.store.create_media(media)
        return media.model_dump(mode="json")

    async def _transcribe(self, job: Job) -> dict[str, Any]:
        segment = await self._require_segment(job.entity_id)
        self._validate_expected_revision(job, segment)
        source = await self._segment_audio(segment, job.payload.get("media_id"))
        dependencies = await self._dependencies_for_segment(segment)
        job_transcript_path = source.parent / ".jobs" / f"{safe_component(job.id)}-transcript.json"
        if job_transcript_path.is_file():
            transcript = Transcript.model_validate(read_json(job_transcript_path))
        else:
            transcript = await asyncio.to_thread(
                dependencies.asr.transcribe,
                source,
                segment.source_language,
                hint=segment.source_text,
            )
            atomic_write_json(job_transcript_path, transcript.model_dump(mode="json"))
        await self._persist_transcript(segment, source, transcript, archive_transcript=True)
        return transcript.model_dump(mode="json")

    async def _load_or_transcribe(
        self,
        segment: Segment,
        source: Path,
        dependencies: PipelineDependencies,
    ) -> tuple[Transcript, Segment]:
        transcript_path = source.parent / "transcript.json"
        if transcript_path.is_file():
            transcript = Transcript.model_validate(read_json(transcript_path))
            if transcript.text != segment.source_text:
                segment = await self._persist_transcript(
                    segment,
                    source,
                    transcript,
                    archive_transcript=False,
                )
            return transcript, segment
        transcript = await asyncio.to_thread(
            dependencies.asr.transcribe,
            source,
            segment.source_language,
            hint=segment.source_text,
        )
        updated = await self._persist_transcript(
            segment, source, transcript, archive_transcript=False
        )
        return transcript, updated

    async def _persist_transcript(
        self,
        segment: Segment,
        source: Path,
        transcript: Transcript,
        *,
        archive_transcript: bool,
    ) -> Segment:
        changed = transcript.text != segment.source_text
        if changed:
            names = ["performance.json", "translations.json"]
            if archive_transcript:
                names.insert(0, "transcript.json")
            self._archive_segment_artifacts(segment, tuple(names))
        atomic_write_json(source.parent / "transcript.json", transcript.model_dump(mode="json"))
        updated = segment.model_copy(
            update={
                "source_text": transcript.text,
                "target_text": "" if changed else segment.target_text,
                "performance_profile_path": None if changed else segment.performance_profile_path,
                "selected_render_id": None if changed else segment.selected_render_id,
                "revision": segment.revision + 1 if changed else segment.revision,
                "updated_at": utc_now(),
            }
        )
        await self.store.update_segment(updated)
        return updated

    async def _analyze(self, job: Job) -> dict[str, Any]:
        segment = await self._require_segment(job.entity_id)
        self._validate_expected_revision(job, segment)
        source = await self._segment_audio(segment, job.payload.get("media_id"))
        dependencies = await self._dependencies_for_segment(segment)
        transcript, segment = await self._load_or_transcribe(segment, source, dependencies)
        performance = await asyncio.to_thread(self._analyze_performance, source, transcript)
        path = source.parent / "performance.json"
        atomic_write_json(path, performance.model_dump(mode="json"))
        updated = segment.model_copy(
            update={"performance_profile_path": path, "updated_at": utc_now()}
        )
        await self.store.update_segment(updated)
        return performance.model_dump(mode="json")

    async def _translate(self, job: Job) -> dict[str, Any]:
        segment = await self._require_segment(job.entity_id)
        self._validate_expected_revision(job, segment)
        source = await self._segment_audio(segment, job.payload.get("media_id"))
        dependencies = await self._dependencies_for_segment(segment)
        transcript, segment = await self._load_or_transcribe(segment, source, dependencies)
        performance = await asyncio.to_thread(self._analyze_performance, source, transcript)
        dependencies = await self._dependencies_for_segment(segment, performance.delivery_label)
        context = await self._translation_context(segment)
        translate_bundle = getattr(dependencies.translator, "translate_bundle", None)
        literal_pack = str(job.payload.get("literal_pack", "core"))
        if literal_pack == "translategemma":
            adapt_literal = getattr(dependencies.translator, "adapt_literal", None)
            if adapt_literal is None:
                raise ValueError("the configured dubbing adapter cannot accept an external literal")
            literal, literal_model_id = await self._translategemma_literal(
                job,
                segment,
                transcript,
            )
            bundle = await asyncio.to_thread(
                adapt_literal,
                literal,
                transcript.text,
                segment.source_language,
                segment.target_language,
                segment.target_duration_ms,
                performance.emphasis,
                context,
                literal_model_id=literal_model_id,
            )
        elif translate_bundle is not None:
            bundle = await asyncio.to_thread(
                translate_bundle,
                transcript.text,
                segment.source_language,
                segment.target_language,
                segment.target_duration_ms,
                performance.emphasis,
                context,
            )
        else:
            translations = await asyncio.to_thread(
                dependencies.translator.translate,
                transcript.text,
                segment.source_language,
                segment.target_language,
                segment.target_duration_ms,
                performance.emphasis,
                context,
            )
            bundle = TranslationBundle(
                literal_translation=translations.literal_translation,
                candidates=translations.candidates,
            )
        history = await self.store.list_duration_observations(
            segment.target_language, segment.target_actor_id
        )
        calibrated = calibrate_candidate_durations(
            bundle.as_translation_set(),
            DurationEstimator(history),
            segment.target_language,
            segment.target_actor_id,
            speech_rate=performance.speech_rate,
            intensity=performance.intensity,
        )
        if segment.target_emphasis_words:
            calibrated = calibrated.model_copy(
                update={
                    "candidates": [
                        candidate.model_copy(
                            update={"emphasis_words": segment.target_emphasis_words}
                        )
                        for candidate in calibrated.candidates
                    ]
                }
            )
        bundle = bundle.model_copy(update={"candidates": calibrated.candidates})
        bundle = DeterministicTranslationEvaluator().evaluate(
            bundle,
            transcript.text,
            segment.source_language,
            segment.target_language,
            context=context,
        )
        bundle = await self._apply_licensed_translation_evaluation(
            job,
            segment,
            transcript,
            bundle,
        )
        atomic_write_json(
            source.parent / "translations.json",
            bundle.as_translation_set().model_dump(mode="json"),
        )
        atomic_write_json(source.parent / "translation-bundle.json", bundle.model_dump(mode="json"))
        return bundle.model_dump(mode="json")

    async def _translategemma_literal(
        self,
        job: Job,
        segment: Segment,
        transcript: Transcript,
    ) -> tuple[str, str]:
        component_id = "translation.translategemma_12b"
        project_manifest = self.project_dir(segment.project_id) / "model-manifest.lock.json"
        catalog_source = (
            project_manifest
            if (project_manifest.parent / "packs").is_dir()
            else self.settings.model_manifest
        )
        _manifest, catalog, _ownership = component_catalog(catalog_source)
        component = catalog.get(component_id)
        if component is None:
            raise LookupError("TranslateGemma pack is not pinned")
        if not self.settings.translategemma_python.is_file():
            raise ValueError("the TranslateGemma runtime is not installed")
        if component.terms_digest is None or not await self.store.has_license_acceptance(
            component_id, component.terms_digest
        ):
            raise PermissionError(
                "accept the pinned TranslateGemma terms before using the literal pack"
            )
        worker = SubprocessWorker(
            self.settings.translategemma_python,
            "workers.evaluation_worker",
            timeout_seconds=self.settings.stage_timeout_seconds,
        )
        self._active_aux_worker = worker
        try:
            response = await asyncio.to_thread(
                worker.run,
                WorkerRequest(
                    request_id=uuid4().hex,
                    stage="literal_translate",
                    model=component,
                    payload={
                        "source_text": transcript.text,
                        "source_language": segment.source_language,
                        "target_language": segment.target_language,
                    },
                    offline=self.settings.offline,
                ),
            )
        except WorkerExecutionError as exc:
            if await self.store.is_cancel_requested(job.id):
                raise JobCancelledError("TranslateGemma literal translation was cancelled") from exc
            raise
        finally:
            worker.close()
            if self._active_aux_worker is worker:
                self._active_aux_worker = None
        literal = str(response.result.get("literal_translation", "")).strip()
        if not literal:
            raise ValueError("TranslateGemma returned no literal translation")
        return literal, f"{component_id}@{component.revision}"

    async def _apply_licensed_translation_evaluation(
        self,
        job: Job,
        segment: Segment,
        transcript: Transcript,
        bundle: TranslationBundle,
    ) -> TranslationBundle:
        quality_pack = str(job.payload.get("quality_pack", "core"))
        if quality_pack == "core":
            return bundle
        evaluator_id = {
            "licensed": "evaluation.cometkiwi",
            "cometkiwi": "evaluation.cometkiwi",
            "xcomet": "evaluation.xcomet_xl",
        }.get(quality_pack)
        if evaluator_id is None:
            raise ValueError(f"unsupported translation evaluation pack: {quality_pack}")
        if any(
            evaluation.evaluator.startswith(f"{evaluator_id}@") for evaluation in bundle.evaluations
        ):
            return bundle
        project_manifest = self.project_dir(segment.project_id) / "model-manifest.lock.json"
        catalog_source = (
            project_manifest
            if (project_manifest.parent / "packs").is_dir()
            else self.settings.model_manifest
        )
        _manifest, catalog, _ownership = component_catalog(catalog_source)
        component = catalog.get(evaluator_id)
        if component is None:
            raise LookupError("licensed translation evaluation pack is not pinned")
        if not self.settings.comet_python.is_file():
            raise ValueError("the evaluation runtime is not installed")
        if component.terms_digest is None or not await self.store.has_license_acceptance(
            evaluator_id, component.terms_digest
        ):
            raise PermissionError(
                f"accept the pinned {evaluator_id} terms before using licensed evaluation"
            )
        worker = SubprocessWorker(
            self.settings.comet_python,
            "workers.evaluation_worker",
            timeout_seconds=self.settings.stage_timeout_seconds,
        )
        self._active_aux_worker = worker
        try:
            response = await asyncio.to_thread(
                worker.run,
                WorkerRequest(
                    request_id=uuid4().hex,
                    stage="translation_evaluate",
                    model=component,
                    payload={
                        "source_text": transcript.text,
                        "candidates": [candidate.text for candidate in bundle.candidates],
                    },
                    offline=self.settings.offline,
                ),
            )
        except WorkerExecutionError as exc:
            if await self.store.is_cancel_requested(job.id):
                raise JobCancelledError("translation evaluation was cancelled") from exc
            raise
        finally:
            worker.close()
            if self._active_aux_worker is worker:
                self._active_aux_worker = None
        scores = response.result.get("scores")
        if not isinstance(scores, list) or len(scores) != len(bundle.candidates):
            raise ValueError("translation evaluator returned an invalid score vector")
        evaluator = f"{evaluator_id}@{component.revision}"
        evaluations = [
            TranslationEvaluation(
                candidate_index=index,
                evaluator=evaluator,
                score=max(0.0, min(1.0, float(score))),
            )
            for index, score in enumerate(scores)
        ]
        return bundle.model_copy(update={"evaluations": [*bundle.evaluations, *evaluations]})

    async def _render(self, job: Job) -> dict[str, Any]:
        segment = await self._require_segment(job.entity_id)
        self._validate_expected_revision(job, segment)
        payload = RenderRequest.model_validate(job.payload)
        source = await self._segment_audio(segment, payload.media_id)
        dependencies = await self._dependencies_for_segment(segment)
        pipeline = DubbingPipeline(dependencies)
        transcript, segment = await self._load_or_transcribe(segment, source, dependencies)
        if (
            self.settings.model_backend == "demo"
            and segment.source_language != segment.target_language
            and not segment.target_text
        ):
            raise ValueError("demo mode requires a manually reviewed target translation")
        reference = (
            await self.store.get_reference(payload.actor_reference_id)
            if payload.actor_reference_id
            else None
        )
        if reference is None and segment.selected_actor_reference_id:
            reference = await self.store.get_reference(segment.selected_actor_reference_id)
        if reference is None and segment.target_actor_id:
            actor_references = await self.store.list_references(segment.target_actor_id)
            performance = await asyncio.to_thread(self._analyze_performance, source, transcript)
            reference = select_reference(actor_references, segment.target_language, performance)
        if reference is None:
            raise LookupError("select an actor reference before rendering")
        if segment.target_actor_id and reference.actor_id != segment.target_actor_id:
            raise ValueError("selected reference does not belong to the segment's target actor")
        if reference.language != segment.target_language:
            raise ValueError("selected reference language must match the segment target language")
        actor = await self.store.get_actor(reference.actor_id)
        if actor is None:
            raise PermissionError("target actor is unavailable")
        consent_grant = await self._active_consent_grant(actor)
        if not consent_grant.permits("voice_synthesis"):
            raise PermissionError("current actor consent does not permit voice_synthesis")
        performance_path = source.parent / "performance.json"
        performance = (
            self._load_performance(performance_path)
            if performance_path.is_file()
            else await asyncio.to_thread(self._analyze_performance, source, transcript)
        )
        dependencies = await self._dependencies_for_segment(segment, performance.delivery_label)
        pipeline = DubbingPipeline(dependencies)
        promotions = await self.store.list_route_promotions()
        resolved_route = RouteRegistry(promotions).resolve(
            payload.route,
            segment.source_language,
            segment.target_language,
            performance.delivery_label,
        )
        if self.settings.model_backend == "demo":
            if resolved_route != "expressive_vc":
                raise ValueError("only the expressive route is available in demo mode")
        else:
            route_profile = dependencies.manifest.routes.get(resolved_route)
            if route_profile is None:
                raise ValueError(f"render route is not configured: {resolved_route}")
            if (
                route_profile.estimated_peak_memory_gb is not None
                and route_profile.estimated_peak_memory_gb > self.settings.max_worker_memory_gb
            ):
                raise MemoryError(
                    f"{resolved_route} estimates {route_profile.estimated_peak_memory_gb:g} GB, "
                    f"above the {self.settings.max_worker_memory_gb:g} GB admission limit"
                )
            if (
                resolved_route in {"direct_moss_local", "direct_moss_8b"}
                and not self.settings.moss_python.is_file()
            ):
                raise ValueError(
                    "the selected MOSS route is not installed; run the local model-pack setup"
                )
        translations_path = source.parent / "translations.json"
        bundle_path = source.parent / "translation-bundle.json"
        translation_bundle = (
            TranslationBundle.model_validate(read_json(bundle_path))
            if bundle_path.is_file() and not segment.target_text
            else None
        )
        if translation_bundle is not None and payload.quality_pack != "core":
            translation_bundle = await self._apply_licensed_translation_evaluation(
                job,
                segment,
                transcript,
                translation_bundle,
            )
            atomic_write_json(bundle_path, translation_bundle.model_dump(mode="json"))
        translation_set = (
            translation_bundle.as_translation_set()
            if translation_bundle is not None
            else (
                TranslationSet.model_validate(read_json(translations_path))
                if translations_path.is_file() and not segment.target_text
                else None
            )
        )
        candidate_penalties = (
            {
                candidate.text: candidate_evaluation_penalty(translation_bundle, index)
                for index, candidate in enumerate(translation_bundle.candidates)
            }
            if translation_bundle is not None
            else {}
        )
        candidate_hard_failures = (
            {
                candidate.text: sorted(
                    {
                        failure
                        for evaluation in translation_bundle.evaluations
                        if evaluation.candidate_index == index
                        for failure in evaluation.hard_failures
                    }
                )
                for index, candidate in enumerate(translation_bundle.candidates)
            }
            if translation_bundle is not None
            else {}
        )
        loop = asyncio.get_running_loop()

        def progress(status: str) -> None:
            future = asyncio.run_coroutine_threadsafe(
                self.store.set_job_status(
                    job.id,
                    JobStatus(status),
                    expected_attempt_count=job.attempt_count,
                ),
                loop,
            )
            future.result(timeout=30)
            cancelled = asyncio.run_coroutine_threadsafe(
                self.store.is_cancel_requested(job.id), loop
            ).result(timeout=30)
            if cancelled:
                raise JobCancelledError("job cancellation requested")

        render = await asyncio.to_thread(
            pipeline.render,
            LineDubbingRequest(
                segment_id=segment.id,
                attempt_id=(
                    f"render_{job.id.removeprefix('job_')}_{segment.id.removeprefix('segment_')}"
                ),
                segment_revision=segment.revision,
                source_audio=source,
                source_language=segment.source_language,
                target_language=segment.target_language,
                actor_reference_id=reference.id,
                actor_reference=reference.path,
                output_directory=self.project_dir(segment.project_id) / "renders" / segment.id,
                target_duration_ms=segment.target_duration_ms,
                source_text=segment.source_text,
                source_transcript=transcript,
                source_performance=performance,
                target_text=segment.target_text,
                translation_set=translation_set,
                route=resolved_route,
                requested_route=payload.route,
                seed=payload.seed,
                context=await self._translation_context(segment),
                target_emphasis_words=segment.target_emphasis_words,
                candidate_evaluation_penalties=candidate_penalties,
                candidate_hard_failures=candidate_hard_failures,
            ),
            progress,
        )
        stage_run = self._active_stage_run
        if stage_run is not None:
            render_artifacts = await self.artifacts.record_result_artifacts(
                job,
                render.model_dump(mode="json"),
                stage_run,
                project_id=segment.project_id,
            )
            render = render.model_copy(
                update={
                    "artifact_ids": [artifact.id for artifact in render_artifacts],
                    "stage_run_ids": [stage_run.id],
                    "consent_grant_id": consent_grant.id,
                }
            )
            atomic_write_json(
                render.output_path.parent / "render.json", render.model_dump(mode="json")
            )
        else:
            render = render.model_copy(update={"consent_grant_id": consent_grant.id})
        await self.store.create_render(render)
        await self.store.record_duration_observation(
            language=segment.target_language,
            actor_id=reference.actor_id,
            text=render.translation_candidate.text,
            speech_rate=performance.speech_rate,
            intensity=performance.intensity,
            duration_ms=render.raw_duration_ms,
            render_id=render.id,
        )
        updated = segment.model_copy(
            update={
                "selected_actor_reference_id": reference.id,
                "target_text": segment.target_text or render.translation_candidate.text,
                "updated_at": utc_now(),
            }
        )
        await self.store.update_segment(updated)
        return render.model_dump(mode="json")

    async def _align(self, job: Job) -> dict[str, Any]:
        render_id = str(job.payload.get("render_id", ""))
        render = await self.store.get_render(render_id)
        if render is None or render.segment_id != job.entity_id:
            raise LookupError("render not found for segment")
        segment = await self._require_segment(job.entity_id)
        delivery_label = "*"
        if segment.performance_profile_path and segment.performance_profile_path.is_file():
            delivery_label = self._load_performance(segment.performance_profile_path).delivery_label
        dependencies = await self._dependencies_for_segment(segment, delivery_label)
        anchors = await asyncio.to_thread(
            dependencies.aligner.align,
            render.output_path,
            render.translation_candidate.text,
            segment.target_language,
        )
        report = {
            "render_id": render.id,
            "segment_id": segment.id,
            "language": segment.target_language,
            "anchors": [anchor.model_dump(mode="json") for anchor in anchors],
        }
        path = render.output_path.parent / "alignment.json"
        atomic_write_json(path, report)
        atomic_write_json(self.segment_dir(segment) / "alignment.json", report)
        return {**report, "alignment_path": str(path)}

    async def _mix(self, job: Job) -> dict[str, Any]:
        project = await self._require_project(job.entity_id)
        payload = MixRequest.model_validate(job.payload)
        selected = await self._selected_render_pairs(project.id)
        if not selected:
            raise ValueError("select at least one render before mixing")
        media = await self._bound_media(project.id, selected)
        assisted_preview = None
        assisted_decision = None
        if payload.assisted_preview_id is not None:
            assisted_preview = await self.store.get_assisted_preview(payload.assisted_preview_id)
            if assisted_preview is None or assisted_preview.project_id != project.id:
                raise LookupError("assisted preview not found for project")
            assisted_decision = await self.store.latest_assisted_preview_decision(
                assisted_preview.id
            )
            if assisted_decision is None or not assisted_decision.approved:
                raise PermissionError(
                    "assisted separation must be explicitly approved before mixing"
                )
            if (
                assisted_preview.kind not in {"separation", "cleanup"}
                or assisted_preview.residual_path is None
                or not assisted_preview.residual_path.is_file()
            ):
                raise ValueError("assisted preview has no usable residual background")
            background = assisted_preview.residual_path
        elif payload.background_path is not None:
            background = validate_input_path(self.settings, payload.background_path)
        else:
            background = media.master_audio_path
        best_effort_without_me = payload.background_path is None and assisted_preview is None
        background_probe = await asyncio.to_thread(probe_media, background, self.settings.ffprobe)
        if (
            payload.background_path is not None
            and abs(background_probe.duration_ms - media.probe.duration_ms) > 250
        ):
            raise ValueError("the M&E/background duration must match source media within 250 ms")
        await self._require_render_actors([render for _segment, render in selected])
        placements: list[DialoguePlacement] = []
        receipt_placements: list[dict[str, Any]] = []
        for segment, render in selected:
            if segment.end_ms > background_probe.duration_ms:
                raise ValueError(f"segment {segment.id} extends beyond the background duration")
            render_sha256 = file_sha256(render.output_path)
            render_lufs = (
                await self._measure_loudness_cached(
                    render.output_path,
                    content_sha256=render_sha256,
                )
            )["integrated_lufs"]
            gain_db = 0.0
            source_line = self.segment_dir(segment) / "source_16k.wav"
            if source_line.is_file():
                source_level = (
                    await self._measure_loudness_cached(
                        source_line,
                        content_sha256=file_sha256(source_line),
                    )
                )["integrated_lufs"]
                gain_db = round(max(-6.0, min(6.0, source_level - render_lufs)), 2)
            placement = DialoguePlacement(
                render.output_path,
                segment.start_ms,
                gain_db=gain_db,
                pan=segment.dialogue_pan,
                source_integrated_lufs=render_lufs,
            )
            placements.append(placement)
            receipt_placements.append(
                {
                    "segment_id": segment.id,
                    "segment_revision": segment.revision,
                    "render_id": render.id,
                    "render_sha256": render_sha256,
                    "start_ms": segment.start_ms,
                    "gain_db": gain_db,
                    "pan": segment.dialogue_pan,
                }
            )
        output = self.project_dir(project.id) / "exports" / "mix_48k.wav"
        profile_defaults = {
            "source_match": None,
            "ebu_r128": -23.0,
            "streaming": -16.0,
            "custom": payload.integrated_lufs,
        }
        integrated_lufs = (
            payload.integrated_lufs
            if payload.integrated_lufs is not None
            else profile_defaults[payload.delivery_profile]
        )
        delivery_profile = DeliveryProfile(
            id=payload.delivery_profile,
            integrated_lufs=integrated_lufs,
            true_peak_dbtp=payload.true_peak_dbtp,
            loudness_range_lu=payload.loudness_range_lu
            or (7.0 if payload.delivery_profile != "source_match" else None),
        )
        report = await asyncio.to_thread(
            mix_dialogue,
            background,
            placements,
            output,
            ffmpeg=self.settings.ffmpeg,
            ffprobe=self.settings.ffprobe,
            duck_original=payload.duck_original,
            best_effort_without_me=best_effort_without_me,
            delivery_profile=delivery_profile,
        )
        atomic_write_json(output.with_suffix(".json"), report)
        receipt = {
            "schema_version": 1,
            "project_id": project.id,
            "media_id": media.id,
            "media_sha256": file_sha256(media.original_path),
            "background": {
                "path": str(background),
                "sha256": file_sha256(background),
                "duration_ms": background_probe.duration_ms,
            },
            "parameters": {
                "duck_original": payload.duck_original,
                "best_effort_without_me": best_effort_without_me,
                "delivery_profile": delivery_profile.model_dump(mode="json"),
            },
            "assisted_preview": (
                {
                    "preview": assisted_preview.model_dump(mode="json"),
                    "decision": assisted_decision.model_dump(mode="json")
                    if assisted_decision
                    else None,
                }
                if assisted_preview
                else None
            ),
            "placements": receipt_placements,
            "output_path": str(output),
            "output_sha256": file_sha256(output),
            "output_duration_ms": duration_ms(output),
            "report": report,
            "created_at": utc_now().isoformat(),
        }
        receipt_path = output.parent / "mix-receipt.json"
        atomic_write_json(receipt_path, receipt)
        return {
            **report,
            "output_path": str(output),
            "mix_receipt_path": str(receipt_path),
        }

    async def _measure_loudness_cached(
        self,
        path: Path,
        *,
        content_sha256: str,
    ) -> dict[str, float]:
        cached = self._loudness_cache.get(content_sha256)
        if cached is not None:
            self._loudness_cache.move_to_end(content_sha256)
            return cached
        measured = await asyncio.to_thread(
            measure_loudness,
            path,
            ffmpeg=self.settings.ffmpeg,
        )
        self._loudness_cache[content_sha256] = measured
        if len(self._loudness_cache) > LOUDNESS_CACHE_SIZE:
            self._loudness_cache.popitem(last=False)
        return measured

    async def _selected_render_pairs(
        self,
        project_id: str,
        *,
        segments: list[Segment] | None = None,
    ) -> list[tuple[Segment, RenderAttempt]]:
        selected: list[tuple[Segment, RenderAttempt]] = []
        project_segments = (
            segments if segments is not None else await self.store.list_segments(project_id)
        )
        renders = await self.store.get_renders(
            segment.selected_render_id for segment in project_segments if segment.selected_render_id
        )
        for segment in project_segments:
            if not segment.selected_render_id:
                continue
            render = renders.get(segment.selected_render_id)
            if render is None or render.segment_id != segment.id:
                raise ValueError(f"selected render for segment {segment.id} is unavailable")
            if render.segment_revision != segment.revision:
                raise ValueError(
                    f"selected render for segment {segment.id} is stale; render a new attempt"
                )
            selected.append((segment, render))
        return selected

    async def _bound_media(
        self, project_id: str, selected: list[tuple[Segment, RenderAttempt]]
    ) -> MediaAsset:
        media_ids = {segment.media_id for segment, _render in selected if segment.media_id}
        if len(media_ids) > 1:
            raise ValueError("selected segments reference different source media assets")
        media = await self.store.get_media(next(iter(media_ids))) if media_ids else None
        if media is None:
            media_items = await self.store.list_media(project_id)
            media = media_items[-1] if media_items else None
        if media is None or media.project_id != project_id:
            raise LookupError("project has no media for the selected segments")
        return media

    async def _require_render_actors(
        self,
        renders: list[RenderAttempt],
    ) -> dict[str, Actor]:
        references = await self.store.get_references(
            render.actor_reference_id for render in renders
        )
        actors = await self.store.get_actors(
            reference.actor_id for reference in references.values()
        )
        grants = await self.store.get_consent_grants(
            render.consent_grant_id for render in renders if render.consent_grant_id
        )
        actors_by_render: dict[str, Actor] = {}
        for render in renders:
            reference = references.get(render.actor_reference_id)
            if reference is None:
                raise ValueError(f"actor reference for render {render.id} is unavailable")
            actor = actors.get(reference.actor_id)
            if actor is None:
                raise PermissionError(f"actor for render {render.id} is unavailable")
            if render.consent_grant_id:
                snapshot = grants.get(render.consent_grant_id)
                if snapshot is None or snapshot.actor_id != actor.id:
                    raise PermissionError(f"consent snapshot for render {render.id} is unavailable")
            elif not actor.consent.permits("voice_synthesis", render.created_at):
                raise PermissionError(
                    f"voice consent did not permit use when render {render.id} was created"
                )
            actors_by_render[render.id] = actor
        return actors_by_render

    async def _active_consent_grant(self, actor: Actor) -> ConsentGrant:
        if actor.active_consent_grant_id:
            grant = await self.store.get_consent_grant(actor.active_consent_grant_id)
            if grant is None:
                raise PermissionError("the actor's active consent grant is unavailable")
            return grant
        grants = await self.store.list_consent_grants(actor.id)
        if grants:
            grant = grants[-1]
            updated = actor.model_copy(update={"active_consent_grant_id": grant.id})
            await self.store.update_actor(updated)
            return grant
        grant = ConsentGrant(
            actor_id=actor.id,
            version=1,
            **actor.consent.model_dump(),
        )
        updated = actor.model_copy(update={"active_consent_grant_id": grant.id})
        await self.store.update_actor_with_grant(updated, grant)
        return grant

    @staticmethod
    def _load_performance(path: Path) -> PerformanceProfile:
        return PerformanceProfile.model_validate(read_json(path))

    async def _scene(self, job: Job) -> dict[str, Any]:
        project = await self._require_project(job.entity_id)
        payload = SceneProcessRequest.model_validate(job.payload)
        segments = await self.store.list_segments(project.id)
        completed: list[str] = []
        failures: list[dict[str, str]] = []
        for index, segment in enumerate(segments):
            if await self.store.is_cancel_requested(job.id):
                raise JobCancelledError("job cancellation requested")
            actor_id = payload.speaker_actor_mapping.get(segment.source_speaker_id)
            if actor_id:
                actor = await self.store.get_actor(actor_id)
                if actor is None:
                    failures.append(
                        {"segment_id": segment.id, "reason": f"mapped actor not found: {actor_id}"}
                    )
                    continue
                if actor.id != segment.target_actor_id:
                    segment = segment.model_copy(
                        update={
                            "target_actor_id": actor.id,
                            "selected_actor_reference_id": None,
                            "selected_render_id": None,
                            "revision": segment.revision + 1,
                            "updated_at": utc_now(),
                        }
                    )
                    await self.store.update_segment(segment)
            subjob = job.model_copy(update={"entity_id": segment.id})
            try:
                if "transcribe" in payload.steps:
                    await self._transcribe(
                        subjob.model_copy(update={"payload": {"media_id": payload.media_id}})
                    )
                if "analyze" in payload.steps:
                    await self._analyze(
                        subjob.model_copy(update={"payload": {"media_id": payload.media_id}})
                    )
                if "translate" in payload.steps:
                    await self._translate(
                        subjob.model_copy(update={"payload": {"media_id": payload.media_id}})
                    )
                if "render" in payload.steps:
                    await self._render(
                        subjob.model_copy(
                            update={
                                "payload": RenderRequest(
                                    media_id=payload.media_id,
                                    route=payload.route,
                                    seed=payload.seed + index,
                                ).model_dump(mode="json")
                            }
                        )
                    )
                completed.append(segment.id)
            except JobCancelledError:
                raise
            except Exception as exc:
                failures.append(
                    {"segment_id": segment.id, "reason": f"{type(exc).__name__}: {exc}"}
                )
        report = {"completed_segments": completed, "failed_segments": failures}
        atomic_write_json(
            self.project_dir(project.id) / "scene-processing-report.json",
            report,
        )
        return report

    def _archive_segment_artifacts(self, segment: Segment, names: tuple[str, ...]) -> None:
        directory = self.segment_dir(segment)
        existing = [directory / name for name in names if (directory / name).is_file()]
        if not existing:
            return
        history = directory / "history" / f"revision_{segment.revision:04d}"
        history.mkdir(parents=True, exist_ok=True)
        for path in existing:
            path.replace(history / path.name)

    async def _export(self, job: Job) -> dict[str, Any]:
        project = await self._require_project(job.entity_id)
        payload = ExportRequest.model_validate(job.payload)
        project_dir = self.project_dir(project.id)
        exports = project_dir / "exports"
        exports.mkdir(parents=True, exist_ok=True)
        segments = await self.store.list_segments(project.id)
        selected = await self._selected_render_pairs(project.id, segments=segments)
        if not selected:
            raise ValueError("select at least one render before export")
        selected_renders = [render for _segment, render in selected]
        actors_by_render = await self._require_render_actors(selected_renders)
        actors_by_id = {}
        for actor in actors_by_render.values():
            actors_by_id[actor.id] = actor
        actors = [actors_by_id[actor_id] for actor_id in sorted(actors_by_id)]
        mixed = exports / "mix_48k.wav"
        receipt_path = exports / "mix-receipt.json"
        if not mixed.is_file() or not receipt_path.is_file():
            raise ValueError("mix the project before export")
        mix_receipt = read_json(receipt_path)
        media = await self._bound_media(project.id, selected)
        self._validate_mix_receipt(
            mix_receipt,
            project_id=project.id,
            media=media,
            selected=selected,
            mixed=mixed,
        )
        model_manifest = read_json(project_dir / "model-manifest.lock.json")
        srt_path = exports / "subtitles.srt"
        write_srt(segments, srt_path)
        manifest_path = exports / "render-manifest.json"
        all_renders = await self.store.list_renders_for_segments(segment.id for segment in segments)
        ratings = await self.store.list_render_ratings(render.id for render in all_renders)
        scene_report_path = project_dir / "scene-processing-report.json"
        scene_failures = (
            read_json(scene_report_path).get("failed_segments", [])
            if scene_report_path.is_file()
            else []
        )
        consent_grants = await self.store.get_consent_grants(
            render.consent_grant_id for render in all_renders if render.consent_grant_id
        )
        consent_snapshots = [
            consent_grants[render.consent_grant_id].model_dump(mode="json")
            for render in all_renders
            if render.consent_grant_id in consent_grants
        ]
        license_acceptances = [
            acceptance.model_dump(mode="json")
            for acceptance in await self.store.list_license_acceptances()
        ]
        project_artifacts = await self.store.list_artifacts(project_id=project.id)
        stage_runs = await self.store.list_stage_runs_for_jobs(
            sorted(
                {
                    str(artifact.metadata["job_id"])
                    for artifact in project_artifacts
                    if artifact.metadata.get("job_id")
                }
            )
        )
        write_render_manifest(
            manifest_path,
            project,
            segments,
            all_renders,
            actors,
            model_manifest,
            media_rights_statement=payload.media_rights_statement,
            failed_segments=[
                {"segment_id": segment.id, "reason": "no selected render"}
                for segment in segments
                if not segment.selected_render_id
            ]
            + scene_failures,
            selected_render_ids=[render.id for render in selected_renders],
            ratings=ratings,
            mix_receipt=mix_receipt,
            consent_snapshots=consent_snapshots,
            license_acceptances=license_acceptances,
            artifacts=[artifact.model_dump(mode="json") for artifact in project_artifacts],
            stage_runs=[run.model_dump(mode="json") for run in stage_runs],
        )
        source_media = (
            validate_input_path(self.settings, payload.source_media_path)
            if payload.source_media_path is not None
            else media.original_path
        )
        media_output = None
        if source_media:
            media_output = exports / "dubbed.mkv"
            await asyncio.to_thread(
                mux_audio,
                source_media,
                mixed,
                media_output,
                ffmpeg=self.settings.ffmpeg,
            )
        archive = exports / f"{project.id}.zip"
        await asyncio.to_thread(create_reproducible_archive, project_dir, archive)
        return {
            "subtitle_path": str(srt_path),
            "manifest_path": str(manifest_path),
            "audio_path": str(mixed),
            "media_path": str(media_output) if media_output else None,
            "archive_path": str(archive),
        }

    @staticmethod
    def _validate_mix_receipt(
        receipt: dict[str, Any],
        *,
        project_id: str,
        media: MediaAsset,
        selected: list[tuple[Segment, RenderAttempt]],
        mixed: Path,
    ) -> None:
        if receipt.get("project_id") != project_id or receipt.get("media_id") != media.id:
            raise ValueError("the saved mix belongs to different project media; remix")
        if receipt.get("media_sha256") != file_sha256(media.original_path):
            raise ValueError("source media changed after mixing; remix")
        if receipt.get("output_path") != str(mixed):
            raise ValueError("mix receipt output path does not match the export audio; remix")
        if receipt.get("output_sha256") != file_sha256(mixed):
            raise ValueError("mixed audio changed after its receipt was written; remix")
        background = receipt.get("background")
        if not isinstance(background, dict):
            raise ValueError("mix receipt has no background provenance; remix")
        background_path = Path(str(background.get("path", "")))
        if not background_path.is_file() or background.get("sha256") != file_sha256(
            background_path
        ):
            raise ValueError("mix background changed or is unavailable; remix")
        expected = [
            {
                "segment_id": segment.id,
                "segment_revision": segment.revision,
                "render_id": render.id,
                "render_sha256": file_sha256(render.output_path),
                "start_ms": segment.start_ms,
                "pan": segment.dialogue_pan,
            }
            for segment, render in selected
        ]
        actual_items = receipt.get("placements")
        if not isinstance(actual_items, list):
            raise ValueError("mix receipt has no render placements; remix")
        actual = [
            {
                key: item.get(key)
                for key in (
                    "segment_id",
                    "segment_revision",
                    "render_id",
                    "render_sha256",
                    "start_ms",
                    "pan",
                )
            }
            for item in actual_items
            if isinstance(item, dict)
        ]
        if actual != expected:
            raise ValueError("render selection or placement changed after mixing; remix")

    async def _require_project(self, project_id: str) -> Project:
        project = await self.store.get_project(project_id)
        if project is None:
            raise LookupError("project not found")
        return project

    async def _translation_context(self, segment: Segment) -> TranslationContext:
        siblings = await self.store.list_segments(segment.project_id)
        glossary = await self.store.list_glossary_entries(segment.project_id)
        translation_memory = await self.store.list_translation_memory(segment.project_id)
        index = next(index for index, item in enumerate(siblings) if item.id == segment.id)
        project_forbidden = [
            entry.target_term or entry.source_term
            for entry in glossary
            if entry.kind == "forbidden"
        ]
        project_names = [
            entry.target_term or entry.source_term
            for entry in glossary
            if entry.kind == "proper_noun"
        ]
        project_required = [
            entry.target_term or entry.source_term for entry in glossary if entry.kind == "required"
        ]
        return TranslationContext(
            previous_line=siblings[index - 1].source_text if index > 0 else "",
            next_line=siblings[index + 1].source_text if index + 1 < len(siblings) else "",
            character_relationship=segment.translation_brief.relationship or "unspecified",
            register=segment.translation_brief.register_label,
            lip_movement_matters=bool(segment.translation_brief.lip_constraints.strip()),
            lip_constraints=segment.translation_brief.lip_constraints,
            forbidden_mistranslations=tuple(
                dict.fromkeys([*segment.translation_brief.forbidden_terms, *project_forbidden])
            ),
            proper_nouns=tuple(
                dict.fromkeys([*segment.translation_brief.proper_nouns, *project_names])
            ),
            required_terms=tuple(dict.fromkeys(project_required)),
            term_mappings=tuple(
                (entry.source_term, entry.target_term) for entry in glossary if entry.target_term
            ),
            translation_memory=tuple(
                (entry.source_text, entry.target_text) for entry in translation_memory[-20:]
            ),
        )

    async def _require_segment(self, segment_id: str) -> Segment:
        segment = await self.store.get_segment(segment_id)
        if segment is None:
            raise LookupError("segment not found")
        return segment

    @staticmethod
    def _validate_expected_revision(job: Job, segment: Segment) -> None:
        expected = job.payload.get("expected_revision")
        if expected is not None and int(expected) != segment.revision:
            raise ValueError(
                f"segment changed after job submission "
                f"(expected revision {expected}, current {segment.revision})"
            )
