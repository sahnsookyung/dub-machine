from __future__ import annotations

import shutil
from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse

from apps.api.database.store import Store
from apps.api.schemas import (
    ActorConsentUpdate,
    ActorCreate,
    AssistedPreviewCreate,
    AssistedPreviewDecisionCreate,
    BenchmarkComparisonCreate,
    ComponentPromotionCreate,
    ExportRequest,
    GlossaryEntryCreate,
    LicenseAcceptanceCreate,
    MediaIngestRequest,
    MixRequest,
    PathAuthorizationCreate,
    PerformanceUpdate,
    ProjectCreate,
    RatingUpdate,
    ReferenceCreate,
    RenderRequest,
    RoutePromotionCreate,
    SceneProcessRequest,
    SegmentActionRequest,
    SegmentActorUpdate,
    SegmentCreate,
    SegmentUpdate,
    StorageCleanupRequest,
    TranscriptUpdate,
    TranslationActionRequest,
    TranslationMemoryCreate,
    TranslationUpdate,
)
from apps.api.services import WorkstationService
from dubcore.benchmark import evaluate_promotion_observations
from dubcore.maintenance import (
    find_abandoned_temporary_paths,
    remove_abandoned_temporary_paths,
)
from dubcore.models import (
    AssistedPreviewDecision,
    ComponentPromotion,
    GlossaryEntry,
    Job,
    LicenseAcceptance,
    Project,
    RoutePromotion,
    Segment,
    TranslationMemoryEntry,
    utc_now,
)
from dubcore.storage import atomic_write_json, ensure_within, file_sha256, read_json
from dubcore.worker_protocol import component_catalog, load_model_packs

router = APIRouter()


def get_store(request: Request) -> Store:
    return request.app.state.store


def get_service(request: Request) -> WorkstationService:
    return request.app.state.service


def component_runtime_available(settings, component) -> bool:
    if component.runtime == "app":
        return True
    if component.runtime == "mlx":
        return settings.mlx_python.is_file()
    if component.runtime == "chatterbox":
        return settings.vc_python.is_file()
    if component.runtime == "moss":
        return settings.moss_python.is_file()
    if component.runtime == "evaluation":
        if component.adapter == "transformers_translategemma":
            return settings.translategemma_python.is_file()
        if component.adapter == "pyannote_pipeline":
            return settings.diarization_python.is_file()
        if component.adapter == "unbabel_comet":
            return settings.comet_python.is_file()
        return settings.evaluation_python.is_file()
    return False


async def require_project(project_id: str, store: Store) -> Project:
    project = await store.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return project


async def require_segment(segment_id: str, store: Store) -> Segment:
    segment = await store.get_segment(segment_id)
    if segment is None:
        raise HTTPException(status_code=404, detail="Segment not found")
    return segment


@router.post("/path-authorizations", status_code=status.HTTP_201_CREATED)
async def authorize_input_path(payload: PathAuthorizationCreate, request: Request):
    try:
        approved = request.app.state.settings.authorize_input_path(payload.path)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"path": str(approved), "scope": "exact_file", "expires": "process_exit"}


@router.get("/health")
async def health(request: Request, store: Store = Depends(get_store)) -> dict[str, object]:
    settings = request.app.state.settings
    checks = {
        "database": await store.ping(),
        "ffmpeg": shutil.which(settings.ffmpeg) is not None,
        "ffprobe": shutil.which(settings.ffprobe) is not None,
        "model_manifest": settings.model_manifest.is_file(),
    }
    if settings.model_backend == "local":
        checks["mlx_worker"] = settings.mlx_python.is_file()
        checks["voice_worker"] = settings.vc_python.is_file()
    return {
        "status": "ok" if all(checks.values()) else "degraded",
        "model_backend": settings.model_backend,
        "checks": checks,
        "jobs": await store.job_counts(),
        "capabilities": {
            "two_stage": settings.model_backend == "demo"
            or (settings.mlx_python.is_file() and settings.vc_python.is_file()),
            "direct_tts": settings.model_backend == "local" and settings.vc_python.is_file(),
            "moss_tts": settings.model_backend == "local" and settings.moss_python.is_file(),
            "automatic_translation": settings.model_backend == "local"
            and settings.mlx_python.is_file(),
        },
    }


@router.get("/capabilities")
async def capabilities(request: Request, store: Store = Depends(get_store)) -> dict[str, object]:
    settings = request.app.state.settings
    manifest, catalog, ownership = component_catalog(settings.model_manifest)
    packs = load_model_packs(settings.model_manifest)
    acceptances = {
        (item.component_id, item.terms_digest) for item in await store.list_license_acceptances()
    }
    components = {}
    for component_id, component in catalog.items():
        interpreter_available = component_runtime_available(settings, component)
        accepted = not component.requires_acceptance or (
            component.terms_digest is not None
            and (component_id, component.terms_digest) in acceptances
        )
        components[component_id] = {
            **component.model_dump(mode="json"),
            "pack_id": ownership[component_id],
            "runtime_available": interpreter_available,
            "license_accepted": accepted,
            "available": component.enabled and interpreter_available and accepted,
        }
    return {
        "manifest_schema": manifest.schema_version,
        "manifest_hash": file_sha256(settings.model_manifest),
        "offline": settings.offline,
        "resource_limit_gb": settings.max_worker_memory_gb,
        "components": components,
        "model_packs": {
            pack_id: {
                "title": pack.title,
                "description": pack.description,
                "components": list(pack.components),
                "accepted": all(
                    not component.requires_acceptance
                    or (
                        component.terms_digest is not None
                        and (component_id, component.terms_digest) in acceptances
                    )
                    for component_id, component in pack.components.items()
                ),
            }
            for pack_id, pack in packs.items()
        },
        "routes": {
            route_id: {
                **profile.model_dump(mode="json"),
                "resource_admitted": profile.estimated_peak_memory_gb is None
                or profile.estimated_peak_memory_gb <= settings.max_worker_memory_gb,
                "available": all(
                    components[component_id]["available"]
                    for component_id in profile.components.values()
                ),
            }
            for route_id, profile in manifest.routes.items()
        },
        "promotions": [
            promotion.model_dump(mode="json") for promotion in await store.list_route_promotions()
        ],
        "component_promotions": [
            promotion.model_dump(mode="json")
            for promotion in await store.list_component_promotions()
        ],
    }


@router.get("/model-packs/licenses")
async def list_license_acceptances(store: Store = Depends(get_store)):
    return await store.list_license_acceptances()


@router.post("/model-packs/licenses", status_code=status.HTTP_201_CREATED)
async def accept_model_license(
    payload: LicenseAcceptanceCreate,
    request: Request,
    store: Store = Depends(get_store),
):
    _manifest, catalog, _ownership = component_catalog(request.app.state.settings.model_manifest)
    component = catalog.get(payload.component_id)
    if component is None:
        raise HTTPException(status_code=404, detail="model component is not configured")
    if not component.requires_acceptance:
        raise HTTPException(
            status_code=422, detail="this component does not require recorded acceptance"
        )
    if component.terms_digest != payload.terms_digest:
        raise HTTPException(
            status_code=409,
            detail="terms digest no longer matches the pinned model manifest",
        )
    return await store.record_license_acceptance(
        LicenseAcceptance(
            component_id=payload.component_id,
            license_id=component.license,
            terms_digest=payload.terms_digest,
            accepted_by=payload.accepted_by,
        )
    )


@router.get("/route-promotions")
async def list_route_promotions(store: Store = Depends(get_store)):
    return await store.list_route_promotions(active_only=False)


@router.get("/component-promotions")
async def list_component_promotions(store: Store = Depends(get_store)):
    return await store.list_component_promotions(active_only=False)


@router.post("/maintenance/storage-cleanup")
async def storage_cleanup(
    payload: StorageCleanupRequest,
    request: Request,
    store: Store = Depends(get_store),
):
    settings = request.app.state.settings
    artifacts = await store.list_artifacts()
    candidates = find_abandoned_temporary_paths(
        settings.data_root,
        registered_paths={artifact.path for artifact in artifacts},
        older_than=timedelta(hours=payload.older_than_hours),
        max_items=payload.max_items,
    )
    removed = (
        [] if payload.dry_run else remove_abandoned_temporary_paths(settings.data_root, candidates)
    )
    return {
        "dry_run": payload.dry_run,
        "candidate_count": len(candidates),
        "candidate_bytes": sum(int(item["size_bytes"]) for item in candidates),
        "candidates": candidates,
        "removed": removed,
    }


@router.post("/benchmark-comparisons", status_code=status.HTTP_201_CREATED)
async def create_benchmark_comparison(
    payload: BenchmarkComparisonCreate,
    request: Request,
):
    settings = request.app.state.settings
    report = evaluate_promotion_observations(
        payload.observations,
        noninferiority_margin=payload.noninferiority_margin,
    )
    report.update(
        {
            "benchmark_id": payload.benchmark_id,
            "manifest_hash": file_sha256(settings.model_manifest),
            "created_at": utc_now().isoformat(),
        }
    )
    directory = settings.data_root / "benchmarks" / payload.benchmark_id
    directory.mkdir(parents=True, exist_ok=True)
    atomic_write_json(directory / "promotion-report.json", report)
    return report


@router.post("/route-promotions", status_code=status.HTTP_201_CREATED)
async def promote_route(
    payload: RoutePromotionCreate,
    request: Request,
    store: Store = Depends(get_store),
):
    settings = request.app.state.settings
    actual_manifest_hash = file_sha256(settings.model_manifest)
    if payload.manifest_hash != actual_manifest_hash:
        raise HTTPException(
            status_code=409, detail="benchmark manifest does not match the active manifest"
        )
    report_path = settings.data_root / "benchmarks" / payload.benchmark_id / "promotion-report.json"
    if not report_path.is_file():
        raise HTTPException(
            status_code=422,
            detail="a benchmark promotion report is required before activating this route",
        )
    report = read_json(report_path)
    if report.get("manifest_hash") != actual_manifest_hash:
        raise HTTPException(
            status_code=409,
            detail="promotion report was produced with a different model manifest",
        )
    matching_cell = next(
        (
            cell
            for cell in report.get("cells", [])
            if cell.get("subject", "route") == "route"
            and cell.get("source_language") == payload.source_language
            and cell.get("target_language") == payload.target_language
            and cell.get("delivery_label") == payload.delivery_label
            and cell.get("candidate_id", cell.get("candidate_route")) == payload.route
        ),
        None,
    )
    if not matching_cell or not matching_cell.get("passed"):
        raise HTTPException(status_code=422, detail="the requested benchmark cell did not pass")
    return await store.promote_route(RoutePromotion(**payload.model_dump()))


@router.post("/component-promotions", status_code=status.HTTP_201_CREATED)
async def promote_component(
    payload: ComponentPromotionCreate,
    request: Request,
    store: Store = Depends(get_store),
):
    settings = request.app.state.settings
    actual_manifest_hash = file_sha256(settings.model_manifest)
    if payload.manifest_hash != actual_manifest_hash:
        raise HTTPException(
            status_code=409, detail="benchmark manifest does not match the active manifest"
        )
    _manifest, catalog, _ownership = component_catalog(settings.model_manifest)
    component = catalog.get(payload.component_id)
    if component is None:
        raise HTTPException(status_code=404, detail="model component is not configured")
    requirements = {
        "asr": {"asr"},
        "alignment": {"forced_alignment"},
        "translation": {"literal_translation", "dubbing_adaptation"},
    }
    missing = requirements[payload.capability] - set(component.capabilities)
    if missing:
        raise HTTPException(
            status_code=422,
            detail=(
                f"{payload.component_id} cannot serve {payload.capability}; "
                f"missing capabilities: {', '.join(sorted(missing))}"
            ),
        )
    if component.requires_acceptance and (
        component.terms_digest is None
        or not await store.has_license_acceptance(payload.component_id, component.terms_digest)
    ):
        raise HTTPException(
            status_code=403,
            detail="the candidate component license terms must be accepted before promotion",
        )
    report_path = settings.data_root / "benchmarks" / payload.benchmark_id / "promotion-report.json"
    if not report_path.is_file():
        raise HTTPException(
            status_code=422,
            detail="a benchmark promotion report is required before activating this component",
        )
    report = read_json(report_path)
    if report.get("manifest_hash") != actual_manifest_hash:
        raise HTTPException(
            status_code=409,
            detail="promotion report was produced with a different model manifest",
        )
    matching_cell = next(
        (
            cell
            for cell in report.get("cells", [])
            if cell.get("subject") == payload.capability
            and cell.get("source_language") == payload.source_language
            and cell.get("target_language") == payload.target_language
            and cell.get("delivery_label") == payload.delivery_label
            and cell.get("candidate_id", cell.get("candidate_route")) == payload.component_id
        ),
        None,
    )
    if not matching_cell or not matching_cell.get("passed"):
        raise HTTPException(status_code=422, detail="the requested benchmark cell did not pass")
    return await store.promote_component(ComponentPromotion(**payload.model_dump()))


@router.get("/artifacts/{artifact_id}")
async def inspect_artifact(artifact_id: str, store: Store = Depends(get_store)):
    artifact = await store.get_artifact(artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail="Artifact not found")
    return {
        "artifact": artifact,
        "lineage": await store.artifact_lineage(artifact_id),
    }


@router.post("/projects", status_code=status.HTTP_201_CREATED)
async def create_project(
    payload: ProjectCreate, service: WorkstationService = Depends(get_service)
):
    return await service.create_project(payload)


@router.get("/projects")
async def list_projects(store: Store = Depends(get_store)):
    return await store.list_projects()


@router.get("/projects/{project_id}")
async def get_project(project_id: str, store: Store = Depends(get_store)):
    return await require_project(project_id, store)


@router.post("/projects/{project_id}/glossary", status_code=status.HTTP_201_CREATED)
async def create_glossary_entry(
    project_id: str,
    payload: GlossaryEntryCreate,
    store: Store = Depends(get_store),
):
    project = await require_project(project_id, store)
    return await store.create_glossary_entry(
        GlossaryEntry(
            project_id=project.id,
            source_language=project.source_language,
            target_language=project.target_language,
            **payload.model_dump(),
        )
    )


@router.get("/projects/{project_id}/glossary")
async def list_glossary_entries(project_id: str, store: Store = Depends(get_store)):
    await require_project(project_id, store)
    return await store.list_glossary_entries(project_id)


@router.post("/projects/{project_id}/translation-memory", status_code=status.HTTP_201_CREATED)
async def create_translation_memory_entry(
    project_id: str,
    payload: TranslationMemoryCreate,
    store: Store = Depends(get_store),
):
    project = await require_project(project_id, store)
    if payload.source_segment_id is not None:
        segment = await require_segment(payload.source_segment_id, store)
        if segment.project_id != project.id:
            raise HTTPException(status_code=422, detail="source segment belongs to another project")
    return await store.create_translation_memory_entry(
        TranslationMemoryEntry(
            project_id=project.id,
            source_language=project.source_language,
            target_language=project.target_language,
            **payload.model_dump(),
        )
    )


@router.get("/projects/{project_id}/translation-memory")
async def list_translation_memory(project_id: str, store: Store = Depends(get_store)):
    await require_project(project_id, store)
    return await store.list_translation_memory(project_id)


@router.post("/projects/{project_id}/assisted-previews", status_code=status.HTTP_202_ACCEPTED)
async def create_assisted_preview(
    project_id: str,
    payload: AssistedPreviewCreate,
    request: Request,
    store: Store = Depends(get_store),
    service: WorkstationService = Depends(get_service),
):
    await require_project(project_id, store)
    media = await store.get_media(payload.media_id)
    if media is None or media.project_id != project_id:
        raise HTTPException(status_code=404, detail="Media not found for project")
    defaults = {
        "diarization": "diarization.pyannote_community_1",
        "separation": "separation.sam_audio",
        "cleanup": "cleanup.deepfilter",
    }
    component_id = payload.component_id or defaults[payload.kind]
    _manifest, catalog, _ownership = component_catalog(request.app.state.settings.model_manifest)
    component = catalog.get(component_id)
    expected_capability = {
        "diarization": "speaker_diarization",
        "separation": "text_guided_separation",
        "cleanup": "speech_enhancement",
    }[payload.kind]
    if component is None or expected_capability not in component.capabilities:
        raise HTTPException(
            status_code=422,
            detail=f"{component_id} does not provide {expected_capability}",
        )
    runtime_available = component_runtime_available(request.app.state.settings, component)
    if not runtime_available:
        raise HTTPException(
            status_code=422,
            detail=f"the {component.runtime} runtime is not installed",
        )
    if (
        component.requires_acceptance
        and component.terms_digest
        and not await store.has_license_acceptance(component_id, component.terms_digest)
    ):
        raise HTTPException(
            status_code=403,
            detail="accept the pinned model terms before using this assisted workflow",
        )
    return await service.enqueue(
        "assisted_preview",
        project_id,
        {**payload.model_dump(mode="json"), "component_id": component_id},
    )


@router.get("/projects/{project_id}/assisted-previews")
async def list_assisted_previews(project_id: str, store: Store = Depends(get_store)):
    await require_project(project_id, store)
    values = await store.list_assisted_previews(project_id)
    return [
        {
            "preview": preview,
            "decision": await store.latest_assisted_preview_decision(preview.id),
        }
        for preview in values
    ]


@router.post("/assisted-previews/{preview_id}/decision", status_code=status.HTTP_201_CREATED)
async def decide_assisted_preview(
    preview_id: str,
    payload: AssistedPreviewDecisionCreate,
    store: Store = Depends(get_store),
):
    preview = await store.get_assisted_preview(preview_id)
    if preview is None:
        raise HTTPException(status_code=404, detail="Assisted preview not found")
    return await store.decide_assisted_preview(
        AssistedPreviewDecision(preview_id=preview.id, **payload.model_dump())
    )


@router.get("/assisted-previews/{preview_id}/audio")
async def get_assisted_preview_audio(
    preview_id: str,
    request: Request,
    store: Store = Depends(get_store),
):
    preview = await store.get_assisted_preview(preview_id)
    if preview is None:
        raise HTTPException(status_code=404, detail="Assisted preview not found")
    path = ensure_within(request.app.state.settings.data_root, preview.preview_path)
    return FileResponse(path, media_type="audio/wav", filename=f"{preview.id}.wav")


@router.post("/projects/{project_id}/media", status_code=status.HTTP_202_ACCEPTED)
async def ingest_project_media(
    project_id: str,
    payload: MediaIngestRequest,
    store: Store = Depends(get_store),
    service: WorkstationService = Depends(get_service),
) -> Job:
    await require_project(project_id, store)
    return await service.enqueue("ingest", project_id, payload.model_dump(mode="json"))


@router.get("/projects/{project_id}/media")
async def list_project_media(project_id: str, store: Store = Depends(get_store)):
    await require_project(project_id, store)
    return await store.list_media(project_id)


@router.get("/media/{media_id}/audio")
async def get_media_audio(
    media_id: str,
    request: Request,
    store: Store = Depends(get_store),
):
    media = await store.get_media(media_id)
    if media is None:
        raise HTTPException(status_code=404, detail="Media not found")
    path = ensure_within(request.app.state.settings.data_root, media.analysis_audio_path)
    return FileResponse(path, media_type="audio/wav", filename=f"{media.id}.wav")


@router.get("/media/{media_id}/original")
async def get_original_media(
    media_id: str,
    request: Request,
    store: Store = Depends(get_store),
):
    media = await store.get_media(media_id)
    if media is None:
        raise HTTPException(status_code=404, detail="Media not found")
    path = ensure_within(request.app.state.settings.data_root, media.original_path)
    return FileResponse(path, filename=path.name)


@router.get("/media/{media_id}/channels/{channel_number}")
async def get_media_channel(
    media_id: str,
    channel_number: int,
    request: Request,
    store: Store = Depends(get_store),
):
    media = await store.get_media(media_id)
    if media is None:
        raise HTTPException(status_code=404, detail="Media not found")
    if channel_number < 1 or channel_number > len(media.channel_paths):
        raise HTTPException(status_code=404, detail="Media channel not found")
    path = ensure_within(
        request.app.state.settings.data_root, media.channel_paths[channel_number - 1]
    )
    return FileResponse(
        path,
        media_type="audio/wav",
        filename=f"{media.id}-channel-{channel_number}.wav",
    )


@router.post("/projects/{project_id}/segments", status_code=status.HTTP_201_CREATED)
async def create_segment(
    project_id: str,
    payload: SegmentCreate,
    store: Store = Depends(get_store),
    service: WorkstationService = Depends(get_service),
):
    project = await require_project(project_id, store)
    try:
        return await service.create_segment(project, payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/projects/{project_id}/segments")
async def list_segments(project_id: str, store: Store = Depends(get_store)):
    await require_project(project_id, store)
    return await store.list_segments(project_id)


@router.patch("/segments/{segment_id}")
async def update_segment(
    segment_id: str,
    payload: SegmentUpdate,
    store: Store = Depends(get_store),
    service: WorkstationService = Depends(get_service),
):
    segment = await require_segment(segment_id, store)
    return await service.update_segment_details(segment, payload)


@router.patch("/segments/{segment_id}/transcript")
async def update_transcript(
    segment_id: str,
    payload: TranscriptUpdate,
    store: Store = Depends(get_store),
    service: WorkstationService = Depends(get_service),
):
    segment = await require_segment(segment_id, store)
    return await service.update_transcript(segment, payload)


@router.patch("/segments/{segment_id}/performance")
async def update_performance(
    segment_id: str,
    payload: PerformanceUpdate,
    store: Store = Depends(get_store),
    service: WorkstationService = Depends(get_service),
):
    segment = await require_segment(segment_id, store)
    return await service.update_performance(
        segment,
        payload,
    )


async def enqueue_segment_action(
    segment_id: str,
    kind: str,
    payload: SegmentActionRequest,
    store: Store,
    service: WorkstationService,
) -> Job:
    segment = await require_segment(segment_id, store)
    effective = payload.model_copy(
        update={
            "expected_revision": payload.expected_revision or segment.revision,
        }
    )
    return await service.enqueue(kind, segment_id, effective.model_dump(mode="json"))


@router.post("/segments/{segment_id}/transcribe", status_code=status.HTTP_202_ACCEPTED)
async def transcribe_segment(
    segment_id: str,
    payload: SegmentActionRequest | None = None,
    store: Store = Depends(get_store),
    service: WorkstationService = Depends(get_service),
):
    return await enqueue_segment_action(
        segment_id, "transcribe", payload or SegmentActionRequest(), store, service
    )


@router.post("/segments/{segment_id}/analyze", status_code=status.HTTP_202_ACCEPTED)
async def analyze_segment(
    segment_id: str,
    payload: SegmentActionRequest | None = None,
    store: Store = Depends(get_store),
    service: WorkstationService = Depends(get_service),
):
    return await enqueue_segment_action(
        segment_id, "analyze", payload or SegmentActionRequest(), store, service
    )


@router.post("/segments/{segment_id}/translate", status_code=status.HTTP_202_ACCEPTED)
async def translate_segment(
    segment_id: str,
    payload: TranslationActionRequest | None = None,
    store: Store = Depends(get_store),
    service: WorkstationService = Depends(get_service),
):
    return await enqueue_segment_action(
        segment_id, "translate", payload or TranslationActionRequest(), store, service
    )


@router.patch("/segments/{segment_id}/translation")
async def update_translation(
    segment_id: str,
    payload: TranslationUpdate,
    store: Store = Depends(get_store),
    service: WorkstationService = Depends(get_service),
):
    segment = await require_segment(segment_id, store)
    return await service.update_translation_text(segment, payload)


@router.patch("/segments/{segment_id}/actor")
async def update_segment_actor(
    segment_id: str,
    payload: SegmentActorUpdate,
    store: Store = Depends(get_store),
    service: WorkstationService = Depends(get_service),
):
    segment = await require_segment(segment_id, store)
    try:
        return await service.update_segment_actor(
            segment,
            payload.target_actor_id,
            payload.actor_reference_id,
            payload.expected_revision,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/segments/{segment_id}/render", status_code=status.HTTP_202_ACCEPTED)
async def render_segment(
    segment_id: str,
    payload: RenderRequest,
    store: Store = Depends(get_store),
    service: WorkstationService = Depends(get_service),
):
    segment = await require_segment(segment_id, store)
    effective = payload.model_copy(
        update={"expected_revision": payload.expected_revision or segment.revision}
    )
    return await service.enqueue("render", segment_id, effective.model_dump(mode="json"))


@router.post("/segments/{segment_id}/align", status_code=status.HTTP_202_ACCEPTED)
async def align_segment(
    segment_id: str,
    render_id: str,
    store: Store = Depends(get_store),
    service: WorkstationService = Depends(get_service),
):
    await require_segment(segment_id, store)
    return await service.enqueue("align", segment_id, {"render_id": render_id})


@router.get("/segments/{segment_id}/renders")
async def list_renders(segment_id: str, store: Store = Depends(get_store)):
    await require_segment(segment_id, store)
    return await store.list_renders(segment_id)


@router.get("/segments/{segment_id}/artifacts")
async def get_segment_artifacts(
    segment_id: str,
    request: Request,
    store: Store = Depends(get_store),
):
    segment = await require_segment(segment_id, store)
    directory = ensure_within(
        request.app.state.settings.data_root,
        request.app.state.service.project_dir(segment.project_id) / "segments" / segment.id,
    )
    artifacts = {}
    for name in ("transcript", "performance", "translations", "alignment"):
        path = directory / f"{name}.json"
        artifacts[name] = read_json(path) if path.is_file() else None
    bundle_path = directory / "translation-bundle.json"
    artifacts["translation_bundle"] = read_json(bundle_path) if bundle_path.is_file() else None
    artifacts["provenance"] = [
        artifact.model_dump(mode="json")
        for artifact in await store.list_artifacts(entity_id=segment.id)
    ]
    return artifacts


@router.get("/renders/{render_id}/audio")
async def get_render_audio(
    render_id: str,
    request: Request,
    store: Store = Depends(get_store),
):
    render = await store.get_render(render_id)
    if render is None:
        raise HTTPException(status_code=404, detail="Render not found")
    path = ensure_within(request.app.state.settings.data_root, render.output_path)
    return FileResponse(path, media_type="audio/wav", filename=f"{render.id}.wav")


@router.get("/renders/{render_id}/qa")
async def get_render_qa(
    render_id: str,
    request: Request,
    store: Store = Depends(get_store),
):
    render = await store.get_render(render_id)
    if render is None:
        raise HTTPException(status_code=404, detail="Render not found")
    path = ensure_within(request.app.state.settings.data_root, render.qa_report_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Render QA report not found")
    return read_json(path)


@router.patch("/renders/{render_id}/rating")
async def rate_render(render_id: str, payload: RatingUpdate, store: Store = Depends(get_store)):
    try:
        return await store.rate_render(render_id, payload)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/renders/{render_id}/rating")
async def get_render_rating(render_id: str, store: Store = Depends(get_store)):
    if await store.get_render(render_id) is None:
        raise HTTPException(status_code=404, detail="Render not found")
    return await store.get_render_rating(render_id) or {}


@router.post("/renders/{render_id}/select")
async def select_render(render_id: str, store: Store = Depends(get_store)):
    render = await store.get_render(render_id)
    if render is None:
        raise HTTPException(status_code=404, detail="Render not found")
    segment = await require_segment(render.segment_id, store)
    if render.segment_revision != segment.revision:
        raise HTTPException(
            status_code=409,
            detail="Render belongs to an older segment revision and cannot be selected",
        )
    updated = segment.model_copy(update={"selected_render_id": render.id, "updated_at": utc_now()})
    await store.update_segment(updated)
    return {"selected_render_id": render.id, "segment_id": segment.id}


@router.post("/actors", status_code=status.HTTP_201_CREATED)
async def create_actor(payload: ActorCreate, service: WorkstationService = Depends(get_service)):
    return await service.create_actor(payload)


@router.get("/actors")
async def list_actors(store: Store = Depends(get_store)):
    return await store.list_actors()


@router.patch("/actors/{actor_id}/consent")
async def update_actor_consent(
    actor_id: str,
    payload: ActorConsentUpdate,
    store: Store = Depends(get_store),
    service: WorkstationService = Depends(get_service),
):
    actor = await store.get_actor(actor_id)
    if actor is None:
        raise HTTPException(status_code=404, detail="Actor not found")
    return await service.update_actor_consent(actor, payload)


@router.post("/actors/{actor_id}/references", status_code=status.HTTP_201_CREATED)
async def create_actor_reference(
    actor_id: str,
    payload: ReferenceCreate,
    store: Store = Depends(get_store),
    service: WorkstationService = Depends(get_service),
):
    actor = await store.get_actor(actor_id)
    if actor is None:
        raise HTTPException(status_code=404, detail="Actor not found")
    try:
        return await service.create_actor_reference(actor, payload)
    except (ValueError, PermissionError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/actors/{actor_id}/references")
async def list_actor_references(actor_id: str, store: Store = Depends(get_store)):
    if await store.get_actor(actor_id) is None:
        raise HTTPException(status_code=404, detail="Actor not found")
    return await store.list_references(actor_id)


@router.get("/references/{reference_id}/audio")
async def get_reference_audio(
    reference_id: str,
    request: Request,
    store: Store = Depends(get_store),
):
    reference = await store.get_reference(reference_id)
    if reference is None:
        raise HTTPException(status_code=404, detail="Reference not found")
    path = ensure_within(request.app.state.settings.data_root, reference.path)
    return FileResponse(path, media_type="audio/wav", filename=f"{reference.id}.wav")


@router.get("/jobs/{job_id}")
async def get_job(job_id: str, store: Store = Depends(get_store)):
    job = await store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.get("/jobs/{job_id}/lineage")
async def get_job_lineage(job_id: str, store: Store = Depends(get_store)):
    job = await store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job": job,
        "stage_runs": await store.list_stage_runs(job_id),
    }


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(
    job_id: str,
    store: Store = Depends(get_store),
    service: WorkstationService = Depends(get_service),
):
    job = await store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return await service.cancel_job(job)


@router.post("/projects/{project_id}/mix", status_code=status.HTTP_202_ACCEPTED)
async def mix_project(
    project_id: str,
    payload: MixRequest,
    store: Store = Depends(get_store),
    service: WorkstationService = Depends(get_service),
):
    await require_project(project_id, store)
    return await service.enqueue("mix", project_id, payload.model_dump(mode="json"))


@router.post("/projects/{project_id}/process-scene", status_code=status.HTTP_202_ACCEPTED)
async def process_scene(
    project_id: str,
    payload: SceneProcessRequest,
    store: Store = Depends(get_store),
    service: WorkstationService = Depends(get_service),
):
    await require_project(project_id, store)
    return await service.enqueue("scene", project_id, payload.model_dump(mode="json"))


@router.post("/projects/{project_id}/export", status_code=status.HTTP_202_ACCEPTED)
async def export_project(
    project_id: str,
    payload: ExportRequest,
    store: Store = Depends(get_store),
    service: WorkstationService = Depends(get_service),
):
    await require_project(project_id, store)
    return await service.enqueue("export", project_id, payload.model_dump(mode="json"))
