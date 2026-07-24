from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import pytest

import apps.api.jobs.handlers as handlers_module
from apps.api.database.store import Store
from apps.api.schemas import ProjectCreate
from apps.api.services import WorkstationService
from dubcore.config import Settings
from dubcore.models import (
    Job,
    LicenseAcceptance,
    Segment,
    Transcript,
    TranslationBundle,
    TranslationCandidate,
)
from dubcore.worker_protocol import WorkerResponse


@pytest.mark.asyncio
async def test_terms_gated_translation_packs(tmp_path: Path, monkeypatch) -> None:
    runtime = tmp_path / "python"
    runtime.touch()
    settings = Settings(
        data_root=tmp_path / "data",
        database_path=tmp_path / "data" / "db.sqlite3",
        model_manifest=Path("models/manifest.lock.json").resolve(),
        model_backend="demo",
        require_api_token=False,
        translategemma_python=runtime,
        comet_python=runtime,
    )
    settings.prepare()
    store = Store(settings.database_path)
    await store.initialize()
    service = WorkstationService(settings, store)
    project = await service.create_project(
        ProjectCreate(name="Project", source_language="ko", target_language="en")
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
    transcript = Transcript(text="기다려", language="ko")
    job = Job(
        kind="translate",
        entity_id=segment.id,
        payload={"literal_pack": "translategemma", "quality_pack": "licensed"},
    )
    bundle = TranslationBundle(
        literal_translation="Wait.",
        candidates=[
            TranslationCandidate(text="Wait.", register="neutral", estimated_duration_ms=1000),
            TranslationCandidate(
                text="Wait for me.", register="neutral", estimated_duration_ms=1100
            ),
        ],
    )

    literal_digest = "f41d1046eb89fed845ae6086cf7db20e415a8a40ca1dc0e174708c85c64f5a58"
    comet_digest = "a33c5cf1e9c07deb54fe4b177c021ebfdedd6a0839cf82b34f98f4511203603d"
    with pytest.raises(PermissionError, match="TranslateGemma terms"):
        await service.jobs._translategemma_literal(job, segment, transcript)
    await store.record_license_acceptance(
        LicenseAcceptance(
            component_id="translation.translategemma_12b",
            license_id="gemma",
            terms_digest=literal_digest,
            accepted_by="reviewer",
        )
    )
    with pytest.raises(PermissionError, match=r"evaluation\.cometkiwi"):
        await service.jobs._apply_licensed_translation_evaluation(job, segment, transcript, bundle)
    await store.record_license_acceptance(
        LicenseAcceptance(
            component_id="evaluation.cometkiwi",
            license_id="CC-BY-NC-SA-4.0",
            terms_digest=comet_digest,
            accepted_by="reviewer",
        )
    )

    class Worker:
        results: ClassVar[dict[str, dict[str, object]]] = {
            "literal_translate": {"literal_translation": " Wait for me. "},
            "translation_evaluate": {"scores": [1.2, -0.2]},
        }

        def __init__(self, *_args, **_kwargs):
            pass

        def run(self, request):
            return WorkerResponse(
                request_id=request.request_id,
                ok=True,
                result=self.results[request.stage],
            )

        def close(self):
            pass

    monkeypatch.setattr(handlers_module, "SubprocessWorker", Worker)
    literal, model_id = await service.jobs._translategemma_literal(job, segment, transcript)
    assert literal == "Wait for me."
    assert model_id.startswith("translation.translategemma_12b@")

    assert (
        await service.jobs._apply_licensed_translation_evaluation(
            job.model_copy(update={"payload": {"quality_pack": "core"}}),
            segment,
            transcript,
            bundle,
        )
        == bundle
    )
    with pytest.raises(ValueError, match="unsupported translation"):
        await service.jobs._apply_licensed_translation_evaluation(
            job.model_copy(update={"payload": {"quality_pack": "unknown"}}),
            segment,
            transcript,
            bundle,
        )
    evaluated = await service.jobs._apply_licensed_translation_evaluation(
        job, segment, transcript, bundle
    )
    assert [item.score for item in evaluated.evaluations] == [1.0, 0.0]
    assert (
        await service.jobs._apply_licensed_translation_evaluation(
            job, segment, transcript, evaluated
        )
        == evaluated
    )

    Worker.results["translation_evaluate"] = {"scores": [0.5]}
    with pytest.raises(ValueError, match="invalid score vector"):
        await service.jobs._apply_licensed_translation_evaluation(job, segment, transcript, bundle)
    Worker.results["literal_translate"] = {"literal_translation": ""}
    with pytest.raises(ValueError, match="no literal translation"):
        await service.jobs._translategemma_literal(job, segment, transcript)
    service.close()
