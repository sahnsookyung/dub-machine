from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

import apps.api.jobs.handlers as handlers_module
from apps.api.jobs.handlers import JobHandlers
from dubcore.models import (
    Job,
    MediaAsset,
    MediaProbe,
    RenderAttempt,
    Segment,
    TranslationCandidate,
)
from dubcore.storage import file_sha256


def test_mix_receipt_rejects_selection_or_pan_changes(tmp_path: Path) -> None:
    media_path = tmp_path / "source.wav"
    background = tmp_path / "background.wav"
    mixed = tmp_path / "mix.wav"
    render_path = tmp_path / "render.wav"
    for path, content in (
        (media_path, "media"),
        (background, "background"),
        (mixed, "mix"),
        (render_path, "render"),
    ):
        path.write_text(content, encoding="utf-8")
    media = MediaAsset(
        id="media_1",
        project_id="project_1",
        original_path=media_path,
        master_audio_path=background,
        analysis_audio_path=background,
        dialogue_source="downmix",
        probe=MediaProbe(
            duration_ms=1000,
            audio_stream_index=0,
            sample_rate=48000,
            channels=2,
            channel_layout="stereo",
            video_frame_rate=None,
            format_name="wav",
        ),
    )
    segment = Segment(
        id="segment_1",
        project_id="project_1",
        media_id=media.id,
        start_ms=0,
        end_ms=1000,
        source_language="ko",
        target_language="en",
        target_duration_ms=1000,
        dialogue_pan=-0.25,
    )
    render = RenderAttempt(
        id="render_1",
        segment_id=segment.id,
        route="demo",
        models={},
        seed=1,
        translation_candidate=TranslationCandidate(
            text="Stay", register="neutral", estimated_duration_ms=1000
        ),
        performance_instruction="Stay",
        actor_reference_id="reference_1",
        actor_reference_path=tmp_path / "reference.wav",
        raw_duration_ms=1000,
        final_duration_ms=1000,
        round_trip_asr=None,
        qa_report_path=tmp_path / "qa.json",
        output_path=render_path,
        watermark_present=False,
    )
    receipt = {
        "project_id": "project_1",
        "media_id": media.id,
        "media_sha256": file_sha256(media_path),
        "background": {
            "path": str(background),
            "sha256": file_sha256(background),
        },
        "output_path": str(mixed),
        "output_sha256": file_sha256(mixed),
        "placements": [
            {
                "segment_id": segment.id,
                "segment_revision": segment.revision,
                "render_id": render.id,
                "render_sha256": file_sha256(render_path),
                "start_ms": segment.start_ms,
                "gain_db": 0,
                "pan": segment.dialogue_pan,
            }
        ],
    }

    JobHandlers._validate_mix_receipt(
        receipt,
        project_id="project_1",
        media=media,
        selected=[(segment, render)],
        mixed=mixed,
    )
    moved = segment.model_copy(update={"dialogue_pan": 0.5})
    with pytest.raises(ValueError, match="selection or placement changed"):
        JobHandlers._validate_mix_receipt(
            receipt,
            project_id="project_1",
            media=media,
            selected=[(moved, render)],
            mixed=mixed,
        )

    invalid_receipts: list[tuple[dict[str, object], str]] = []
    for key, value, message in (
        ("project_id", "other", "different project media"),
        ("media_sha256", "0" * 64, "source media changed"),
        ("output_path", "/different/mix.wav", "output path"),
        ("output_sha256", "0" * 64, "mixed audio changed"),
        ("background", None, "no background provenance"),
        ("placements", None, "no render placements"),
    ):
        invalid = deepcopy(receipt)
        invalid[key] = value
        invalid_receipts.append((invalid, message))
    missing_background = deepcopy(receipt)
    missing_background["background"] = {
        "path": str(tmp_path / "missing.wav"),
        "sha256": "0" * 64,
    }
    invalid_receipts.append((missing_background, "mix background changed"))

    for invalid, message in invalid_receipts:
        with pytest.raises(ValueError, match=message):
            JobHandlers._validate_mix_receipt(
                invalid,
                project_id="project_1",
                media=media,
                selected=[(segment, render)],
                mixed=mixed,
            )

    JobHandlers._validate_expected_revision(
        Job(kind="render", entity_id=segment.id),
        segment,
    )
    JobHandlers._validate_expected_revision(
        Job(
            kind="render",
            entity_id=segment.id,
            payload={"expected_revision": segment.revision},
        ),
        segment,
    )
    with pytest.raises(ValueError, match="segment changed"):
        JobHandlers._validate_expected_revision(
            Job(
                kind="render",
                entity_id=segment.id,
                payload={"expected_revision": segment.revision + 1},
            ),
            segment,
        )


def test_job_handler_close_deduplicates_dependencies_and_closes_aux_worker() -> None:
    calls: list[str] = []

    class Dependency:
        def close(self) -> None:
            calls.append("dependency")

    class Worker:
        def close(self) -> None:
            calls.append("worker")

    dependency = Dependency()
    handler = JobHandlers.__new__(JobHandlers)
    handler._dependency_cache = {
        ("project", "manifest", "first"): dependency,
        ("project", "manifest", "second"): dependency,
    }
    handler._loudness_cache = OrderedDict({"hash": {"integrated_lufs": -20.0}})
    handler._active_aux_worker = Worker()

    handler.close()

    assert calls == ["dependency", "worker"]
    assert handler._dependency_cache == {}
    assert handler._loudness_cache == {}
    assert handler._active_aux_worker is None


@pytest.mark.asyncio
async def test_job_handler_loudness_cache_reuses_content_and_evicts_oldest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[Path] = []
    monkeypatch.setattr(handlers_module, "LOUDNESS_CACHE_SIZE", 2)
    monkeypatch.setattr(
        handlers_module,
        "measure_loudness",
        lambda path, **_kwargs: calls.append(path) or {"integrated_lufs": -20.0},
    )
    handler = JobHandlers.__new__(JobHandlers)
    handler.settings = SimpleNamespace(ffmpeg="ffmpeg")
    handler._loudness_cache = OrderedDict()
    first = tmp_path / "first.wav"

    measured = await handler._measure_loudness_cached(first, content_sha256="1" * 64)
    cached = await handler._measure_loudness_cached(first, content_sha256="1" * 64)
    await handler._measure_loudness_cached(
        tmp_path / "second.wav",
        content_sha256="2" * 64,
    )
    await handler._measure_loudness_cached(
        tmp_path / "third.wav",
        content_sha256="3" * 64,
    )

    assert measured == cached == {"integrated_lufs": -20.0}
    assert calls == [first, tmp_path / "second.wav", tmp_path / "third.wav"]
    assert list(handler._loudness_cache) == ["2" * 64, "3" * 64]


@pytest.mark.asyncio
async def test_render_actor_batch_rejects_a_grant_for_another_actor() -> None:
    actor = SimpleNamespace(id="actor_1")
    reference = SimpleNamespace(id="reference_1", actor_id=actor.id)
    render = SimpleNamespace(
        id="render_1",
        actor_reference_id=reference.id,
        consent_grant_id="grant_1",
    )

    class Store:
        grant_actor_id = actor.id

        async def get_references(self, _identifiers):
            return {reference.id: reference}

        async def get_actors(self, _identifiers):
            return {actor.id: actor}

        async def get_consent_grants(self, _identifiers):
            return {
                render.consent_grant_id: SimpleNamespace(
                    actor_id=self.grant_actor_id,
                )
            }

    store = Store()
    handler = JobHandlers.__new__(JobHandlers)
    handler.store = store

    assert await handler._require_render_actors([render]) == {render.id: actor}
    store.grant_actor_id = "actor_2"
    with pytest.raises(PermissionError, match="consent snapshot"):
        await handler._require_render_actors([render])
