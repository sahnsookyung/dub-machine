from __future__ import annotations

from pathlib import Path

import pytest

from apps.api.jobs.handlers import JobHandlers
from dubcore.models import (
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
