from __future__ import annotations

from pathlib import Path

import pytest

from dubcore.audio import duration_ms
from dubcore.media import ingest_media
from dubcore.mixing import DialoguePlacement, mix_dialogue


@pytest.mark.requires_ffmpeg
def test_ingest_creates_master_analysis_and_channel_previews(audio_factory, tmp_path: Path) -> None:
    source = audio_factory("stereo.wav", duration_seconds=2, sample_rate=44100, channels=2)
    asset = ingest_media(source, tmp_path / "project", "project_1")
    assert asset.original_path.is_file()
    assert asset.master_audio_path.is_file()
    assert asset.analysis_audio_path.is_file()
    assert len(asset.channel_paths) == 2
    assert asset.probe.sample_rate == 44100

    second = ingest_media(source, tmp_path / "project", "project_1")
    assert second.id != asset.id
    assert second.master_audio_path.parent != asset.master_audio_path.parent
    assert asset.master_audio_path.is_file()
    assert second.master_audio_path.is_file()


@pytest.mark.requires_ffmpeg
def test_ingest_retry_reuses_fixed_id_and_preserves_uploaded_dialogue_source(
    audio_factory, tmp_path: Path
) -> None:
    source = audio_factory("source.wav", duration_seconds=2, channels=2)
    stem = audio_factory("dialogue.wav", duration_seconds=2)
    first = ingest_media(
        source,
        tmp_path / "project",
        "project_1",
        dialogue_source="stem",
        manual_dialogue_path=stem,
        media_id="media_job_1",
    )
    second = ingest_media(
        source,
        tmp_path / "project",
        "project_1",
        dialogue_source="stem",
        manual_dialogue_path=stem,
        media_id="media_job_1",
    )

    assert second == first
    assert first.dialogue_source_path
    assert first.dialogue_source_path.is_file()
    assert first.dialogue_source_path.read_bytes() == stem.read_bytes()


@pytest.mark.requires_ffmpeg
def test_mix_places_dialogue_and_preserves_background_duration(
    audio_factory, tmp_path: Path
) -> None:
    background = audio_factory("background.wav", duration_seconds=4, sample_rate=48000, channels=2)
    dialogue = audio_factory("dialogue.wav", duration_seconds=1, sample_rate=24000)
    output = tmp_path / "mix.wav"
    report = mix_dialogue(
        background,
        [DialoguePlacement(dialogue, 1000)],
        output,
    )
    assert output.is_file()
    assert abs(duration_ms(output) - 4000) <= 5
    assert report["dialogue_count"] == 1
    assert report["best_effort_without_me"] is False
