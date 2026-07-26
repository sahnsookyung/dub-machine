from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from dubcore.export import create_reproducible_archive, write_render_manifest, write_srt
from dubcore.models import (
    Project,
    RenderAttempt,
    RenderRatings,
    Segment,
    TranslationCandidate,
)
from dubcore.storage import file_sha256


def _segment(project_id: str, *, target_text: str = "Wait.") -> Segment:
    return Segment(
        id="segment_1",
        project_id=project_id,
        start_ms=1_234,
        end_ms=63_456,
        source_language="ko",
        target_language="en",
        target_text=target_text,
        target_duration_ms=62_222,
    )


def _render(segment: Segment, output: Path) -> RenderAttempt:
    return RenderAttempt(
        id="render_1",
        segment_id=segment.id,
        route="demo",
        models={},
        seed=1,
        translation_candidate=TranslationCandidate(
            text="Wait.",
            register="neutral",
            estimated_duration_ms=1000,
        ),
        performance_instruction="Wait.",
        actor_reference_id="reference_1",
        actor_reference_path=output.parent / "reference.wav",
        raw_duration_ms=1000,
        final_duration_ms=1000,
        round_trip_asr=None,
        qa_report_path=output.parent / "qa.json",
        output_path=output,
        watermark_present=True,
    )


def test_srt_omits_empty_targets_and_formats_long_timestamps(tmp_path: Path) -> None:
    project = Project(name="Project", source_language="ko", target_language="en")
    translated = _segment(project.id)
    empty = _segment(project.id, target_text="").model_copy(
        update={"id": "segment_2", "start_ms": 0, "end_ms": 1000, "target_duration_ms": 1000}
    )
    destination = tmp_path / "subtitles.srt"

    write_srt([translated, empty], destination)

    content = destination.read_text(encoding="utf-8")
    assert "00:00:01,234 --> 00:01:03,456" in content
    assert "Wait." in content
    assert "segment_2" not in content


def test_render_manifest_records_missing_and_verified_outputs(tmp_path: Path) -> None:
    project = Project(name="Project", source_language="ko", target_language="en")
    segment = _segment(project.id)
    output = tmp_path / "render.wav"
    output.write_bytes(b"render")
    render = _render(segment, output).model_copy(update={"output_sha256": file_sha256(output)})
    missing = _render(segment, tmp_path / "missing.wav").model_copy(update={"id": "render_2"})
    destination = tmp_path / "manifest.json"

    payload = write_render_manifest(
        destination,
        project,
        [segment],
        [render, missing],
        [],
        {"schema_version": 2},
        media_rights_statement="Licensed input.",
        ratings={"render_1": RenderRatings(meaning=5)},
    )

    assert payload["renders"][0]["sha256"] == file_sha256(output)
    assert payload["renders"][0]["ratings"]["meaning"] == 5
    assert payload["renders"][1]["artifact_error"] == "output unavailable"
    assert payload["synthetic_audio_watermarked"] is True
    assert destination.is_file()


def test_render_manifest_rejects_foreign_selected_or_modified_output(tmp_path: Path) -> None:
    project = Project(name="Project", source_language="ko", target_language="en")
    segment = _segment(project.id)
    output = tmp_path / "render.wav"
    output.write_bytes(b"changed")
    render = _render(segment, output).model_copy(update={"output_sha256": "0" * 64})
    destination = tmp_path / "manifest.json"

    with pytest.raises(ValueError, match="integrity"):
        write_render_manifest(
            destination,
            project,
            [segment],
            [render],
            [],
            {},
            media_rights_statement="Licensed input.",
            selected_render_ids=[render.id],
        )

    foreign = render.model_copy(update={"segment_id": "other"})
    with pytest.raises(ValueError, match="does not belong"):
        write_render_manifest(
            destination,
            project,
            [segment],
            [foreign],
            [],
            {},
            media_rights_statement="Licensed input.",
        )

    missing = render.model_copy(update={"output_path": tmp_path / "missing.wav"})
    with pytest.raises(ValueError, match="unavailable"):
        write_render_manifest(
            destination,
            project,
            [segment],
            [missing],
            [],
            {},
            media_rights_statement="Licensed input.",
            selected_render_ids=[missing.id],
        )


def test_reproducible_archive_excludes_itself_and_cleans_failed_temporary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    (project_dir / "a.txt").write_text("a", encoding="utf-8")
    nested = project_dir / "nested"
    nested.mkdir()
    (nested / "b.txt").write_text("b", encoding="utf-8")
    destination = project_dir / "export.zip"

    create_reproducible_archive(project_dir, destination)
    first = destination.read_bytes()
    create_reproducible_archive(project_dir, destination)
    assert destination.read_bytes() == first
    with zipfile.ZipFile(destination) as archive:
        assert archive.namelist() == ["a.txt", "nested/b.txt"]
        assert all(item.date_time == (1980, 1, 1, 0, 0, 0) for item in archive.infolist())

    def fail_replace(_source: Path, _destination: Path) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr("dubcore.export.os.replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        create_reproducible_archive(project_dir, tmp_path / "failed.zip")
    assert not list(tmp_path.glob(".failed.zip.*.tmp"))
