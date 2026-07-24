from __future__ import annotations

import os
import tempfile
import zipfile
from collections.abc import Iterable
from pathlib import Path

from dubcore.models import Actor, Project, RenderAttempt, RenderRatings, Segment
from dubcore.storage import atomic_write_json, atomic_write_text, file_sha256


def _srt_timestamp(milliseconds: int) -> str:
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def write_srt(segments: Iterable[Segment], destination: Path) -> None:
    lines: list[str] = []
    translated = [segment for segment in segments if segment.target_text.strip()]
    for index, segment in enumerate(sorted(translated, key=lambda item: item.start_ms), start=1):
        lines.extend(
            [
                str(index),
                f"{_srt_timestamp(segment.start_ms)} --> {_srt_timestamp(segment.end_ms)}",
                segment.target_text,
                "",
            ]
        )
    atomic_write_text(destination, "\n".join(lines))


def write_render_manifest(
    destination: Path,
    project: Project,
    segments: list[Segment],
    renders: list[RenderAttempt],
    actors: list[Actor],
    model_manifest: dict[str, object],
    *,
    media_rights_statement: str,
    failed_segments: list[dict[str, str]] | None = None,
    selected_render_ids: list[str] | None = None,
    ratings: dict[str, RenderRatings] | None = None,
    mix_receipt: dict[str, object] | None = None,
    consent_snapshots: list[dict[str, object]] | None = None,
    license_acceptances: list[dict[str, object]] | None = None,
    artifacts: list[dict[str, object]] | None = None,
    stage_runs: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    segment_ids = {segment.id for segment in segments}
    selected_ids = set(selected_render_ids or [])
    render_hashes: dict[str, str | None] = {}
    render_errors: dict[str, str] = {}
    for render in renders:
        if render.segment_id not in segment_ids:
            raise ValueError(f"render {render.id} does not belong to the exported project")
        if not render.output_path.is_file():
            if render.id in selected_ids:
                raise ValueError(f"selected render output is unavailable: {render.id}")
            render_hashes[render.id] = None
            render_errors[render.id] = "output unavailable"
            continue
        actual_hash = file_sha256(render.output_path)
        render_hashes[render.id] = actual_hash
        if render.output_sha256 is not None and render.output_sha256 != actual_hash:
            if render.id in selected_ids:
                raise ValueError(f"render output integrity check failed: {render.id}")
            render_errors[render.id] = "output integrity check failed"
    payload = {
        "schema_version": 2,
        "project": project.model_dump(mode="json"),
        "models": model_manifest,
        "media_rights_statement": media_rights_statement,
        "voice_consents": [actor.model_dump(mode="json") for actor in actors],
        "consent_snapshots": consent_snapshots or [],
        "model_license_acceptances": license_acceptances or [],
        "segments": [segment.model_dump(mode="json") for segment in segments],
        "renders": [
            {
                **render.model_dump(mode="json"),
                "sha256": render_hashes[render.id],
                "artifact_error": render_errors.get(render.id),
                "ratings": (ratings or {}).get(render.id).model_dump(mode="json")
                if (ratings or {}).get(render.id)
                else None,
            }
            for render in renders
        ],
        "selected_render_ids": selected_render_ids or [],
        "mix_receipt": mix_receipt,
        "artifact_dag": artifacts or [],
        "stage_runs": stage_runs or [],
        "c2pa": {
            "signed": False,
            "reason": "No C2PA signing credential was configured; this manifest is the provenance sidecar.",
        },
        "synthetic_audio_watermarked": any(render.watermark_present for render in renders),
        "failed_segments": failed_segments or [],
    }
    atomic_write_json(destination, payload)
    return payload


def create_reproducible_archive(project_dir: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        excluded = {destination.resolve(), temporary.resolve()}
        with zipfile.ZipFile(
            temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
        ) as archive:
            for path in sorted(
                candidate
                for candidate in project_dir.rglob("*")
                if candidate.is_file() and candidate.resolve() not in excluded
            ):
                relative = path.relative_to(project_dir).as_posix()
                info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                archive.writestr(info, path.read_bytes())
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
