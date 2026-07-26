from __future__ import annotations

from pathlib import Path
from typing import Any

from apps.api.database.store import Store
from dubcore.models import Artifact, Job, StageRun
from dubcore.provenance import build_artifact

STAGE_INPUT_KINDS = {
    "transcribe": {"segment_audio"},
    "analyze": {"segment_audio", "transcript"},
    "translate": {"transcript", "performance"},
    "render": {"segment_audio", "transcript", "performance", "translation_bundle"},
    "align": {"render_audio", "transcript"},
    "mix": {"render_audio"},
    "export": {"mix_audio", "mix_receipt", "render_audio"},
    "assisted_preview": {"media_master", "media_analysis", "media_dialogue"},
}

KNOWN_STAGE_OUTPUTS = {
    "transcribe": ("transcript.json",),
    "analyze": ("performance.json",),
    "translate": ("translations.json", "translation-bundle.json"),
    "align": ("alignment.json",),
}

PROJECT_SCOPED_STAGES = {"ingest", "mix", "export", "scene", "assisted_preview"}


class JobArtifactRecorder:
    """Discover and persist immutable job outputs without coupling stage handlers."""

    def __init__(self, store: Store, data_root: Path) -> None:
        self.store = store
        self.data_root = data_root

    async def input_artifact_ids(self, job: Job) -> list[str]:
        relevant = STAGE_INPUT_KINDS.get(job.kind, set())
        if not relevant:
            return []
        scope_filter = (
            {"project_id": job.entity_id}
            if job.kind in PROJECT_SCOPED_STAGES
            else {"entity_id": job.entity_id}
        )
        artifacts = await self.store.list_artifacts(**scope_filter)
        matches = [
            artifact
            for artifact in artifacts
            if artifact.kind in relevant
            and (
                artifact.metadata.get("entity_id") == job.entity_id
                or artifact.metadata.get("project_id") == job.entity_id
            )
        ]
        latest: dict[tuple[str, str], Artifact] = {}
        for artifact in matches:
            key = (artifact.kind, str(artifact.metadata.get("entity_id", "")))
            previous = latest.get(key)
            if previous is None or artifact.created_at > previous.created_at:
                latest[key] = artifact
        return sorted(artifact.id for artifact in latest.values())

    async def record_result_artifacts(
        self,
        job: Job,
        result: dict[str, Any],
        stage_run: StageRun,
        *,
        project_id: str,
    ) -> list[Artifact]:
        existing = await self._existing_result_artifacts(result)
        if existing:
            return existing
        artifacts = []
        for label, path in self._artifact_paths(job, result, project_id).items():
            try:
                artifact = build_artifact(
                    path,
                    managed_root=self.data_root,
                    kind=self._artifact_kind(job.kind, label, path),
                    producer=f"job:{job.kind}",
                    parameters=dict(job.payload),
                    input_artifact_ids=stage_run.input_artifact_ids,
                    metadata={
                        "job_id": job.id,
                        "entity_id": job.entity_id,
                        "project_id": project_id,
                        "label": label,
                    },
                )
                artifacts.append(await self.store.create_artifact(artifact))
            except (FileNotFoundError, PermissionError):
                continue
        return artifacts

    async def _existing_result_artifacts(self, result: dict[str, Any]) -> list[Artifact]:
        identifiers = result.get("artifact_ids")
        if not isinstance(identifiers, list):
            return []
        artifacts = []
        for identifier in identifiers:
            if not isinstance(identifier, str):
                continue
            artifact = await self.store.get_artifact(identifier)
            if artifact is not None:
                artifacts.append(artifact)
        return artifacts

    def _artifact_paths(
        self,
        job: Job,
        result: dict[str, Any],
        project_id: str,
    ) -> dict[str, Path]:
        paths: dict[str, Path] = {}
        self._collect_paths(result, "", paths)
        segment_directory = (
            self._segment_dir(project_id, job.entity_id)
            if job.kind in KNOWN_STAGE_OUTPUTS
            else None
        )
        if segment_directory is not None:
            for name in KNOWN_STAGE_OUTPUTS[job.kind]:
                path = segment_directory / name
                if path.is_file():
                    paths[name] = path
        return paths

    @classmethod
    def _collect_paths(
        cls,
        value: Any,
        label: str,
        paths: dict[str, Path],
    ) -> None:
        if isinstance(value, dict):
            for key, nested in value.items():
                cls._collect_paths(nested, f"{label}.{key}" if label else str(key), paths)
            return
        if isinstance(value, list):
            for index, nested in enumerate(value):
                cls._collect_paths(nested, f"{label}.{index}", paths)
            return
        if not isinstance(value, str):
            return
        if not (label.endswith("path") or "_path" in label or label.endswith("paths")):
            return
        candidate = Path(value)
        if candidate.is_file():
            paths[label] = candidate

    def _segment_dir(self, project_id: str, segment_id: str) -> Path | None:
        candidate = self.data_root / project_id / "segments" / segment_id
        return candidate if candidate.is_dir() else None

    @staticmethod
    def _artifact_kind(job_kind: str, label: str, path: Path) -> str:
        lowered = f"{label} {path.name}".lower()
        for needle, kind in (
            ("translation-bundle", "translation_bundle"),
            ("translations", "translation_bundle"),
            ("transcript", "transcript"),
            ("performance", "performance"),
            ("alignment", "alignment"),
            ("qa", "qa_report"),
            ("receipt", "mix_receipt"),
            ("final.wav", "render_audio"),
            ("mix_48k", "mix_audio"),
            ("manifest", "export_manifest"),
            ("archive", "export_archive"),
            ("master_audio", "media_master"),
            ("analysis_audio", "media_analysis"),
            ("original", "media_original"),
        ):
            if needle in lowered:
                return kind
        if job_kind in {"transcribe", "analyze", "translate"} and path.suffix == ".wav":
            return "segment_audio"
        return f"{job_kind}_output"
