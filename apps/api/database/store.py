from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any, TypeVar

import aiosqlite
from pydantic import BaseModel

from dubcore.models import (
    Actor,
    ActorReference,
    Artifact,
    AssistedPreview,
    AssistedPreviewDecision,
    ComponentPromotion,
    ConsentGrant,
    GlossaryEntry,
    Job,
    JobCancelledError,
    JobStatus,
    LicenseAcceptance,
    MediaAsset,
    Project,
    RenderAttempt,
    RenderRatings,
    RoutePromotion,
    Segment,
    StageRun,
    StageRunStatus,
    StaleRevisionError,
    TranslationMemoryEntry,
    utc_now,
)

ModelT = TypeVar("ModelT", bound=BaseModel)

LATEST_SCHEMA_VERSION = 7
BEGIN_IMMEDIATE = "BEGIN IMMEDIATE"
SQLITE_BATCH_SIZE = 900

SCHEMA_V1 = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    data_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS media_assets (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    data_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS segments (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    data_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS segments_project_window ON segments(project_id, start_ms, end_ms);

CREATE TABLE IF NOT EXISTS actors (
    id TEXT PRIMARY KEY,
    data_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS actor_references (
    id TEXT PRIMARY KEY,
    actor_id TEXT NOT NULL REFERENCES actors(id) ON DELETE CASCADE,
    language TEXT NOT NULL,
    data_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS references_actor_language ON actor_references(actor_id, language);

CREATE TABLE IF NOT EXISTS render_attempts (
    id TEXT PRIMARY KEY,
    segment_id TEXT NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
    data_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS renders_segment_created ON render_attempts(segment_id, created_at);

CREATE TRIGGER IF NOT EXISTS render_attempts_immutable
BEFORE UPDATE OF data_json ON render_attempts
BEGIN
    SELECT RAISE(ABORT, 'render attempts are immutable');
END;

CREATE TABLE IF NOT EXISTS render_ratings (
    render_id TEXT PRIMARY KEY REFERENCES render_attempts(id) ON DELETE CASCADE,
    ratings_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    result_json TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_status_created ON jobs(status, created_at);
"""

MIGRATION_2 = """
ALTER TABLE jobs ADD COLUMN attempt_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE jobs ADD COLUMN started_at TEXT;
ALTER TABLE jobs ADD COLUMN heartbeat_at TEXT;
ALTER TABLE jobs ADD COLUMN cancel_requested INTEGER NOT NULL DEFAULT 0;

CREATE TABLE duration_observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    language TEXT NOT NULL,
    actor_id TEXT,
    text TEXT NOT NULL,
    characters INTEGER NOT NULL,
    speech_rate REAL NOT NULL,
    intensity REAL NOT NULL,
    duration_ms INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX duration_observations_lookup
ON duration_observations(language, actor_id, created_at);
"""

MIGRATION_3 = """
ALTER TABLE duration_observations ADD COLUMN render_id TEXT;
CREATE UNIQUE INDEX duration_observations_render
ON duration_observations(render_id) WHERE render_id IS NOT NULL;
"""

MIGRATION_4 = """
ALTER TABLE segments ADD COLUMN revision INTEGER NOT NULL DEFAULT 1;
UPDATE segments
SET revision = COALESCE(CAST(json_extract(data_json, '$.revision') AS INTEGER), 1);

CREATE TABLE artifacts (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    path TEXT NOT NULL,
    producer TEXT NOT NULL,
    parameters_hash TEXT NOT NULL,
    model_id TEXT,
    model_revision TEXT,
    data_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX artifacts_kind_created ON artifacts(kind, created_at);
CREATE INDEX artifacts_sha256 ON artifacts(sha256);

CREATE TABLE artifact_edges (
    parent_id TEXT NOT NULL REFERENCES artifacts(id) ON DELETE RESTRICT,
    child_id TEXT NOT NULL REFERENCES artifacts(id) ON DELETE CASCADE,
    relation TEXT NOT NULL DEFAULT 'input',
    PRIMARY KEY(parent_id, child_id, relation)
);
CREATE INDEX artifact_edges_child ON artifact_edges(child_id);

CREATE TRIGGER artifacts_immutable
BEFORE UPDATE ON artifacts
BEGIN
    SELECT RAISE(ABORT, 'artifacts are immutable');
END;

CREATE TABLE stage_runs (
    id TEXT PRIMARY KEY,
    job_id TEXT,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    data_json TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE INDEX stage_runs_job_started ON stage_runs(job_id, started_at);
CREATE INDEX stage_runs_stage_started ON stage_runs(stage, started_at);

CREATE TABLE consent_grants (
    id TEXT PRIMARY KEY,
    actor_id TEXT NOT NULL REFERENCES actors(id) ON DELETE RESTRICT,
    version INTEGER NOT NULL,
    granted INTEGER NOT NULL,
    data_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(actor_id, version)
);
CREATE INDEX consent_grants_actor_version ON consent_grants(actor_id, version);

CREATE TRIGGER consent_grants_immutable
BEFORE UPDATE ON consent_grants
BEGIN
    SELECT RAISE(ABORT, 'consent grants are immutable');
END;

CREATE TABLE license_acceptances (
    id TEXT PRIMARY KEY,
    component_id TEXT NOT NULL,
    terms_digest TEXT NOT NULL,
    data_json TEXT NOT NULL,
    accepted_at TEXT NOT NULL,
    UNIQUE(component_id, terms_digest)
);

CREATE TABLE route_promotions (
    id TEXT PRIMARY KEY,
    source_language TEXT NOT NULL,
    target_language TEXT NOT NULL,
    delivery_label TEXT NOT NULL,
    route TEXT NOT NULL,
    active INTEGER NOT NULL,
    data_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX active_route_promotion
ON route_promotions(source_language, target_language, delivery_label)
WHERE active = 1;
"""

MIGRATION_5 = """
CREATE TABLE glossary_entries (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    source_term TEXT NOT NULL,
    kind TEXT NOT NULL,
    data_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX glossary_project_created ON glossary_entries(project_id, created_at);

CREATE TRIGGER glossary_entries_immutable
BEFORE UPDATE ON glossary_entries
BEGIN
    SELECT RAISE(ABORT, 'glossary entries are immutable');
END;

CREATE TABLE translation_memory (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    source_text TEXT NOT NULL,
    data_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX translation_memory_project_created
ON translation_memory(project_id, created_at);

CREATE TRIGGER translation_memory_immutable
BEFORE UPDATE ON translation_memory
BEGIN
    SELECT RAISE(ABORT, 'translation memory entries are immutable');
END;

CREATE TABLE assisted_previews (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    media_id TEXT NOT NULL REFERENCES media_assets(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    data_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX assisted_previews_project_created
ON assisted_previews(project_id, created_at);

CREATE TRIGGER assisted_previews_immutable
BEFORE UPDATE ON assisted_previews
BEGIN
    SELECT RAISE(ABORT, 'assisted previews are immutable');
END;

CREATE TABLE assisted_preview_decisions (
    id TEXT PRIMARY KEY,
    preview_id TEXT NOT NULL REFERENCES assisted_previews(id) ON DELETE CASCADE,
    approved INTEGER NOT NULL,
    data_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX assisted_decisions_preview_created
ON assisted_preview_decisions(preview_id, created_at);

CREATE TRIGGER assisted_preview_decisions_immutable
BEFORE UPDATE ON assisted_preview_decisions
BEGIN
    SELECT RAISE(ABORT, 'assisted preview decisions are immutable');
END;
"""

MIGRATION_6 = """
CREATE TABLE component_promotions (
    id TEXT PRIMARY KEY,
    source_language TEXT NOT NULL,
    target_language TEXT NOT NULL,
    delivery_label TEXT NOT NULL,
    capability TEXT NOT NULL,
    component_id TEXT NOT NULL,
    active INTEGER NOT NULL,
    data_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX active_component_promotion
ON component_promotions(
    source_language, target_language, delivery_label, capability
)
WHERE active = 1;
CREATE INDEX component_promotions_cell
ON component_promotions(
    source_language, target_language, delivery_label, capability, created_at
);
"""

MIGRATION_7 = """
CREATE INDEX artifacts_entity_created
ON artifacts(json_extract(data_json, '$.metadata.entity_id'), created_at);
CREATE INDEX artifacts_project_created
ON artifacts(json_extract(data_json, '$.metadata.project_id'), created_at);
"""


def _json(model_or_value: BaseModel | dict[str, Any] | list[Any]) -> str:
    if isinstance(model_or_value, BaseModel):
        value = model_or_value.model_dump(mode="json")
    else:
        value = model_or_value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class Store:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    @asynccontextmanager
    async def connect(self):
        connection = await aiosqlite.connect(self.database_path, timeout=30)
        connection.row_factory = aiosqlite.Row
        await connection.execute("PRAGMA foreign_keys=ON")
        await connection.execute("PRAGMA busy_timeout=30000")
        try:
            yield connection
        finally:
            await connection.close()

    async def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        version = await self._schema_version()
        if 0 < version < LATEST_SCHEMA_VERSION:
            await self._backup_before_migration(version)
        async with self.connect() as connection:
            if version > LATEST_SCHEMA_VERSION:
                raise RuntimeError(
                    f"database schema {version} is newer than supported schema {LATEST_SCHEMA_VERSION}"
                )
            migrations = {
                0: SCHEMA_V1.replace("PRAGMA journal_mode=WAL;\n", "").replace(
                    "PRAGMA foreign_keys=ON;\n", ""
                ),
                1: MIGRATION_2,
                2: MIGRATION_3,
                3: MIGRATION_4,
                4: MIGRATION_5,
                5: MIGRATION_6,
                6: MIGRATION_7,
            }
            while version < LATEST_SCHEMA_VERSION:
                if version == 0:
                    await connection.execute("PRAGMA journal_mode=WAL")
                version = await self._apply_migration(
                    connection,
                    expected_version=version,
                    target_version=version + 1,
                    script=migrations[version],
                )
            cursor = await connection.execute("PRAGMA integrity_check")
            integrity = str((await cursor.fetchone())[0])
            if integrity != "ok":
                raise RuntimeError(f"database integrity check failed after migration: {integrity}")

    @staticmethod
    async def _apply_migration(
        connection: aiosqlite.Connection,
        *,
        expected_version: int,
        target_version: int,
        script: str,
    ) -> int:
        """Apply one schema step atomically and fence concurrent initializers."""

        await connection.execute(BEGIN_IMMEDIATE)
        try:
            cursor = await connection.execute("PRAGMA user_version")
            actual_version = int((await cursor.fetchone())[0])
            if actual_version != expected_version:
                await connection.rollback()
                return actual_version
            pending = ""
            for line in script.splitlines(keepends=True):
                pending += line
                if sqlite3.complete_statement(pending):
                    statement = pending.strip()
                    if statement:
                        await connection.execute(statement)
                    pending = ""
            if pending.strip():
                raise ValueError("migration contains an incomplete SQL statement")
            await connection.execute(f"PRAGMA user_version={target_version}")
            await connection.commit()
            return target_version
        except BaseException:
            await connection.rollback()
            raise

    async def _schema_version(self) -> int:
        if not self.database_path.is_file():
            return 0
        async with self.connect() as connection:
            cursor = await connection.execute("PRAGMA user_version")
            return int((await cursor.fetchone())[0])

    async def _backup_before_migration(self, version: int) -> None:
        destination = self.database_path.with_suffix(
            f"{self.database_path.suffix}.schema-v{version}.backup"
        )
        if destination.is_file():
            return
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        async with (
            aiosqlite.connect(self.database_path) as source,
            aiosqlite.connect(temporary) as backup,
        ):
            await source.backup(backup)
            cursor = await backup.execute("PRAGMA integrity_check")
            integrity = str((await cursor.fetchone())[0])
        if integrity != "ok":
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"refusing to migrate a corrupt database: {integrity}")
        temporary.replace(destination)

    async def _insert_model(
        self,
        table: str,
        model: BaseModel,
        extra_columns: dict[str, Any] | None = None,
        *,
        idempotent: bool = False,
    ) -> None:
        values = {"id": model.model_dump()["id"], "data_json": _json(model)}
        values.update(extra_columns or {})
        columns = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        async with self.connect() as connection:
            verb = "INSERT OR IGNORE" if idempotent else "INSERT"
            cursor = await connection.execute(
                f"{verb} INTO {table} ({columns}) VALUES ({placeholders})",
                tuple(values.values()),
            )
            if idempotent and cursor.rowcount == 0:
                existing = await connection.execute(
                    f"SELECT data_json FROM {table} WHERE id=?", (values["id"],)
                )
                row = await existing.fetchone()
                if row is None or json.loads(row["data_json"]) != json.loads(values["data_json"]):
                    raise ValueError(
                        f"{table} id already exists with different immutable data: {values['id']}"
                    )
            await connection.commit()

    async def _get_model(
        self, table: str, identifier: str, model_type: type[ModelT]
    ) -> ModelT | None:
        async with self.connect() as connection:
            cursor = await connection.execute(
                f"SELECT data_json FROM {table} WHERE id = ?",
                (identifier,),
            )
            row = await cursor.fetchone()
        return model_type.model_validate_json(row["data_json"]) if row else None

    async def _list_models(
        self,
        table: str,
        model_type: type[ModelT],
        *,
        where: str = "",
        parameters: Iterable[Any] = (),
        order_by: str = "created_at",
    ) -> list[ModelT]:
        query = f"SELECT data_json FROM {table}"
        if where:
            query += f" WHERE {where}"
        query += f" ORDER BY {order_by}"
        async with self.connect() as connection:
            cursor = await connection.execute(query, tuple(parameters))
            rows = await cursor.fetchall()
        return [model_type.model_validate_json(row["data_json"]) for row in rows]

    async def _get_models_by_ids(
        self,
        table: str,
        model_type: type[ModelT],
        identifiers: Iterable[str],
    ) -> dict[str, ModelT]:
        unique_ids = list(dict.fromkeys(identifiers))
        if not unique_ids:
            return {}
        models: dict[str, ModelT] = {}
        async with self.connect() as connection:
            for offset in range(0, len(unique_ids), SQLITE_BATCH_SIZE):
                batch = unique_ids[offset : offset + SQLITE_BATCH_SIZE]
                placeholders = ",".join("?" for _ in batch)
                cursor = await connection.execute(
                    f"SELECT id,data_json FROM {table} WHERE id IN ({placeholders})",
                    batch,
                )
                for row in await cursor.fetchall():
                    models[str(row["id"])] = model_type.model_validate_json(row["data_json"])
        return models

    async def _list_models_by_values(
        self,
        table: str,
        model_type: type[ModelT],
        *,
        column: str,
        values: Iterable[str],
    ) -> list[ModelT]:
        unique_values = list(dict.fromkeys(values))
        if not unique_values:
            return []
        models: list[ModelT] = []
        async with self.connect() as connection:
            for offset in range(0, len(unique_values), SQLITE_BATCH_SIZE):
                batch = unique_values[offset : offset + SQLITE_BATCH_SIZE]
                placeholders = ",".join("?" for _ in batch)
                cursor = await connection.execute(
                    f"SELECT data_json FROM {table} WHERE {column} IN ({placeholders})",
                    batch,
                )
                models.extend(
                    model_type.model_validate_json(row["data_json"])
                    for row in await cursor.fetchall()
                )
        return models

    async def create_project(self, project: Project) -> Project:
        await self._insert_model(
            "projects", project, {"created_at": project.created_at.isoformat()}
        )
        return project

    async def get_project(self, project_id: str) -> Project | None:
        return await self._get_model("projects", project_id, Project)

    async def list_projects(self) -> list[Project]:
        return await self._list_models("projects", Project)

    async def create_glossary_entry(self, entry: GlossaryEntry) -> GlossaryEntry:
        await self._insert_model(
            "glossary_entries",
            entry,
            {
                "project_id": entry.project_id,
                "source_term": entry.source_term,
                "kind": entry.kind,
                "created_at": entry.created_at.isoformat(),
            },
            idempotent=True,
        )
        return entry

    async def list_glossary_entries(self, project_id: str) -> list[GlossaryEntry]:
        return await self._list_models(
            "glossary_entries",
            GlossaryEntry,
            where="project_id=?",
            parameters=(project_id,),
        )

    async def create_translation_memory_entry(
        self, entry: TranslationMemoryEntry
    ) -> TranslationMemoryEntry:
        await self._insert_model(
            "translation_memory",
            entry,
            {
                "project_id": entry.project_id,
                "source_text": entry.source_text,
                "created_at": entry.created_at.isoformat(),
            },
            idempotent=True,
        )
        return entry

    async def list_translation_memory(self, project_id: str) -> list[TranslationMemoryEntry]:
        return await self._list_models(
            "translation_memory",
            TranslationMemoryEntry,
            where="project_id=?",
            parameters=(project_id,),
        )

    async def create_assisted_preview(self, preview: AssistedPreview) -> AssistedPreview:
        await self._insert_model(
            "assisted_previews",
            preview,
            {
                "project_id": preview.project_id,
                "media_id": preview.media_id,
                "kind": preview.kind,
                "created_at": preview.created_at.isoformat(),
            },
            idempotent=True,
        )
        return preview

    async def get_assisted_preview(self, preview_id: str) -> AssistedPreview | None:
        return await self._get_model("assisted_previews", preview_id, AssistedPreview)

    async def list_assisted_previews(self, project_id: str) -> list[AssistedPreview]:
        return await self._list_models(
            "assisted_previews",
            AssistedPreview,
            where="project_id=?",
            parameters=(project_id,),
        )

    async def decide_assisted_preview(
        self, decision: AssistedPreviewDecision
    ) -> AssistedPreviewDecision:
        if await self.get_assisted_preview(decision.preview_id) is None:
            raise LookupError(f"assisted preview not found: {decision.preview_id}")
        await self._insert_model(
            "assisted_preview_decisions",
            decision,
            {
                "preview_id": decision.preview_id,
                "approved": int(decision.approved),
                "created_at": decision.created_at.isoformat(),
            },
            idempotent=True,
        )
        return decision

    async def latest_assisted_preview_decision(
        self, preview_id: str
    ) -> AssistedPreviewDecision | None:
        values = await self._list_models(
            "assisted_preview_decisions",
            AssistedPreviewDecision,
            where="preview_id=?",
            parameters=(preview_id,),
        )
        return values[-1] if values else None

    async def create_media(self, media: MediaAsset) -> MediaAsset:
        await self._insert_model(
            "media_assets",
            media,
            {"project_id": media.project_id, "created_at": media.created_at.isoformat()},
            idempotent=True,
        )
        return media

    async def get_media(self, media_id: str) -> MediaAsset | None:
        return await self._get_model("media_assets", media_id, MediaAsset)

    async def list_media(self, project_id: str) -> list[MediaAsset]:
        return await self._list_models(
            "media_assets", MediaAsset, where="project_id = ?", parameters=(project_id,)
        )

    async def create_segment(self, segment: Segment) -> Segment:
        await self._insert_model(
            "segments",
            segment,
            {
                "project_id": segment.project_id,
                "start_ms": segment.start_ms,
                "end_ms": segment.end_ms,
                "revision": segment.revision,
                "updated_at": segment.updated_at.isoformat(),
            },
        )
        return segment

    async def get_segment(self, segment_id: str) -> Segment | None:
        return await self._get_model("segments", segment_id, Segment)

    async def list_segments(self, project_id: str) -> list[Segment]:
        return await self._list_models(
            "segments",
            Segment,
            where="project_id = ?",
            parameters=(project_id,),
            order_by="start_ms",
        )

    async def update_segment(
        self, segment: Segment, *, expected_revision: int | None = None
    ) -> Segment:
        where = "id=?"
        parameters: list[Any] = [
            _json(segment),
            segment.start_ms,
            segment.end_ms,
            segment.revision,
            segment.updated_at.isoformat(),
            segment.id,
        ]
        if expected_revision is not None:
            where += " AND revision=?"
            parameters.append(expected_revision)
        async with self.connect() as connection:
            cursor = await connection.execute(
                f"""
                UPDATE segments
                SET data_json=?, start_ms=?, end_ms=?, revision=?, updated_at=?
                WHERE {where}
                """,
                parameters,
            )
            if cursor.rowcount != 1:
                existing = await connection.execute(
                    "SELECT revision FROM segments WHERE id=?", (segment.id,)
                )
                row = await existing.fetchone()
                if row is None:
                    raise LookupError(f"segment not found: {segment.id}")
                raise StaleRevisionError(
                    f"stale segment revision: expected {expected_revision}, "
                    f"current {int(row['revision'])}"
                )
            await connection.commit()
        return segment

    async def create_actor(self, actor: Actor) -> Actor:
        await self._insert_model("actors", actor, {"created_at": actor.created_at.isoformat()})
        return actor

    async def create_actor_with_grant(self, actor: Actor, grant: ConsentGrant) -> Actor:
        if grant.actor_id != actor.id or actor.active_consent_grant_id != grant.id:
            raise ValueError("actor and active consent grant do not match")
        async with self.connect() as connection:
            await connection.execute(BEGIN_IMMEDIATE)
            await connection.execute(
                "INSERT INTO actors(id,data_json,created_at) VALUES(?,?,?)",
                (actor.id, _json(actor), actor.created_at.isoformat()),
            )
            await connection.execute(
                """
                INSERT INTO consent_grants(
                    id,actor_id,version,granted,data_json,created_at
                ) VALUES(?,?,?,?,?,?)
                """,
                (
                    grant.id,
                    grant.actor_id,
                    grant.version,
                    int(grant.granted and grant.revoked_at is None),
                    _json(grant),
                    grant.created_at.isoformat(),
                ),
            )
            await connection.commit()
        return actor

    async def get_actor(self, actor_id: str) -> Actor | None:
        return await self._get_model("actors", actor_id, Actor)

    async def get_actors(self, actor_ids: Iterable[str]) -> dict[str, Actor]:
        return await self._get_models_by_ids("actors", Actor, actor_ids)

    async def list_actors(self) -> list[Actor]:
        return await self._list_models("actors", Actor)

    async def update_actor(self, actor: Actor) -> Actor:
        async with self.connect() as connection:
            cursor = await connection.execute(
                "UPDATE actors SET data_json=? WHERE id=?", (_json(actor), actor.id)
            )
            if cursor.rowcount != 1:
                raise LookupError(f"actor not found: {actor.id}")
            await connection.commit()
        return actor

    async def update_actor_with_grant(self, actor: Actor, grant: ConsentGrant) -> Actor:
        if grant.actor_id != actor.id or actor.active_consent_grant_id != grant.id:
            raise ValueError("actor and active consent grant do not match")
        async with self.connect() as connection:
            await connection.execute(BEGIN_IMMEDIATE)
            cursor = await connection.execute("SELECT 1 FROM actors WHERE id=?", (actor.id,))
            if await cursor.fetchone() is None:
                await connection.rollback()
                raise LookupError(f"actor not found: {actor.id}")
            await connection.execute(
                """
                INSERT INTO consent_grants(
                    id,actor_id,version,granted,data_json,created_at
                ) VALUES(?,?,?,?,?,?)
                """,
                (
                    grant.id,
                    grant.actor_id,
                    grant.version,
                    int(grant.granted and grant.revoked_at is None),
                    _json(grant),
                    grant.created_at.isoformat(),
                ),
            )
            await connection.execute(
                "UPDATE actors SET data_json=? WHERE id=?", (_json(actor), actor.id)
            )
            await connection.commit()
        return actor

    async def create_reference(self, reference: ActorReference) -> ActorReference:
        await self._insert_model(
            "actor_references",
            reference,
            {
                "actor_id": reference.actor_id,
                "language": reference.language,
                "created_at": reference.created_at.isoformat(),
            },
        )
        return reference

    async def get_reference(self, reference_id: str) -> ActorReference | None:
        return await self._get_model("actor_references", reference_id, ActorReference)

    async def get_references(self, reference_ids: Iterable[str]) -> dict[str, ActorReference]:
        return await self._get_models_by_ids(
            "actor_references",
            ActorReference,
            reference_ids,
        )

    async def list_references(self, actor_id: str) -> list[ActorReference]:
        return await self._list_models(
            "actor_references",
            ActorReference,
            where="actor_id = ?",
            parameters=(actor_id,),
        )

    async def create_render(self, render: RenderAttempt) -> RenderAttempt:
        await self._insert_model(
            "render_attempts",
            render,
            {"segment_id": render.segment_id, "created_at": render.created_at.isoformat()},
            idempotent=True,
        )
        return render

    async def get_render(self, render_id: str) -> RenderAttempt | None:
        return await self._get_model("render_attempts", render_id, RenderAttempt)

    async def get_renders(self, render_ids: Iterable[str]) -> dict[str, RenderAttempt]:
        return await self._get_models_by_ids("render_attempts", RenderAttempt, render_ids)

    async def list_renders(self, segment_id: str) -> list[RenderAttempt]:
        return await self._list_models(
            "render_attempts",
            RenderAttempt,
            where="segment_id = ?",
            parameters=(segment_id,),
        )

    async def list_renders_for_segments(
        self,
        segment_ids: Iterable[str],
    ) -> list[RenderAttempt]:
        renders = await self._list_models_by_values(
            "render_attempts",
            RenderAttempt,
            column="segment_id",
            values=segment_ids,
        )
        return sorted(renders, key=lambda render: render.created_at)

    async def create_artifact(self, artifact: Artifact) -> Artifact:
        async with self.connect() as connection:
            await connection.execute(BEGIN_IMMEDIATE)
            cursor = await connection.execute(
                "SELECT data_json FROM artifacts WHERE id=?", (artifact.id,)
            )
            existing = await cursor.fetchone()
            serialized = _json(artifact)
            if existing is not None:
                stored = Artifact.model_validate_json(existing["data_json"])
                invariant_fields = (
                    "id",
                    "kind",
                    "sha256",
                    "path",
                    "producer",
                    "parameters_hash",
                    "model_id",
                    "model_revision",
                    "input_artifact_ids",
                    "failure",
                )
                if any(
                    getattr(stored, field) != getattr(artifact, field) for field in invariant_fields
                ):
                    await connection.rollback()
                    raise ValueError(
                        f"artifact id already exists with different immutable data: {artifact.id}"
                    )
                await connection.rollback()
                return stored
            await connection.execute(
                """
                INSERT INTO artifacts(
                    id,kind,sha256,path,producer,parameters_hash,model_id,model_revision,
                    data_json,created_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    artifact.id,
                    artifact.kind,
                    artifact.sha256,
                    str(artifact.path),
                    artifact.producer,
                    artifact.parameters_hash,
                    artifact.model_id,
                    artifact.model_revision,
                    serialized,
                    artifact.created_at.isoformat(),
                ),
            )
            for parent_id in artifact.input_artifact_ids:
                parent = await connection.execute(
                    "SELECT 1 FROM artifacts WHERE id=?", (parent_id,)
                )
                if await parent.fetchone() is None:
                    await connection.rollback()
                    raise LookupError(f"input artifact not found: {parent_id}")
                await connection.execute(
                    """
                    INSERT OR IGNORE INTO artifact_edges(parent_id,child_id,relation)
                    VALUES(?,?,'input')
                    """,
                    (parent_id, artifact.id),
                )
            await connection.commit()
        return artifact

    async def get_artifact(self, artifact_id: str) -> Artifact | None:
        return await self._get_model("artifacts", artifact_id, Artifact)

    async def list_artifacts(
        self,
        *,
        kind: str | None = None,
        producer: str | None = None,
        entity_id: str | None = None,
        project_id: str | None = None,
    ) -> list[Artifact]:
        clauses: list[str] = []
        parameters: list[str] = []
        if kind is not None:
            clauses.append("kind=?")
            parameters.append(kind)
        if producer is not None:
            clauses.append("producer=?")
            parameters.append(producer)
        if entity_id is not None:
            clauses.append("json_extract(data_json, '$.metadata.entity_id')=?")
            parameters.append(entity_id)
        if project_id is not None:
            clauses.append("json_extract(data_json, '$.metadata.project_id')=?")
            parameters.append(project_id)
        return await self._list_models(
            "artifacts",
            Artifact,
            where=" AND ".join(clauses),
            parameters=parameters,
        )

    async def artifact_lineage(self, artifact_id: str) -> dict[str, list[Artifact]]:
        artifact = await self.get_artifact(artifact_id)
        if artifact is None:
            raise LookupError(f"artifact not found: {artifact_id}")
        async with self.connect() as connection:
            parents_cursor = await connection.execute(
                """
                SELECT a.data_json FROM artifacts a
                JOIN artifact_edges e ON e.parent_id=a.id
                WHERE e.child_id=? ORDER BY a.created_at
                """,
                (artifact_id,),
            )
            children_cursor = await connection.execute(
                """
                SELECT a.data_json FROM artifacts a
                JOIN artifact_edges e ON e.child_id=a.id
                WHERE e.parent_id=? ORDER BY a.created_at
                """,
                (artifact_id,),
            )
            parents = await parents_cursor.fetchall()
            children = await children_cursor.fetchall()
        return {
            "parents": [Artifact.model_validate_json(row["data_json"]) for row in parents],
            "children": [Artifact.model_validate_json(row["data_json"]) for row in children],
        }

    async def create_stage_run(self, run: StageRun) -> StageRun:
        await self._insert_model(
            "stage_runs",
            run,
            {
                "job_id": run.job_id,
                "stage": run.stage,
                "status": run.status.value,
                "request_hash": run.request_hash,
                "started_at": run.started_at.isoformat(),
                "finished_at": run.finished_at.isoformat() if run.finished_at else None,
            },
            idempotent=True,
        )
        return run

    async def finish_stage_run(
        self,
        stage_run_id: str,
        status: StageRunStatus,
        *,
        output_artifact_ids: list[str] | None = None,
        metrics: dict[str, int | float | str | bool | None] | None = None,
        error: str | None = None,
    ) -> StageRun:
        if status is StageRunStatus.RUNNING:
            raise ValueError("stage run may only finish in a terminal state")
        run = await self._get_model("stage_runs", stage_run_id, StageRun)
        if run is None:
            raise LookupError(f"stage run not found: {stage_run_id}")
        if run.status is not StageRunStatus.RUNNING:
            return run
        finished = run.model_copy(
            update={
                "status": status,
                "output_artifact_ids": output_artifact_ids or [],
                "metrics": metrics or {},
                "error": error,
                "finished_at": utc_now(),
            }
        )
        async with self.connect() as connection:
            cursor = await connection.execute(
                """
                UPDATE stage_runs SET status=?,data_json=?,finished_at=?
                WHERE id=? AND status=?
                """,
                (
                    status.value,
                    _json(finished),
                    finished.finished_at.isoformat(),
                    stage_run_id,
                    StageRunStatus.RUNNING.value,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError("stage run changed while it was being finished")
            await connection.commit()
        return finished

    async def list_stage_runs(self, job_id: str) -> list[StageRun]:
        return await self._list_models(
            "stage_runs",
            StageRun,
            where="job_id=?",
            parameters=(job_id,),
            order_by="started_at",
        )

    async def list_stage_runs_for_jobs(self, job_ids: Iterable[str]) -> list[StageRun]:
        runs = await self._list_models_by_values(
            "stage_runs",
            StageRun,
            column="job_id",
            values=job_ids,
        )
        return sorted(runs, key=lambda run: run.started_at)

    async def create_consent_grant(self, grant: ConsentGrant) -> ConsentGrant:
        await self._insert_model(
            "consent_grants",
            grant,
            {
                "actor_id": grant.actor_id,
                "version": grant.version,
                "granted": int(grant.granted and grant.revoked_at is None),
                "created_at": grant.created_at.isoformat(),
            },
            idempotent=True,
        )
        return grant

    async def get_consent_grant(self, grant_id: str) -> ConsentGrant | None:
        return await self._get_model("consent_grants", grant_id, ConsentGrant)

    async def get_consent_grants(
        self,
        grant_ids: Iterable[str],
    ) -> dict[str, ConsentGrant]:
        return await self._get_models_by_ids("consent_grants", ConsentGrant, grant_ids)

    async def list_consent_grants(self, actor_id: str) -> list[ConsentGrant]:
        return await self._list_models(
            "consent_grants",
            ConsentGrant,
            where="actor_id=?",
            parameters=(actor_id,),
            order_by="version",
        )

    async def record_license_acceptance(self, acceptance: LicenseAcceptance) -> LicenseAcceptance:
        await self._insert_model(
            "license_acceptances",
            acceptance,
            {
                "component_id": acceptance.component_id,
                "terms_digest": acceptance.terms_digest,
                "accepted_at": acceptance.accepted_at.isoformat(),
            },
            idempotent=True,
        )
        return acceptance

    async def list_license_acceptances(self) -> list[LicenseAcceptance]:
        return await self._list_models(
            "license_acceptances",
            LicenseAcceptance,
            order_by="accepted_at",
        )

    async def has_license_acceptance(self, component_id: str, terms_digest: str) -> bool:
        async with self.connect() as connection:
            cursor = await connection.execute(
                """
                SELECT 1 FROM license_acceptances
                WHERE component_id=? AND terms_digest=?
                """,
                (component_id, terms_digest),
            )
            return await cursor.fetchone() is not None

    async def promote_route(self, promotion: RoutePromotion) -> RoutePromotion:
        async with self.connect() as connection:
            await connection.execute(BEGIN_IMMEDIATE)
            if promotion.active:
                await connection.execute(
                    """
                    UPDATE route_promotions SET active=0
                    WHERE source_language=? AND target_language=? AND delivery_label=? AND active=1
                    """,
                    (
                        promotion.source_language,
                        promotion.target_language,
                        promotion.delivery_label,
                    ),
                )
            await connection.execute(
                """
                INSERT INTO route_promotions(
                    id,source_language,target_language,delivery_label,route,active,data_json,created_at
                ) VALUES(?,?,?,?,?,?,?,?)
                """,
                (
                    promotion.id,
                    promotion.source_language,
                    promotion.target_language,
                    promotion.delivery_label,
                    promotion.route,
                    int(promotion.active),
                    _json(promotion),
                    promotion.created_at.isoformat(),
                ),
            )
            await connection.commit()
        return promotion

    async def list_route_promotions(self, *, active_only: bool = True) -> list[RoutePromotion]:
        query = "SELECT data_json,active FROM route_promotions"
        if active_only:
            query += " WHERE active=1"
        query += " ORDER BY created_at"
        async with self.connect() as connection:
            cursor = await connection.execute(query)
            rows = await cursor.fetchall()
        return [
            RoutePromotion.model_validate_json(row["data_json"]).model_copy(
                update={"active": bool(row["active"])}
            )
            for row in rows
        ]

    async def promote_component(self, promotion: ComponentPromotion) -> ComponentPromotion:
        async with self.connect() as connection:
            await connection.execute(BEGIN_IMMEDIATE)
            if promotion.active:
                await connection.execute(
                    """
                    UPDATE component_promotions SET active=0
                    WHERE source_language=? AND target_language=? AND delivery_label=?
                        AND capability=? AND active=1
                    """,
                    (
                        promotion.source_language,
                        promotion.target_language,
                        promotion.delivery_label,
                        promotion.capability,
                    ),
                )
            await connection.execute(
                """
                INSERT INTO component_promotions(
                    id,source_language,target_language,delivery_label,capability,
                    component_id,active,data_json,created_at
                ) VALUES(?,?,?,?,?,?,?,?,?)
                """,
                (
                    promotion.id,
                    promotion.source_language,
                    promotion.target_language,
                    promotion.delivery_label,
                    promotion.capability,
                    promotion.component_id,
                    int(promotion.active),
                    _json(promotion),
                    promotion.created_at.isoformat(),
                ),
            )
            await connection.commit()
        return promotion

    async def list_component_promotions(
        self, *, active_only: bool = True
    ) -> list[ComponentPromotion]:
        query = "SELECT data_json,active FROM component_promotions"
        if active_only:
            query += " WHERE active=1"
        query += " ORDER BY created_at"
        async with self.connect() as connection:
            cursor = await connection.execute(query)
            rows = await cursor.fetchall()
        return [
            ComponentPromotion.model_validate_json(row["data_json"]).model_copy(
                update={"active": bool(row["active"])}
            )
            for row in rows
        ]

    async def rate_render(self, render_id: str, ratings: RenderRatings) -> RenderRatings:
        now = utc_now().isoformat()
        async with self.connect() as connection:
            exists = await connection.execute_fetchall(
                "SELECT 1 FROM render_attempts WHERE id=?", (render_id,)
            )
            if not exists:
                raise LookupError(f"render not found: {render_id}")
            await connection.execute(
                """
                INSERT INTO render_ratings(render_id, ratings_json, updated_at) VALUES(?,?,?)
                ON CONFLICT(render_id) DO UPDATE SET ratings_json=excluded.ratings_json, updated_at=excluded.updated_at
                """,
                (render_id, _json(ratings), now),
            )
            await connection.commit()
        return ratings

    async def get_render_rating(self, render_id: str) -> RenderRatings | None:
        async with self.connect() as connection:
            cursor = await connection.execute(
                "SELECT ratings_json FROM render_ratings WHERE render_id=?", (render_id,)
            )
            row = await cursor.fetchone()
        return RenderRatings.model_validate_json(row["ratings_json"]) if row else None

    async def list_render_ratings(self, render_ids: Iterable[str]) -> dict[str, RenderRatings]:
        identifiers = list(render_ids)
        if not identifiers:
            return {}
        placeholders = ",".join("?" for _ in identifiers)
        async with self.connect() as connection:
            cursor = await connection.execute(
                f"SELECT render_id,ratings_json FROM render_ratings "
                f"WHERE render_id IN ({placeholders})",
                identifiers,
            )
            rows = await cursor.fetchall()
        return {
            str(row["render_id"]): RenderRatings.model_validate_json(row["ratings_json"])
            for row in rows
        }

    async def enqueue(self, job: Job) -> Job:
        async with self.connect() as connection:
            await self._insert_job(connection, job)
            await connection.commit()
        return job

    async def enqueue_unique(self, job: Job, *, max_queued_jobs: int) -> Job:
        """Atomically deduplicate active work and enforce queue backpressure."""

        payload_json = _json(job.payload)
        async with self.connect() as connection:
            await connection.execute(BEGIN_IMMEDIATE)
            cursor = await connection.execute(
                """
                SELECT * FROM jobs
                WHERE kind=? AND entity_id=? AND payload_json=?
                    AND (status=? OR status LIKE 'RUNNING_%')
                ORDER BY created_at LIMIT 1
                """,
                (job.kind, job.entity_id, payload_json, JobStatus.QUEUED.value),
            )
            existing = await cursor.fetchone()
            if existing is not None:
                await connection.rollback()
                return self._job_from_row(existing)
            cursor = await connection.execute(
                "SELECT COUNT(*) FROM jobs WHERE status=?", (JobStatus.QUEUED.value,)
            )
            queued = int((await cursor.fetchone())[0])
            if queued >= max_queued_jobs:
                await connection.rollback()
                raise ValueError("job queue is full; wait for existing work to finish")
            await self._insert_job(connection, job)
            await connection.commit()
        return job

    @staticmethod
    async def _insert_job(connection: aiosqlite.Connection, job: Job) -> None:
        await connection.execute(
            """
            INSERT INTO jobs(
                id,kind,entity_id,status,payload_json,result_json,error,created_at,updated_at,
                attempt_count,started_at,heartbeat_at,cancel_requested
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                job.id,
                job.kind,
                job.entity_id,
                job.status.value,
                _json(job.payload),
                _json(job.result) if job.result is not None else None,
                job.error,
                job.created_at.isoformat(),
                job.updated_at.isoformat(),
                job.attempt_count,
                job.started_at.isoformat() if job.started_at else None,
                job.heartbeat_at.isoformat() if job.heartbeat_at else None,
                int(job.cancel_requested),
            ),
        )

    async def get_job(self, job_id: str) -> Job | None:
        async with self.connect() as connection:
            cursor = await connection.execute("SELECT * FROM jobs WHERE id=?", (job_id,))
            row = await cursor.fetchone()
        return self._job_from_row(row) if row else None

    async def claim_next_job(
        self, *, lease_timeout_seconds: float = 60, max_attempts: int = 2
    ) -> Job | None:
        running_by_kind = {
            "ingest": JobStatus.RUNNING_INGEST,
            "transcribe": JobStatus.RUNNING_ASR,
            "translate": JobStatus.RUNNING_TRANSLATION,
            "analyze": JobStatus.RUNNING_ANALYSIS,
            "render": JobStatus.RUNNING_TTS,
            "align": JobStatus.RUNNING_QA,
            "mix": JobStatus.RUNNING_MIX,
            "export": JobStatus.RUNNING_EXPORT,
            "scene": JobStatus.RUNNING_ASR,
            "assisted_preview": JobStatus.RUNNING_ANALYSIS,
        }
        async with self.connect() as connection:
            await connection.execute(BEGIN_IMMEDIATE)
            active_cursor = await connection.execute(
                "SELECT * FROM jobs WHERE status LIKE 'RUNNING_%' ORDER BY updated_at LIMIT 1"
            )
            active = await active_cursor.fetchone()
            if active is not None:
                lease_value = active["heartbeat_at"] or active["updated_at"]
                lease_expired = utc_now() - timedelta(seconds=lease_timeout_seconds)
                if lease_value >= lease_expired.isoformat():
                    await connection.rollback()
                    return None
                if bool(active["cancel_requested"]):
                    await connection.execute(
                        """
                        UPDATE jobs SET status=?,error=?,updated_at=?,heartbeat_at=NULL
                        WHERE id=? AND status LIKE 'RUNNING_%'
                        """,
                        (
                            JobStatus.CANCELLED.value,
                            "cancelled by user before worker lease expired",
                            utc_now().isoformat(),
                            active["id"],
                        ),
                    )
                elif int(active["attempt_count"]) >= max_attempts:
                    await connection.execute(
                        """
                        UPDATE jobs SET status=?,error=?,updated_at=?,heartbeat_at=NULL
                        WHERE id=? AND status LIKE 'RUNNING_%'
                        """,
                        (
                            JobStatus.FAILED.value,
                            "worker lease expired; retry limit reached",
                            utc_now().isoformat(),
                            active["id"],
                        ),
                    )
                else:
                    await connection.execute(
                        """
                        UPDATE jobs SET status=?,error=?,updated_at=?,heartbeat_at=NULL,
                            cancel_requested=0
                        WHERE id=? AND status LIKE 'RUNNING_%'
                        """,
                        (
                            JobStatus.QUEUED.value,
                            "requeued after an expired worker lease",
                            utc_now().isoformat(),
                            active["id"],
                        ),
                    )
            cursor = await connection.execute(
                "SELECT * FROM jobs WHERE status=? ORDER BY created_at LIMIT 1",
                (JobStatus.QUEUED.value,),
            )
            row = await cursor.fetchone()
            if row is None:
                await connection.rollback()
                return None
            status = running_by_kind.get(row["kind"], JobStatus.RUNNING_QA)
            updated_at = utc_now().isoformat()
            await connection.execute(
                """
                UPDATE jobs SET status=?,updated_at=?,started_at=?,heartbeat_at=?,
                    attempt_count=attempt_count+1,error=NULL
                WHERE id=? AND status=?
                """,
                (
                    status.value,
                    updated_at,
                    updated_at,
                    updated_at,
                    row["id"],
                    JobStatus.QUEUED.value,
                ),
            )
            await connection.commit()
        return self._job_from_row(
            {
                **dict(row),
                "status": status.value,
                "updated_at": updated_at,
                "started_at": updated_at,
                "heartbeat_at": updated_at,
                "attempt_count": int(row["attempt_count"]) + 1,
                "error": None,
            }
        )

    async def finish_job(
        self,
        job_id: str,
        status: JobStatus,
        *,
        result: dict[str, Any] | None = None,
        error: str | None = None,
        expected_attempt_count: int | None = None,
    ) -> bool:
        if status not in {JobStatus.COMPLETE, JobStatus.FAILED, JobStatus.CANCELLED}:
            raise ValueError("job may only finish in a terminal state")
        where = "id=?"
        parameters: list[Any] = [
            status.value,
            _json(result) if result is not None else None,
            error,
            utc_now().isoformat(),
            job_id,
        ]
        if expected_attempt_count is not None:
            where += " AND attempt_count=? AND status LIKE 'RUNNING_%'"
            parameters.append(expected_attempt_count)
        async with self.connect() as connection:
            cursor = await connection.execute(
                f"""
                UPDATE jobs SET status=?,result_json=?,error=?,updated_at=?,heartbeat_at=NULL
                WHERE {where}
                """,
                parameters,
            )
            await connection.commit()
        return cursor.rowcount == 1

    async def set_job_status(
        self,
        job_id: str,
        status: JobStatus,
        *,
        expected_attempt_count: int | None = None,
    ) -> None:
        if status in {JobStatus.QUEUED, JobStatus.COMPLETE, JobStatus.FAILED, JobStatus.CANCELLED}:
            raise ValueError("use enqueue or finish_job for queue and terminal states")
        attempt_clause = " AND attempt_count=?" if expected_attempt_count is not None else ""
        parameters: list[Any] = [
            status.value,
            utc_now().isoformat(),
            utc_now().isoformat(),
            job_id,
            JobStatus.COMPLETE.value,
            JobStatus.FAILED.value,
            JobStatus.CANCELLED.value,
        ]
        if expected_attempt_count is not None:
            parameters.append(expected_attempt_count)
        async with self.connect() as connection:
            cursor = await connection.execute(
                f"""
                UPDATE jobs SET status=?,updated_at=?,heartbeat_at=?
                WHERE id=? AND cancel_requested=0 AND status NOT IN (?,?,?)
                    {attempt_clause}
                """,
                parameters,
            )
            if cursor.rowcount != 1:
                if await self._cancel_requested(connection, job_id):
                    raise JobCancelledError("job cancellation requested")
                raise LookupError(f"active job not found: {job_id}")
            await connection.commit()

    @staticmethod
    async def _cancel_requested(connection: aiosqlite.Connection, job_id: str) -> bool:
        cursor = await connection.execute("SELECT cancel_requested FROM jobs WHERE id=?", (job_id,))
        row = await cursor.fetchone()
        return bool(row and row[0])

    async def is_cancel_requested(self, job_id: str) -> bool:
        async with self.connect() as connection:
            return await self._cancel_requested(connection, job_id)

    async def request_job_cancellation(self, job_id: str) -> Job:
        async with self.connect() as connection:
            await connection.execute(BEGIN_IMMEDIATE)
            cursor = await connection.execute("SELECT * FROM jobs WHERE id=?", (job_id,))
            row = await cursor.fetchone()
            if row is None:
                await connection.rollback()
                raise LookupError(f"job not found: {job_id}")
            if row["status"] == JobStatus.QUEUED.value:
                await connection.execute(
                    """
                    UPDATE jobs SET status=?,cancel_requested=1,error=?,updated_at=? WHERE id=?
                    """,
                    (
                        JobStatus.CANCELLED.value,
                        "cancelled by user",
                        utc_now().isoformat(),
                        job_id,
                    ),
                )
            elif str(row["status"]).startswith("RUNNING_"):
                await connection.execute(
                    "UPDATE jobs SET cancel_requested=1,updated_at=? WHERE id=?",
                    (utc_now().isoformat(), job_id),
                )
            await connection.commit()
        cancelled = await self.get_job(job_id)
        if cancelled is None:
            raise LookupError(f"job not found: {job_id}")
        return cancelled

    async def heartbeat_job(
        self, job_id: str, *, expected_attempt_count: int | None = None
    ) -> bool:
        now = utc_now().isoformat()
        attempt_clause = " AND attempt_count=?" if expected_attempt_count is not None else ""
        parameters: list[Any] = [now, now, job_id]
        if expected_attempt_count is not None:
            parameters.append(expected_attempt_count)
        async with self.connect() as connection:
            cursor = await connection.execute(
                f"""
                UPDATE jobs SET heartbeat_at=?,updated_at=?
                WHERE id=? AND status LIKE 'RUNNING_%'
                    {attempt_clause}
                """,
                parameters,
            )
            await connection.commit()
        return cursor.rowcount == 1

    async def count_queued_jobs(self) -> int:
        async with self.connect() as connection:
            cursor = await connection.execute(
                "SELECT COUNT(*) FROM jobs WHERE status=?", (JobStatus.QUEUED.value,)
            )
            row = await cursor.fetchone()
        return int(row[0])

    async def job_counts(self) -> dict[str, int]:
        async with self.connect() as connection:
            cursor = await connection.execute(
                "SELECT status,COUNT(*) AS count FROM jobs GROUP BY status"
            )
            rows = await cursor.fetchall()
        return {str(row["status"]): int(row["count"]) for row in rows}

    async def ping(self) -> bool:
        async with self.connect() as connection:
            cursor = await connection.execute("SELECT 1")
            row = await cursor.fetchone()
        return bool(row and row[0] == 1)

    async def find_active_job(
        self, kind: str, entity_id: str, payload: dict[str, Any]
    ) -> Job | None:
        async with self.connect() as connection:
            cursor = await connection.execute(
                """
                SELECT * FROM jobs
                WHERE kind=? AND entity_id=? AND payload_json=?
                    AND (status=? OR status LIKE 'RUNNING_%')
                ORDER BY created_at LIMIT 1
                """,
                (kind, entity_id, _json(payload), JobStatus.QUEUED.value),
            )
            row = await cursor.fetchone()
        return self._job_from_row(row) if row else None

    async def record_duration_observation(
        self,
        *,
        language: str,
        actor_id: str | None,
        text: str,
        speech_rate: float,
        intensity: float,
        duration_ms: int,
        render_id: str,
    ) -> None:
        async with self.connect() as connection:
            await connection.execute(
                """
                INSERT OR IGNORE INTO duration_observations(
                    language,actor_id,text,characters,speech_rate,intensity,duration_ms,created_at,
                    render_id
                ) VALUES(?,?,?,?,?,?,?,?,?)
                """,
                (
                    language,
                    actor_id,
                    text,
                    len(text.replace(" ", "")),
                    speech_rate,
                    intensity,
                    duration_ms,
                    utc_now().isoformat(),
                    render_id,
                ),
            )
            await connection.commit()

    async def list_duration_observations(
        self, language: str, actor_id: str | None
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM duration_observations WHERE language=?"
        parameters: list[Any] = [language]
        if actor_id is not None:
            query += " AND actor_id=?"
            parameters.append(actor_id)
        query += " ORDER BY created_at"
        async with self.connect() as connection:
            cursor = await connection.execute(query, parameters)
            rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _job_from_row(row: Any) -> Job:
        keys = set(row.keys()) if hasattr(row, "keys") else set(row)
        return Job.model_validate(
            {
                "id": row["id"],
                "kind": row["kind"],
                "entity_id": row["entity_id"],
                "status": row["status"],
                "payload": json.loads(row["payload_json"]),
                "result": json.loads(row["result_json"]) if row["result_json"] else None,
                "error": row["error"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "attempt_count": row["attempt_count"] if "attempt_count" in keys else 0,
                "started_at": row["started_at"] if "started_at" in keys else None,
                "heartbeat_at": row["heartbeat_at"] if "heartbeat_at" in keys else None,
                "cancel_requested": bool(row["cancel_requested"])
                if "cancel_requested" in keys
                else False,
            }
        )
