from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import aiosqlite
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from apps.api.database.store import Store
from apps.api.main import create_app
from dubcore.config import Settings
from dubcore.models import Actor, ActorConsent, ConsentGrant, StageRun, StageRunStatus
from dubcore.provenance import build_artifact, canonical_json_hash


def test_secure_runtime_defaults_and_exact_local_origins(tmp_path: Path) -> None:
    settings = Settings(
        data_root=tmp_path / "data",
        database_path=tmp_path / "data" / "app.sqlite3",
        model_manifest=Path("models/manifest.lock.json"),
    )
    settings.prepare()
    assert settings.require_api_token is True
    assert settings.api_token is not None
    assert len(settings.api_token) >= 32

    with pytest.raises(ValidationError, match="loopback"):
        Settings(api_host="0.0.0.0")
    with pytest.raises(ValidationError, match="exact loopback"):
        Settings(cors_origins="https://attacker.example")
    with pytest.raises(ValidationError, match="exact loopback"):
        Settings(cors_origins="*")


def test_cors_preflight_precedes_bearer_authentication(tmp_path: Path) -> None:
    settings = Settings(
        data_root=tmp_path / "data",
        database_path=tmp_path / "data" / "app.sqlite3",
        model_manifest=Path("models/manifest.lock.json").resolve(),
        require_api_token=True,
        api_token="launch-secret",
    )
    preflight_headers = {
        "Origin": "tauri://localhost",
        "Access-Control-Request-Method": "GET",
        "Access-Control-Request-Headers": "authorization",
    }
    with TestClient(create_app(settings, start_worker=False)) as client:
        response = client.options("/api/health", headers=preflight_headers)
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == "tauri://localhost"
        assert "Authorization" in response.headers["access-control-allow-headers"]

        rejected = client.options(
            "/api/health",
            headers={**preflight_headers, "Origin": "https://attacker.example"},
        )
        assert rejected.status_code == 400
        assert "access-control-allow-origin" not in rejected.headers


def test_token_stale_revision_and_input_roots(tmp_path: Path) -> None:
    settings = Settings(
        data_root=tmp_path / "data",
        database_path=tmp_path / "data" / "app.sqlite3",
        model_manifest=Path("models/manifest.lock.json").resolve(),
        require_api_token=True,
        api_token="launch-secret",
        allowed_input_roots=str(tmp_path),
    )
    headers = {"Authorization": "Bearer launch-secret"}
    with TestClient(create_app(settings, start_worker=False)) as client:
        assert client.get("/api/health").status_code == 401
        assert client.get("/api/health", headers=headers).status_code == 200
        project = client.post(
            "/api/projects",
            headers=headers,
            json={"name": "Secure", "source_language": "ko", "target_language": "en"},
        ).json()
        segment = client.post(
            f"/api/projects/{project['id']}/segments",
            headers=headers,
            json={"start_ms": 0, "end_ms": 1000},
        ).json()
        updated = client.patch(
            f"/api/segments/{segment['id']}",
            headers=headers,
            json={"start_ms": 10, "expected_revision": 1},
        )
        assert updated.status_code == 200
        stale = client.patch(
            f"/api/segments/{segment['id']}",
            headers=headers,
            json={"end_ms": 900, "expected_revision": 1},
        )
        assert stale.status_code == 409
        assert stale.json()["detail"]["code"] == "stale_revision"

        actor = client.post(
            "/api/actors",
            headers=headers,
            json={
                "name": "Actor",
                "consent_granted": True,
                "consent_granted_by": "Actor",
                "consent_granted_at": "2026-01-01T00:00:00Z",
                "permitted_uses": ["voice_synthesis"],
            },
        ).json()
        forbidden = client.post(
            f"/api/actors/{actor['id']}/references",
            headers=headers,
            json={
                "source_path": "/etc/hosts",
                "language": "en",
                "styles": ["neutral"],
                "transcript": {"text": "reference", "language": "en"},
            },
        )
        assert forbidden.status_code == 422
        assert "allowed roots" in forbidden.text
    assert not (settings.data_root / ".api-token").exists()


@pytest.mark.asyncio
async def test_artifact_dag_stage_runs_and_consent_are_immutable(tmp_path: Path) -> None:
    store = Store(tmp_path / "app.sqlite3")
    await store.initialize()
    actor = Actor(
        name="Actor",
        consent=ActorConsent(
            granted=True,
            granted_by="Actor",
            granted_at=datetime(2026, 1, 1, tzinfo=UTC),
            permitted_uses=["voice_synthesis"],
        ),
    )
    grant = ConsentGrant(
        actor_id=actor.id,
        version=1,
        **actor.consent.model_dump(),
    )
    actor = actor.model_copy(update={"active_consent_grant_id": grant.id})
    await store.create_actor_with_grant(actor, grant)

    source_path = tmp_path / "source.bin"
    source_path.write_bytes(b"source")
    source = await store.create_artifact(
        build_artifact(
            source_path,
            managed_root=tmp_path,
            kind="source",
            producer="test",
        )
    )
    output_path = tmp_path / "output.bin"
    output_path.write_bytes(b"output")
    output = await store.create_artifact(
        build_artifact(
            output_path,
            managed_root=tmp_path,
            kind="output",
            producer="test",
            input_artifact_ids=[source.id],
        )
    )
    lineage = await store.artifact_lineage(output.id)
    assert [artifact.id for artifact in lineage["parents"]] == [source.id]

    run = await store.create_stage_run(
        StageRun(stage="render", request_hash=canonical_json_hash({"seed": 1}))
    )
    finished = await store.finish_stage_run(
        run.id,
        StageRunStatus.COMPLETE,
        output_artifact_ids=[output.id],
        metrics={"duration_ms": 42},
    )
    assert finished.status == StageRunStatus.COMPLETE
    assert finished.metrics == {"duration_ms": 42}

    async with aiosqlite.connect(store.database_path) as connection:
        with pytest.raises(aiosqlite.IntegrityError, match="immutable"):
            await connection.execute("UPDATE artifacts SET data_json='{}' WHERE id=?", (output.id,))
        with pytest.raises(aiosqlite.IntegrityError, match="immutable"):
            await connection.execute(
                "UPDATE consent_grants SET data_json='{}' WHERE id=?", (grant.id,)
            )
