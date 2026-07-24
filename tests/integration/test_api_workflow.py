from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from apps.api.main import create_app
from dubcore.config import Settings
from dubcore.storage import read_json


def _wait(client: TestClient, job_id: str) -> dict:
    job = _wait_terminal(client, job_id)
    assert job["status"] == "COMPLETE", job
    return job


def _wait_terminal(client: TestClient, job_id: str) -> dict:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in {"COMPLETE", "FAILED", "CANCELLED"}:
            return job
        time.sleep(0.05)
    raise AssertionError(f"job did not finish: {job_id}")


def test_complete_api_workflow(audio_factory, tmp_path: Path) -> None:
    source = audio_factory(
        "source.wav", duration_seconds=3, sample_rate=48000, channels=2, pause=None
    )
    actor_audio = audio_factory(
        "actor.wav", duration_seconds=6, sample_rate=24000, frequency=230, pause=None
    )
    replacement_source = audio_factory(
        "replacement.wav",
        duration_seconds=3,
        sample_rate=48000,
        frequency=310,
        channels=2,
        pause=None,
    )
    settings = Settings(
        data_root=tmp_path / "data",
        database_path=tmp_path / "data" / "app.sqlite3",
        model_manifest=Path("models/manifest.lock.json").resolve(),
        model_backend="demo",
        require_api_token=False,
        job_poll_seconds=0.05,
        allowed_input_roots=str(tmp_path),
    )
    with TestClient(create_app(settings)) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["checks"]["database"]
        project = client.post(
            "/api/projects",
            json={"name": "Scene 12", "source_language": "ko", "target_language": "en"},
        ).json()
        assert client.get("/api/projects").json()[0]["id"] == project["id"]
        assert client.get(f"/api/projects/{project['id']}").json()["name"] == "Scene 12"
        assert client.get("/api/capabilities").json()["manifest_schema"] == 2
        assert client.get("/api/model-packs/licenses").json() == []
        ingest = client.post(
            f"/api/projects/{project['id']}/media",
            json={"source_path": str(source), "dialogue_source": "downmix"},
        )
        assert ingest.status_code == 202
        _wait(client, ingest.json()["id"])
        media = client.get(f"/api/projects/{project['id']}/media").json()[0]
        assert (
            client.post("/api/path-authorizations", json={"path": str(source)}).json()["scope"]
            == "exact_file"
        )
        assert client.get(f"/api/media/{media['id']}/audio").status_code == 200
        assert client.get(f"/api/media/{media['id']}/original").status_code == 200
        assert client.get(f"/api/media/{media['id']}/channels/1").status_code == 200
        assert client.get(f"/api/media/{media['id']}/channels/3").status_code == 404

        actor = client.post(
            "/api/actors",
            json={
                "name": "Anna",
                "consent_granted": True,
                "consent_granted_by": "Anna",
                "consent_granted_at": "2026-07-23T00:00:00Z",
                "permitted_uses": ["voice_synthesis"],
            },
        ).json()
        assert client.get("/api/actors").json()[0]["id"] == actor["id"]
        reference_response = client.post(
            f"/api/actors/{actor['id']}/references",
            json={
                "source_path": str(actor_audio),
                "language": "en",
                "styles": ["neutral"],
                "transcript": {"text": "This is my reference voice", "language": "en", "words": []},
            },
        )
        assert reference_response.status_code == 201, reference_response.text
        reference = reference_response.json()
        assert (
            client.get(f"/api/actors/{actor['id']}/references").json()[0]["id"] == reference["id"]
        )
        assert client.get(f"/api/references/{reference['id']}/audio").status_code == 200

        segment_response = client.post(
            f"/api/projects/{project['id']}/segments",
            json={
                "start_ms": 250,
                "end_ms": 2250,
                "source_text": "기다려",
                "target_text": "Wait for me.",
                "target_actor_id": actor["id"],
            },
        )
        assert segment_response.status_code == 201, segment_response.text
        segment = segment_response.json()
        assert segment["media_id"] == media["id"]
        assert (
            client.get(f"/api/projects/{project['id']}/segments").json()[0]["id"] == segment["id"]
        )
        glossary = client.post(
            f"/api/projects/{project['id']}/glossary",
            json={"source_term": "기다려", "target_term": "wait", "kind": "required"},
        )
        assert glossary.status_code == 201
        assert client.get(f"/api/projects/{project['id']}/glossary").json()[0]["kind"] == "required"
        memory = client.post(
            f"/api/projects/{project['id']}/translation-memory",
            json={
                "source_text": "기다려",
                "target_text": "Wait.",
                "register": "urgent",
                "approved_by": "reviewer",
                "source_segment_id": segment["id"],
            },
        )
        assert memory.status_code == 201
        assert (
            client.get(f"/api/projects/{project['id']}/translation-memory").json()[0]["register"]
            == "urgent"
        )

        boundary = client.patch(
            f"/api/segments/{segment['id']}", json={"start_ms": 300, "end_ms": 2300}
        )
        assert boundary.status_code == 200, boundary.text
        segment = boundary.json()
        assert segment["revision"] == 2

        scene_job = client.post(
            f"/api/projects/{project['id']}/process-scene",
            json={"steps": ["transcribe", "analyze"]},
        ).json()
        scene_result = _wait(client, scene_job["id"])["result"]
        assert scene_result["completed_segments"] == [segment["id"]]
        artifacts = client.get(f"/api/segments/{segment['id']}/artifacts").json()
        assert artifacts["performance"]["duration_ms"] == 2000
        performance_update = client.patch(
            f"/api/segments/{segment['id']}/performance",
            json={
                "delivery_label": "tense",
                "intensity": 0.7,
                "pauses": [{"start_ms": 900, "duration_ms": 120}],
                "emphasis": [{"word_index": 0, "strength": 0.8, "source_concept": "urgency"}],
            },
        )
        assert performance_update.status_code == 200, performance_update.text
        segment = performance_update.json()
        translate_job = client.post(
            f"/api/segments/{segment['id']}/translate",
            json={"expected_revision": segment["revision"]},
        ).json()
        translated = _wait(client, translate_job["id"])["result"]
        assert translated["literal_translation"]
        artifacts = client.get(f"/api/segments/{segment['id']}/artifacts").json()
        assert artifacts["translation_bundle"]["candidates"]

        render_job = client.post(
            f"/api/segments/{segment['id']}/render",
            json={"actor_reference_id": reference["id"], "route": "two_stage", "seed": 11},
        ).json()
        rendered = _wait(client, render_job["id"])["result"]
        assert rendered["final_duration_ms"] == 2000
        render_id = rendered["id"]
        renders = client.get(f"/api/segments/{segment['id']}/renders").json()
        assert renders[0]["id"] == render_id
        assert client.get(f"/api/renders/{render_id}/audio").status_code == 200
        qa = client.get(f"/api/renders/{render_id}/qa")
        assert qa.status_code == 200
        assert "flags" in qa.json()
        alignment_job = client.post(
            f"/api/segments/{segment['id']}/align",
            params={"render_id": render_id},
        ).json()
        alignment = _wait(client, alignment_job["id"])["result"]
        assert alignment["anchors"]
        artifacts = client.get(f"/api/segments/{segment['id']}/artifacts").json()
        assert artifacts["alignment"]["anchors"]
        artifact_id = artifacts["provenance"][0]["id"]
        inspected = client.get(f"/api/artifacts/{artifact_id}").json()
        assert inspected["artifact"]["id"] == artifact_id

        rating = client.patch(
            f"/api/renders/{render_id}/rating",
            json={"meaning": 5, "performance": 4, "voice_identity": 4, "audio_quality": 5},
        )
        assert rating.status_code == 200
        assert client.get(f"/api/renders/{render_id}/rating").json()["meaning"] == 5
        assert client.post(f"/api/renders/{render_id}/select").status_code == 200

        replacement_ingest = client.post(
            f"/api/projects/{project['id']}/media",
            json={"source_path": str(replacement_source), "dialogue_source": "downmix"},
        ).json()
        _wait(client, replacement_ingest["id"])

        mix_job = client.post(
            f"/api/projects/{project['id']}/mix", json={"duck_original": True}
        ).json()
        mixed = _wait(client, mix_job["id"])["result"]
        assert media["id"] in mixed["background"]
        receipt = read_json(Path(mixed["mix_receipt_path"]))
        assert receipt["placements"][0]["render_id"] == render_id
        export_job = client.post(
            f"/api/projects/{project['id']}/export",
            json={"media_rights_statement": "Licensed test fixture."},
        ).json()
        exported = _wait(client, export_job["id"])["result"]
        assert Path(exported["manifest_path"]).is_file()
        assert Path(exported["subtitle_path"]).is_file()
        assert Path(exported["archive_path"]).is_file()
        assert Path(exported["audio_path"]).is_file()
        assert Path(exported["media_path"]).is_file()
        manifest = read_json(Path(exported["manifest_path"]))
        assert manifest["selected_render_ids"] == [render_id]
        assert manifest["renders"][0]["ratings"]["meaning"] == 5
        assert manifest["mix_receipt"]["output_sha256"] == receipt["output_sha256"]

        panned = client.patch(f"/api/segments/{segment['id']}", json={"dialogue_pan": 0.35})
        assert panned.status_code == 200
        assert panned.json()["revision"] == segment["revision"]
        assert panned.json()["selected_render_id"] == render_id
        stale_export = client.post(
            f"/api/projects/{project['id']}/export",
            json={"media_rights_statement": "Licensed test fixture."},
        ).json()
        stale_export_result = _wait_terminal(client, stale_export["id"])
        assert stale_export_result["status"] == "FAILED"
        assert "remix" in stale_export_result["error"].lower()
        refreshed_mix = client.post(
            f"/api/projects/{project['id']}/mix", json={"duck_original": True}
        ).json()
        assert _wait(client, refreshed_mix["id"])["status"] == "COMPLETE"

        revoked = client.patch(
            f"/api/actors/{actor['id']}/consent",
            json={
                "consent_granted": False,
                "consent_granted_by": "Anna",
                "consent_granted_at": "2026-07-23T00:00:00Z",
                "permitted_uses": ["voice_synthesis"],
            },
        )
        assert revoked.status_code == 200
        historical_mix = client.post(
            f"/api/projects/{project['id']}/mix", json={"duck_original": True}
        ).json()
        historical_mix_result = _wait_terminal(client, historical_mix["id"])
        assert historical_mix_result["status"] == "COMPLETE"

        blocked_render = client.post(
            f"/api/segments/{segment['id']}/render",
            json={
                "actor_reference_id": reference["id"],
                "route": "expressive_vc",
                "seed": 12,
            },
        ).json()
        blocked_render_result = _wait_terminal(client, blocked_render["id"])
        assert blocked_render_result["status"] == "FAILED"
        assert "consent" in blocked_render_result["error"].lower()
        blocked_export = client.post(
            f"/api/projects/{project['id']}/export",
            json={"media_rights_statement": "Licensed test fixture."},
        ).json()
        blocked_export_result = _wait_terminal(client, blocked_export["id"])
        assert blocked_export_result["status"] == "COMPLETE"

        edited = client.patch(
            f"/api/segments/{segment['id']}/translation", json={"target_text": "Wait."}
        )
        assert edited.status_code == 200
        assert edited.json()["selected_render_id"] is None
        assert edited.json()["revision"] == segment["revision"] + 1
        stale_selection = client.post(f"/api/renders/{render_id}/select")
        assert stale_selection.status_code == 409

        corrected = client.patch(
            f"/api/segments/{segment['id']}/transcript", json={"source_text": "잠깐 기다려"}
        )
        assert corrected.status_code == 200
        assert corrected.json()["target_text"] == ""
        artifacts = client.get(f"/api/segments/{segment['id']}/artifacts").json()
        assert artifacts["transcript"]["corrected_by_user"] is True
        assert artifacts["performance"] is None

        cancelled_job = client.post(f"/api/segments/{segment['id']}/analyze", json={}).json()
        cancelled = client.post(f"/api/jobs/{cancelled_job['id']}/cancel").json()
        assert cancelled["cancel_requested"] is True
