from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

import apps.api.jobs.handlers as handlers_module
from apps.api.main import create_app
from dubcore.config import Settings
from dubcore.storage import atomic_write_json, file_sha256
from dubcore.worker_protocol import WorkerResponse


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        data_root=tmp_path / "data",
        database_path=tmp_path / "data" / "app.sqlite3",
        model_manifest=Path("models/manifest.lock.json").resolve(),
        model_backend="demo",
        require_api_token=False,
        allowed_input_roots=str(tmp_path),
        mlx_python=Path(sys.executable),
        evaluation_python=Path(sys.executable),
        diarization_python=Path(sys.executable),
        job_poll_seconds=0.05,
    )


def _project(client: TestClient, name: str = "Project") -> dict:
    response = client.post(
        "/api/projects",
        json={"name": name, "source_language": "ko", "target_language": "en"},
    )
    assert response.status_code == 201
    return response.json()


def _actor(client: TestClient) -> dict:
    response = client.post(
        "/api/actors",
        json={
            "name": "Actor",
            "consent_granted": True,
            "consent_granted_by": "Actor",
            "consent_granted_at": "2026-07-23T00:00:00Z",
            "permitted_uses": ["voice_synthesis"],
        },
    )
    assert response.status_code == 201
    return response.json()


def _wait(client: TestClient, job_id: str) -> dict:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in {"COMPLETE", "FAILED", "CANCELLED"}:
            return job
        time.sleep(0.02)
    raise AssertionError(f"job did not finish: {job_id}")


def test_api_not_found_validation_and_concurrency_contracts(tmp_path: Path) -> None:
    with TestClient(create_app(_settings(tmp_path))) as client:
        missing_routes = [
            ("get", "/api/projects/missing"),
            ("get", "/api/projects/missing/media"),
            ("get", "/api/projects/missing/segments"),
            ("get", "/api/projects/missing/glossary"),
            ("get", "/api/projects/missing/translation-memory"),
            ("get", "/api/projects/missing/assisted-previews"),
            ("get", "/api/segments/missing/renders"),
            ("get", "/api/segments/missing/artifacts"),
            ("get", "/api/media/missing/audio"),
            ("get", "/api/media/missing/original"),
            ("get", "/api/renders/missing/audio"),
            ("get", "/api/renders/missing/qa"),
            ("get", "/api/renders/missing/rating"),
            ("get", "/api/references/missing/audio"),
            ("get", "/api/jobs/missing"),
            ("get", "/api/artifacts/missing"),
            ("get", "/api/actors/missing/references"),
        ]
        for method, path in missing_routes:
            assert client.request(method, path).status_code == 404, path
        assert (
            client.post(
                "/api/assisted-previews/missing/decision",
                json={"approved": False, "decided_by": "reviewer"},
            ).status_code
            == 404
        )
        assert client.post("/api/jobs/missing/cancel").status_code == 404
        assert client.post("/api/renders/missing/select").status_code == 404
        assert (
            client.patch(
                "/api/renders/missing/rating",
                json={"meaning": 3, "performance": 3, "voice_identity": 3, "audio_quality": 3},
            ).status_code
            == 404
        )
        assert (
            client.patch(
                "/api/actors/missing/consent",
                json={
                    "consent_granted": False,
                    "consent_granted_by": "reviewer",
                    "consent_granted_at": "2026-07-23T00:00:00Z",
                    "permitted_uses": ["voice_synthesis"],
                },
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/actors/missing/references",
                json={
                    "source_path": str(tmp_path / "missing.wav"),
                    "language": "en",
                    "styles": ["neutral"],
                    "transcript": {"text": "hello", "language": "en", "words": []},
                },
            ).status_code
            == 404
        )

        missing_file = client.post(
            "/api/path-authorizations", json={"path": str(tmp_path / "missing.wav")}
        )
        assert missing_file.status_code == 422

        project = _project(client)
        other = _project(client, "Other")
        actor = _actor(client)
        segment = client.post(
            f"/api/projects/{project['id']}/segments",
            json={
                "start_ms": 0,
                "end_ms": 1000,
                "source_text": "기다려",
                "target_actor_id": actor["id"],
            },
        ).json()
        foreign = client.post(
            f"/api/projects/{other['id']}/segments",
            json={"start_ms": 0, "end_ms": 1000, "source_text": "다른"},
        ).json()

        assert (
            client.post(
                f"/api/projects/{project['id']}/translation-memory",
                json={
                    "source_text": "other",
                    "target_text": "other",
                    "approved_by": "reviewer",
                    "source_segment_id": foreign["id"],
                },
            ).status_code
            == 422
        )
        assert (
            client.patch(
                f"/api/segments/{segment['id']}",
                json={"start_ms": 100, "expected_revision": 99},
            ).status_code
            == 409
        )
        assert (
            client.patch(
                f"/api/segments/{segment['id']}/actor",
                json={"target_actor_id": "missing"},
            ).status_code
            == 404
        )
        assert (
            client.patch(
                f"/api/segments/{segment['id']}/performance",
                json={"intensity": 0.5},
            ).status_code
            == 404
        )
        for suffix, payload in (
            ("transcribe", {}),
            ("analyze", {}),
            ("translate", {}),
        ):
            assert (
                client.post(f"/api/segments/{segment['id']}/{suffix}", json=payload).status_code
                == 202
            )
        assert (
            client.post(
                f"/api/segments/{segment['id']}/render",
                json={"route": "direct"},
            ).status_code
            == 202
        )
        assert (
            client.post(
                f"/api/segments/{segment['id']}/align",
                params={"render_id": "missing"},
            ).status_code
            == 202
        )


def test_model_license_benchmark_and_promotion_contracts(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    with TestClient(create_app(settings)) as client:
        assert (
            client.post(
                "/api/model-packs/licenses",
                json={"component_id": "missing", "terms_digest": "0" * 64, "accepted_by": "test"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/model-packs/licenses",
                json={
                    "component_id": "vad.energy",
                    "terms_digest": "0" * 64,
                    "accepted_by": "test",
                },
            ).status_code
            == 422
        )
        component_id = "diarization.pyannote_community_1"
        digest = "2db91f9265bd81f1653ff088b5bff22bf6aebebea03328513af65501643f8a31"
        assert (
            client.post(
                "/api/model-packs/licenses",
                json={
                    "component_id": component_id,
                    "terms_digest": "0" * 64,
                    "accepted_by": "test",
                },
            ).status_code
            == 409
        )
        accepted = client.post(
            "/api/model-packs/licenses",
            json={"component_id": component_id, "terms_digest": digest, "accepted_by": "test"},
        )
        assert accepted.status_code == 201
        assert client.get("/api/model-packs/licenses").json()[0]["component_id"] == component_id

        observation = {
            "line_id": "line-1",
            "rater_id": "rater-1",
            "source_language": "ko",
            "target_language": "en",
            "delivery_label": "neutral",
            "incumbent_route": "expressive_vc",
            "candidate_route": "direct_moss_local",
            "preference": "candidate",
            "primary_delta": 1.0,
            "meaning_delta": 0.0,
            "actor_identity_delta": 0.0,
        }
        report = client.post(
            "/api/benchmark-comparisons",
            json={"benchmark_id": "comparison-one", "observations": [observation]},
        )
        assert report.status_code == 201
        assert report.json()["passed"] is False

        manifest_hash = file_sha256(settings.model_manifest)
        payload = {
            "source_language": "ko",
            "target_language": "en",
            "delivery_label": "neutral",
            "route": "direct_moss_local",
            "manifest_hash": manifest_hash,
            "benchmark_id": "missing-report",
        }
        assert (
            client.post(
                "/api/route-promotions", json={**payload, "manifest_hash": "0" * 64}
            ).status_code
            == 409
        )
        assert client.post("/api/route-promotions", json=payload).status_code == 422
        payload["benchmark_id"] = "approved"
        report_path = settings.data_root / "benchmarks" / "approved" / "promotion-report.json"
        report_path.parent.mkdir(parents=True)
        atomic_write_json(report_path, {"passed": True, "manifest_hash": "0" * 64, "cells": []})
        assert client.post("/api/route-promotions", json=payload).status_code == 409
        atomic_write_json(
            report_path,
            {
                "passed": False,
                "manifest_hash": manifest_hash,
                "cells": [
                    {
                        "subject": "route",
                        "source_language": "ko",
                        "target_language": "en",
                        "delivery_label": "neutral",
                        "candidate_route": "direct_moss_local",
                        "passed": True,
                    }
                ],
            },
        )
        promoted = client.post("/api/route-promotions", json=payload)
        assert promoted.status_code == 201, promoted.text
        assert client.get("/api/route-promotions").json()[0]["route"] == "direct_moss_local"

        component_report = settings.data_root / "benchmarks" / "asr-approved"
        component_report.mkdir(parents=True)
        atomic_write_json(
            component_report / "promotion-report.json",
            {
                "passed": True,
                "manifest_hash": manifest_hash,
                "cells": [
                    {
                        "subject": "asr",
                        "source_language": "ko",
                        "target_language": "en",
                        "delivery_label": "*",
                        "candidate_id": "asr.qwen3",
                        "passed": True,
                    }
                ],
            },
        )
        component_payload = {
            "source_language": "ko",
            "target_language": "en",
            "delivery_label": "*",
            "capability": "asr",
            "component_id": "asr.qwen3",
            "manifest_hash": manifest_hash,
            "benchmark_id": "asr-approved",
        }
        component_promoted = client.post("/api/component-promotions", json=component_payload)
        assert component_promoted.status_code == 201, component_promoted.text
        assert client.get("/api/component-promotions").json()[0]["component_id"] == "asr.qwen3"


def test_storage_cleanup_is_preview_first_and_excludes_recent_files(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.prepare()
    abandoned = settings.data_root / ".render_abandoned-staging"
    abandoned.mkdir()
    old_timestamp = time.time() - 48 * 60 * 60
    os.utime(abandoned, (old_timestamp, old_timestamp))
    recent = settings.data_root / ".render_recent-staging"
    recent.mkdir()

    with TestClient(create_app(settings)) as client:
        preview = client.post(
            "/api/maintenance/storage-cleanup",
            json={"dry_run": True, "older_than_hours": 24},
        )
        assert preview.status_code == 200
        assert preview.json()["candidate_count"] == 1
        assert abandoned.exists()

        removed = client.post(
            "/api/maintenance/storage-cleanup",
            json={"dry_run": False, "older_than_hours": 24},
        )
        assert removed.status_code == 200
        assert removed.json()["removed"] == [abandoned.name]
        assert not abandoned.exists()
        assert recent.exists()


def test_assisted_preview_request_validation(audio_factory, tmp_path: Path, monkeypatch) -> None:
    source = audio_factory("scene.wav", duration_seconds=0.2, sample_rate=16000)
    settings = _settings(tmp_path)

    class FakeWorker:
        def __init__(self, *_args, **_kwargs):
            self.closed = False

        def run(self, request):
            if request.output_path is not None:
                request.output_path.write_bytes(source.read_bytes())
                Path(request.payload["residual_path"]).write_bytes(source.read_bytes())
            return WorkerResponse(
                request_id=request.request_id,
                ok=True,
                result={
                    "turns": [
                        {
                            "start_ms": 0,
                            "end_ms": 100,
                            "speaker_label": "speaker_1",
                            "overlap": True,
                        }
                    ]
                },
            )

        def close(self):
            self.closed = True

    monkeypatch.setattr(handlers_module, "SubprocessWorker", FakeWorker)
    with TestClient(create_app(settings)) as client:
        project = _project(client)
        ingest = client.post(
            f"/api/projects/{project['id']}/media",
            json={"source_path": str(source), "dialogue_source": "downmix"},
        )
        assert ingest.status_code == 202
        job = _wait(client, ingest.json()["id"])
        assert job["status"] == "COMPLETE"
        media = client.get(f"/api/projects/{project['id']}/media").json()[0]

        assert (
            client.post(
                f"/api/projects/{project['id']}/assisted-previews",
                json={"media_id": "missing", "kind": "diarization"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                f"/api/projects/{project['id']}/assisted-previews",
                json={"media_id": media["id"], "kind": "diarization", "component_id": "vad.energy"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                f"/api/projects/{project['id']}/assisted-previews",
                json={"media_id": media["id"], "kind": "diarization"},
            ).status_code
            == 403
        )
        licenses = (
            (
                "diarization.pyannote_community_1",
                "2db91f9265bd81f1653ff088b5bff22bf6aebebea03328513af65501643f8a31",
            ),
            (
                "separation.sam_audio",
                "8e979ec5ba6f13f92564c18ab29fb305cceb0345dd2b6509a901502974e0d934",
            ),
        )
        for component_id, digest in licenses:
            assert (
                client.post(
                    "/api/model-packs/licenses",
                    json={
                        "component_id": component_id,
                        "terms_digest": digest,
                        "accepted_by": "reviewer",
                    },
                ).status_code
                == 201
            )

        diarization_job = client.post(
            f"/api/projects/{project['id']}/assisted-previews",
            json={"media_id": media["id"], "kind": "diarization"},
        ).json()
        diarization = _wait(client, diarization_job["id"])
        assert diarization["status"] == "COMPLETE", diarization
        preview_id = diarization["result"]["id"]
        assert "overlapping_speech_requires_manual_resolution" in diarization["result"]["warnings"]
        assert client.get(f"/api/assisted-previews/{preview_id}/audio").status_code == 200
        decision = client.post(
            f"/api/assisted-previews/{preview_id}/decision",
            json={"approved": True, "decided_by": "reviewer", "notes": "confirmed"},
        )
        assert decision.status_code == 201

        separation_job = client.post(
            f"/api/projects/{project['id']}/assisted-previews",
            json={"media_id": media["id"], "kind": "separation"},
        ).json()
        separation = _wait(client, separation_job["id"])
        assert separation["status"] == "COMPLETE", separation
        previews = client.get(f"/api/projects/{project['id']}/assisted-previews").json()
        assert len(previews) == 2
        assert previews[0]["decision"]["approved"] is True
