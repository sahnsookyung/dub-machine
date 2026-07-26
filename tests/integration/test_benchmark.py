from __future__ import annotations

from pathlib import Path

import pytest

from dubcore.benchmark import run_benchmark
from dubcore.config import Settings
from dubcore.storage import atomic_write_json


def test_demo_benchmark_records_reproducible_result(audio_factory, tmp_path: Path) -> None:
    source = audio_factory("source.wav", duration_seconds=2)
    actor = audio_factory("actor.wav", duration_seconds=6, frequency=240, pause=None)
    corpus = tmp_path / "corpus.json"
    atomic_write_json(
        corpus,
        {
            "name": "smoke",
            "cases": [
                {
                    "id": "line_1",
                    "source_audio": str(source),
                    "source_language": "ko",
                    "target_language": "en",
                    "source_text": "기다려",
                    "target_text": "Wait for me.",
                    "target_duration_ms": 2000,
                    "actor_id": "actor_anna",
                    "actor_reference_id": "reference_anna",
                    "actor_reference": str(actor),
                    "style": "tense",
                    "routes": ["two_stage"],
                    "seeds": [7],
                }
            ],
        },
    )
    settings = Settings(
        data_root=tmp_path / "data",
        database_path=tmp_path / "db.sqlite3",
        model_manifest=Path("models/manifest.lock.json"),
        model_backend="demo",
    )
    report = run_benchmark(corpus, tmp_path / "benchmark", settings)
    assert report["results"][0]["status"] == "complete"
    assert report["results"][0]["seed"] == 7
    assert report["results"][0]["actor_reference"] == str(actor)
    assert report["results"][0]["performance_instruction"]
    assert len(report["results"][0]["output_sha256"]) == 64
    assert len(report["results"][0]["source_sha256"]) == 64
    assert len(report["results"][0]["actor_reference_sha256"]) == 64
    assert len(report["results"][0]["qa_report_sha256"]) == 64
    assert report["schema_version"] == 2
    assert report["manifest_hash"]
    assert (tmp_path / "benchmark" / "benchmark-results.csv").is_file()
    with pytest.raises(FileExistsError, match="immutable"):
        run_benchmark(corpus, tmp_path / "benchmark", settings)


def test_demo_benchmark_records_skips_failures_and_missing_inputs(
    audio_factory,
    tmp_path: Path,
) -> None:
    source = audio_factory("source.wav", duration_seconds=1)
    actor = audio_factory("actor.wav", duration_seconds=6, frequency=220, pause=None)
    corpus = tmp_path / "mixed.json"
    base = {
        "source_language": "ko",
        "target_language": "en",
        "source_text": "기다려",
        "target_text": "Wait.",
        "target_duration_ms": 1_000,
        "actor_id": "actor",
        "actor_reference_id": "reference",
        "style": "neutral",
        "seeds": [1],
    }
    atomic_write_json(
        corpus,
        {
            "name": "mixed",
            "cases": [
                {
                    **base,
                    "id": "skipped",
                    "source_audio": str(source),
                    "actor_reference": str(actor),
                    "routes": ["direct"],
                },
                {
                    **base,
                    "id": "failed",
                    "source_audio": str(source),
                    "actor_reference": str(source),
                    "routes": ["two_stage"],
                },
            ],
        },
    )
    settings = Settings(
        model_manifest=Path("models/manifest.lock.json"),
        model_backend="demo",
    )
    report = run_benchmark(corpus, tmp_path / "mixed-output", settings)
    assert [row["status"] for row in report["results"]] == ["skipped", "failed"]
    assert report["results"][1]["error_type"] == "ValueError"
    assert report["results"][1]["oom"] is False

    missing = tmp_path / "missing.json"
    atomic_write_json(
        missing,
        {
            "name": "missing",
            "cases": [
                {
                    **base,
                    "id": "missing",
                    "source_audio": str(tmp_path / "missing.wav"),
                    "actor_reference": str(actor),
                    "routes": ["two_stage"],
                }
            ],
        },
    )
    with pytest.raises(FileNotFoundError, match="benchmark inputs are missing"):
        run_benchmark(missing, tmp_path / "missing-output", settings)
