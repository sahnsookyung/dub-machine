from __future__ import annotations

from pathlib import Path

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
    assert (tmp_path / "benchmark" / "benchmark-results.csv").is_file()
