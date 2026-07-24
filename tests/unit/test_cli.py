from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from dubcore import cli
from dubcore.config import Settings
from dubcore.models import RenderAttempt, Transcript, TranslationCandidate, TranslationSet


def _arguments(tmp_path: Path) -> list[str]:
    return [
        "dub-line",
        "--source",
        str(tmp_path / "source.wav"),
        "--source-language",
        "ko",
        "--target-language",
        "en",
        "--actor-reference",
        str(tmp_path / "actor.wav"),
        "--output",
        str(tmp_path / "output.wav"),
        "--backend",
        "demo",
    ]


def test_cli_settings_and_atomic_copy(tmp_path: Path, monkeypatch) -> None:
    base = Settings(
        data_root=tmp_path / "data",
        database_path=tmp_path / "db.sqlite3",
        model_manifest=Path("models/manifest.lock.json"),
        model_backend="local",
        offline=False,
    )
    monkeypatch.setattr(cli, "get_settings", lambda: base)
    assert cli._settings("demo", True).model_backend == "demo"
    assert cli._settings(None, None).offline is False

    source = tmp_path / "source.bin"
    source.write_bytes(b"content")
    destination = tmp_path / "nested" / "copy.bin"
    cli._copy_atomic(source, destination)
    assert destination.read_bytes() == b"content"

    monkeypatch.setattr(cli.shutil, "copy2", lambda *_args: (_ for _ in ()).throw(OSError("copy")))
    with pytest.raises(OSError, match="copy"):
        cli._copy_atomic(source, tmp_path / "failed.bin")


def test_line_cli_translation_review(tmp_path: Path, monkeypatch, capsys) -> None:
    closed: list[bool] = []
    dependencies = SimpleNamespace(close=lambda: closed.append(True))
    translations = TranslationSet(
        literal_translation="wait",
        candidates=[
            TranslationCandidate(text="Wait.", register="neutral", estimated_duration_ms=1000)
        ],
    )

    class Pipeline:
        def __init__(self, _dependencies):
            pass

        def prepare_translation(self, request):
            assert request.context.proper_nouns == ("Mina",)
            return Transcript(text="기다려", language="ko"), translations

    monkeypatch.setattr(cli, "build_dependencies", lambda _settings: dependencies)
    monkeypatch.setattr(cli, "DubbingPipeline", Pipeline)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *_arguments(tmp_path),
            "--review-translation",
            "--proper-noun",
            "Mina",
            "--forbidden-term",
            "wrong",
        ],
    )
    with pytest.raises(SystemExit, match="2"):
        cli.line_main()
    assert closed == [True]
    assert (tmp_path / "output.translation.json").is_file()
    assert "translation_review_required" in capsys.readouterr().out


def test_line_cli_renders_and_closes_dependencies(tmp_path: Path, monkeypatch, capsys) -> None:
    rendered_audio = tmp_path / "rendered.wav"
    rendered_audio.write_bytes(b"audio")
    render = SimpleNamespace(
        id="render_1",
        output_path=rendered_audio,
        qa_report_path=tmp_path / "qa.json",
        watermark_present=True,
    )
    closed: list[bool] = []
    dependencies = SimpleNamespace(close=lambda: closed.append(True))

    class Pipeline:
        def __init__(self, _dependencies):
            pass

        def render(self, request):
            assert request.target_text == "Wait."
            assert request.requested_route == "auto"
            return render

    monkeypatch.setattr(cli, "build_dependencies", lambda _settings: dependencies)
    monkeypatch.setattr(cli, "DubbingPipeline", Pipeline)
    monkeypatch.setattr(sys, "argv", [*_arguments(tmp_path), "--target-text", "Wait."])
    cli.line_main()
    assert (tmp_path / "output.wav").read_bytes() == b"audio"
    assert closed == [True]
    assert '"status": "complete"' in capsys.readouterr().out


@pytest.mark.parametrize("passed,exit_code", [(True, None), (False, 1)])
def test_benchmark_cli_evaluates_existing_results(
    tmp_path: Path, monkeypatch, capsys, passed: bool, exit_code: int | None
) -> None:
    results = tmp_path / "results.csv"
    results.write_text("row")
    monkeypatch.setattr(cli, "load_benchmark_csv", lambda _path: [{"status": "complete"}])
    monkeypatch.setattr(
        cli,
        "evaluate_release_rows",
        lambda rows, minimum_human_rating: {"passed": passed, "rows": len(rows)},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["dub-benchmark", "--evaluate-results", str(results), "--minimum-human-rating", "4"],
    )
    if exit_code is None:
        cli.benchmark_main()
    else:
        with pytest.raises(SystemExit, match=str(exit_code)):
            cli.benchmark_main()
    assert f'"passed": {str(passed).lower()}' in capsys.readouterr().out


@pytest.mark.parametrize("failed", [False, True])
def test_benchmark_cli_runs_corpus(tmp_path: Path, monkeypatch, capsys, failed: bool) -> None:
    corpus = tmp_path / "corpus.json"
    corpus.write_text("{}")
    output = tmp_path / "benchmark"
    rows = [{"status": "complete"}, {"status": "failed" if failed else "complete"}]
    monkeypatch.setattr(cli, "run_benchmark", lambda *args, **kwargs: {"results": rows})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dub-benchmark",
            str(corpus),
            "--output",
            str(output),
            "--tier",
            "smoke",
            "--validate-release-corpus",
        ],
    )
    if failed:
        with pytest.raises(SystemExit, match="1"):
            cli.benchmark_main()
    else:
        cli.benchmark_main()
    assert f'"failed": {int(failed)}' in capsys.readouterr().out


def test_line_cli_closes_dependencies_when_render_fails(tmp_path: Path, monkeypatch) -> None:
    closed: list[bool] = []
    dependencies = SimpleNamespace(close=lambda: closed.append(True))

    class Pipeline:
        def __init__(self, _dependencies):
            pass

        def render(self, _request) -> RenderAttempt:
            raise RuntimeError("synthesis failed")

    monkeypatch.setattr(cli, "build_dependencies", lambda _settings: dependencies)
    monkeypatch.setattr(cli, "DubbingPipeline", Pipeline)
    monkeypatch.setattr(sys, "argv", [*_arguments(tmp_path), "--target-text", "Wait."])
    with pytest.raises(RuntimeError, match="synthesis failed"):
        cli.line_main()
    assert closed == [True]
