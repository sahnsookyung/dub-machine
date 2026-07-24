from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from contextlib import suppress
from pathlib import Path

from dubcore.benchmark import evaluate_release_rows, load_benchmark_csv, run_benchmark
from dubcore.config import Settings, get_settings
from dubcore.pipeline import DubbingPipeline, LineDubbingRequest, build_dependencies
from dubcore.storage import atomic_write_json
from dubcore.translation import TranslationContext, load_translation_file


def _settings(backend: str | None, offline: bool | None = None) -> Settings:
    settings = get_settings()
    updates: dict[str, object] = {}
    if backend:
        updates["model_backend"] = backend
    if offline is not None:
        updates["offline"] = offline
    return settings.model_copy(update=updates)


def _copy_atomic(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    os.close(fd)
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


def _line_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dub-line",
        description="Transcribe, adapt, perform, convert, align and QA one dialogue line.",
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-language", choices=["ko", "en", "ja"], required=True)
    parser.add_argument("--target-language", choices=["ko", "en", "ja"], required=True)
    parser.add_argument("--actor-reference", type=Path, required=True)
    parser.add_argument("--actor-reference-id", default="cli_reference")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-text", default="")
    parser.add_argument("--target-text", default="")
    parser.add_argument("--target-emphasis-word", action="append", default=[])
    parser.add_argument("--proper-noun", action="append", default=[])
    parser.add_argument("--forbidden-term", action="append", default=[])
    parser.add_argument("--relationship", default="")
    parser.add_argument("--register", default="neutral")
    parser.add_argument("--lip-constraints", default="")
    parser.add_argument("--translation-file", type=Path)
    parser.add_argument("--target-duration-ms", type=int)
    parser.add_argument(
        "--route",
        choices=[
            "auto",
            "expressive_vc",
            "direct_chatterbox",
            "direct_moss_local",
            "direct_moss_8b",
            "two_stage",
            "direct",
        ],
        default="auto",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backend", choices=["demo", "local"])
    parser.add_argument(
        "--review-translation",
        action="store_true",
        help="write translation candidates and stop before synthesis",
    )
    parser.add_argument("--online", action="store_true", help="allow missing models to download")
    return parser


def line_main() -> None:
    arguments = _line_parser().parse_args()
    settings = _settings(arguments.backend, offline=not arguments.online)
    dependencies = build_dependencies(settings)
    pipeline = DubbingPipeline(dependencies)
    translation_set = (
        load_translation_file(arguments.translation_file) if arguments.translation_file else None
    )
    request = LineDubbingRequest(
        source_audio=arguments.source,
        source_language=arguments.source_language,
        target_language=arguments.target_language,
        actor_reference_id=arguments.actor_reference_id,
        actor_reference=arguments.actor_reference,
        output_directory=arguments.output.parent / f".{arguments.output.stem}.renders",
        target_duration_ms=arguments.target_duration_ms,
        source_text=arguments.source_text,
        target_text=arguments.target_text,
        translation_set=translation_set,
        route="expressive_vc" if arguments.route == "auto" else arguments.route,
        requested_route=arguments.route,
        seed=arguments.seed,
        target_emphasis_words=arguments.target_emphasis_word,
        context=TranslationContext(
            character_relationship=arguments.relationship or "unspecified",
            register=arguments.register,
            lip_movement_matters=bool(arguments.lip_constraints),
            lip_constraints=arguments.lip_constraints,
            forbidden_mistranslations=tuple(arguments.forbidden_term),
            proper_nouns=tuple(arguments.proper_noun),
        ),
    )
    review_required = arguments.review_translation or (
        settings.model_backend == "demo"
        and request.source_language != request.target_language
        and not request.target_text
        and request.translation_set is None
    )
    if review_required:
        transcript, translations = pipeline.prepare_translation(request)
        review_path = arguments.output.with_suffix(".translation.json")
        atomic_write_json(review_path, translations.model_dump(mode="json"))
        print(
            json.dumps(
                {
                    "status": "translation_review_required",
                    "source_transcript": transcript.text,
                    "translation_file": str(review_path),
                    "next": f"Edit the candidate, then rerun with --translation-file {review_path}",
                },
                ensure_ascii=False,
            )
        )
        dependencies.close()
        raise SystemExit(2)
    try:
        render = pipeline.render(request)
        _copy_atomic(render.output_path, arguments.output)
    finally:
        dependencies.close()
    print(
        json.dumps(
            {
                "status": "complete",
                "output": str(arguments.output),
                "render_id": render.id,
                "render_manifest": str(render.output_path.parent / "render.json"),
                "qa_report": str(render.qa_report_path),
                "watermark_present": render.watermark_present,
            },
            ensure_ascii=False,
        )
    )


def benchmark_main() -> None:
    parser = argparse.ArgumentParser(prog="dub-benchmark")
    parser.add_argument("corpus", type=Path, nargs="?")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--backend", choices=["demo", "local"])
    parser.add_argument("--online", action="store_true")
    parser.add_argument(
        "--validate-release-corpus",
        action="store_true",
        help="require 20+ cases, both directions, five styles, two actors, and both routes",
    )
    parser.add_argument(
        "--tier",
        choices=["smoke", "development", "held_out"],
        help="validate the SOTA smoke, development, or held-out corpus contract",
    )
    parser.add_argument(
        "--evaluate-results",
        type=Path,
        help="evaluate a reviewed benchmark-results.csv as the release gate",
    )
    parser.add_argument("--minimum-human-rating", type=int, default=3, choices=range(1, 6))
    arguments = parser.parse_args()
    if arguments.evaluate_results:
        gate = evaluate_release_rows(
            load_benchmark_csv(arguments.evaluate_results),
            minimum_human_rating=arguments.minimum_human_rating,
        )
        print(json.dumps(gate, ensure_ascii=False))
        if not gate["passed"]:
            raise SystemExit(1)
        return
    if arguments.corpus is None or arguments.output is None:
        parser.error("corpus and --output are required unless --evaluate-results is used")
    report = run_benchmark(
        arguments.corpus,
        arguments.output,
        _settings(arguments.backend, offline=not arguments.online),
        validate_release=arguments.validate_release_corpus,
        tier=arguments.tier,
    )
    completed = sum(row["status"] == "complete" for row in report["results"])
    failed = sum(row["status"] == "failed" for row in report["results"])
    print(json.dumps({"completed": completed, "failed": failed, "output": str(arguments.output)}))
    if failed:
        raise SystemExit(1)
