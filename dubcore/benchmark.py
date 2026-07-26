from __future__ import annotations

import csv
import io
import json
import math
import platform
import statistics
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dubcore.config import Settings
from dubcore.models import LanguageCode, ResolvedRenderRoute
from dubcore.pipeline import DubbingPipeline, LineDubbingRequest, build_dependencies
from dubcore.provenance import canonical_json_hash
from dubcore.storage import atomic_write_json, atomic_write_text, file_sha256, read_json
from dubcore.translation import TranslationContext


class BenchmarkCase(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_by_name=True,
        serialize_by_alias=True,
    )

    id: str
    source_audio: Path
    source_language: LanguageCode
    target_language: LanguageCode
    source_text: str
    target_text: str
    target_duration_ms: int
    actor_id: str
    actor_reference_id: str
    actor_reference: Path
    style: str
    relationship: str = ""
    register_label: str = Field(
        default="neutral",
        validation_alias="register",
        serialization_alias="register",
    )
    lip_constraints: str = ""
    forbidden_terms: list[str] = Field(default_factory=list)
    proper_nouns: list[str] = Field(default_factory=list)
    target_emphasis_words: list[str] = Field(default_factory=list)
    routes: list[ResolvedRenderRoute] = Field(default_factory=lambda: ["two_stage", "direct"])
    seeds: list[int] = Field(default_factory=lambda: [0])


class BenchmarkCorpus(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    cases: list[BenchmarkCase] = Field(min_length=1)
    routes_under_test: list[ResolvedRenderRoute] = Field(default_factory=list)


BenchmarkTier = Literal["smoke", "development", "held_out"]
ALL_LANGUAGE_PAIRS = {
    ("ko", "en"),
    ("en", "ko"),
    ("ko", "ja"),
    ("ja", "ko"),
    ("en", "ja"),
    ("ja", "en"),
}
TIER_MINIMUM_LINES = {"smoke": 30, "development": 150, "held_out": 120}


def validate_tier_corpus(corpus: BenchmarkCorpus, tier: BenchmarkTier) -> None:
    errors: list[str] = []
    if len(corpus.cases) < TIER_MINIMUM_LINES[tier]:
        errors.append(f"{tier} requires at least {TIER_MINIMUM_LINES[tier]} lines")
    pairs = {(case.source_language, case.target_language) for case in corpus.cases}
    if missing := ALL_LANGUAGE_PAIRS - pairs:
        errors.append(
            "missing language directions: "
            + ", ".join(f"{source}-{target}" for source, target in sorted(missing))
        )
    if tier in {"development", "held_out"} and len({case.actor_id for case in corpus.cases}) < 3:
        errors.append(f"{tier} requires at least three consented actors")
    if tier == "development":
        required_conditions = {
            "noise",
            "names",
            "code-switching",
            "difficult-timing",
        }
        observed = {case.style.casefold() for case in corpus.cases}
        if missing_conditions := required_conditions - observed:
            errors.append(
                "development corpus is missing conditions: " + ", ".join(sorted(missing_conditions))
            )
    duplicate_ids = sorted(
        case_id for case_id, count in Counter(case.id for case in corpus.cases).items() if count > 1
    )
    if duplicate_ids:
        errors.append("case ids must be unique: " + ", ".join(duplicate_ids))
    for route in corpus.routes_under_test:
        missing_route_pairs = ALL_LANGUAGE_PAIRS - {
            (case.source_language, case.target_language)
            for case in corpus.cases
            if route in case.routes
        }
        if missing_route_pairs:
            errors.append(
                f"{route} is missing language directions: "
                + ", ".join(f"{source}-{target}" for source, target in sorted(missing_route_pairs))
            )
    if errors:
        raise ValueError("benchmark tier is incomplete: " + "; ".join(errors))


PromotionSubject = Literal["route", "asr", "alignment", "translation"]


class PromotionObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    line_id: str = Field(min_length=1, max_length=200)
    rater_id: str = Field(min_length=1, max_length=200)
    source_language: LanguageCode
    target_language: LanguageCode
    delivery_label: str = Field(min_length=1, max_length=100)
    subject: PromotionSubject = "route"
    incumbent_route: str = Field(min_length=1, max_length=200)
    candidate_route: str = Field(min_length=1, max_length=200)
    preference: Literal["candidate", "incumbent", "tie"]
    primary_delta: float = Field(ge=-4, le=4)
    meaning_delta: float = Field(ge=-4, le=4)
    actor_identity_delta: float = Field(ge=-4, le=4)
    safety_passed: bool = True
    oom: bool = False
    cancellation_recovery_passed: bool = True

    @model_validator(mode="after")
    def distinct_candidates(self) -> PromotionObservation:
        if self.incumbent_route == self.candidate_route:
            raise ValueError("incumbent and candidate must differ")
        return self


def _wilson_interval(
    successes: int, trials: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    if trials <= 0:
        return 0.0, 1.0
    proportion = successes / trials
    denominator = 1 + z * z / trials
    center = (proportion + z * z / (2 * trials)) / denominator
    margin = (
        z
        * math.sqrt(proportion * (1 - proportion) / trials + z * z / (4 * trials * trials))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def _mean_interval(values: list[float], z: float = 1.959963984540054) -> tuple[float, float]:
    if not values:
        return float("-inf"), float("inf")
    mean = statistics.fmean(values)
    if len(values) == 1:
        return mean, mean
    margin = z * statistics.stdev(values) / math.sqrt(len(values))
    return mean - margin, mean + margin


def evaluate_promotion_observations(
    observations: list[PromotionObservation],
    *,
    minimum_raters_per_line: int = 3,
    minimum_lines_per_cell: int = 120,
    noninferiority_margin: float = 0.0,
) -> dict[str, Any]:
    if minimum_raters_per_line < 1:
        raise ValueError("minimum_raters_per_line must be positive")
    if minimum_lines_per_cell < 1:
        raise ValueError("minimum_lines_per_cell must be positive")
    seen: set[tuple[str, str, str, str, str, str, str, str]] = set()
    duplicates: list[tuple[str, str, str, str, str, str, str, str]] = []
    grouped: dict[tuple[str, str, str, str, str, str], list[PromotionObservation]] = {}
    for observation in observations:
        observation_key = (
            observation.subject,
            observation.source_language,
            observation.target_language,
            observation.delivery_label,
            observation.incumbent_route,
            observation.candidate_route,
            observation.line_id,
            observation.rater_id,
        )
        if observation_key in seen:
            duplicates.append(observation_key)
        seen.add(observation_key)
        key = (
            observation.subject,
            observation.source_language,
            observation.target_language,
            observation.delivery_label,
            observation.incumbent_route,
            observation.candidate_route,
        )
        grouped.setdefault(key, []).append(observation)
    if duplicates:
        raise ValueError(
            "duplicate blinded observations are not allowed for the same line, rater, and cell"
        )
    cells: list[dict[str, Any]] = []
    for key, values in sorted(grouped.items()):
        subject, source, target, delivery, incumbent, candidate = key
        raters_by_line: dict[str, set[str]] = {}
        for value in values:
            raters_by_line.setdefault(value.line_id, set()).add(value.rater_id)
        under_rated = sorted(
            line_id
            for line_id, raters in raters_by_line.items()
            if len(raters) < minimum_raters_per_line
        )
        decisive = [value for value in values if value.preference != "tie"]
        candidate_wins = sum(value.preference == "candidate" for value in decisive)
        preference_ci = _wilson_interval(candidate_wins, len(decisive))
        primary_ci = _mean_interval([value.primary_delta for value in values])
        meaning_ci = _mean_interval([value.meaning_delta for value in values])
        identity_ci = _mean_interval([value.actor_identity_delta for value in values])
        reasons: list[str] = []
        if len(raters_by_line) < minimum_lines_per_cell:
            reasons.append(
                f"comparison cell requires at least {minimum_lines_per_cell} untouched lines"
            )
        if under_rated:
            reasons.append(
                f"fewer than {minimum_raters_per_line} blinded raters for one or more lines"
            )
        if preference_ci[0] <= 0.5:
            reasons.append("pairwise-preference 95% lower confidence bound is not above 50%")
        if primary_ci[0] <= 0:
            reasons.append("primary-dimension 95% confidence interval does not improve")
        if meaning_ci[0] < -noninferiority_margin:
            reasons.append("meaning is not non-inferior")
        if identity_ci[0] < -noninferiority_margin:
            reasons.append("actor identity is not non-inferior")
        if any(not value.safety_passed for value in values):
            reasons.append("a safety-critical observation failed")
        if any(value.oom for value in values):
            reasons.append("candidate route encountered OOM")
        if any(not value.cancellation_recovery_passed for value in values):
            reasons.append("cancellation or recovery failed")
        cells.append(
            {
                "subject": subject,
                "source_language": source,
                "target_language": target,
                "delivery_label": delivery,
                "incumbent_route": incumbent,
                "candidate_route": candidate,
                "incumbent_id": incumbent,
                "candidate_id": candidate,
                "line_count": len(raters_by_line),
                "rating_count": len(values),
                "pairwise_preference": candidate_wins / max(1, len(decisive)),
                "pairwise_preference_ci95": list(preference_ci),
                "primary_delta_ci95": list(primary_ci),
                "meaning_delta_ci95": list(meaning_ci),
                "actor_identity_delta_ci95": list(identity_ci),
                "passed": not reasons,
                "reasons": reasons,
            }
        )
    unique_lines = {observation.line_id for observation in observations}
    return {
        "schema_version": 1,
        "passed": bool(cells) and all(cell["passed"] for cell in cells),
        "minimum_raters_per_line": minimum_raters_per_line,
        "minimum_lines_per_cell": minimum_lines_per_cell,
        "line_count": len(unique_lines),
        "reasons": [],
        "cells": cells,
    }


RELEASE_STYLES = {"neutral", "tense", "angry", "soft", "shouting"}
RELEASE_LANGUAGE_PAIRS = {("ko", "en"), ("en", "ko")}
HUMAN_RATING_FIELDS = (
    "meaning_rating",
    "performance_rating",
    "voice_identity_rating",
    "audio_quality_rating",
)


def validate_release_corpus(corpus: BenchmarkCorpus) -> None:
    errors: list[str] = []
    if len(corpus.cases) < 20:
        errors.append("at least 20 dialogue lines are required")
    language_pairs = {(case.source_language, case.target_language) for case in corpus.cases}
    missing_pairs = RELEASE_LANGUAGE_PAIRS - language_pairs
    if missing_pairs:
        errors.append(
            "missing language pairs: "
            + ", ".join(f"{source}-{target}" for source, target in sorted(missing_pairs))
        )
    styles = {case.style.casefold() for case in corpus.cases}
    missing_styles = RELEASE_STYLES - styles
    if missing_styles:
        errors.append("missing styles: " + ", ".join(sorted(missing_styles)))
    if len({case.actor_id for case in corpus.cases}) < 2:
        errors.append("at least two target actors are required")
    routes = {route for case in corpus.cases for route in case.routes}
    if not {"two_stage", "direct"}.issubset(routes):
        errors.append("both two_stage and direct routes must be represented")
    duplicate_ids = {
        case.id for case in corpus.cases if sum(item.id == case.id for item in corpus.cases) > 1
    }
    if duplicate_ids:
        errors.append("case ids must be unique: " + ", ".join(sorted(duplicate_ids)))
    if errors:
        raise ValueError("release corpus is incomplete: " + "; ".join(errors))


def evaluate_release_rows(
    rows: list[dict[str, object]], *, minimum_human_rating: int = 3
) -> dict[str, object]:
    completed = [row for row in rows if row.get("status") == "complete"]
    failures = [row for row in rows if row.get("status") != "complete"]
    automated_failures = [
        row
        for row in completed
        if str(row.get("passed", "")).casefold() not in {"true", "1"}
        and row.get("passed") is not True
    ]
    missing_ratings: list[str] = []
    low_ratings: list[str] = []
    for row in completed:
        identity = f"{row.get('case_id')}:{row.get('route')}:{row.get('seed')}"
        for field in HUMAN_RATING_FIELDS:
            value = row.get(field)
            try:
                numeric = int(str(value))
            except (TypeError, ValueError):
                missing_ratings.append(f"{identity}:{field}")
                continue
            if numeric < minimum_human_rating:
                low_ratings.append(f"{identity}:{field}={numeric}")
    reasons: list[str] = []
    case_ids = {str(row.get("case_id")) for row in completed}
    if len(case_ids) < 20:
        reasons.append("fewer than 20 unique completed dialogue lines")
    result_pairs = {str(row.get("language_pair")) for row in completed}
    required_pairs = {f"{source}-{target}" for source, target in RELEASE_LANGUAGE_PAIRS}
    if not required_pairs.issubset(result_pairs):
        reasons.append("completed runs do not cover both ko-en and en-ko")
    result_styles = {str(row.get("style", "")).casefold() for row in completed}
    if not RELEASE_STYLES.issubset(result_styles):
        reasons.append("completed runs do not cover all five required delivery styles")
    if len({str(row.get("actor_id")) for row in completed}) < 2:
        reasons.append("completed runs do not cover at least two target actors")
    if not {"two_stage", "direct"}.issubset({str(row.get("route")) for row in completed}):
        reasons.append("completed runs do not cover both synthesis routes")
    if failures:
        reasons.append(f"{len(failures)} runs failed or were skipped")
    if automated_failures:
        reasons.append(f"{len(automated_failures)} runs failed automated QA")
    if missing_ratings:
        reasons.append(f"{len(missing_ratings)} human ratings are missing")
    if low_ratings:
        reasons.append(f"{len(low_ratings)} human ratings are below {minimum_human_rating}")
    if not completed:
        reasons.append("no completed runs")
    return {
        "passed": not reasons,
        "minimum_human_rating": minimum_human_rating,
        "completed_runs": len(completed),
        "reasons": reasons,
        "missing_ratings": missing_ratings,
        "low_ratings": low_ratings,
    }


def load_benchmark_csv(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _validate_benchmark_inputs(corpus: BenchmarkCorpus) -> None:
    missing = sorted(
        {
            str(path)
            for case in corpus.cases
            for path in (case.source_audio, case.actor_reference)
            if not path.is_file()
        }
    )
    if missing:
        raise FileNotFoundError("benchmark inputs are missing: " + ", ".join(missing))


def run_benchmark(
    corpus_path: Path,
    output_dir: Path,
    settings: Settings,
    *,
    validate_release: bool = False,
    tier: BenchmarkTier | None = None,
) -> dict[str, object]:
    corpus_path = corpus_path.resolve(strict=True)
    corpus = BenchmarkCorpus.model_validate(read_json(corpus_path))
    if tier is not None:
        validate_tier_corpus(corpus, tier)
    if validate_release:
        validate_release_corpus(corpus)
    _validate_benchmark_inputs(corpus)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "benchmark-report.json"
    if report_path.exists():
        raise FileExistsError(
            f"benchmark evidence is immutable; choose a new output directory: {report_path}"
        )
    started_at = datetime.now(UTC)
    corpus_sha256 = file_sha256(corpus_path)
    manifest_sha256 = file_sha256(settings.model_manifest)
    dependencies = build_dependencies(settings)
    pipeline = DubbingPipeline(dependencies)
    rows: list[dict[str, object]] = []
    try:
        for case in corpus.cases:
            source_sha256 = file_sha256(case.source_audio)
            actor_reference_sha256 = file_sha256(case.actor_reference)
            for route in case.routes:
                if settings.model_backend == "demo" and route == "direct":
                    rows.append(
                        {
                            "case_id": case.id,
                            "source_audio": str(case.source_audio),
                            "source_sha256": source_sha256,
                            "source_text": case.source_text,
                            "target_text": case.target_text,
                            "target_duration_ms": case.target_duration_ms,
                            "style": case.style,
                            "language_pair": f"{case.source_language}-{case.target_language}",
                            "actor_id": case.actor_id,
                            "route": route,
                            "actor_reference_id": case.actor_reference_id,
                            "actor_reference": str(case.actor_reference),
                            "actor_reference_sha256": actor_reference_sha256,
                            "status": "skipped",
                            "error": "direct route is unavailable in demo mode",
                        }
                    )
                    continue
                for seed in case.seeds:
                    started = time.monotonic()
                    try:
                        render = pipeline.render(
                            LineDubbingRequest(
                                segment_id=f"benchmark_{case.id}",
                                source_audio=case.source_audio,
                                source_language=case.source_language,
                                target_language=case.target_language,
                                actor_reference_id=case.actor_reference_id,
                                actor_reference=case.actor_reference,
                                output_directory=output_dir / "renders" / case.id / route,
                                target_duration_ms=case.target_duration_ms,
                                source_text=case.source_text,
                                target_text=case.target_text,
                                route=route,
                                seed=seed,
                                target_emphasis_words=case.target_emphasis_words,
                                context=TranslationContext(
                                    character_relationship=case.relationship or "unspecified",
                                    register=case.register_label,
                                    lip_movement_matters=bool(case.lip_constraints),
                                    lip_constraints=case.lip_constraints,
                                    forbidden_mistranslations=tuple(case.forbidden_terms),
                                    proper_nouns=tuple(case.proper_nouns),
                                ),
                            )
                        )
                        qa = read_json(render.qa_report_path)
                        rows.append(
                            {
                                "case_id": case.id,
                                "source_audio": str(case.source_audio),
                                "source_sha256": source_sha256,
                                "source_text": case.source_text,
                                "target_text": case.target_text,
                                "target_duration_ms": case.target_duration_ms,
                                "style": case.style,
                                "language_pair": (f"{case.source_language}-{case.target_language}"),
                                "actor_id": case.actor_id,
                                "route": route,
                                "seed": seed,
                                "actor_reference_id": case.actor_reference_id,
                                "actor_reference": str(case.actor_reference),
                                "actor_reference_sha256": actor_reference_sha256,
                                "status": "complete",
                                "runtime_seconds": round(time.monotonic() - started, 3),
                                "render_id": render.id,
                                "output_path": str(render.output_path),
                                "output_sha256": render.output_sha256,
                                "qa_report_sha256": file_sha256(render.qa_report_path),
                                "translation_candidate": render.translation_candidate.text,
                                "performance_instruction": render.performance_instruction,
                                "models": json.dumps(
                                    render.models, ensure_ascii=False, sort_keys=True
                                ),
                                "duration_error_percent": qa["duration"]["duration_error_percent"],
                                "word_error_rate": qa["semantic"]["word_error_rate"],
                                "f0_correlation": qa["prosody"]["f0_correlation"],
                                "energy_correlation": qa["prosody"]["energy_correlation"],
                                "meaning_rating": "",
                                "performance_rating": "",
                                "voice_identity_rating": "",
                                "audio_quality_rating": "",
                                "passed": qa["passed"],
                                "oom": False,
                                "error": "",
                            }
                        )
                    except Exception as exc:
                        rows.append(
                            {
                                "case_id": case.id,
                                "source_audio": str(case.source_audio),
                                "source_sha256": source_sha256,
                                "source_text": case.source_text,
                                "target_text": case.target_text,
                                "target_duration_ms": case.target_duration_ms,
                                "style": case.style,
                                "language_pair": (f"{case.source_language}-{case.target_language}"),
                                "actor_id": case.actor_id,
                                "route": route,
                                "seed": seed,
                                "actor_reference_id": case.actor_reference_id,
                                "actor_reference": str(case.actor_reference),
                                "actor_reference_sha256": actor_reference_sha256,
                                "status": "failed",
                                "runtime_seconds": round(time.monotonic() - started, 3),
                                "error_type": type(exc).__name__,
                                "oom": isinstance(exc, MemoryError)
                                or "out of memory" in str(exc).casefold(),
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
    finally:
        dependencies.close()
    benchmark_identity = canonical_json_hash(
        {
            "corpus_sha256": corpus_sha256,
            "manifest_sha256": manifest_sha256,
            "tier": tier,
            "backend": settings.model_backend,
            "offline": settings.offline,
        }
    )
    report = {
        "schema_version": 2,
        "benchmark_identity": benchmark_identity,
        "corpus": corpus.name,
        "corpus_sha256": corpus_sha256,
        "model_backend": settings.model_backend,
        "manifest_hash": manifest_sha256,
        "model_manifest": json.loads(settings.model_manifest.read_text(encoding="utf-8")),
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "offline": settings.offline,
            "max_worker_memory_gb": settings.max_worker_memory_gb,
        },
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "results": rows,
        "tier": tier,
        "tier_corpus_validated": tier is not None,
        "release_corpus_validated": validate_release,
        "release_gate": evaluate_release_rows(rows) if validate_release else None,
    }
    atomic_write_json(report_path, report)
    fieldnames = sorted({key for row in rows for key in row})
    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(output_dir / "benchmark-results.csv", csv_buffer.getvalue())
    return report
