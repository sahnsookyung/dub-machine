from __future__ import annotations

import json
from pathlib import Path

import pytest

from dubcore.models import (
    TranslationBundle,
    TranslationCandidate,
    TranslationEvaluation,
    TranslationSet,
)
from dubcore.translation import (
    DurationEstimator,
    QwenTranslator,
    QwenTwoPassTranslator,
    TranslationContext,
    calibrate_candidate_durations,
    filter_duration_outliers,
    load_translation_file,
    rank_candidates,
)
from dubcore.translation_evaluation import (
    DeterministicTranslationEvaluator,
    candidate_evaluation_penalty,
)
from dubcore.worker_protocol import ModelSpec, WorkerRequest, WorkerResponse


def test_duration_estimator_learns_history_and_reuses_fitted_model() -> None:
    history = [
        {
            "language": "en",
            "actor_id": "actor_1",
            "text": "x" * characters,
            "characters": characters,
            "speech_rate": 3.0,
            "intensity": 0.5,
            "duration_ms": characters * 100,
        }
        for characters in range(5, 17)
    ]
    estimator = DurationEstimator(history)

    first = estimator.estimate("x" * 10, "en", "actor_1", speech_rate=3.0, intensity=0.5)
    second = estimator.estimate("x" * 11, "en", "actor_1", speech_rate=3.0, intensity=0.5)

    assert 800 <= first <= 1_200
    assert 900 <= second <= 1_300
    assert len(estimator._models) == 1


def test_duration_calibration_and_outlier_filtering() -> None:
    translations = TranslationSet(
        literal_translation="Wait.",
        candidates=[
            TranslationCandidate(text="Wait.", register="neutral", estimated_duration_ms=10_000),
            TranslationCandidate(
                text="Please wait.", register="neutral", estimated_duration_ms=10_000
            ),
        ],
    )
    calibrated = calibrate_candidate_durations(
        translations,
        DurationEstimator(),
        "en",
        None,
        speech_rate=3.0,
        intensity=0.5,
    )

    assert all(candidate.estimated_duration_ms < 2_000 for candidate in calibrated.candidates)
    plausible = filter_duration_outliers(calibrated.candidates, 500, tolerance=0.5)
    assert plausible


def test_candidate_penalty_combines_independent_evaluators() -> None:
    bundle = TranslationBundle(
        literal_translation="Wait.",
        candidates=[
            TranslationCandidate(text="Wait.", register="neutral", estimated_duration_ms=500)
        ],
        evaluations=[
            TranslationEvaluation(candidate_index=0, evaluator="deterministic", score=1.0),
            TranslationEvaluation(candidate_index=0, evaluator="cometkiwi", score=0.4),
        ],
    )

    assert candidate_evaluation_penalty(bundle, 0) == pytest.approx(0.3)


def test_deterministic_translation_evaluator_reports_all_policy_findings() -> None:
    bundle = TranslationBundle(
        literal_translation="Wait.",
        candidates=[
            TranslationCandidate(
                text="source forbidden",
                register="neutral",
                estimated_duration_ms=500,
            ),
            TranslationCandidate(
                text="안나 필수",
                register="neutral",
                estimated_duration_ms=500,
            ),
        ],
        evaluations=[TranslationEvaluation(candidate_index=1, evaluator="existing", score=0.5)],
    )
    context = TranslationContext(
        proper_nouns=("안나",),
        forbidden_mistranslations=("forbidden",),
        required_terms=("필수",),
    )

    evaluated = DeterministicTranslationEvaluator().evaluate(
        bundle,
        "source forbidden",
        "en",
        "ko",
        context=context,
    )

    first = evaluated.evaluations[1]
    assert {
        "missing_proper_nouns",
        "forbidden_translation",
        "missing_required_terminology",
        "wrong_script",
    } == set(first.hard_failures)
    assert first.warnings == ["unchanged_source_text"]
    assert first.score == 0
    assert evaluated.evaluations[0].evaluator == "existing"
    assert candidate_evaluation_penalty(evaluated, 0) == 100
    assert candidate_evaluation_penalty(evaluated, 99) == 0


def test_candidate_penalty_without_numeric_scores_is_zero() -> None:
    bundle = TranslationBundle(
        literal_translation="Wait.",
        candidates=[
            TranslationCandidate(text="Wait.", register="neutral", estimated_duration_ms=500)
        ],
        evaluations=[TranslationEvaluation(candidate_index=0, evaluator="human")],
    )
    assert candidate_evaluation_penalty(bundle, 0) == 0


def test_external_literal_keeps_literal_and_adaptation_model_provenance_separate() -> None:
    class AdaptationWorker:
        def run(self, request: WorkerRequest) -> WorkerResponse:
            assert request.stage == "dubbing_adaptation"
            return WorkerResponse(
                request_id=request.request_id,
                ok=True,
                result={
                    "candidates": [
                        {
                            "text": text,
                            "register": "neutral",
                            "estimated_duration_ms": 500,
                        }
                        for text in ("Wait.", "Hold on.", "Stay there.")
                    ]
                },
            )

        def close(self) -> None:
            return None

    model = ModelSpec(
        repository="mlx-community/Qwen3.5-9B-4bit",
        revision="1" * 40,
        license="Apache-2.0",
    )
    translator = QwenTwoPassTranslator(AdaptationWorker(), model)
    bundle = translator.adapt_literal(
        "Wait.",
        "기다려.",
        "ko",
        "en",
        500,
        [],
        TranslationContext(),
        literal_model_id=f"translation.translategemma_12b@{'2' * 40}",
    )

    assert bundle.literal_model_id.startswith("translation.translategemma_12b@")
    assert bundle.adaptation_model_id == f"{model.repository}@{model.revision}"
    assert len(bundle.candidates) == 3


class TranslationWorker:
    def __init__(self, *, empty_literal: bool = False, candidate_count: int = 3) -> None:
        self.empty_literal = empty_literal
        self.candidate_count = candidate_count
        self.stages: list[str] = []

    def run(self, request: WorkerRequest) -> WorkerResponse:
        self.stages.append(request.stage)
        if request.stage == "literal_translation":
            result = {"literal_translation": "" if self.empty_literal else "Wait."}
        else:
            result = {
                "candidates": [
                    {
                        "text": f"Wait {index}.",
                        "register": "neutral",
                        "estimated_duration_ms": 500 + index * 20,
                    }
                    for index in range(self.candidate_count)
                ],
                "literal_translation": "Wait.",
            }
        return WorkerResponse(request_id=request.request_id, ok=True, result=result)

    def close(self) -> None:
        return None


def _translation_model() -> ModelSpec:
    return ModelSpec(
        repository="mlx-community/Qwen3-8B-4bit",
        revision="3" * 40,
        license="Apache-2.0",
    )


def test_qwen_single_and_two_pass_translation_contracts() -> None:
    worker = TranslationWorker()
    context = TranslationContext(
        proper_nouns=("Seoul",),
        required_terms=("manager",),
        term_mappings=(("서울", "Seoul"),),
        translation_memory=(("기다려.", "Wait."),),
    )
    single = QwenTranslator(worker, _translation_model()).translate(
        "기다려.",
        "ko",
        "en",
        500,
        [],
        context,
    )
    assert len(single.candidates) == 3

    bundle = QwenTwoPassTranslator(worker, _translation_model()).translate_bundle(
        "기다려.",
        "ko",
        "en",
        500,
        [],
        context,
    )
    assert worker.stages == ["translation", "literal_translation", "dubbing_adaptation"]
    assert bundle.literal_translation == "Wait."
    assert bundle.adaptation_model_id.endswith("@" + "3" * 40)


def test_qwen_translation_rejects_incomplete_model_responses() -> None:
    with pytest.raises(ValueError, match="at least three"):
        QwenTranslator(
            TranslationWorker(candidate_count=2),
            _translation_model(),
        ).translate("source", "ko", "en", 500, [], TranslationContext())

    with pytest.raises(ValueError, match="no text"):
        QwenTwoPassTranslator(
            TranslationWorker(empty_literal=True),
            _translation_model(),
        ).translate_bundle("source", "ko", "en", 500, [], TranslationContext())

    with pytest.raises(ValueError, match="at least three"):
        QwenTwoPassTranslator(
            TranslationWorker(candidate_count=2),
            _translation_model(),
        ).adapt_literal(
            "literal",
            "source",
            "ko",
            "en",
            500,
            [],
            TranslationContext(),
            literal_model_id="literal@1",
        )


def test_candidate_ranking_fallback_and_translation_file_loading(tmp_path: Path) -> None:
    candidates = [
        TranslationCandidate(text="long", register="neutral", estimated_duration_ms=2_000),
        TranslationCandidate(text="fit", register="neutral", estimated_duration_ms=1_050),
    ]
    assert rank_candidates(candidates, 1_000)[0].text == "fit"
    assert filter_duration_outliers(candidates, 1_000, tolerance=0.01) == candidates

    path = tmp_path / "translation.json"
    path.write_text(
        json.dumps(
            {
                "literal_translation": "Wait.",
                "candidates": [
                    {
                        "text": "Wait.",
                        "register": "neutral",
                        "estimated_duration_ms": 500,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert load_translation_file(path).literal_translation == "Wait."
