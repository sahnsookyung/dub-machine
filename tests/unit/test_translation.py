from __future__ import annotations

import pytest

from dubcore.models import (
    TranslationBundle,
    TranslationCandidate,
    TranslationEvaluation,
    TranslationSet,
)
from dubcore.translation import (
    DurationEstimator,
    QwenTwoPassTranslator,
    TranslationContext,
    calibrate_candidate_durations,
    filter_duration_outliers,
)
from dubcore.translation_evaluation import candidate_evaluation_penalty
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
