from __future__ import annotations

import pytest

from dubcore.benchmark import (
    BenchmarkCorpus,
    PromotionObservation,
    evaluate_promotion_observations,
    evaluate_release_rows,
    validate_release_corpus,
    validate_tier_corpus,
)


def _release_cases() -> list[dict[str, object]]:
    styles = ["neutral", "tense", "angry", "soft", "shouting"]
    return [
        {
            "id": f"line_{index:02d}",
            "source_audio": f"/source/{index}.wav",
            "source_language": "ko" if index % 2 == 0 else "en",
            "target_language": "en" if index % 2 == 0 else "ko",
            "source_text": "source",
            "target_text": "target",
            "target_duration_ms": 1000,
            "actor_id": f"actor_{index % 2}",
            "actor_reference_id": f"reference_{index % 2}",
            "actor_reference": f"/reference/{index % 2}.wav",
            "style": styles[index % len(styles)],
            "routes": ["two_stage", "direct"],
            "seeds": [7],
        }
        for index in range(20)
    ]


def test_release_corpus_enforces_planned_coverage() -> None:
    corpus = BenchmarkCorpus(name="release", cases=_release_cases())
    validate_release_corpus(corpus)

    incomplete = corpus.model_copy(update={"cases": corpus.cases[:5]})
    with pytest.raises(ValueError, match="at least 20"):
        validate_release_corpus(incomplete)


def test_release_results_require_automated_and_four_part_human_acceptance() -> None:
    cases = _release_cases()
    rows = []
    for case in cases:
        for route in ("two_stage", "direct"):
            rows.append(
                {
                    "case_id": case["id"],
                    "language_pair": (f"{case['source_language']}-{case['target_language']}"),
                    "style": case["style"],
                    "actor_id": case["actor_id"],
                    "route": route,
                    "seed": 7,
                    "status": "complete",
                    "passed": True,
                    "meaning_rating": 3,
                    "performance_rating": 4,
                    "voice_identity_rating": 3,
                    "audio_quality_rating": 5,
                }
            )

    assert evaluate_release_rows(rows)["passed"] is True
    rows[0]["voice_identity_rating"] = ""
    result = evaluate_release_rows(rows)
    assert result["passed"] is False
    assert result["missing_ratings"]


def test_smoke_tier_requires_thirty_lines_and_all_six_directions() -> None:
    directions = [
        ("ko", "en"),
        ("en", "ko"),
        ("ko", "ja"),
        ("ja", "ko"),
        ("en", "ja"),
        ("ja", "en"),
    ]
    cases = []
    for index in range(30):
        source_language, target_language = directions[index % len(directions)]
        cases.append(
            {
                **_release_cases()[index % 20],
                "id": f"smoke_{index}",
                "source_language": source_language,
                "target_language": target_language,
            }
        )
    corpus = BenchmarkCorpus(name="smoke", cases=cases)
    validate_tier_corpus(corpus, "smoke")

    with pytest.raises(ValueError, match="smoke requires at least 30"):
        validate_tier_corpus(corpus.model_copy(update={"cases": corpus.cases[:-1]}), "smoke")


def test_development_tier_reports_actor_condition_direction_and_duplicate_gaps() -> None:
    duplicated = {
        **_release_cases()[0],
        "id": "duplicate",
        "source_language": "ko",
        "target_language": "en",
        "actor_id": "one",
        "style": "neutral",
    }
    corpus = BenchmarkCorpus(name="incomplete", cases=[duplicated] * 150)
    with pytest.raises(ValueError) as error:
        validate_tier_corpus(corpus, "development")
    message = str(error.value)
    assert "missing language directions" in message
    assert "at least three consented actors" in message
    assert "missing conditions" in message
    assert "case ids must be unique" in message


def test_promotion_gate_parameter_and_safety_failure_paths() -> None:
    observation = PromotionObservation(
        line_id="line",
        rater_id="rater",
        source_language="ko",
        target_language="en",
        delivery_label="neutral",
        incumbent_route="control",
        candidate_route="candidate",
        preference="tie",
        primary_delta=-1,
        meaning_delta=-1,
        actor_identity_delta=-1,
        safety_passed=False,
    )
    with pytest.raises(ValueError, match="minimum_raters"):
        evaluate_promotion_observations([observation], minimum_raters_per_line=0)
    with pytest.raises(ValueError, match="minimum_lines"):
        evaluate_promotion_observations([observation], minimum_lines_per_cell=0)
    report = evaluate_promotion_observations(
        [observation],
        minimum_raters_per_line=1,
        minimum_lines_per_cell=1,
    )
    reasons = report["cells"][0]["reasons"]
    assert "primary-dimension 95% confidence interval does not improve" in reasons
    assert "meaning is not non-inferior" in reasons
    assert "actor identity is not non-inferior" in reasons
    assert "a safety-critical observation failed" in reasons
    assert report["cells"][0]["pairwise_preference"] == 0

    with pytest.raises(ValueError, match="must differ"):
        PromotionObservation.model_validate(
            {
                **observation.model_dump(),
                "candidate_route": observation.incumbent_route,
            }
        )


def test_release_gate_reports_all_missing_evidence_for_empty_results() -> None:
    report = evaluate_release_rows([])
    assert not report["passed"]
    assert "no completed runs" in report["reasons"]
    assert "completed runs do not cover both ko-en and en-ko" in report["reasons"]
    assert "completed runs do not cover all five required delivery styles" in report["reasons"]
    assert "completed runs do not cover both synthesis routes" in report["reasons"]
