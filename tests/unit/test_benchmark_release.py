from __future__ import annotations

import pytest

from dubcore.benchmark import (
    BenchmarkCorpus,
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
