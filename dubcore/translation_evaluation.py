from __future__ import annotations

import re

from dubcore.models import (
    LanguageCode,
    TerminologyFinding,
    TranslationBundle,
    TranslationEvaluation,
)
from dubcore.translation import TranslationContext

SCRIPT_PATTERNS = {
    "en": re.compile(r"[A-Za-z]"),
    "ko": re.compile(r"[\uac00-\ud7af]"),
    "ja": re.compile(r"[\u3040-\u30ff\u3400-\u9fff]"),
}


class DeterministicTranslationEvaluator:
    """License-free checks that never rely on a model's self-reported risk."""

    name = "deterministic-v1"

    def evaluate(
        self,
        bundle: TranslationBundle,
        source_text: str,
        source_language: LanguageCode,
        target_language: LanguageCode,
        *,
        context: TranslationContext,
    ) -> TranslationBundle:
        findings: list[TerminologyFinding] = []
        evaluations: list[TranslationEvaluation] = []
        target_pattern = SCRIPT_PATTERNS[target_language]
        for index, candidate in enumerate(bundle.candidates):
            hard_failures: list[str] = []
            warnings: list[str] = []
            text_folded = candidate.text.casefold()
            missing_names = [
                noun for noun in context.proper_nouns if noun.casefold() not in text_folded
            ]
            forbidden = [
                term for term in context.forbidden_mistranslations if term.casefold() in text_folded
            ]
            missing_required = [
                term for term in context.required_terms if term.casefold() not in text_folded
            ]
            if missing_names:
                hard_failures.append("missing_proper_nouns")
                findings.extend(
                    TerminologyFinding(
                        term=noun,
                        kind="proper_noun",
                        severity="error",
                        message=f"Candidate {index + 1} does not preserve the required name.",
                    )
                    for noun in missing_names
                )
            if forbidden:
                hard_failures.append("forbidden_translation")
                findings.extend(
                    TerminologyFinding(
                        term=term,
                        kind="forbidden",
                        severity="error",
                        message=f"Candidate {index + 1} contains a forbidden translation.",
                    )
                    for term in forbidden
                )
            if missing_required:
                hard_failures.append("missing_required_terminology")
                findings.extend(
                    TerminologyFinding(
                        term=term,
                        kind="required",
                        severity="error",
                        message=f"Candidate {index + 1} omits required terminology.",
                    )
                    for term in missing_required
                )
            alphabetic = [character for character in candidate.text if character.isalpha()]
            if len(alphabetic) >= 2 and not target_pattern.search(candidate.text):
                hard_failures.append("wrong_script")
                findings.append(
                    TerminologyFinding(
                        term=target_language,
                        kind="script",
                        severity="error",
                        message=f"Candidate {index + 1} does not use the expected target script.",
                    )
                )
            if candidate.text.strip().casefold() == source_text.strip().casefold() and (
                source_language != target_language
            ):
                warnings.append("unchanged_source_text")
            score = max(0.0, 1.0 - len(hard_failures) * 0.5 - len(warnings) * 0.1)
            evaluations.append(
                TranslationEvaluation(
                    candidate_index=index,
                    evaluator=self.name,
                    score=score,
                    hard_failures=hard_failures,
                    warnings=warnings,
                )
            )
        return bundle.model_copy(
            update={
                "terminology": findings,
                "evaluations": [*bundle.evaluations, *evaluations],
            }
        )


def candidate_evaluation_penalty(bundle: TranslationBundle, candidate_index: int) -> float:
    matching = [value for value in bundle.evaluations if value.candidate_index == candidate_index]
    if not matching:
        return 0.0
    if any(value.hard_failures for value in matching):
        return 100.0
    scores = [value.score for value in matching if value.score is not None]
    # Every configured evaluator is an independent signal. Taking the maximum
    # would let the deterministic baseline (normally 1.0) erase a weaker
    # COMET/XCOMET result completely.
    return 1.0 - (sum(scores) / len(scores)) if scores else 0.0
