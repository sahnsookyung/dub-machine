from __future__ import annotations

import hashlib
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Protocol
from uuid import uuid4

from dubcore.models import (
    Emphasis,
    LanguageCode,
    TranslationBundle,
    TranslationCandidate,
    TranslationSet,
)
from dubcore.worker_protocol import ModelSpec, WorkerClient, WorkerRequest


@dataclass(frozen=True)
class TranslationContext:
    previous_line: str = ""
    next_line: str = ""
    character_relationship: str = "unspecified"
    register: str = "neutral"
    lip_movement_matters: bool = False
    lip_constraints: str = ""
    forbidden_mistranslations: tuple[str, ...] = ()
    proper_nouns: tuple[str, ...] = ()
    required_terms: tuple[str, ...] = ()
    term_mappings: tuple[tuple[str, str], ...] = ()
    translation_memory: tuple[tuple[str, str], ...] = ()


class Translator(Protocol):
    def translate(
        self,
        source_text: str,
        source_language: LanguageCode,
        target_language: LanguageCode,
        target_duration_ms: int,
        emphasis: list[Emphasis],
        context: TranslationContext,
    ) -> TranslationSet: ...


class DurationEstimator:
    """Small local estimator that can learn per-language/actor pacing from render history."""

    DEFAULT_CHARS_PER_SECOND: ClassVar[dict[str, float]] = {
        "en": 14.0,
        "ko": 9.0,
        "ja": 8.0,
    }

    def __init__(self, history: list[dict[str, object]] | None = None) -> None:
        self.history = history or []
        self._models: dict[tuple[LanguageCode, str | None], object] = {}

    def estimate(
        self,
        text: str,
        language: LanguageCode,
        actor_id: str | None = None,
        *,
        speech_rate: float = 0.0,
        intensity: float = 0.5,
    ) -> int:
        matching = [
            row
            for row in self.history
            if row.get("language") == language
            and (actor_id is None or row.get("actor_id") == actor_id)
            and int(row.get("characters", 0)) > 0
            and int(row.get("duration_ms", 0)) > 0
        ]
        if len(matching) >= 12:
            try:
                from sklearn.ensemble import GradientBoostingRegressor

                cache_key = (language, actor_id)
                model = self._models.get(cache_key)
                if model is None:
                    training = [
                        self._features(
                            str(row.get("text", "x" * int(row["characters"]))),
                            float(row.get("speech_rate", 0.0)),
                            float(row.get("intensity", 0.5)),
                        )
                        for row in matching
                    ]
                    durations = [int(row["duration_ms"]) for row in matching]
                    model = GradientBoostingRegressor(
                        loss="huber", max_depth=2, n_estimators=60, random_state=0
                    )
                    model.fit(training, durations)
                    self._models[cache_key] = model
                prediction = model.predict([self._features(text, speech_rate, intensity)])[0]
                return max(250, round(float(prediction)))
            except ImportError:
                pass
        if matching:
            milliseconds_per_character = statistics.median(
                int(row["duration_ms"]) / int(row["characters"]) for row in matching
            )
        else:
            milliseconds_per_character = 1000 / self.DEFAULT_CHARS_PER_SECOND[language]
        punctuation_pause = sum(text.count(mark) for mark in ",;:—…") * 130
        terminal_pause = sum(text.count(mark) for mark in ".?!") * 90
        return max(
            250,
            round(
                len(text.replace(" ", "")) * milliseconds_per_character
                + punctuation_pause
                + terminal_pause
            ),
        )

    @staticmethod
    def _features(text: str, speech_rate: float, intensity: float) -> list[float]:
        compact = text.replace(" ", "")
        return [
            len(compact),
            DurationEstimator._syllable_proxy(text),
            sum(text.count(mark) for mark in ",;:—…"),
            sum(text.count(mark) for mark in ".?!"),
            speech_rate,
            intensity,
        ]

    @staticmethod
    def _syllable_proxy(text: str) -> int:
        import re

        hangul = len(re.findall(r"[\uac00-\ud7af]", text))
        japanese = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff]", text))
        latin_groups = len(re.findall(r"[aeiouy]+", text.casefold()))
        return max(1, hangul + japanese + latin_groups)


def build_translation_prompt(
    source_text: str,
    source_language: LanguageCode,
    target_language: LanguageCode,
    target_duration_ms: int,
    emphasis: list[Emphasis],
    context: TranslationContext,
    *,
    literal_translation: str | None = None,
) -> str:
    contract = {
        "literal_translation": "string",
        "candidates": [
            {
                "text": "string",
                "register": "string",
                "estimated_duration_ms": "integer",
                "emphasis_words": ["string"],
                "meaning_risk": "medium",
            }
        ],
    }
    request = {
        "task": "duration-constrained dubbing adaptation",
        "rules": [
            "Return JSON only, matching the contract.",
            "Provide 3 to 5 meaning-preserving candidates.",
            "Do not invent facts or add a continuation.",
            "Map emphasis by concept rather than source word position.",
            "Do not self-evaluate meaning risk; that field is compatibility-only.",
        ],
        "source_language": source_language,
        "target_language": target_language,
        "previous_line": context.previous_line,
        "current_line": source_text,
        "literal_translation": literal_translation,
        "next_line": context.next_line,
        "character_relationship": context.character_relationship,
        "register": context.register,
        "target_duration_ms": target_duration_ms,
        "emphasis_concepts": [item.source_concept for item in emphasis],
        "lip_movement_matters": context.lip_movement_matters,
        "lip_constraints": context.lip_constraints,
        "forbidden_mistranslations": list(context.forbidden_mistranslations),
        "proper_nouns": list(context.proper_nouns),
        "required_terms": list(context.required_terms),
        "terminology_mappings": [
            {"source": source, "target": target} for source, target in context.term_mappings
        ],
        "approved_translation_memory": [
            {"source": source, "target": target} for source, target in context.translation_memory
        ],
        "output_contract": contract,
    }
    return json.dumps(request, ensure_ascii=False)


class DemoTranslator:
    def __init__(self, estimator: DurationEstimator | None = None) -> None:
        self.estimator = estimator or DurationEstimator()

    def translate(
        self,
        source_text: str,
        source_language: LanguageCode,
        target_language: LanguageCode,
        target_duration_ms: int,
        emphasis: list[Emphasis],
        context: TranslationContext,
    ) -> TranslationSet:
        # Demo mode never pretends to translate. It makes the manual-review requirement explicit.
        candidate = TranslationCandidate(
            text=source_text,
            register=context.register,
            estimated_duration_ms=self.estimator.estimate(source_text, target_language),
            emphasis_words=[item.source_concept for item in emphasis],
            meaning_risk="high" if source_language != target_language else "low",
        )
        return TranslationSet(literal_translation=source_text, candidates=[candidate])


class QwenTranslator:
    def __init__(self, worker: WorkerClient, model: ModelSpec, *, offline: bool = True) -> None:
        self.worker = worker
        self.model = model
        self.offline = offline

    def translate(
        self,
        source_text: str,
        source_language: LanguageCode,
        target_language: LanguageCode,
        target_duration_ms: int,
        emphasis: list[Emphasis],
        context: TranslationContext,
    ) -> TranslationSet:
        prompt = build_translation_prompt(
            source_text,
            source_language,
            target_language,
            target_duration_ms,
            emphasis,
            context,
        )
        response = self.worker.run(
            WorkerRequest(
                request_id=uuid4().hex,
                stage="translation",
                model=self.model,
                offline=self.offline,
                payload={
                    "prompt": prompt,
                    "temperature": 0.45,
                    "max_tokens": 1200,
                    "seed": int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:4], "big"),
                },
            )
        )
        translations = TranslationSet.model_validate(response.result)
        if len(translations.candidates) < 3:
            raise ValueError("translation model must return at least three candidates")
        return translations


class QwenTwoPassTranslator(QwenTranslator):
    """Keep literal fidelity and duration-aware adaptation as separate model calls."""

    def adapt_literal(
        self,
        literal: str,
        source_text: str,
        source_language: LanguageCode,
        target_language: LanguageCode,
        target_duration_ms: int,
        emphasis: list[Emphasis],
        context: TranslationContext,
        *,
        literal_model_id: str,
    ) -> TranslationBundle:
        adaptation_prompt = build_translation_prompt(
            source_text,
            source_language,
            target_language,
            target_duration_ms,
            emphasis,
            context,
            literal_translation=literal,
        )
        adaptation_response = self.worker.run(
            WorkerRequest(
                request_id=uuid4().hex,
                stage="dubbing_adaptation",
                model=self.model,
                offline=self.offline,
                payload={
                    "prompt": adaptation_prompt,
                    "temperature": 0.45,
                    "max_tokens": 1200,
                    "seed": int.from_bytes(
                        hashlib.sha256(adaptation_prompt.encode()).digest()[:4], "big"
                    ),
                },
            )
        )
        payload = dict(adaptation_response.result)
        payload["literal_translation"] = literal
        translations = TranslationSet.model_validate(payload)
        if len(translations.candidates) < 3:
            raise ValueError("dubbing adaptation must return at least three candidates")
        return TranslationBundle(
            literal_translation=literal,
            candidates=translations.candidates,
            literal_model_id=literal_model_id,
            adaptation_model_id=f"{self.model.repository}@{self.model.revision}",
        )

    def translate_bundle(
        self,
        source_text: str,
        source_language: LanguageCode,
        target_language: LanguageCode,
        target_duration_ms: int,
        emphasis: list[Emphasis],
        context: TranslationContext,
    ) -> TranslationBundle:
        literal_prompt = json.dumps(
            {
                "task": "literal dialogue translation",
                "rules": [
                    "Return JSON only.",
                    "Preserve every fact, name, polarity, and relationship.",
                    "Do not optimize wording for duration in this pass.",
                ],
                "source_language": source_language,
                "target_language": target_language,
                "source_text": source_text,
                "proper_nouns": list(context.proper_nouns),
                "required_terms": list(context.required_terms),
                "terminology_mappings": [
                    {"source": source, "target": target} for source, target in context.term_mappings
                ],
                "approved_translation_memory": [
                    {"source": source, "target": target}
                    for source, target in context.translation_memory
                ],
                "output_contract": {"literal_translation": "string"},
            },
            ensure_ascii=False,
        )
        literal_response = self.worker.run(
            WorkerRequest(
                request_id=uuid4().hex,
                stage="literal_translation",
                model=self.model,
                offline=self.offline,
                payload={
                    "prompt": literal_prompt,
                    "temperature": 0.0,
                    "max_tokens": 500,
                    "seed": int.from_bytes(
                        hashlib.sha256(literal_prompt.encode()).digest()[:4], "big"
                    ),
                },
            )
        )
        literal = str(literal_response.result.get("literal_translation", "")).strip()
        if not literal:
            raise ValueError("literal translation pass returned no text")
        return self.adapt_literal(
            literal,
            source_text,
            source_language,
            target_language,
            target_duration_ms,
            emphasis,
            context,
            literal_model_id=f"{self.model.repository}@{self.model.revision}",
        )

    def translate(
        self,
        source_text: str,
        source_language: LanguageCode,
        target_language: LanguageCode,
        target_duration_ms: int,
        emphasis: list[Emphasis],
        context: TranslationContext,
    ) -> TranslationSet:
        return self.translate_bundle(
            source_text,
            source_language,
            target_language,
            target_duration_ms,
            emphasis,
            context,
        ).as_translation_set()


def rank_candidates(
    candidates: list[TranslationCandidate], target_duration_ms: int
) -> list[TranslationCandidate]:
    return sorted(
        candidates,
        key=lambda candidate: (
            abs(candidate.estimated_duration_ms - target_duration_ms) / target_duration_ms
        ),
    )


def calibrate_candidate_durations(
    translations: TranslationSet,
    estimator: DurationEstimator,
    language: LanguageCode,
    actor_id: str | None,
    *,
    speech_rate: float,
    intensity: float,
) -> TranslationSet:
    candidates = [
        candidate.model_copy(
            update={
                "estimated_duration_ms": estimator.estimate(
                    candidate.text,
                    language,
                    actor_id,
                    speech_rate=speech_rate,
                    intensity=intensity,
                )
            }
        )
        for candidate in translations.candidates
    ]
    return translations.model_copy(update={"candidates": candidates})


def filter_duration_outliers(
    candidates: list[TranslationCandidate], target_duration_ms: int, *, tolerance: float = 0.35
) -> list[TranslationCandidate]:
    plausible = [
        candidate
        for candidate in candidates
        if abs(candidate.estimated_duration_ms - target_duration_ms) / target_duration_ms
        <= tolerance
    ]
    return plausible or candidates


def load_translation_file(path: Path) -> TranslationSet:
    with path.open(encoding="utf-8") as handle:
        return TranslationSet.model_validate(json.load(handle))
