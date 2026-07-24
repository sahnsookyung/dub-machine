from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from dubcore.audio import analyze_audio_quality, audio_content_similarity
from dubcore.models import AlignmentAnchor, AudioQuality, PerformanceProfile, Transcript
from dubcore.ports import SpeakerVerifier


class SemanticQA(BaseModel):
    model_config = ConfigDict(frozen=True)
    word_error_rate: float
    character_error_rate: float
    missing_proper_nouns: list[str] = Field(default_factory=list)
    repeated_phrase: bool = False
    wrong_language: bool = False
    hallucinated_continuation: bool = False


class DurationQA(BaseModel):
    model_config = ConfigDict(frozen=True)
    target_duration_ms: int
    final_duration_ms: int
    duration_error_ms: int
    duration_error_percent: float
    start_error_ms: int
    end_error_ms: int
    largest_phrase_anchor_error_ms: int | None
    alignment_source: str = "asr_word_timestamps"
    passes: bool


class ProsodyQA(BaseModel):
    model_config = ConfigDict(frozen=True)
    f0_correlation: float | None
    energy_correlation: float | None
    pause_position_error_ms: float | None
    emphasis_agreement: float | None
    terminal_contour_agreement: bool


class ReferenceNoiseQA(BaseModel):
    model_config = ConfigDict(frozen=True)
    reference_snr_db: float | None = None
    output_snr_db: float
    snr_delta_db: float | None = None
    possible_noise_transfer: bool = False


class SpeakerIdentityQA(BaseModel):
    model_config = ConfigDict(frozen=True)
    verifier: str
    target_similarity: float | None = None
    source_similarity: float | None = None
    severe_source_leakage: bool = False


class RenderQAReport(BaseModel):
    model_config = ConfigDict(frozen=True)
    semantic: SemanticQA
    duration: DurationQA
    prosody: ProsodyQA
    audio: AudioQuality
    reference_noise: ReferenceNoiseQA
    speaker_identity: SpeakerIdentityQA
    passed: bool
    hard_failures: list[str] = Field(default_factory=list)
    advisories: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)


def _levenshtein(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, reference_item in enumerate(reference, start=1):
        current = [row]
        for column, hypothesis_item in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (reference_item != hypothesis_item),
                )
            )
        previous = current
    return previous[-1]


def semantic_qa(
    expected: str, transcript: Transcript, proper_nouns: list[str] | None = None
) -> SemanticQA:
    expected_words = expected.casefold().split()
    actual_words = transcript.text.casefold().split()
    expected_characters = list("".join(expected.casefold().split()))
    actual_characters = list("".join(transcript.text.casefold().split()))
    missing = [
        noun for noun in proper_nouns or [] if noun.casefold() not in transcript.text.casefold()
    ]
    repeated = any(
        actual_words[index : index + width] == actual_words[index + width : index + 2 * width]
        for width in range(2, min(5, len(actual_words) // 2) + 1)
        for index in range(len(actual_words) - 2 * width + 1)
    )
    scripts = {
        "hangul": re.compile(r"[\uac00-\ud7af]"),
        "kana": re.compile(r"[\u3040-\u30ff]"),
        "latin": re.compile(r"[A-Za-z]"),
    }
    expected_counts = {name: len(pattern.findall(expected)) for name, pattern in scripts.items()}
    expected_script = max(expected_counts, key=expected_counts.get)
    wrong_language = (
        expected_counts[expected_script] >= 2
        and len(scripts[expected_script].findall(transcript.text)) == 0
        and any(character.isalpha() for character in transcript.text)
    )
    compact_expected = "".join(expected_characters)
    compact_actual = "".join(actual_characters)
    hallucinated_continuation = bool(
        compact_expected
        and len(compact_actual)
        >= max(len(compact_expected) + 5, round(len(compact_expected) * 1.3))
    )
    return SemanticQA(
        word_error_rate=_levenshtein(expected_words, actual_words) / max(1, len(expected_words)),
        character_error_rate=_levenshtein(expected_characters, actual_characters)
        / max(1, len(expected_characters)),
        missing_proper_nouns=missing,
        repeated_phrase=repeated,
        wrong_language=wrong_language,
        hallucinated_continuation=hallucinated_continuation,
    )


def _resample_series(values: list[float | None] | list[float], count: int) -> np.ndarray:
    array = np.array([np.nan if value is None else value for value in values], dtype=np.float64)
    if array.size == 0 or count == 0:
        return np.array([], dtype=np.float64)
    finite = np.isfinite(array)
    if not np.any(finite):
        return np.full(count, np.nan)
    filled = np.interp(np.arange(len(array)), np.flatnonzero(finite), array[finite])
    return np.interp(np.linspace(0, len(array) - 1, count), np.arange(len(array)), filled)


def _correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    valid = np.isfinite(left) & np.isfinite(right)
    if np.sum(valid) < 3 or np.std(left[valid]) < 1e-8 or np.std(right[valid]) < 1e-8:
        return None
    return float(np.corrcoef(left[valid], right[valid])[0, 1])


def _dtw_pair(
    left: np.ndarray, right: np.ndarray, limit: int = 350
) -> tuple[np.ndarray, np.ndarray]:
    left = left[np.isfinite(left)]
    right = right[np.isfinite(right)]
    if left.size == 0 or right.size == 0:
        return left, right
    if left.size > limit:
        left = _resample_series(left.tolist(), limit)
    if right.size > limit:
        right = _resample_series(right.tolist(), limit)
    left_scale = max(float(np.std(left)), 1e-6)
    right_scale = max(float(np.std(right)), 1e-6)
    normalized_left = (left - np.mean(left)) / left_scale
    normalized_right = (right - np.mean(right)) / right_scale
    rows, columns = len(left), len(right)
    costs = np.full((rows + 1, columns + 1), np.inf, dtype=np.float64)
    costs[0, 0] = 0
    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            local = abs(normalized_left[row - 1] - normalized_right[column - 1])
            costs[row, column] = local + min(
                costs[row - 1, column],
                costs[row, column - 1],
                costs[row - 1, column - 1],
            )
    row, column = rows, columns
    path: list[tuple[int, int]] = []
    while row > 0 and column > 0:
        path.append((row - 1, column - 1))
        choice = int(
            np.argmin(
                [
                    costs[row - 1, column - 1],
                    costs[row - 1, column],
                    costs[row, column - 1],
                ]
            )
        )
        if choice == 0:
            row -= 1
            column -= 1
        elif choice == 1:
            row -= 1
        else:
            column -= 1
    path.reverse()
    return (
        np.array([left[left_index] for left_index, _ in path]),
        np.array([right[right_index] for _, right_index in path]),
    )


def prosody_qa(
    source: PerformanceProfile,
    output: PerformanceProfile,
    round_trip: Transcript | None = None,
    target_emphasis_words: list[str] | None = None,
) -> ProsodyQA:
    source_f0, output_f0 = _dtw_pair(
        _resample_series(source.relative_f0_st, len(source.relative_f0_st)),
        _resample_series(output.relative_f0_st, len(output.relative_f0_st)),
    )
    source_energy, output_energy = _dtw_pair(
        np.asarray(source.relative_energy_db, dtype=np.float64),
        np.asarray(output.relative_energy_db, dtype=np.float64),
    )
    pause_error = None
    if source.pauses and output.pauses:
        pairs = zip(source.pauses, output.pauses, strict=False)
        pause_error = float(np.mean([abs(left.start_ms - right.start_ms) for left, right in pairs]))
    source_emphasis = {item.source_concept.casefold() for item in source.emphasis}
    output_emphasis = {item.source_concept.casefold() for item in output.emphasis}
    agreement = None
    if source_emphasis and target_emphasis_words and round_trip:
        detected_indexes = {item.word_index for item in output.emphasis}
        target_indexes = {
            index
            for index, word in enumerate(round_trip.words)
            if word.text.strip(".,!?;:\"'").casefold()
            in {value.strip(".,!?;:\"'").casefold() for value in target_emphasis_words}
        }
        expected_count = min(len(source_emphasis), len(target_emphasis_words))
        matched = sum(
            any(abs(detected - target) <= 1 for detected in detected_indexes)
            for target in target_indexes
        )
        agreement = min(1.0, matched / expected_count) if expected_count else None
    elif source_emphasis:
        agreement = len(source_emphasis & output_emphasis) / len(source_emphasis)
    return ProsodyQA(
        f0_correlation=_correlation(source_f0, output_f0),
        energy_correlation=_correlation(source_energy, output_energy),
        pause_position_error_ms=pause_error,
        emphasis_agreement=agreement,
        terminal_contour_agreement=source.terminal_contour == output.terminal_contour,
    )


def build_qa_report(
    output_path: Path,
    expected_text: str,
    round_trip: Transcript,
    source_profile: PerformanceProfile,
    output_profile: PerformanceProfile,
    target_duration_ms: int,
    final_duration_ms: int,
    *,
    proper_nouns: list[str] | None = None,
    target_emphasis_words: list[str] | None = None,
    actor_reference_path: Path | None = None,
    source_audio_path: Path | None = None,
    speaker_verifier: SpeakerVerifier | None = None,
    alignment_anchors: list[AlignmentAnchor] | None = None,
) -> RenderQAReport:
    semantic = semantic_qa(expected_text, round_trip, proper_nouns)
    audio = analyze_audio_quality(output_path)
    error_ms = final_duration_ms - target_duration_ms
    start_error = round_trip.words[0].start_ms if round_trip.words else target_duration_ms
    end_error = (
        round_trip.words[-1].end_ms - target_duration_ms
        if round_trip.words
        else -target_duration_ms
    )
    expected_word_count = max(1, len(expected_text.split()))
    timing_anchors = alignment_anchors or round_trip.words
    anchors = [
        abs(anchor.end_ms - round((index + 1) * target_duration_ms / expected_word_count))
        for index, anchor in enumerate(timing_anchors[:expected_word_count])
    ]
    duration = DurationQA(
        target_duration_ms=target_duration_ms,
        final_duration_ms=final_duration_ms,
        duration_error_ms=error_ms,
        duration_error_percent=abs(error_ms) / target_duration_ms * 100,
        start_error_ms=start_error,
        end_error_ms=end_error,
        largest_phrase_anchor_error_ms=max(anchors) if anchors else None,
        alignment_source=(
            alignment_anchors[0].source if alignment_anchors else "asr_word_timestamps"
        ),
        passes=abs(error_ms) <= 100 or abs(error_ms) / target_duration_ms <= 0.05,
    )
    prosody = prosody_qa(
        source_profile,
        output_profile,
        round_trip,
        target_emphasis_words,
    )
    reference_quality = (
        analyze_audio_quality(actor_reference_path)
        if actor_reference_path is not None and actor_reference_path.is_file()
        else None
    )
    snr_delta = (
        audio.snr_estimate_db - reference_quality.snr_estimate_db
        if reference_quality is not None
        else None
    )
    reference_noise = ReferenceNoiseQA(
        reference_snr_db=reference_quality.snr_estimate_db if reference_quality else None,
        output_snr_db=audio.snr_estimate_db,
        snr_delta_db=snr_delta,
        possible_noise_transfer=snr_delta is not None and snr_delta < -6.0,
    )
    verifier_name = "acoustic-fallback-v1"
    speaker_verifier_failed = False
    if speaker_verifier is not None:
        try:
            target_similarity = (
                speaker_verifier.similarity(output_path, actor_reference_path)
                if actor_reference_path is not None and actor_reference_path.is_file()
                else None
            )
            source_similarity = (
                speaker_verifier.similarity(output_path, source_audio_path)
                if source_audio_path is not None and source_audio_path.is_file()
                else None
            )
            verifier_name = speaker_verifier.model_id
        except (RuntimeError, ValueError, OSError):
            speaker_verifier_failed = True
            target_similarity = None
            source_similarity = None
    else:
        target_similarity = None
        source_similarity = None
    if target_similarity is None and actor_reference_path is not None:
        target_similarity = audio_content_similarity(output_path, actor_reference_path)
    if source_similarity is None and source_audio_path is not None:
        source_similarity = audio_content_similarity(output_path, source_audio_path)
    if verifier_name == "acoustic-fallback-v1":
        severe_source_leakage = bool(
            source_similarity is not None
            and source_similarity > 0.995
            and (target_similarity is None or source_similarity > target_similarity + 0.02)
        )
    else:
        severe_source_leakage = bool(
            source_similarity is not None
            and source_similarity >= 0.75
            and (target_similarity is None or source_similarity > target_similarity + 0.1)
        )
    speaker_identity = SpeakerIdentityQA(
        verifier=verifier_name,
        target_similarity=target_similarity,
        source_similarity=source_similarity,
        severe_source_leakage=severe_source_leakage,
    )
    hard_failures: list[str] = []
    advisories: list[str] = []
    if "clipping" in audio.issues:
        hard_failures.append("clipping")
    advisories.extend(issue for issue in audio.issues if issue != "clipping")
    if semantic.word_error_rate > 0.35:
        advisories.append("semantic_mismatch")
    if semantic.missing_proper_nouns:
        hard_failures.append("missing_proper_nouns")
    if semantic.repeated_phrase:
        advisories.append("repeated_phrase")
    if semantic.wrong_language:
        hard_failures.append("wrong_language")
    if semantic.hallucinated_continuation:
        hard_failures.append("hallucinated_continuation")
    if not duration.passes:
        hard_failures.append("duration_mismatch")
    if severe_source_leakage:
        hard_failures.append("severe_source_identity_leakage")
    if reference_noise.possible_noise_transfer:
        advisories.append("possible_reference_noise_transfer")
    if speaker_verifier_failed:
        advisories.append("speaker_verifier_unavailable")
    if (
        verifier_name != "acoustic-fallback-v1"
        and target_similarity is not None
        and target_similarity < 0.35
    ):
        advisories.append("low_target_actor_similarity")
    flags = [*hard_failures, *advisories]
    return RenderQAReport(
        semantic=semantic,
        duration=duration,
        prosody=prosody,
        audio=audio,
        reference_noise=reference_noise,
        speaker_identity=speaker_identity,
        passed=not hard_failures,
        hard_failures=hard_failures,
        advisories=advisories,
        flags=flags,
    )
