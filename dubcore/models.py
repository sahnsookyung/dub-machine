from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

LanguageCode = Literal["ko", "en", "ja"]
RequestedRenderRoute = Literal[
    "auto",
    "expressive_vc",
    "direct_moss_local",
    "direct_moss_8b",
    "direct_chatterbox",
    "two_stage",
    "direct",
]
ResolvedRenderRoute = Literal[
    "expressive_vc",
    "direct_moss_local",
    "direct_moss_8b",
    "direct_chatterbox",
    "two_stage",
    "direct",
    "demo",
]
DeliveryLabel = Literal[
    "neutral",
    "restrained",
    "warm",
    "tense",
    "angry",
    "afraid",
    "sad",
    "urgent",
    "shouting",
    "whispered",
]


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


def utc_now() -> datetime:
    return datetime.now(UTC)


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Pause(FrozenModel):
    start_ms: Annotated[int, Field(ge=0)]
    duration_ms: Annotated[int, Field(ge=0)]
    after_word_index: int | None = None


class Emphasis(FrozenModel):
    word_index: Annotated[int, Field(ge=0)]
    strength: Annotated[float, Field(ge=0, le=1)]
    source_concept: str


class PerformanceProfile(FrozenModel):
    duration_ms: Annotated[int, Field(gt=0)]
    frame_hop_ms: Annotated[int, Field(gt=0)] = 10
    relative_f0_st: list[float | None]
    relative_energy_db: list[float]
    f0_confidence: list[float | None] = Field(default_factory=list)
    speech_mask_confidence: list[float] = Field(default_factory=list)
    pauses: list[Pause] = Field(default_factory=list)
    emphasis: list[Emphasis] = Field(default_factory=list)
    voiced_ratio: Annotated[float, Field(ge=0, le=1)]
    voiced_duration_ms: Annotated[int, Field(ge=0)] = 0
    speech_rate: Annotated[float, Field(ge=0)]
    speech_rate_unit: Literal[
        "words_per_second",
        "hangul_syllables_per_second",
        "japanese_morae_per_second",
    ] = "words_per_second"
    intensity: Annotated[float, Field(ge=0, le=1)]
    terminal_contour: Literal["rising", "falling", "level"]
    delivery_label: DeliveryLabel
    extractor_provenance: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def frame_series_are_aligned(self) -> PerformanceProfile:
        if len(self.relative_f0_st) != len(self.relative_energy_db):
            raise ValueError("pitch and energy frame series must have the same length")
        for name, values in (
            ("f0 confidence", self.f0_confidence),
            ("speech-mask confidence", self.speech_mask_confidence),
        ):
            if values and len(values) != len(self.relative_energy_db):
                raise ValueError(f"{name} series must align with the energy frame series")
        return self


class WordTimestamp(FrozenModel):
    text: str
    start_ms: Annotated[int, Field(ge=0)]
    end_ms: Annotated[int, Field(ge=0)]
    confidence: Annotated[float | None, Field(default=None, ge=0, le=1)]

    @model_validator(mode="after")
    def end_not_before_start(self) -> WordTimestamp:
        if self.end_ms < self.start_ms:
            raise ValueError("word end must not precede word start")
        return self


class AlignmentAnchor(FrozenModel):
    text: str
    start_ms: Annotated[int, Field(ge=0)]
    end_ms: Annotated[int, Field(ge=0)]
    unit: Literal["word", "character", "phrase"] = "word"
    confidence: Annotated[float | None, Field(default=None, ge=0, le=1)]
    source: str = "unknown"

    @model_validator(mode="after")
    def end_not_before_start(self) -> AlignmentAnchor:
        if self.end_ms < self.start_ms:
            raise ValueError("alignment end must not precede its start")
        return self


class Transcript(FrozenModel):
    text: str
    language: LanguageCode
    words: list[WordTimestamp] = Field(default_factory=list)
    average_confidence: Annotated[float | None, Field(default=None, ge=0, le=1)]
    no_speech_probability: Annotated[float | None, Field(default=None, ge=0, le=1)]
    corrected_by_user: bool = False

    @model_validator(mode="after")
    def word_timestamps_are_ordered(self) -> Transcript:
        previous_end = 0
        for word in self.words:
            if word.start_ms < previous_end:
                raise ValueError("word timestamps must be ordered and non-overlapping")
            previous_end = word.end_ms
        return self


class TranslationCandidate(FrozenModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_by_name=True,
        serialize_by_alias=True,
    )

    text: str
    register_label: str = Field(
        default="neutral",
        validation_alias="register",
        serialization_alias="register",
    )
    estimated_duration_ms: Annotated[int, Field(gt=0)]
    emphasis_words: list[str] = Field(default_factory=list)
    # Kept for manifest/schema-v1 compatibility. Ranking must use independent
    # evaluations, not a model's self-assessment.
    meaning_risk: Literal["low", "medium", "high"] = "medium"


class TranslationSet(FrozenModel):
    literal_translation: str
    candidates: list[TranslationCandidate] = Field(min_length=1, max_length=5)


class TerminologyFinding(FrozenModel):
    term: str
    kind: Literal["required", "forbidden", "proper_noun", "script"]
    severity: Literal["warning", "error"]
    message: str


class TranslationEvaluation(FrozenModel):
    candidate_index: Annotated[int, Field(ge=0)]
    evaluator: str
    score: float | None = None
    hard_failures: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error_spans: list[str] = Field(default_factory=list)


class TranslationBundle(FrozenModel):
    schema_version: Literal[1] = 1
    literal_translation: str
    candidates: list[TranslationCandidate] = Field(min_length=1, max_length=5)
    terminology: list[TerminologyFinding] = Field(default_factory=list)
    evaluations: list[TranslationEvaluation] = Field(default_factory=list)
    selected_candidate_index: int | None = Field(default=None, ge=0)
    literal_model_id: str | None = None
    adaptation_model_id: str | None = None

    def as_translation_set(self) -> TranslationSet:
        return TranslationSet(
            literal_translation=self.literal_translation,
            candidates=self.candidates,
        )


class ActorConsent(FrozenModel):
    granted: bool
    granted_by: str
    granted_at: datetime
    permitted_uses: list[str]
    expires_at: datetime | None = None
    evidence_uri: str | None = None

    @model_validator(mode="after")
    def valid_window_and_uses(self) -> ActorConsent:
        if self.granted_at.utcoffset() is None:
            raise ValueError("consent grant time must include a timezone")
        if self.expires_at is not None and self.expires_at.utcoffset() is None:
            raise ValueError("consent expiry must include a timezone")
        if self.expires_at is not None and self.expires_at <= self.granted_at:
            raise ValueError("consent expiry must be after the grant time")
        if len(set(self.permitted_uses)) != len(self.permitted_uses):
            raise ValueError("permitted uses must not contain duplicates")
        return self

    def permits(self, usage: str, at: datetime | None = None) -> bool:
        now = at or utc_now()
        return (
            self.granted
            and usage in self.permitted_uses
            and (self.expires_at is None or self.expires_at > now)
        )


class ConsentGrant(FrozenModel):
    id: str = Field(default_factory=lambda: new_id("consent"))
    actor_id: str
    version: Annotated[int, Field(ge=1)]
    granted: bool
    granted_by: str
    granted_at: datetime
    permitted_uses: list[str]
    expires_at: datetime | None = None
    evidence_uri: str | None = None
    evidence_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    revoked_at: datetime | None = None
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def valid_consent(self) -> ConsentGrant:
        ActorConsent(
            granted=self.granted,
            granted_by=self.granted_by,
            granted_at=self.granted_at,
            permitted_uses=self.permitted_uses,
            expires_at=self.expires_at,
            evidence_uri=self.evidence_uri,
        )
        if self.revoked_at is not None and self.revoked_at.utcoffset() is None:
            raise ValueError("consent revocation time must include a timezone")
        return self

    def permits(self, usage: str, at: datetime | None = None) -> bool:
        now = at or utc_now()
        return (
            self.granted
            and self.revoked_at is None
            and usage in self.permitted_uses
            and (self.expires_at is None or self.expires_at > now)
        )


class Actor(FrozenModel):
    id: str = Field(default_factory=lambda: new_id("actor"))
    name: str = Field(min_length=1, max_length=200)
    consent: ActorConsent
    active_consent_grant_id: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class AudioQuality(FrozenModel):
    duration_ms: int
    peak_dbfs: float
    rms_dbfs: float
    dc_offset: float
    clipped_sample_ratio: float
    silence_ratio: float
    snr_estimate_db: float
    issues: list[str] = Field(default_factory=list)


class ActorReference(FrozenModel):
    id: str = Field(default_factory=lambda: new_id("reference"))
    actor_id: str
    clip_id: str
    path: Path
    language: LanguageCode
    style: list[str]
    duration_ms: int
    median_f0_hz: float | None
    pitch_variability_st: float
    speech_rate: float
    voiced_ratio: float
    intensity: float
    snr_estimate_db: float
    transcript: str
    quality: AudioQuality
    speaker_embedding_model: str | None = None
    speaker_embedding_path: Path | None = None
    duplicate_of_reference_id: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class Project(FrozenModel):
    id: str = Field(default_factory=lambda: new_id("project"))
    name: str = Field(min_length=1, max_length=200)
    source_language: LanguageCode
    target_language: LanguageCode
    created_at: datetime = Field(default_factory=utc_now)


class GlossaryEntry(FrozenModel):
    id: str = Field(default_factory=lambda: new_id("term"))
    project_id: str
    source_language: LanguageCode
    target_language: LanguageCode
    source_term: str = Field(min_length=1, max_length=500)
    target_term: str = Field(default="", max_length=500)
    kind: Literal["required", "proper_noun", "forbidden"]
    case_sensitive: bool = False
    notes: str = Field(default="", max_length=2_000)
    created_at: datetime = Field(default_factory=utc_now)


class TranslationMemoryEntry(FrozenModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_by_name=True,
        serialize_by_alias=True,
    )

    id: str = Field(default_factory=lambda: new_id("tm"))
    project_id: str
    source_language: LanguageCode
    target_language: LanguageCode
    source_text: str = Field(min_length=1, max_length=20_000)
    target_text: str = Field(min_length=1, max_length=20_000)
    register_label: str = Field(
        default="neutral",
        max_length=200,
        validation_alias="register",
        serialization_alias="register",
    )
    approved_by: str = Field(min_length=1, max_length=200)
    source_segment_id: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class DiarizationTurn(FrozenModel):
    start_ms: Annotated[int, Field(ge=0)]
    end_ms: Annotated[int, Field(gt=0)]
    speaker_label: str = Field(min_length=1, max_length=200)
    confidence: Annotated[float | None, Field(default=None, ge=0, le=1)]
    overlap: bool = False

    @model_validator(mode="after")
    def valid_window(self) -> DiarizationTurn:
        if self.end_ms <= self.start_ms:
            raise ValueError("diarization turn end must be after start")
        return self


class AssistedPreview(FrozenModel):
    id: str = Field(default_factory=lambda: new_id("preview"))
    project_id: str
    media_id: str
    kind: Literal["diarization", "separation", "cleanup"]
    component_id: str
    source_path: Path
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    preview_path: Path
    residual_path: Path | None = None
    turns: list[DiarizationTurn] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    artifact_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class AssistedPreviewDecision(FrozenModel):
    id: str = Field(default_factory=lambda: new_id("decision"))
    preview_id: str
    approved: bool
    decided_by: str = Field(min_length=1, max_length=200)
    notes: str = Field(default="", max_length=2_000)
    created_at: datetime = Field(default_factory=utc_now)


class MediaProbe(FrozenModel):
    duration_ms: int
    audio_stream_index: int
    sample_rate: int
    channels: int
    channel_layout: str | None
    video_frame_rate: str | None
    format_name: str


class MediaAsset(FrozenModel):
    id: str = Field(default_factory=lambda: new_id("media"))
    project_id: str
    original_path: Path
    master_audio_path: Path
    analysis_audio_path: Path
    channel_paths: list[Path] = Field(default_factory=list)
    dialogue_source_path: Path | None = None
    dialogue_source: Literal["stem", "center", "downmix", "manual"]
    probe: MediaProbe
    created_at: datetime = Field(default_factory=utc_now)


class TranslationBrief(FrozenModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_by_name=True,
        serialize_by_alias=True,
    )

    relationship: str = ""
    register_label: str = Field(
        default="neutral",
        validation_alias="register",
        serialization_alias="register",
    )
    lip_constraints: str = ""
    forbidden_terms: list[str] = Field(default_factory=list)
    proper_nouns: list[str] = Field(default_factory=list)


class Segment(FrozenModel):
    id: str = Field(default_factory=lambda: new_id("segment"))
    project_id: str
    media_id: str | None = None
    start_ms: Annotated[int, Field(ge=0)]
    end_ms: Annotated[int, Field(gt=0)]
    source_language: LanguageCode
    target_language: LanguageCode
    source_speaker_id: str = "speaker_01"
    target_actor_id: str | None = None
    source_text: str = ""
    target_text: str = ""
    translation_brief: TranslationBrief = Field(default_factory=TranslationBrief)
    target_emphasis_words: list[str] = Field(default_factory=list)
    dialogue_pan: Annotated[float, Field(ge=-1, le=1)] = 0.0
    target_duration_ms: Annotated[int, Field(gt=0)]
    performance_profile_path: Path | None = None
    selected_actor_reference_id: str | None = None
    selected_render_id: str | None = None
    revision: Annotated[int, Field(ge=1)] = 1
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def valid_window(self) -> Segment:
        if self.end_ms <= self.start_ms:
            raise ValueError("segment end must be after start")
        if self.target_duration_ms != self.end_ms - self.start_ms:
            raise ValueError("target duration must match the segment window")
        return self


class RenderRatings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    meaning: Annotated[int | None, Field(default=None, ge=1, le=5)]
    performance: Annotated[int | None, Field(default=None, ge=1, le=5)]
    voice_identity: Annotated[int | None, Field(default=None, ge=1, le=5)]
    audio_quality: Annotated[int | None, Field(default=None, ge=1, le=5)]


class GenerationRecord(FrozenModel):
    candidate_index: Annotated[int, Field(ge=0)]
    candidate: TranslationCandidate
    seed: Annotated[int, Field(ge=0)]
    raw_path: Path | None = None
    donor_path: Path | None = None
    aligned_path: Path | None = None
    raw_duration_ms: Annotated[int | None, Field(default=None, gt=0)]
    aligned_duration_ms: Annotated[int | None, Field(default=None, gt=0)]
    timing_action: str | None = None
    accepted: bool = False
    error: str | None = None


class Artifact(FrozenModel):
    id: str
    kind: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    path: Path
    producer: str
    parameters_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_id: str | None = None
    model_revision: str | None = None
    input_artifact_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    failure: dict[str, Any] | None = None
    created_at: datetime = Field(default_factory=utc_now)


class StageRunStatus(StrEnum):
    RUNNING = "RUNNING"
    COMPLETE = "COMPLETE"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class StageRun(FrozenModel):
    id: str = Field(default_factory=lambda: new_id("stage"))
    job_id: str | None = None
    stage: str
    status: StageRunStatus = StageRunStatus.RUNNING
    request_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_id: str | None = None
    model_revision: str | None = None
    input_artifact_ids: list[str] = Field(default_factory=list)
    output_artifact_ids: list[str] = Field(default_factory=list)
    metrics: dict[str, int | float | str | bool | None] = Field(default_factory=dict)
    error: str | None = None
    started_at: datetime = Field(default_factory=utc_now)
    finished_at: datetime | None = None


class LicenseAcceptance(FrozenModel):
    id: str = Field(default_factory=lambda: new_id("license"))
    component_id: str
    license_id: str
    terms_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    accepted_by: str
    accepted_at: datetime = Field(default_factory=utc_now)


class RoutePromotion(FrozenModel):
    id: str = Field(default_factory=lambda: new_id("promotion"))
    source_language: LanguageCode
    target_language: LanguageCode
    delivery_label: DeliveryLabel | Literal["*"] = "*"
    route: ResolvedRenderRoute
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    benchmark_id: str
    active: bool = True
    created_at: datetime = Field(default_factory=utc_now)


PromotionCapability = Literal["asr", "alignment", "translation"]


class ComponentPromotion(FrozenModel):
    id: str = Field(default_factory=lambda: new_id("component-promotion"))
    source_language: LanguageCode
    target_language: LanguageCode
    delivery_label: DeliveryLabel | Literal["*"] = "*"
    capability: PromotionCapability
    component_id: str = Field(min_length=1, max_length=200)
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    benchmark_id: str = Field(min_length=1, max_length=100)
    active: bool = True
    created_at: datetime = Field(default_factory=utc_now)


class DeliveryProfile(FrozenModel):
    id: Literal["source_match", "ebu_r128", "streaming", "custom"]
    integrated_lufs: float | None = None
    true_peak_dbtp: float = Field(default=-1.0, le=0)
    loudness_range_lu: float | None = Field(default=None, gt=0)
    dialogue_match_limit_db: float = Field(default=6.0, ge=0, le=24)

    @model_validator(mode="after")
    def custom_requires_target(self) -> DeliveryProfile:
        if self.id in {"ebu_r128", "streaming", "custom"} and self.integrated_lufs is None:
            raise ValueError(f"{self.id} delivery requires integrated_lufs")
        return self


class RenderAttempt(FrozenModel):
    id: str = Field(default_factory=lambda: new_id("render"))
    segment_id: str
    segment_revision: Annotated[int, Field(ge=1)] = 1
    route: ResolvedRenderRoute
    requested_route: RequestedRenderRoute | None = None
    resolved_route: ResolvedRenderRoute | None = None
    models: dict[str, dict[str, Any]]
    seed: int
    translation_candidate: TranslationCandidate
    performance_instruction: str
    actor_reference_id: str
    actor_reference_path: Path
    raw_duration_ms: int
    final_duration_ms: int
    round_trip_asr: Transcript | None
    qa_report_path: Path
    output_path: Path
    alignment_path: Path | None = None
    watermark_present: bool
    artifact_ids: list[str] = Field(default_factory=list)
    stage_run_ids: list[str] = Field(default_factory=list)
    consent_grant_id: str | None = None
    timing_intervention: str | None = None
    qa_passed: bool | None = None
    output_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    generations: list[GenerationRecord] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class JobStatus(StrEnum):
    QUEUED = "QUEUED"
    RUNNING_INGEST = "RUNNING_INGEST"
    RUNNING_ASR = "RUNNING_ASR"
    RUNNING_TRANSLATION = "RUNNING_TRANSLATION"
    RUNNING_ANALYSIS = "RUNNING_ANALYSIS"
    RUNNING_TTS = "RUNNING_TTS"
    RUNNING_VOICE_CONVERSION = "RUNNING_VOICE_CONVERSION"
    RUNNING_QA = "RUNNING_QA"
    RUNNING_MIX = "RUNNING_MIX"
    RUNNING_EXPORT = "RUNNING_EXPORT"
    COMPLETE = "COMPLETE"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class JobCancelledError(RuntimeError):
    """Raised at a cooperative stage boundary after a cancellation request."""


class StaleRevisionError(ValueError):
    """An optimistic-concurrency write used an obsolete segment revision."""


class Job(FrozenModel):
    id: str = Field(default_factory=lambda: new_id("job"))
    kind: str
    entity_id: str
    status: JobStatus = JobStatus.QUEUED
    payload: dict[str, object] = Field(default_factory=dict)
    result: dict[str, object] | None = None
    error: str | None = None
    attempt_count: Annotated[int, Field(ge=0)] = 0
    started_at: datetime | None = None
    heartbeat_at: datetime | None = None
    cancel_requested: bool = False
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
