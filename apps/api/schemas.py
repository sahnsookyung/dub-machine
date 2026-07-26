from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dubcore.benchmark import PromotionObservation
from dubcore.models import (
    DeliveryLabel,
    Emphasis,
    LanguageCode,
    Pause,
    PromotionCapability,
    RenderRatings,
    RequestedRenderRoute,
    Transcript,
    TranslationBrief,
)


class ProjectCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=200)
    source_language: LanguageCode
    target_language: LanguageCode


class MediaIngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_path: Path
    dialogue_source: Literal["stem", "center", "downmix", "manual"] = "downmix"
    manual_dialogue_path: Path | None = None


class SegmentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    media_id: str | None = None
    source_speaker_id: str = Field(default="speaker_01", min_length=1, max_length=200)
    target_actor_id: str | None = None
    source_text: str = Field(default="", max_length=20_000)
    target_text: str = Field(default="", max_length=20_000)
    translation_brief: TranslationBrief = Field(default_factory=TranslationBrief)
    target_emphasis_words: list[str] = Field(default_factory=list)
    dialogue_pan: float = Field(default=0.0, ge=-1, le=1)


class SegmentUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_revision: int | None = Field(default=None, ge=1)
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, gt=0)
    source_speaker_id: str | None = Field(default=None, min_length=1, max_length=200)
    media_id: str | None = None
    translation_brief: TranslationBrief | None = None
    target_emphasis_words: list[str] | None = None
    dialogue_pan: float | None = Field(default=None, ge=-1, le=1)

    @model_validator(mode="after")
    def has_update(self) -> SegmentUpdate:
        if all(
            value is None
            for value in (
                self.start_ms,
                self.end_ms,
                self.source_speaker_id,
                self.media_id,
                self.translation_brief,
                self.target_emphasis_words,
                self.dialogue_pan,
            )
        ):
            raise ValueError("at least one segment field must be provided")
        return self


class TranscriptUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_text: str = Field(min_length=1, max_length=20_000)
    expected_revision: int | None = Field(default=None, ge=1)


class PerformanceUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    delivery_label: DeliveryLabel | None = None
    intensity: float | None = Field(default=None, ge=0, le=1)
    pauses: list[Pause] | None = None
    emphasis: list[Emphasis] | None = None
    expected_revision: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def has_update(self) -> PerformanceUpdate:
        if (
            self.delivery_label is None
            and self.intensity is None
            and self.pauses is None
            and self.emphasis is None
        ):
            raise ValueError("at least one performance field is required")
        return self


class TranslationUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_text: str = Field(min_length=1, max_length=20_000)
    emphasis_words: list[str] = Field(default_factory=list)
    expected_revision: int | None = Field(default=None, ge=1)


class SegmentActorUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_actor_id: str
    actor_reference_id: str | None = None
    expected_revision: int | None = Field(default=None, ge=1)


class ActorCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=200)
    consent_granted: bool
    consent_granted_by: str = Field(min_length=1)
    consent_granted_at: datetime
    permitted_uses: list[str] = Field(min_length=1)
    consent_expires_at: datetime | None = None
    evidence_uri: str | None = None


class ActorConsentUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    consent_granted: bool
    consent_granted_by: str = Field(min_length=1)
    consent_granted_at: datetime
    permitted_uses: list[str] = Field(min_length=1)
    consent_expires_at: datetime | None = None
    evidence_uri: str | None = None


class ReferenceCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_path: Path
    language: LanguageCode
    styles: list[str] = Field(min_length=1)
    transcript: Transcript
    clip_id: str | None = None


class SegmentActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    media_id: str | None = None
    expected_revision: int | None = Field(default=None, ge=1)


class TranslationActionRequest(SegmentActionRequest):
    literal_pack: Literal["core", "translategemma"] = "core"
    quality_pack: Literal["core", "licensed", "cometkiwi", "xcomet"] = "core"


class RenderRequest(SegmentActionRequest):
    actor_reference_id: str | None = None
    route: RequestedRenderRoute = "auto"
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    quality_pack: Literal["core", "licensed", "cometkiwi", "xcomet"] = "core"


class RatingUpdate(RenderRatings):
    pass


class MixRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    background_path: Path | None = None
    duck_original: bool = False
    delivery_profile: Literal["source_match", "ebu_r128", "streaming", "custom"] = "source_match"
    integrated_lufs: float | None = Field(default=None, ge=-36, le=-5)
    true_peak_dbtp: float = Field(default=-1.0, ge=-6, le=0)
    loudness_range_lu: float | None = Field(default=None, gt=0, le=30)
    assisted_preview_id: str | None = None


class ExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_media_path: Path | None = None
    media_rights_statement: str = Field(min_length=1)


class SceneProcessRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    media_id: str | None = None
    steps: list[Literal["transcribe", "analyze", "translate", "render"]] = Field(
        default_factory=lambda: ["transcribe", "analyze", "translate", "render"]
    )
    speaker_actor_mapping: dict[str, str] = Field(default_factory=dict)
    route: RequestedRenderRoute = "auto"
    seed: int = Field(default=0, ge=0, le=2**31 - 1)


class LicenseAcceptanceCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    component_id: str = Field(min_length=1, max_length=200)
    terms_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    accepted_by: str = Field(min_length=1, max_length=200)


class RoutePromotionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_language: LanguageCode
    target_language: LanguageCode
    delivery_label: DeliveryLabel | Literal["*"] = "*"
    route: Literal[
        "expressive_vc",
        "direct_moss_local",
        "direct_moss_8b",
        "direct_chatterbox",
    ]
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    benchmark_id: str = Field(min_length=1)


class ComponentPromotionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_language: LanguageCode
    target_language: LanguageCode
    delivery_label: DeliveryLabel | Literal["*"] = "*"
    capability: PromotionCapability
    component_id: str = Field(min_length=1, max_length=200)
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    benchmark_id: str = Field(min_length=1, max_length=100)


class BenchmarkComparisonCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    benchmark_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
    observations: list[PromotionObservation] = Field(min_length=1)
    noninferiority_margin: float = Field(default=0.0, ge=0, le=1)


class StorageCleanupRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dry_run: bool = True
    older_than_hours: int = Field(default=24, ge=24, le=24 * 365)
    max_items: int = Field(default=1_000, ge=1, le=10_000)


class GlossaryEntryCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_term: str = Field(min_length=1, max_length=500)
    target_term: str = Field(default="", max_length=500)
    kind: Literal["required", "proper_noun", "forbidden"]
    case_sensitive: bool = False
    notes: str = Field(default="", max_length=2_000)


class TranslationMemoryCreate(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        validate_by_name=True,
        serialize_by_alias=True,
    )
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


class AssistedPreviewCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    media_id: str
    kind: Literal["diarization", "separation", "cleanup"]
    component_id: str | None = None


class AssistedPreviewDecisionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approved: bool
    decided_by: str = Field(min_length=1, max_length=200)
    notes: str = Field(default="", max_length=2_000)


class PathAuthorizationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: Path
