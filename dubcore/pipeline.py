from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from dubcore.alignment import TimingAction, decide_timing, fit_audio_preserving_pauses
from dubcore.asr import (
    DemoSpeechRecognizer,
    ForcedAligner,
    MlxForcedAligner,
    MlxWhisperRecognizer,
    Qwen3SpeechRecognizer,
    SpeechRecognizer,
    TranscriptForcedAligner,
)
from dubcore.audio import audio_content_similarity, duration_ms
from dubcore.config import Settings
from dubcore.models import (
    GenerationRecord,
    LanguageCode,
    PerformanceProfile,
    RenderAttempt,
    RequestedRenderRoute,
    ResolvedRenderRoute,
    Transcript,
    TranslationCandidate,
    TranslationSet,
    new_id,
)
from dubcore.ports import SpeakerVerifier
from dubcore.prosody import analyze_performance, build_performance_instruction
from dubcore.qa import build_qa_report
from dubcore.speaker_verification import WorkerSpeakerVerifier
from dubcore.storage import atomic_write_json, file_sha256, files_identical
from dubcore.translation import (
    DemoTranslator,
    QwenTwoPassTranslator,
    TranslationContext,
    Translator,
    filter_duration_outliers,
    rank_candidates,
)
from dubcore.tts import (
    ChatterboxDirectSynthesizer,
    DemoDonorSynthesizer,
    DirectSynthesizer,
    DonorSynthesizer,
    MossDirectSynthesizer,
    QwenVoiceDesignSynthesizer,
)
from dubcore.voice_conversion import (
    ChatterboxVoiceConverter,
    PassthroughVoiceConverter,
    VoiceConverter,
)
from dubcore.worker_protocol import (
    ModelManifest,
    PersistentSubprocessWorker,
    ResilientWorker,
    SubprocessWorker,
    WorkerClient,
)


class LineDubbingRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    segment_id: str = Field(default_factory=lambda: new_id("segment"))
    attempt_id: str = Field(default_factory=lambda: new_id("render"))
    segment_revision: int = Field(default=1, ge=1)
    source_audio: Path
    source_language: LanguageCode
    target_language: LanguageCode
    actor_reference_id: str
    actor_reference: Path
    output_directory: Path
    target_duration_ms: int | None = Field(default=None, gt=0)
    source_text: str = ""
    source_transcript: Transcript | None = None
    source_performance: PerformanceProfile | None = None
    target_text: str = ""
    translation_set: TranslationSet | None = None
    route: ResolvedRenderRoute = "expressive_vc"
    requested_route: RequestedRenderRoute | None = None
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    context: TranslationContext = Field(default_factory=TranslationContext)
    target_emphasis_words: list[str] = Field(default_factory=list)
    candidate_evaluation_penalties: dict[str, float] = Field(default_factory=dict)
    candidate_hard_failures: dict[str, list[str]] = Field(default_factory=dict)


@dataclass(frozen=True)
class PipelineDependencies:
    asr: SpeechRecognizer
    qa_asr: SpeechRecognizer
    aligner: ForcedAligner
    translator: Translator
    donor_tts: DonorSynthesizer
    voice_converter: VoiceConverter
    direct_tts: DirectSynthesizer | None
    direct_synthesizers: dict[ResolvedRenderRoute, DirectSynthesizer]
    speaker_verifier: SpeakerVerifier | None
    manifest: ModelManifest
    ffmpeg: str
    backend: str
    workers: tuple[WorkerClient, ...] = ()

    def close(self) -> None:
        closed: set[int] = set()
        for worker in self.workers:
            if id(worker) in closed:
                continue
            worker.close()
            closed.add(id(worker))

    def cancel(self) -> None:
        for worker in self.workers:
            cancel = getattr(worker, "cancel", None)
            if cancel is not None:
                cancel()
            else:
                worker.close()


@dataclass(frozen=True)
class ViableGeneration:
    score: float
    candidate_index: int
    candidate: TranslationCandidate
    seed: int
    raw_duration_ms: int
    aligned_path: Path
    instruction: str


def build_dependencies(
    settings: Settings,
    manifest_path: Path | None = None,
    *,
    component_overrides: dict[str, str] | None = None,
) -> PipelineDependencies:
    manifest = ModelManifest.load(manifest_path or settings.model_manifest)
    overrides = component_overrides or {}
    if settings.model_backend == "demo":
        return PipelineDependencies(
            asr=DemoSpeechRecognizer(),
            qa_asr=DemoSpeechRecognizer(),
            aligner=TranscriptForcedAligner(DemoSpeechRecognizer()),
            translator=DemoTranslator(),
            donor_tts=DemoDonorSynthesizer(),
            voice_converter=PassthroughVoiceConverter(),
            direct_tts=None,
            direct_synthesizers={},
            speaker_verifier=None,
            manifest=manifest,
            ffmpeg=settings.ffmpeg,
            backend="demo",
        )

    def worker(python: Path, module: str) -> WorkerClient:
        disposable = SubprocessWorker(
            python, module, timeout_seconds=settings.stage_timeout_seconds
        )
        if not settings.persistent_workers:
            return disposable
        return ResilientWorker(
            PersistentSubprocessWorker(
                python,
                module,
                timeout_seconds=settings.stage_timeout_seconds,
                offline=settings.offline,
            ),
            disposable,
        )

    mlx_worker = worker(settings.mlx_python, "workers.mlx_worker")
    vc_worker = worker(settings.vc_python, "workers.chatterbox_worker")
    moss_worker = worker(settings.moss_python, "workers.moss_worker")
    evaluation_worker = (
        worker(settings.evaluation_python, "workers.evaluation_worker")
        if settings.evaluation_python.is_file()
        else None
    )
    qa_asr = MlxWhisperRecognizer(
        mlx_worker, manifest.component("asr.whisper"), offline=settings.offline
    )
    primary_asr_model = manifest.component(overrides["asr"]) if "asr" in overrides else manifest.asr
    primary_asr_type = (
        Qwen3SpeechRecognizer
        if primary_asr_model.adapter == "mlx_qwen3_asr"
        else MlxWhisperRecognizer
    )
    alignment_model = manifest.component(overrides.get("alignment", "alignment.qwen3"))
    translation_model = (
        manifest.component(overrides["translation"])
        if "translation" in overrides
        else manifest.translation
    )
    if primary_asr_model.adapter not in {"mlx_whisper", "mlx_qwen3_asr"}:
        raise ValueError(f"unsupported promoted ASR adapter: {primary_asr_model.adapter}")
    if alignment_model.adapter != "mlx_qwen3_forced_aligner":
        raise ValueError(f"unsupported promoted alignment adapter: {alignment_model.adapter}")
    if translation_model.adapter not in {"mlx_lm", "mlx_vlm"}:
        raise ValueError(f"unsupported promoted translation adapter: {translation_model.adapter}")
    chatterbox_direct = ChatterboxDirectSynthesizer(
        vc_worker, manifest.component("tts.chatterbox_direct"), offline=settings.offline
    )
    direct_synthesizers: dict[ResolvedRenderRoute, DirectSynthesizer] = {
        "direct_chatterbox": chatterbox_direct,
        "direct_moss_local": MossDirectSynthesizer(
            moss_worker, manifest.component("tts.moss_local"), offline=settings.offline
        ),
        "direct_moss_8b": MossDirectSynthesizer(
            moss_worker, manifest.component("tts.moss_8b"), offline=settings.offline
        ),
    }
    return PipelineDependencies(
        asr=primary_asr_type(mlx_worker, primary_asr_model, offline=settings.offline),
        qa_asr=qa_asr,
        aligner=MlxForcedAligner(mlx_worker, alignment_model, offline=settings.offline),
        translator=QwenTwoPassTranslator(mlx_worker, translation_model, offline=settings.offline),
        donor_tts=QwenVoiceDesignSynthesizer(
            mlx_worker, manifest.donor_tts, offline=settings.offline
        ),
        voice_converter=ChatterboxVoiceConverter(
            vc_worker, manifest.voice_conversion, offline=settings.offline
        ),
        direct_tts=chatterbox_direct,
        direct_synthesizers=direct_synthesizers,
        speaker_verifier=(
            WorkerSpeakerVerifier(
                evaluation_worker,
                manifest.component("speaker.eres2netv2"),
                offline=settings.offline,
            )
            if evaluation_worker is not None
            else None
        ),
        manifest=manifest,
        ffmpeg=settings.ffmpeg,
        backend="local",
        workers=tuple(
            worker_client
            for worker_client in (mlx_worker, vc_worker, moss_worker, evaluation_worker)
            if worker_client is not None
        ),
    )


class DubbingPipeline:
    def __init__(self, dependencies: PipelineDependencies) -> None:
        self.dependencies = dependencies

    def prepare_translation(
        self,
        request: LineDubbingRequest,
        progress: Callable[[str], None] | None = None,
    ) -> tuple[Transcript, TranslationSet]:
        transcript, translations, _profile = self._prepare_translation(request, progress)
        return transcript, translations

    def _prepare_translation(
        self,
        request: LineDubbingRequest,
        progress: Callable[[str], None] | None = None,
    ) -> tuple[Transcript, TranslationSet, PerformanceProfile]:
        notify = progress or (lambda _status: None)
        if request.source_transcript is None:
            notify("RUNNING_ASR")
            transcript = self.dependencies.asr.transcribe(
                request.source_audio, request.source_language, hint=request.source_text
            )
        else:
            transcript = request.source_transcript
        if not transcript.text:
            raise ValueError("source transcript is empty; provide corrected source text")
        notify("RUNNING_ANALYSIS")
        source_profile = request.source_performance or analyze_performance(
            request.source_audio,
            transcript,
            prefer_neural=self.dependencies.backend != "demo",
        )
        if request.translation_set is not None:
            return transcript, request.translation_set, source_profile
        if request.target_text:
            candidate = TranslationCandidate(
                text=request.target_text,
                register=request.context.register,
                estimated_duration_ms=request.target_duration_ms or source_profile.duration_ms,
                emphasis_words=request.target_emphasis_words,
                meaning_risk="low",
            )
            return (
                transcript,
                TranslationSet(literal_translation=request.target_text, candidates=[candidate]),
                source_profile,
            )
        notify("RUNNING_TRANSLATION")
        translations = self.dependencies.translator.translate(
            transcript.text,
            request.source_language,
            request.target_language,
            request.target_duration_ms or source_profile.duration_ms,
            source_profile.emphasis,
            request.context,
        )
        if request.target_emphasis_words:
            translations = translations.model_copy(
                update={
                    "candidates": [
                        candidate.model_copy(
                            update={"emphasis_words": request.target_emphasis_words}
                        )
                        for candidate in translations.candidates
                    ]
                }
            )
        return transcript, translations, source_profile

    @staticmethod
    def _existing_render(
        request: LineDubbingRequest,
        final_dir: Path,
    ) -> RenderAttempt | None:
        manifest_path = final_dir / "render.json"
        if not manifest_path.is_file():
            return None
        try:
            existing = RenderAttempt.model_validate_json(manifest_path.read_text())
        except (OSError, ValueError):
            return None
        if (
            existing.id != request.attempt_id
            or existing.segment_id != request.segment_id
            or existing.segment_revision != request.segment_revision
            or not existing.output_path.is_file()
            or existing.output_sha256 != file_sha256(existing.output_path)
        ):
            return None
        return existing

    def _synthesize_candidate(
        self,
        request: LineDubbingRequest,
        candidate: TranslationCandidate,
        source_profile: PerformanceProfile,
        *,
        seed: int,
        target_duration_ms: int,
        instruction: str,
        raw_path: Path,
        donor_path: Path,
        notify: Callable[[str], None],
    ) -> None:
        notify("RUNNING_TTS")
        if request.route in {
            "direct",
            "direct_chatterbox",
            "direct_moss_local",
            "direct_moss_8b",
        }:
            direct_tts = self.dependencies.direct_synthesizers.get(request.route)
            if direct_tts is None and request.route == "direct":
                direct_tts = self.dependencies.direct_tts
            if direct_tts is None:
                raise RuntimeError("direct TTS is unavailable in the selected backend")
            direct_tts.synthesize(
                candidate.text,
                request.target_language,
                request.actor_reference,
                raw_path,
                seed=seed,
                target_duration_ms=target_duration_ms,
                pauses=source_profile.pauses,
            )
            return
        self.dependencies.donor_tts.synthesize(
            candidate.text,
            request.target_language,
            instruction,
            donor_path,
            seed=seed,
            target_duration_ms=target_duration_ms,
            profile=source_profile,
        )
        notify("RUNNING_VOICE_CONVERSION")
        self.dependencies.voice_converter.convert(
            donor_path,
            request.actor_reference,
            raw_path,
            seed=seed,
        )

    def _evaluate_candidate(
        self,
        request: LineDubbingRequest,
        candidate: TranslationCandidate,
        candidate_index: int,
        source_profile: PerformanceProfile,
        target_duration_ms: int,
        staging: Path,
        final_dir: Path,
        notify: Callable[[str], None],
    ) -> tuple[ViableGeneration | None, GenerationRecord]:
        seed = request.seed + candidate_index
        instruction = build_performance_instruction(
            source_profile,
            candidate.text,
            candidate.emphasis_words,
        )
        failures = request.candidate_hard_failures.get(candidate.text, [])
        if failures:
            return None, GenerationRecord(
                candidate_index=candidate_index,
                candidate=candidate,
                seed=seed,
                timing_action="translation_qa_rejected",
                error="translation QA hard failures: " + ", ".join(failures),
            )
        raw_path = staging / f"raw_{candidate_index}.wav"
        donor_path = staging / f"donor_{candidate_index}.wav"
        try:
            self._synthesize_candidate(
                request,
                candidate,
                source_profile,
                seed=seed,
                target_duration_ms=target_duration_ms,
                instruction=instruction,
                raw_path=raw_path,
                donor_path=donor_path,
                notify=notify,
            )
            raw_duration = duration_ms(raw_path)
            timing = decide_timing(raw_duration, target_duration_ms)
            record = GenerationRecord(
                candidate_index=candidate_index,
                candidate=candidate,
                seed=seed,
                raw_path=final_dir / raw_path.name,
                donor_path=final_dir / donor_path.name if donor_path.is_file() else None,
                raw_duration_ms=raw_duration,
                timing_action=timing.action.value,
            )
            if timing.action in {TimingAction.REGENERATE, TimingAction.REWRITE}:
                return None, record
            aligned_path = staging / f"aligned_{candidate_index}.wav"
            fit_audio_preserving_pauses(
                raw_path,
                aligned_path,
                target_duration_ms,
                source_profile.pauses,
                ffmpeg=self.dependencies.ffmpeg,
            )
            aligned_duration = duration_ms(aligned_path)
            score = abs(raw_duration - target_duration_ms) / target_duration_ms
            score += request.candidate_evaluation_penalties.get(candidate.text, 0.0)
            viable = ViableGeneration(
                score=score,
                candidate_index=candidate_index,
                candidate=candidate,
                seed=seed,
                raw_duration_ms=raw_duration,
                aligned_path=aligned_path,
                instruction=instruction,
            )
            return viable, record.model_copy(
                update={
                    "aligned_path": final_dir / aligned_path.name,
                    "aligned_duration_ms": aligned_duration,
                }
            )
        except Exception as exc:
            return None, GenerationRecord(
                candidate_index=candidate_index,
                candidate=candidate,
                seed=seed,
                raw_path=final_dir / raw_path.name if raw_path.is_file() else None,
                donor_path=final_dir / donor_path.name if donor_path.is_file() else None,
                raw_duration_ms=duration_ms(raw_path) if raw_path.is_file() else None,
                error=f"{type(exc).__name__}: {exc}",
            )

    def _generate_candidates(
        self,
        request: LineDubbingRequest,
        candidates: list[TranslationCandidate],
        source_profile: PerformanceProfile,
        target_duration_ms: int,
        staging: Path,
        final_dir: Path,
        notify: Callable[[str], None],
    ) -> tuple[list[ViableGeneration], list[GenerationRecord]]:
        viable = []
        records = []
        for candidate_index, candidate in enumerate(candidates):
            generation, record = self._evaluate_candidate(
                request,
                candidate,
                candidate_index,
                source_profile,
                target_duration_ms,
                staging,
                final_dir,
                notify,
            )
            records.append(record)
            if generation is not None:
                viable.append(generation)
        return viable, records

    @staticmethod
    def _require_viable_generation(
        request: LineDubbingRequest,
        viable: list[ViableGeneration],
        records: list[GenerationRecord],
    ) -> ViableGeneration:
        if viable:
            return min(viable, key=lambda item: item.score)
        failure_path = request.output_directory / (f"{request.attempt_id}.failed-generations.json")
        atomic_write_json(
            failure_path,
            {
                "attempt_id": request.attempt_id,
                "segment_id": request.segment_id,
                "segment_revision": request.segment_revision,
                "generations": [record.model_dump(mode="json") for record in records],
            },
        )
        details = "; ".join(
            record.error or record.timing_action or "rejected" for record in records
        )
        raise ValueError(
            "no synthesis candidate passed generation and the ±8% timing "
            f"policy; inspect {failure_path.name}: {details[:500]}"
        )

    def _model_receipt(self, request: LineDubbingRequest) -> dict[str, dict[str, object]]:
        if self.dependencies.backend != "local":
            return {}
        models = {"asr": self.dependencies.asr.model.model_dump(mode="json")}
        if not request.target_text and request.translation_set is None:
            models["translation"] = self.dependencies.translator.model.model_dump(mode="json")
        if request.route in {"two_stage", "expressive_vc"}:
            models["donor_tts"] = self.dependencies.manifest.donor_tts.model_dump(mode="json")
            models["voice_conversion"] = self.dependencies.manifest.voice_conversion.model_dump(
                mode="json"
            )
            return models
        route_profile = self.dependencies.manifest.routes.get(request.route)
        direct_component = route_profile.components.get("direct_tts") if route_profile else None
        models["direct_tts"] = self.dependencies.manifest.component(
            direct_component or "tts.chatterbox_direct"
        ).model_dump(mode="json")
        return models

    def render(
        self,
        request: LineDubbingRequest,
        progress: Callable[[str], None] | None = None,
    ) -> RenderAttempt:
        notify = progress or (lambda _status: None)
        if not request.source_audio.is_file():
            raise FileNotFoundError(request.source_audio)
        if not request.actor_reference.is_file():
            raise FileNotFoundError(request.actor_reference)
        if (
            files_identical(request.source_audio, request.actor_reference)
            or audio_content_similarity(request.source_audio, request.actor_reference) > 0.995
        ):
            raise ValueError("the source actor clip cannot be used as the target actor reference")
        request.output_directory.mkdir(parents=True, exist_ok=True)
        final_dir = request.output_directory / request.attempt_id
        existing = self._existing_render(request, final_dir)
        if existing is not None:
            return existing
        if final_dir.exists():
            recovery = final_dir.with_name(f".{final_dir.name}.incomplete-{new_id('recovery')}")
            os.replace(final_dir, recovery)
        transcript, translations, source_profile = self._prepare_translation(request, notify)
        target_duration = request.target_duration_ms or source_profile.duration_ms
        candidates = rank_candidates(
            filter_duration_outliers(translations.candidates, target_duration), target_duration
        )
        attempt_id = request.attempt_id
        staging = Path(tempfile.mkdtemp(prefix=f".{attempt_id}-", dir=request.output_directory))
        try:
            viable, generation_records = self._generate_candidates(
                request,
                candidates,
                source_profile,
                target_duration,
                staging,
                final_dir,
                notify,
            )
            selected = self._require_viable_generation(
                request,
                viable,
                generation_records,
            )
            chosen_index = selected.candidate_index
            chosen = selected.candidate
            generation_records = [
                record.model_copy(update={"accepted": record.candidate_index == chosen_index})
                for record in generation_records
            ]

            notify("RUNNING_QA")
            aligned = staging / "final.wav"
            shutil.copy2(selected.aligned_path, aligned)
            final_duration = duration_ms(aligned)
            round_trip = self.dependencies.qa_asr.transcribe(
                aligned, request.target_language, hint=chosen.text
            )
            alignment_anchors = self.dependencies.aligner.align(
                aligned,
                chosen.text,
                request.target_language,
            )
            output_profile = analyze_performance(
                aligned,
                round_trip,
                prefer_neural=self.dependencies.backend != "demo",
            )
            report = build_qa_report(
                aligned,
                chosen.text,
                round_trip,
                source_profile,
                output_profile,
                target_duration,
                final_duration,
                proper_nouns=list(request.context.proper_nouns),
                target_emphasis_words=chosen.emphasis_words,
                actor_reference_path=request.actor_reference,
                source_audio_path=request.source_audio,
                speaker_verifier=self.dependencies.speaker_verifier,
                alignment_anchors=alignment_anchors,
            )
            atomic_write_json(staging / "qa.json", report.model_dump(mode="json"))
            atomic_write_json(
                staging / "alignment.json",
                {
                    "language": request.target_language,
                    "anchors": [anchor.model_dump(mode="json") for anchor in alignment_anchors],
                },
            )
            atomic_write_json(
                staging / "source_transcript.json", transcript.model_dump(mode="json")
            )
            atomic_write_json(staging / "performance.json", source_profile.model_dump(mode="json"))
            atomic_write_json(staging / "translations.json", translations.model_dump(mode="json"))
            models = self._model_receipt(request)
            resolved_route: ResolvedRenderRoute = (
                "demo" if self.dependencies.backend == "demo" else request.route
            )
            render = RenderAttempt(
                id=attempt_id,
                segment_id=request.segment_id,
                segment_revision=request.segment_revision,
                route=resolved_route,
                requested_route=request.requested_route,
                resolved_route=resolved_route,
                models=models,
                seed=selected.seed,
                translation_candidate=chosen,
                performance_instruction=selected.instruction,
                actor_reference_id=request.actor_reference_id,
                actor_reference_path=request.actor_reference,
                raw_duration_ms=selected.raw_duration_ms,
                final_duration_ms=final_duration,
                round_trip_asr=round_trip,
                qa_report_path=final_dir / "qa.json",
                alignment_path=final_dir / "alignment.json",
                output_path=final_dir / "final.wav",
                watermark_present=self.dependencies.voice_converter.watermark_present
                if request.route in {"two_stage", "expressive_vc"}
                else self.dependencies.backend == "local" and request.route == "direct_chatterbox",
                timing_intervention=next(
                    (
                        record.timing_action
                        for record in generation_records
                        if record.candidate_index == chosen_index
                    ),
                    None,
                ),
                qa_passed=report.passed,
                output_sha256=file_sha256(aligned),
                generations=generation_records,
            )
            atomic_write_json(staging / "render.json", render.model_dump(mode="json"))
            atomic_write_json(
                staging / "generations.json",
                [record.model_dump(mode="json") for record in generation_records],
            )
            os.replace(staging, final_dir)
            return render
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
