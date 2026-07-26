from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from dubcore.benchmark import (
    BenchmarkCase,
    BenchmarkCorpus,
    PromotionObservation,
    evaluate_promotion_observations,
    validate_tier_corpus,
)
from dubcore.models import (
    ComponentPromotion,
    ConsentGrant,
    RoutePromotion,
)
from dubcore.provenance import build_artifact
from dubcore.routing import ComponentRegistry, RouteRegistry, normalize_route
from dubcore.worker_protocol import ModelManifest, component_catalog, load_model_packs


def test_manifest_v2_has_pinned_components_and_experimental_routes() -> None:
    manifest = ModelManifest.load(Path("models/manifest.lock.json"))
    assert manifest.schema_version == 2
    assert manifest.component("asr.qwen3").revision == ("a8379a2e2f9e313c9292cdf1af4055ab56d50d55")
    assert manifest.routes["direct_moss_local"].experimental
    assert not manifest.routes["expressive_vc"].experimental
    assert all(len(component.revision) == 40 for component in manifest.components.values())


def test_route_registry_preserves_aliases_and_never_auto_selects_unpromoted_moss() -> None:
    assert normalize_route("two_stage") == "expressive_vc"
    assert normalize_route("direct") == "direct_chatterbox"
    registry = RouteRegistry()
    assert registry.resolve("auto", "ko", "en", "angry") == "expressive_vc"
    promotion = RoutePromotion(
        source_language="ko",
        target_language="en",
        delivery_label="angry",
        route="direct_moss_local",
        manifest_hash="0" * 64,
        benchmark_id="held-out-1",
    )
    assert RouteRegistry([promotion]).resolve("auto", "ko", "en", "angry") == "direct_moss_local"


def test_content_lineage_changes_for_parameters_and_inputs(tmp_path: Path) -> None:
    output = tmp_path / "output.wav"
    output.write_bytes(b"audio")
    first = build_artifact(
        output,
        managed_root=tmp_path,
        kind="render_audio",
        producer="test",
        parameters={"seed": 1},
    )
    changed_parameters = build_artifact(
        output,
        managed_root=tmp_path,
        kind="render_audio",
        producer="test",
        parameters={"seed": 2},
    )
    changed_inputs = build_artifact(
        output,
        managed_root=tmp_path,
        kind="render_audio",
        producer="test",
        parameters={"seed": 1},
        input_artifact_ids=["artifact_parent"],
    )
    assert len({first.id, changed_parameters.id, changed_inputs.id}) == 3
    assert first.sha256 == changed_parameters.sha256


def test_consent_grant_is_versioned_and_expiry_aware() -> None:
    grant = ConsentGrant(
        actor_id="actor_1",
        version=2,
        granted=True,
        granted_by="Actor",
        granted_at=datetime(2026, 1, 1, tzinfo=UTC),
        permitted_uses=["voice_synthesis"],
        expires_at=datetime(2027, 1, 1, tzinfo=UTC),
    )
    assert grant.permits("voice_synthesis", datetime(2026, 7, 1, tzinfo=UTC))
    assert not grant.permits("voice_synthesis", datetime(2027, 1, 1, tzinfo=UTC))


def _passing_observations() -> list[PromotionObservation]:
    return [
        PromotionObservation(
            line_id=f"line_{line}",
            rater_id=f"rater_{rater}",
            source_language="ko",
            target_language="en",
            delivery_label="angry",
            incumbent_route="expressive_vc",
            candidate_route="direct_moss_local",
            preference="candidate",
            primary_delta=0.4,
            meaning_delta=0.1,
            actor_identity_delta=0.1,
        )
        for line in range(120)
        for rater in range(3)
    ]


def test_benchmark_promotion_requires_held_out_confidence_and_recovery() -> None:
    report = evaluate_promotion_observations(_passing_observations())
    assert report["passed"]
    assert report["cells"][0]["pairwise_preference_ci95"][0] > 0.5

    failed = _passing_observations()
    failed[0] = failed[0].model_copy(update={"oom": True, "cancellation_recovery_passed": False})
    report = evaluate_promotion_observations(failed)
    assert not report["passed"]
    assert "candidate route encountered OOM" in report["cells"][0]["reasons"]


def test_benchmark_promotion_enforces_each_cell_and_rejects_duplicate_ratings() -> None:
    passing = _passing_observations()
    incomplete = [
        observation.model_copy(
            update={
                "line_id": f"ja-{observation.line_id}",
                "source_language": "ja",
                "target_language": "en",
            }
        )
        for observation in passing
        if observation.line_id != "line_119"
    ]
    report = evaluate_promotion_observations([*passing, *incomplete])
    cells = {(cell["source_language"], cell["target_language"]): cell for cell in report["cells"]}
    assert cells[("ko", "en")]["passed"]
    assert not cells[("ja", "en")]["passed"]
    assert not report["passed"]

    with pytest.raises(ValueError, match="duplicate blinded observations"):
        evaluate_promotion_observations([passing[0], passing[0]])


def test_component_registry_promotes_only_the_matching_capability_and_cell() -> None:
    promotion = ComponentPromotion(
        source_language="ko",
        target_language="en",
        delivery_label="*",
        capability="asr",
        component_id="asr.qwen3",
        manifest_hash="0" * 64,
        benchmark_id="asr-held-out",
    )
    registry = ComponentRegistry([promotion])
    assert registry.resolve("asr", "asr.whisper", "ko", "en") == "asr.qwen3"
    assert registry.resolve("asr", "asr.whisper", "ja", "en") == "asr.whisper"
    assert (
        registry.resolve("translation", "translation.qwen3_8b", "ko", "en")
        == "translation.qwen3_8b"
    )


def test_smoke_corpus_requires_declared_routes_in_every_language_direction(
    tmp_path: Path,
) -> None:
    cases = [
        BenchmarkCase(
            id=f"{source}-{target}-{index}",
            source_audio=tmp_path / f"{index}.wav",
            source_language=source,
            target_language=target,
            source_text="source",
            target_text="target",
            target_duration_ms=1_000,
            actor_id="actor",
            actor_reference_id="reference",
            actor_reference=tmp_path / "reference.wav",
            style="neutral",
            routes=["expressive_vc"] if index else ["direct_moss_local"],
        )
        for index, (source, target) in enumerate(
            [
                ("ko", "en"),
                ("en", "ko"),
                ("ko", "ja"),
                ("ja", "ko"),
                ("en", "ja"),
                ("ja", "en"),
            ]
            * 5
        )
    ]
    corpus = BenchmarkCorpus(
        name="route coverage",
        routes_under_test=["direct_moss_local"],
        cases=cases,
    )
    with pytest.raises(ValueError, match="direct_moss_local is missing language directions"):
        validate_tier_corpus(corpus, "smoke")


def test_manifest_rejects_non_exact_revision() -> None:
    payload = ModelManifest.load(Path("models/manifest.lock.json")).model_dump(mode="json")
    payload["components"]["asr.qwen3"]["revision"] = "main"
    with pytest.raises(ValueError, match="exact 40-character"):
        ModelManifest.model_validate(payload)


def test_optional_model_packs_are_isolated_and_terms_pinned() -> None:
    manifest_path = Path("models/manifest.lock.json")
    packs = load_model_packs(manifest_path)
    _manifest, components, ownership = component_catalog(manifest_path)

    assert set(packs) == {"assisted-workflows", "evaluation"}
    assert ownership["speaker.eres2netv2"] == "core"
    assert ownership["evaluation.cometkiwi"] == "evaluation"
    assert ownership["separation.sam_audio"] == "assisted-workflows"
    for component_id, spec in components.items():
        assert len(spec.revision) == 40, component_id
        if spec.requires_acceptance:
            assert spec.terms_url and spec.terms_digest
