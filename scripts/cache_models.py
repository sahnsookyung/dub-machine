from __future__ import annotations

import argparse
from pathlib import Path

from dubcore.model_cache import cache_inventory_document, snapshot_inventory
from dubcore.storage import atomic_write_json, file_sha256, read_json
from dubcore.worker_protocol import component_catalog, load_model_packs


def main() -> None:
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(
        description="Cache exact model revisions for offline inference"
    )
    parser.add_argument("--manifest", type=Path, default=Path("models/manifest.lock.json"))
    parser.add_argument(
        "--group",
        choices=["mlx", "chatterbox", "moss", "evaluation", "app", "all"],
        default="all",
    )
    parser.add_argument(
        "--pack",
        action="append",
        default=[],
        help="Optional pack id to cache; may be repeated.",
    )
    parser.add_argument(
        "--component",
        action="append",
        default=[],
        help="Cache only the named component id; may be repeated.",
    )
    parser.add_argument(
        "--accept-terms-digest",
        action="append",
        default=[],
        help="Exact terms digest acknowledged for this cache operation; may be repeated.",
    )
    parser.add_argument(
        "--inventory-output",
        type=Path,
        default=Path("projects/model-cache-inventory.json"),
        help="Write or merge a complete file-hash inventory for cached snapshots.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Require snapshots to exist locally; never contact the model hub.",
    )
    arguments = parser.parse_args()
    manifest, catalog, ownership = component_catalog(arguments.manifest)
    packs = load_model_packs(arguments.manifest)
    unknown_packs = set(arguments.pack) - set(packs)
    if unknown_packs:
        parser.error("unknown model packs: " + ", ".join(sorted(unknown_packs)))
    unknown_components = set(arguments.component) - set(catalog)
    if unknown_components:
        parser.error("unknown model components: " + ", ".join(sorted(unknown_components)))
    selected = {
        component_id: model
        for component_id, model in catalog.items()
        if ownership[component_id] == "core" or ownership[component_id] in arguments.pack
    }
    if arguments.group != "all":
        selected = {
            component_id: model
            for component_id, model in selected.items()
            if model.runtime == arguments.group
        }
    if arguments.component:
        selected = {
            component_id: model
            for component_id, model in selected.items()
            if component_id in arguments.component
        }
        missing_from_selected_packs = set(arguments.component) - set(selected)
        if missing_from_selected_packs:
            parser.error(
                "components require their owning --pack or selected --group: "
                + ", ".join(sorted(missing_from_selected_packs))
            )
    accepted_digests = set(arguments.accept_terms_digest)
    downloaded: set[tuple[str, str]] = set()
    snapshots: dict[str, dict[str, object]] = {}
    if arguments.inventory_output.is_file():
        existing = read_json(arguments.inventory_output)
        existing_snapshots = existing.get("snapshots", {})
        if isinstance(existing_snapshots, dict):
            snapshots.update(
                {
                    str(identity): value
                    for identity, value in existing_snapshots.items()
                    if isinstance(value, dict)
                }
            )
    for component_id, model in selected.items():
        if not model.enabled or model.repository.startswith("local/"):
            continue
        if model.requires_acceptance and model.terms_digest not in accepted_digests:
            raise SystemExit(
                f"{component_id} requires --accept-terms-digest {model.terms_digest}; "
                f"review {model.terms_url} first"
            )
        identity = (model.repository, model.revision)
        if identity in downloaded:
            continue
        path = Path(
            snapshot_download(
                repo_id=model.repository,
                revision=model.revision,
                local_files_only=arguments.verify_only,
            )
        )
        downloaded.add(identity)
        model_file = getattr(model, "model_file", None)
        expected_file_hash = getattr(model, "file_sha256", None)
        if model_file and expected_file_hash:
            actual = file_sha256(path / model_file)
            if actual != expected_file_hash:
                raise SystemExit(
                    f"{component_id} file hash mismatch: expected "
                    f"{expected_file_hash}, got {actual}"
                )
        inventory_key = f"{model.repository}@{model.revision}"
        snapshots[inventory_key] = snapshot_inventory(
            path,
            model.repository,
            model.revision,
        )
        print(f"{component_id}: {model.repository}@{model.revision} -> {path}")
    atomic_write_json(
        arguments.inventory_output,
        cache_inventory_document(
            snapshots,
            manifest_hash=file_sha256(arguments.manifest),
        ),
    )
    print(
        f"Verified {len(downloaded)} exact snapshots for manifest schema "
        f"{manifest.schema_version}; inventory: {arguments.inventory_output}."
    )


if __name__ == "__main__":
    main()
