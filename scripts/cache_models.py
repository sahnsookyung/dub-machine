from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from huggingface_hub import snapshot_download

from dubcore.worker_protocol import component_catalog, load_model_packs


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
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
        path = Path(snapshot_download(repo_id=model.repository, revision=model.revision))
        downloaded.add(identity)
        model_file = getattr(model, "model_file", None)
        expected_file_hash = getattr(model, "file_sha256", None)
        if model_file and expected_file_hash:
            actual = sha256(path / model_file)
            if actual != expected_file_hash:
                raise SystemExit(
                    f"{component_id} file hash mismatch: expected "
                    f"{expected_file_hash}, got {actual}"
                )
        print(f"{component_id}: {model.repository}@{model.revision} -> {path}")
    print(
        f"Cached {len(downloaded)} exact snapshots for manifest schema {manifest.schema_version}."
    )


if __name__ == "__main__":
    main()
