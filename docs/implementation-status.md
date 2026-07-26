# SOTA upgrade implementation status

Status date: 2026-07-26

## Delivered

| Plan area | Repository implementation |
|---|---|
| Compatibility | Legacy database/manifest fields, CLI, browser flow, exports, demo pipeline, render history, and `two_stage`/`direct` routes remain readable and callable. |
| Architecture | Explicit ports cover VAD, ASR, alignment, prosody, literal/adapted translation, evaluation, speaker verification, donor/direct TTS, VC, separation, QA, and mixing. |
| Manifest/licenses | Schema-v2 core manifest and isolated pack manifests use exact revisions, terms digests, runtime/capability/memory metadata, acceptance records, and project snapshots. |
| Persistence | Additive transactional SQLite schema v7, verified backup and rollback, immutable artifacts/stage runs/consent/glossary/TM/previews/decisions, route and component promotions, indexed artifact scopes, bounded export-graph batch reads, artifact DAG, and lazy backfill. |
| Routing/resources | `auto`, stable controls, experimental MOSS routes, legacy aliases, independently benchmarked per-cell route/ASR/alignment/translation promotion registries, manifest-hash scoping, and memory admission. |
| Workers | Protocol-v2 handshake, capabilities, IDs, deadlines, artifact inputs, progress snapshots, typed errors, unload/shutdown, cancellation teardown, attempt-fenced lease recovery, and disposable fallback. |
| Understanding | Silero/energy VAD, Qwen3-ASR/Whisper, Qwen forced alignment/word fallback, confidence-aware torchcrepe/fallback prosody, and editable anchors/profile. |
| Identity | ERes2NetV2 with CAM++/acoustic fallback, actor-reference embeddings and duplicate clustering, target similarity, source leakage QA, and no source conditioning. |
| Translation | Separate literal/adaptation prompts, 3–5 candidates, glossary/proper-name/forbidden-term/TM context, local duration prediction, deterministic hard failures, optional COMET adapter, and evaluator-aware ranking. |
| Synthesis/timing | Stable VoiceDesign→ChatterboxVC and Chatterbox direct controls; isolated MOSS candidate adapters; raw/aligned/postprocessed artifacts; 1/8/15% timing policy; pause preservation. |
| QA | Independently configured ASR, forced anchors, script/language, terminology, repeat/tail, target/source similarity, prosody, signal quality, and hard-failure/advisory separation. |
| Assisted preparation | pyannote, DeepFilter, and SAM preview adapters; warnings; immutable approval; residual mix guard. |
| Mixing/export | One-pass ingest derivatives, source-match/EBU R128/streaming/custom profiles, bounded content-addressed loudness reuse, dialogue/effect provenance, panning, loudness/true peak, limiter, receipt, license/consent/artifact/QA/watermark sidecars. |
| Security | Loopback, per-launch token, exact-origin CORS, managed roots plus exact session file authorization, traversal checks, offline exact snapshots. |
| Operations | Structured content-free job/worker events, stage duration/attempt/artifact metrics, complete lineage API, and dry-run-first cleanup limited to old unregistered staging paths with symlink/traversal guards. |
| Workstation | React waveform/spectrogram/regions/anchors/overlays, transport, conflict-recovering optimistic autosave, undo/redo, candidates, blind A/B four-axis ratings, provenance/licenses/packs/previews/jobs. |
| Desktop | Tauri 2 wrapper, ephemeral API port, injected token, readiness wait, native dialogs, startup-failure and clean-exit teardown, sidecar build, `.app`/DMG path, optional signing/notarization. |
| Verification | 90% branch-aware Python and frontend gates, Vitest 4, Playwright/axe workflow, zero-high-vulnerability dependency audit, Rust test/Clippy, deterministic demo mode, hash-inventoried real-model markers, tiered per-subject/per-cell benchmark promotion checks, and macOS `.app`/DMG/package-sidecar CI. |

## Defaults intentionally not promoted

The automatic stable route remains `expressive_vc`. The existing Qwen3-8B
translator remains the incumbent route component. Qwen3.5, Qwen3-ASR as primary,
and both MOSS routes are implemented candidates, not promoted defaults.

This is required behavior: the repository has no lawful way to include the
rights-controlled media, consented target actors, or independent blinded raters
needed to prove perceptual superiority. “Implemented” and “promoted” are separate
states.

## External release evidence

The following are operational gates, not missing code:

- Download/cache the pinned snapshots, write the complete inventory, and verify
  every cached file hash.
- Run the 30-line six-direction smoke tier on the target machine.
- Run the 150–300-line development tier.
- Run at least 120 untouched held-out lines with three blinded raters for every
  proposed language/style cell.
- Confirm no candidate OOM and verify cancellation/recovery in real runtimes.
- Complete a fresh offline installation.
- Exercise browser and packaged `.app` workflows with consented real media.
- Compare export reproduction hashes.
- Provide Apple signing/notarization credentials if a notarized public DMG is
  required.
- Provide an operator key if C2PA signing is required.

No benchmark result is fabricated in this repository. Until a promotion report
passes, failed or unevaluated cells keep the incumbent automatically.

## Verification commands

```bash
uv lock --check
uv run ruff format --check .
uv run ruff check .
uv run pytest --cov --cov-report=xml:coverage.xml

cd apps/web
npm run test:coverage
npm run build
npm run test:e2e
npm audit --audit-level=high

cd ../desktop
npm run build -- --no-bundle
cd src-tauri
cargo fmt --check
cargo test
cargo clippy --all-targets -- -D warnings
```

For real-model and packaging verification:

```bash
./scripts/setup-local.sh
.venv-mlx/bin/python scripts/cache_models.py --group mlx
.venv-vc/bin/python scripts/cache_models.py --group chatterbox
.venv-moss/bin/python scripts/cache_models.py --group moss
.venv-eval/bin/python scripts/cache_models.py --group evaluation
.venv-mlx/bin/python scripts/cache_models.py --group mlx --verify-only
.venv-vc/bin/python scripts/cache_models.py --group chatterbox --verify-only
.venv-moss/bin/python scripts/cache_models.py --group moss --verify-only
.venv-eval/bin/python scripts/cache_models.py --group evaluation --verify-only

uv run pytest -m model
./scripts/build-macos-app.sh
./scripts/smoke-packaged-api.sh
```
