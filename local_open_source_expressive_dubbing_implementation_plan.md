# Local Open-Source Expressive Dubbing: Implemented Upgrade Plan

Status date: 2026-07-25

This document is the implementation contract for Dub Machine’s SOTA upgrade. The
application remains an incremental evolution of the existing FastAPI, React,
SQLite, CLI, and FFmpeg workstation. Existing projects, historical route names,
render attempts, exports, browser mode, and the Qwen VoiceDesign → ChatterboxVC
route remain supported.

The central safety boundary is unchanged:

- Source dialogue supplies content, timing, and normalized performance.
- A consented target-actor reference supplies target identity.
- Source-speaker embeddings are used only for leakage detection and never as
  synthesis conditioning.

## 1. Completion contract

The code implementation is complete when it provides:

- Korean, English, and Japanese contracts for all six translation directions.
- Immutable content-addressed artifacts and stage-run lineage.
- Versioned consent and model-license snapshots.
- Benchmark-gated, per-language/style route promotion.
- Browser workstation and Tauri 2 macOS shell.
- Passing static analysis, Python tests, frontend tests/build, browser E2E, and
  desktop compilation.

Model quality promotion is a separate evidence gate. No experimental route becomes
an automatic default until a rights-controlled held-out corpus and blinded human
evaluation pass the promotion rules in section 8. The repository does not contain
consented actors or copyrighted source material and therefore cannot fabricate
that evidence.

## 2. Implemented component catalog

Exact repositories, 40-character revisions, runtime boundaries, licenses,
capabilities, memory estimates, and terms digests live in
`models/manifest.lock.json` and `models/packs/*.json`.

| Capability | Candidate implementation | Stable fallback or boundary | Status |
|---|---|---|---|
| VAD | Silero VAD through MLX | Deterministic energy VAD | Implemented; fallback remains available |
| ASR | Qwen3-ASR 1.7B through MLX-Audio | Whisper large-v3-turbo verifier/fallback | Implemented; promotion required |
| Alignment | Qwen3 ForcedAligner 0.6B | Whisper word timestamps | Implemented |
| Pitch/prosody | confidence-aware torchcrepe plus speech mask | `librosa.pyin` and autocorrelation | Implemented with deterministic fallback |
| Translation | Qwen3.5-9B 4-bit | Current Qwen3-8B | Candidate implemented; incumbent remains default |
| Translation pack | TranslateGemma 12B | Core translator | Terms-gated optional pack |
| Evaluation | deterministic terminology/script checks plus COMET-family adapters | Human review | Core and terms-gated optional pack implemented |
| Expressive synthesis | Qwen VoiceDesign → ChatterboxVC | — | Stable control |
| Direct synthesis | MOSS local and MOSS 8B | Chatterbox Multilingual direct | MOSS routes experimental |
| Speaker verification | 3D-Speaker ERes2NetV2 ONNX | CAM++ and acoustic fallback | Implemented |
| Diarization | pyannote Community-1 | Manual segmentation | Preview-and-confirm optional pack |
| Cleanup/separation | DeepFilterNet; SAM Audio optional | Clean dialogue/M&E requirement | Assisted preview only |
| Mixing/export | FFmpeg delivery profiles and buses | source-match behavior | Implemented |

Seed-VC is not a dependency or strategic recommendation.

## 3. Architecture and persistence

### Ports and adapters

`dubcore/ports.py` defines ports for VAD, recognition, forced alignment, prosody,
literal translation, dubbing adaptation, translation evaluation, speaker
verification, donor and direct synthesis, voice conversion, separation, QA, and
mixing. Current and new model implementations are adapters behind these ports.

Heavy dependencies are isolated into app, MLX, Chatterbox, MOSS, speaker
evaluation, pyannote, and COMET environments. The app admits only one heavy job
at a time.

### Manifest v2 and optional packs

Manifest v2 is additive and reads legacy manifest fields. Route profiles reference
component IDs. A component records its adapter, repository, exact revision,
runtime, quantization, license, terms URL/digest, acceptance requirement,
languages, capabilities, and memory estimate.

Terms-governed models are absent from the permissive core path until the exact
terms digest is accepted. Project creation freezes both the core manifest and
pack catalog.

### Artifact DAG and stage runs

Each derived file is represented by an immutable `Artifact` containing:

- SHA-256, kind, producer, and path.
- Canonical parameters hash.
- Model component and exact revision.
- Input artifact IDs and failure metadata.
- Creation timestamp.

Artifact edges form a content-addressed DAG. Changed inputs or parameters produce
new IDs; retries with identical semantic inputs reuse the existing artifact.
`StageRun` records hold request hashes, inputs, outputs, model revision, status,
timestamps, typed failure data, duration, attempt, and output-artifact metrics.

### SQLite migration

The current additive schema version is 6. Startup makes a verified backup before
migration. Existing v1–v5 records remain readable. New tables hold artifacts,
edges, stage runs, consent grants, license acceptance, route promotions,
component promotions, glossaries, translation memory, assisted previews, and
immutable approval decisions. Legacy derived files are lazily backfilled as
artifacts.

### Consent

Consent grants are append-only versions. A render snapshots the applicable grant.
Revocation blocks future synthesis but does not delete or invalidate historical
evidence or exports.

## 4. Routes, translation, synthesis, and timing

Accepted render requests are:

- `auto`
- `expressive_vc`
- `direct_moss_local`
- `direct_moss_8b`
- `direct_chatterbox`
- Legacy `two_stage` and `direct`

The legacy names preserve their historical behavior. `auto` uses an immutable
route-promotion registry and falls back to `expressive_vc`; it never selects an
unpromoted experimental model. ASR, alignment, and translation candidates have a
separate immutable component-promotion registry keyed by manifest hash,
language direction, and delivery style. A promoted component is resolved only
inside its passing cell.

Translation is split into a literal pass and a duration-aware adaptation pass.
Project glossary entries support required terms, proper nouns, and forbidden
translations. Approved translation-memory entries supply register-aware examples.
The adapter produces three to five candidates. Local duration prediction,
deterministic hard failures, optional independent evaluator scores, and measured
synthesis duration contribute to ranking. A model-authored “meaning risk” is not
an authority.

Raw synthesis, aligned audio, and postprocessed output are distinct artifacts.
Timing policy is:

- Within 1%: accept/pad/trim without material tempo correction.
- Above 1% through 8%: bounded FFmpeg `atempo`.
- Above 8% through 15%: regenerate.
- Above 15%: require adaptation rewrite.

Meaningful clause pauses are preserved as explicit intervals while speech windows
are fit independently with short fades.

## 5. Speech understanding and actor-reference intelligence

The analysis pipeline records canonical word/character anchors and an editable
performance profile with per-frame relative F0, F0 confidence/periodicity,
speech-mask confidence, relative energy, pauses, emphasis, pace, intensity,
terminal contour, and extractor provenance.

Speaker embeddings are created for target-reference clustering, duplicate
detection, target similarity, and source-identity leakage QA. They are never used
as source conditioning.

Diarization, cleanup, and separation create preview artifacts with warnings.
Overlaps remain manual-resolution cases. A preview cannot affect a production mix
until an immutable human approval record exists; the mix receipt snapshots that
decision.

## 6. Independent QA, mixing, and provenance

QA uses independently configured round-trip ASR, forced-alignment anchors,
language/script checks, terminology checks, repeat/tail checks, target/source
speaker similarity, prosody comparison, and signal checks.

Hard failures include clipping, wrong language, missing required terminology or
proper names, hallucinated continuation, timing outside policy, missing consent,
and severe source-identity leakage. Advisory scores remain visible but do not
replace listening.

Mixing supports:

- `source_match`
- `ebu_r128`
- `streaming`
- `custom`

It records dialogue/effect buses, gain, source-derived panning, measured loudness,
true peak, limiter behavior, background source, assisted-preview approval where
applicable, all selected render hashes, and the final output hash. Export refuses
stale receipts.

Exports include artifact lineage, route decisions, model and license snapshots,
consent snapshots, QA, ratings, mix receipt, watermark state, subtitles, and an
unsigned provenance sidecar. C2PA signing remains optional because it requires
operator-controlled signing credentials.

## 7. API, worker, browser, and desktop delivery

The loopback API provides project/media/segment workflows plus:

- Alignment and performance editing.
- Optimistic segment revisions with HTTP 409 on stale writes.
- Artifact and stage lineage inspection.
- Glossary and translation memory.
- Model capabilities, license acceptance, and route promotion.
- Per-cell ASR/alignment/translation component promotion.
- Benchmark comparison evaluation.
- Assisted preview creation and approval.
- Resource/job monitoring and cancellation.
- Complete job/stage/artifact lineage and dry-run-first abandoned-storage cleanup.

Worker protocol v2 includes handshake/capabilities, request ID, deadline, artifact
inputs, typed progress snapshots, typed errors, unload, shutdown, timeout recovery,
and disposable fallback. A cancelled or unhealthy persistent worker is terminated.
Application and worker lifecycle events are emitted as structured, content-free
JSON records; dialogue, audio, consent evidence, and secrets are never logged.

Each launch requires a random bearer token. The server binds to loopback, limits
CORS to configured browser/Tauri origins, and accepts files only from managed
roots, configured import roots, or exact session-authorized native-dialog paths.

The React workstation contains synchronized waveform lanes, optional spectrogram,
regions and anchors, pause/emphasis/F0/energy overlays, keyboard transport,
revision-conflict handling, autosave, undo/redo, candidate comparison, randomized
blind A/B ratings, provenance/license views, model-pack setup, assisted workflows,
and job/resource status.

The Tauri 2 shell launches a bundled FastAPI sidecar on an ephemeral port, injects
the launch token, waits for readiness, uses native dialogs, and shuts down workers.
Browser development remains supported. The build script creates an `.app`/DMG;
signing/notarization run only when release secrets are supplied.

## 8. Verification and promotion gates

Automated coverage includes unit, port/manifest, artifact invalidation, route,
consent, timing, QA, mixing, migration, worker death/timeout/cancellation,
idempotency, offline, stale revision, token/CORS/path security, React, accessibility,
browser workflow, and Tauri compilation checks. Real-model tests remain explicitly
marked and validate a complete per-file cached-snapshot inventory before inference.
Both Python and frontend suites enforce at least 90% statements/lines and
branch-aware aggregate coverage.

Benchmark tiers are:

- Smoke: at least 30 lines spanning all six language directions.
- Development: 150–300 lines, all directions, at least three actors, and named
  difficult conditions.
- Held-out: at least 120 untouched lines with at least three blinded raters per
  line/comparison.

Promotion is per subject, source language, target language, and delivery style.
Subjects are synthesis routes, ASR, alignment, and translation. Every proposed
cell independently requires at least 120 held-out lines and three ratings per
line; a passing cell can be promoted even when another candidate cell fails. The
candidate must:

- Have a pairwise-preference 95% lower confidence bound above 50%.
- Improve the intended primary dimension.
- Be non-inferior on meaning, actor identity, and every safety-critical dimension.
- Produce no OOM on the target 48 GB machine.
- Pass cancellation and recovery.

Failed cells retain the incumbent automatically.

## 9. External evidence still required

The engineering implementation and deterministic demo suite do not establish
speech quality. Before changing defaults or claiming a perceptual release, an
operator must:

1. Cache every exact model snapshot, write its complete file inventory, and
   verify every file hash before running inference.
2. Run all real-model smoke and development corpora offline.
3. Freeze an untouched held-out corpus using authorized media and at least three
   consented actors.
4. Collect blinded ratings and submit the resulting observations to the promotion
   endpoint/CLI.
5. Run the signed or unsigned macOS package on a clean offline machine.
6. Compare exported reproduction hashes.

Until that evidence exists, `expressive_vc` remains the automatic stable default,
Qwen3-8B remains the translation incumbent, and MOSS/Qwen3.5 candidates remain
explicit or experimental choices.
