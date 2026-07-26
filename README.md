# Dub Machine

Dub Machine is a local, segment-based workstation for expressive Korean, English, and Japanese dubbing on Apple Silicon. It keeps three concerns separate:

1. The source line provides content, timing, and a normalized performance profile.
2. Qwen VoiceDesign produces a temporary target-language performance.
3. Chatterbox voice conversion applies the consented target actor identity.

The source actor's raw timbre is never passed to the actor-identity stage.

> [!IMPORTANT]
> Open-source models do not grant rights to source media or a person's synthetic voice. Record actor consent and confirm media rights before rendering or exporting.

## What is implemented

- Immutable single-line pipeline, browser workstation, Tauri 2 shell, and `dub-line` CLI.
- Manifest-v2 exact-revision adapters for Silero, Whisper, Qwen3-ASR/ForcedAligner,
  Qwen3/Qwen3.5 translation, Qwen VoiceDesign, Chatterbox, MOSS, DeepFilterNet,
  and 3D-Speaker.
- Optional, terms-gated TranslateGemma, COMET-family, pyannote, and SAM Audio packs.
- Content-addressed artifact DAG, typed stage runs, model/license/consent snapshots,
  and project-pinned manifests.
- Confidence-aware F0/speech-mask analysis, editable anchors, pauses, emphasis,
  energy, rate, intensity, and terminal contour.
- Separate literal and duration-aware adaptation passes with glossary, translation
  memory, deterministic terminology checks, and three-to-five candidates.
- Measured 1/8/15% timing policy, pause-preserving FFmpeg correction, independent
  ASR/alignment/speaker/prosody/signal QA, and hard-failure policy.
- Consent-gated actor references with speaker embeddings, duplicate clustering,
  target similarity, and source-identity leakage checks.
- Persistent SQLite job queue that runs one heavy stage at a time.
- Worker protocol v2 with capabilities, deadlines, typed progress/errors,
  cancellation, health recovery, and disposable fallback.
- Retry-idempotent media/render commits and render-linked duration observations.
- FastAPI project/segment/alignment/render/provenance/license/benchmark/mix/export API.
- React waveform/spectrogram timeline, optimistic autosave, undo/redo, candidate
  listening, blind A/B ratings, assisted-workflow approval, and resource status.
- Source-match, EBU R128, streaming, and custom mixing with complete receipts.
- Tiered six-direction benchmark and confidence-interval promotion gates.

Model training is intentionally not implemented. The implementation plan makes it a post-v1 decision only after a measured zero-shot failure is identified.

## Requirements

- macOS on Apple Silicon for real MLX/MPS inference.
- Python 3.11 for the isolated runtime environments.
- Node.js 20 or newer.
- FFmpeg/ffprobe and `uv`.
- Approximately 48 GB unified memory is recommended for the real two-stage route.

```bash
xcode-select --install
brew install ffmpeg uv
```

## Quick start in demo mode

Demo mode exercises storage, analysis, jobs, timing, QA, mixing, API, CLI, and UI without downloading models. Its generated signal is not intelligible speech and must not be evaluated as synthesis quality.

```bash
uv sync --extra dev --extra analysis
npm --prefix apps/web install
./scripts/dev-browser.sh
```

Open `http://127.0.0.1:5173`. The development launcher generates one
in-memory bearer token, shares it with the Vite proxy, binds the API to
loopback, and cleans up the API process when the browser server exits.

## macOS workstation package

The reproducible package build exports a minimal, lock-derived Python 3.11
sidecar environment, embeds it in the Tauri app, verifies the app seal, and
creates a DMG without Finder automation:

```bash
./scripts/build-macos-app.sh
./scripts/smoke-packaged-api.sh
```

Unsigned local builds receive a complete ad-hoc signature. Set the documented
Apple signing variables for release signing; set `DUB_NOTARYTOOL_PROFILE` to a
configured keychain profile to submit and staple the DMG.

## Real local models

The heavy stacks have incompatible dependency families. Setup therefore creates
isolated app, MLX, Chatterbox, MOSS, and speaker-evaluation environments.

```bash
./scripts/setup-local.sh
```

Cache the exact revisions in `models/manifest.lock.json` while online:

```bash
.venv-mlx/bin/python scripts/cache_models.py --group mlx
.venv-vc/bin/python scripts/cache_models.py --group vc
.venv-moss/bin/python scripts/cache_models.py --group moss
.venv-eval/bin/python scripts/cache_models.py --group evaluation
```

Terms-governed packs require an explicit matching digest. For example:

```bash
DUB_INSTALL_LICENSED_EVALUATION=1 ./scripts/setup-local.sh
.venv-comet/bin/python scripts/cache_models.py \
  --pack evaluation \
  --component evaluation.cometkiwi \
  --accept-terms-digest <digest-from-models/packs/evaluation.json>
```

Then configure:

```bash
cp .env.example .env
# Set DUB_MODEL_BACKEND=local in .env
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
.venv-app/bin/dub-api
```

Every saved project receives a copy of the exact model lock. A 40-character revision is mandatory; `latest` is rejected.
All ASR, translation, and synthesis jobs load that project copy, so changing the
workstation default cannot silently change an existing project's inference.

## Single-line CLI

Use a clean, pre-cut, single-speaker line and a distinct target-actor reference:

```bash
uv run dub-line \
  --source source_ko.wav \
  --source-language ko \
  --target-language en \
  --source-text '너는 그걸 다 보고 죽어야 돼.' \
  --target-text 'You have to live long enough to see it all.' \
  --actor-reference actor_en.wav \
  --target-duration-ms 2630 \
  --output final_en.wav
```

Omit `--target-text` to generate a translation set. `--review-translation` writes a JSON file and stops before synthesis. Demo mode always forces this stop for a cross-language line rather than pretending the source text was translated.

Real inference defaults to cached/offline models. Add `--online` only when intentionally fetching a missing pinned snapshot.

## Benchmark and promotion

Copy `tests/benchmark/corpus.example.json` and use authorized media and consented
references. The smoke tier requires 30 lines across all six directions; the
development tier requires 150–300 balanced lines and at least three actors; the
held-out tier requires at least 120 untouched lines with three blinded raters.

```bash
uv run dub-benchmark corpus.json \
  --output benchmark-output \
  --backend local \
  --tier smoke
```

The promotion endpoint evaluates held-out observations per subject and
language/style cell. Subjects are synthesis routes, ASR, alignment, and
translation. Every cell independently requires at least 120 lines and three
ratings per line, a pairwise-preference 95% lower bound above 50%,
primary-dimension improvement, safety/meaning/identity non-inferiority, no OOM,
and successful cancellation/recovery. Missing or failed cells retain the
incumbent without blocking a different passing cell.

This repository has not run that real-actor perceptual gate because it does not
ship rights-controlled source or voice material. Demo-mode success is an
engineering smoke test, not evidence of speech quality or identity preservation.

## API workflow

The OpenAPI UI is available at `http://127.0.0.1:8000/docs`.

1. `POST /api/projects`
2. `POST /api/projects/{id}/media`
3. `POST /api/projects/{id}/segments`
4. Transcribe, analyze, translate, and manually edit the target line.
5. Add a consented actor and one or more clean target-language references.
6. Render alternatives, rate the four dimensions, and select one.
7. Mix selected renders and export.

For scene-level work, `POST /api/projects/{id}/process-scene` runs selected stages sequentially across every manual segment and applies an optional speaker-to-actor mapping. It records per-segment failures without losing completed work.

Every expensive operation returns a job. Poll `GET /api/jobs/{id}` or request
cooperative cancellation with `POST /api/jobs/{id}/cancel`. A single SQLite-backed
worker serializes heavy stages and uses one persistent worker per healthy runtime,
with a disposable retry after a protocol/process failure.

Segments are explicitly bound to a media asset. Editing media, boundaries,
transcript, translation brief/text/emphasis, performance, or actor assignment
creates a new segment revision and prevents older renders from being selected
or exported. Pan is mix-only state: changing it invalidates the mix receipt
without unnecessarily invalidating the rendered line.

## Audio and timing policy

- Master/mix assets: 48 kHz, 32-bit float WAV.
- ASR/analysis assets: 16 kHz mono WAV.
- Segment timestamps always use the original media time base.
- Within 1% is accepted with bounded pad/trim.
- Above 1% through 8% may use `atempo`.
- Above 8% requests regeneration; above 15% requires translation rewriting.
- Final duration must be within 100 ms or 5%.
- Output is oversampled before a −1 dBTP limiter and measured again after mixing.
- Dialogue integrated loudness is matched to its source line within a conservative ±6 dB range.
- Exports without an M&E stem are marked best-effort because residual original speech can remain.

## Actor reference rules

References must be 5–15 seconds, single-speaker, unclipped, and reasonably clean. The library records language, styles, transcript, F0, variability, rate, voiced ratio, intensity, SNR estimate, and quality findings. Retrieval filters by target language and broad delivery before ranking acoustic similarity.

The API refuses to add a reference unless current consent permits `voice_synthesis`. Chatterbox output is marked as watermarked in every render and export manifest.

## Testing

```bash
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run pytest \
  --cov \
  --cov-report=term-missing \
  --cov-report=xml:coverage.xml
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

cd ../../../
./scripts/build-macos-app.sh
./scripts/smoke-packaged-api.sh
```

Python line/branch aggregate coverage and frontend statement, line, function,
and branch aggregate coverage are enforced at 90% or higher. SonarCloud reads `coverage.xml` and
`apps/web/coverage/lcov.info` through the separate `SonarCloud` workflow. The
public project key is `sahnsookyung_dub-machine`; repository administrators can
rotate its analysis token with:

```bash
gh secret set SONAR_TOKEN --repo sahnsookyung/dub-machine
```

The workflow still runs both coverage gates on public pull requests and when
the secret is absent; only the SonarCloud upload is skipped.

Heavy model tests are marked `model` and are not part of the default offline suite.

`scripts/setup-local.sh` exports frozen dependency sets from `uv.lock`, syncs
each isolated environment exactly, and installs only the local project editable
without re-resolving dependencies.

## Repository map

```text
apps/api/                 FastAPI, SQLite repository, service layer, persistent worker
apps/web/                 React/Vite/WaveSurfer segment editor
apps/desktop/             Tauri 2 lifecycle, native dialogs, and FastAPI sidecar
dubcore/                  Media, prosody, adapters, timing, QA, mixing, export, CLI
workers/                  MLX, Chatterbox, MOSS, and evaluation workers
models/                   Exact core lock and terms-gated pack manifests
scripts/                  Isolated environment and cache setup
tests/                    Unit, integration, FFmpeg, CLI, and API coverage
```

See [docs/architecture.md](docs/architecture.md) for trust boundaries, [docs/implementation-status.md](docs/implementation-status.md) for plan coverage, and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for runtime licensing.

## Scope limitations

Production output still requires a clean or manually prepared dialogue/M&E path.
Diarization, cleanup, and separation are assisted preview-and-approve workflows;
overlap remains manual. The workstation does not promise singing, frame-perfect
lip sync, unattended full-film translation, or perfect emotional equivalence.
