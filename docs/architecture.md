# Architecture and operational boundaries

## Data and trust flow

```text
source media ──► VAD/ASR/alignment ──► literal translation ──► dubbing adaptation
      │                   │                                          │
      └──► performance profile/anchors ──────────────────────────────┤
                                                                      ▼
                                               donor or direct synthesis
                                                                      │
consented target reference ──► target embedding/identity ─────────────┤
                                                                      ▼
                                                   independent QA/timing
                                                                      │
approved M&E or assisted residual ────────────────────────────────────┤
                                                                      ▼
                                                         mix and export
```

Source-speaker embeddings may flow only to QA leakage detection. They cannot be a
donor/direct-TTS/voice-conversion conditioning input. The pipeline also rejects an
actor reference that resolves to the source file.

## Layers

- `dubcore/ports.py` is the dependency-inversion boundary.
- `dubcore/` owns domain records, model-independent policy, artifact hashing,
  timing, QA, mixing, routing, benchmark gates, and adapter interfaces.
- `apps/api/` owns HTTP, application services, jobs, migrations, and repositories.
- `workers/` owns heavy runtime adapters.
- `apps/web/` owns the browser/Tauri React workstation.
- `apps/desktop/` owns Tauri lifecycle, native dialogs, and the sidecar.

FastAPI routes do not invoke model libraries directly. Application job handlers
select adapters and commit immutable results through the store.

## Runtime isolation and admission

| Runtime | Responsibility |
|---|---|
| app | API, SQLite, orchestration, FFmpeg, deterministic analysis |
| MLX | Silero, Qwen ASR/alignment/translation/TTS, DeepFilter/SAM |
| Chatterbox | voice conversion and direct multilingual TTS |
| MOSS | experimental direct synthesis |
| evaluation | 3D-Speaker embeddings |
| diarization | optional pyannote |
| COMET | optional licensed translation evaluation |

Only one heavy job is claimed at a time. A route whose declared peak memory
exceeds the configured limit is rejected before load.

Each project freezes the current schema-v2 manifest and optional-pack catalog.
Models are loaded offline from exact pinned snapshots. Remote-code components
must be cached at that exact revision and hash-checked before offline execution.

## Worker protocol v2

Requests carry a protocol version, request ID, stage, command, deadline, model
specification, artifact inputs, output path, and offline flag. Responses carry
typed errors, retryability, capabilities, and progress snapshots.

A healthy runtime keeps one persistent single-flight worker. Handshake, unload,
shutdown, deadline, and request-ID checks protect the boundary. Timeout, process
death, failed unload, cancellation, or memory failure closes the persistent
worker; a resilient adapter may retry once through a disposable process.

## Persistence, provenance, and recovery

- Original media is copied and never modified.
- Media and render IDs are stable across job retries.
- JSON writes use fsync and atomic replace.
- SQLite migrations are additive and preceded by a verified backup.
- Render attempts, artifacts, consent grants, glossary/TM records, assisted
  previews, and preview decisions are immutable.
- Export graph reads use bounded SQLite batches, avoiding per-segment query
  growth while remaining below SQLite parameter limits.
- Artifact identity is content/parameters/model/input derived; artifact edges form
  a DAG.
- Stage runs store request hash, exact model revision, input/output artifacts,
  status, failure, elapsed time, attempt, and artifact-count metrics.
- Segment revision is optimistic concurrency control. A stale update returns 409.
- Synthesis-relevant edits invalidate selected renders; mix-only pan edits
  invalidate only the mix receipt.
- Revoked consent blocks future synthesis without deleting historical evidence.
- A successful mix receipt covers selections, segment revisions, artifact hashes,
  background/approval, gain/pan, delivery profile, loudness, true peak, and output
  hash. Export recomputes these invariants.

## Route promotion

Legacy `two_stage` and `direct` normalize to their historical implementations.
Explicit candidate routes are available when installed. `auto` resolves from
append-only route-promotion records keyed by manifest hash, language direction,
and delivery style; in the absence of a passing promotion it uses
`expressive_vc`.

ASR, alignment, and translation resolve through an independent append-only
component-promotion registry with the same manifest/language/style scoping. The
promotion report identifies its subject (`route`, `asr`, `alignment`, or
`translation`) and candidate/incumbent pair. Every cell independently requires
at least 120 held-out lines, three blinded raters per line, confidence intervals,
safety non-inferiority, no OOM, and cancellation/recovery success. A failed cell
cannot prevent a different passing cell from being promoted.

## Assisted workflows

Diarization, cleanup, and source separation never modify project segments or mix
inputs automatically. They produce immutable previews with warnings. Diarization
turns must be reviewed; overlap is manual. An audio residual can enter a mix only
when the latest immutable decision explicitly approves that preview, and the
receipt embeds both records.

## Security and privacy

- Server bind defaults to `127.0.0.1`.
- Tauri generates a fresh bearer token per launch.
- Browser development uses the same per-launch policy through
  `scripts/dev-browser.sh`; Vite injects the token only into its loopback proxy.
- Browser/Tauri origins are explicit CORS entries.
- File inputs must resolve beneath a managed/configured root or match a file
  authorized for the current launch by a native/user file selection.
- Served output paths are revalidated against managed roots.
- Subprocesses receive argument arrays, never shell fragments.
- Logs omit transcript/audio/consent contents and environment secrets.
- Job and runtime lifecycle logs are structured JSON with identifiers, attempts,
  durations, artifact counts, and typed error classes only.
- No model or media request uses a hosted inference service.

The workstation is local single-user software, not a network service. Do not bind
it to an untrusted interface.

## Delivery profiles

`source_match` retains the historical source-derived target. `ebu_r128`,
`streaming`, and `custom` provide explicit LUFS and true-peak delivery behavior.
Dialogue and effect/background provenance remain separate through the mix receipt.
An export without clean M&E or an approved assisted residual is labeled
best-effort.

Media ingest emits the master, per-channel previews, and source-derived analysis
audio in one FFmpeg process. Mix analysis reuses a bounded, content-hash-keyed
loudness cache; changed audio necessarily produces a cache miss.

Abandoned storage maintenance is an explicit two-step operation: the API first
returns a dry-run inventory, and deletion requires a separate confirmed request.
Only hidden staging/temp names older than 24 hours are eligible. Registered
artifact paths, descendants containing registered artifacts, symlinks, recent
paths, and paths outside the managed root are rejected.

## Extension policy

New models enter as adapters and manifest components. They do not replace a
default because they are newer. The benchmark/promotion boundary is mandatory,
and terms-governed components stay in opt-in packs.
