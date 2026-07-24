import { useCallback, useEffect, useState } from "react";

import { api } from "../api";
import type {
  Actor,
  ActorReference,
  Artifacts,
  MediaAsset,
  RenderAttempt,
  Segment,
} from "../types";
import { ProsodyPlot } from "./ProsodyPlot";
import { BlindABComparison } from "./BlindABComparison";
import { RenderCard } from "./RenderCard";
import { TimelineWorkstation } from "./TimelineWorkstation";

const deliveryLabels = [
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
] as const;

interface Props {
  segment: Segment;
  actors: Actor[];
  references: ActorReference[];
  artifacts: Artifacts;
  renders: RenderAttempt[];
  media: MediaAsset[];
  directTtsAvailable: boolean;
  mossAvailable: boolean;
  automaticTranslationAvailable: boolean;
  busy: boolean;
  onLaunch: (path: string, payload?: unknown) => Promise<void>;
  onReload: () => Promise<unknown>;
  onNotice: (value: string) => void;
}

export function SegmentEditor({
  segment,
  actors,
  references,
  artifacts,
  renders,
  media,
  directTtsAvailable,
  mossAvailable,
  automaticTranslationAvailable,
  busy,
  onLaunch,
  onReload,
  onNotice,
}: Props) {
  const [sourceText, setSourceText] = useState(segment.source_text);
  const [translation, setTranslation] = useState(segment.target_text);
  const [referenceId, setReferenceId] = useState(segment.selected_actor_reference_id ?? "");
  const [startMs, setStartMs] = useState(segment.start_ms);
  const [endMs, setEndMs] = useState(segment.end_ms);
  const [route, setRoute] = useState<
    | "auto"
    | "expressive_vc"
    | "direct_chatterbox"
    | "direct_moss_local"
    | "direct_moss_8b"
  >("auto");
  const [literalPack, setLiteralPack] = useState<"core" | "translategemma">("core");
  const [qualityPack, setQualityPack] = useState<
    "core" | "cometkiwi" | "xcomet"
  >("core");
  const [mediaId, setMediaId] = useState(segment.media_id ?? "");
  const [relationship, setRelationship] = useState(
    segment.translation_brief.relationship,
  );
  const [register, setRegister] = useState(segment.translation_brief.register);
  const [lipConstraints, setLipConstraints] = useState(
    segment.translation_brief.lip_constraints,
  );
  const [forbiddenTerms, setForbiddenTerms] = useState(
    segment.translation_brief.forbidden_terms.join(", "),
  );
  const [properNouns, setProperNouns] = useState(
    segment.translation_brief.proper_nouns.join(", "),
  );
  const [emphasisWords, setEmphasisWords] = useState(
    segment.target_emphasis_words.join(", "),
  );
  const [dialoguePan, setDialoguePan] = useState(segment.dialogue_pan);
  const [editedPauses, setEditedPauses] = useState(
    artifacts.performance?.pauses ?? [],
  );

  useEffect(() => {
    setSourceText(segment.source_text);
    setTranslation(segment.target_text);
    setStartMs(segment.start_ms);
    setEndMs(segment.end_ms);
    setMediaId(segment.media_id ?? "");
    setRelationship(segment.translation_brief.relationship);
    setRegister(segment.translation_brief.register);
    setLipConstraints(segment.translation_brief.lip_constraints);
    setForbiddenTerms(segment.translation_brief.forbidden_terms.join(", "));
    setProperNouns(segment.translation_brief.proper_nouns.join(", "));
    setEmphasisWords(segment.target_emphasis_words.join(", "));
    setDialoguePan(segment.dialogue_pan);
  }, [segment]);

  useEffect(() => {
    setEditedPauses(artifacts.performance?.pauses ?? []);
  }, [artifacts.performance]);

  useEffect(() => {
    setReferenceId(
      segment.selected_actor_reference_id ??
        references.find((reference) => reference.language === segment.target_language)?.id ??
        "",
    );
  }, [
    references,
    segment.id,
    segment.selected_actor_reference_id,
    segment.target_language,
  ]);

  const request = async (path: string, payload: unknown, success: string) => {
    try {
      await api.patch(path, {
        ...(payload as Record<string, unknown>),
        expected_revision: segment.revision,
      });
      await onReload();
      onNotice(success);
      return true;
    } catch (error) {
      if ((error as Error & { status?: number }).status === 409) {
        try {
          await onReload();
          onNotice("This segment changed in another edit. Reloaded the latest revision.");
        } catch (reloadError) {
          onNotice(`Revision conflict; reload failed: ${(reloadError as Error).message}`);
        }
      } else {
        onNotice((error as Error).message);
      }
      return false;
    }
  };

  const saveTimelineBoundary = useCallback(
    async ({ startMs: nextStart, endMs: nextEnd }: { startMs: number; endMs: number }) => {
      try {
        await api.patch(`/segments/${segment.id}`, {
          start_ms: nextStart,
          end_ms: nextEnd,
          media_id: segment.media_id,
          expected_revision: segment.revision,
        });
        await onReload();
        onNotice("Timeline boundary autosaved");
        return true;
      } catch (error) {
        if ((error as Error & { status?: number }).status === 409) {
          try {
            await onReload();
            onNotice(
              "Timeline changed in another edit. Reloaded the latest boundary; review and retry.",
            );
          } catch (reloadError) {
            onNotice(`Timeline conflict; reload failed: ${(reloadError as Error).message}`);
          }
        } else {
          onNotice((error as Error).message);
        }
        return false;
      }
    },
    [onNotice, onReload, segment.id, segment.media_id, segment.revision],
  );

  const assignActor = async (actorId: string) => {
    if (!actorId) return;
    await request(
      `/segments/${segment.id}/actor`,
      { target_actor_id: actorId },
      "Target actor assigned",
    );
  };

  const assignReference = async (id: string) => {
    setReferenceId(id);
    if (!segment.target_actor_id || !id) return;
    await request(
      `/segments/${segment.id}/actor`,
      { target_actor_id: segment.target_actor_id, actor_reference_id: id },
      "Actor reference assigned",
    );
  };

  const candidates = artifacts.translations?.candidates ?? [];
  const performance = artifacts.performance;
  const targetReferences = references.filter(
    (reference) => reference.language === segment.target_language,
  );
  const splitTerms = (value: string) =>
    value
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);
  const pacingUnit: Record<string, string> = {
    words_per_second: "words/s",
    hangul_syllables_per_second: "Hangul syllables/s",
    japanese_morae_per_second: "Japanese morae/s",
  };

  return (
    <>
      {segment.media_id && (
        <TimelineWorkstation
          sourceUrl={`/api/media/${segment.media_id}/audio`}
          targetUrl={
            segment.selected_render_id
              ? `/api/renders/${segment.selected_render_id}/audio`
              : renders.at(-1)
                ? `/api/renders/${renders.at(-1)?.id}/audio`
                : null
          }
          startMs={segment.start_ms}
          endMs={segment.end_ms}
          artifacts={artifacts}
          onBoundarySave={saveTimelineBoundary}
        />
      )}
      <section className="panel transcript-panel">
        <div className="panel-title">
          <div>
            <p className="eyebrow">02 · ADAPT</p>
            <h2>Meaning &amp; duration</h2>
          </div>
          <span>
            {segment.target_duration_ms} ms · revision {segment.revision}
          </span>
        </div>
        <div className="boundary-row">
          <label>
            Source media
            <select value={mediaId} onChange={(event) => setMediaId(event.target.value)}>
              {media.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.id}
                </option>
              ))}
            </select>
          </label>
          <label>
            Start (ms)
            <input
              type="number"
              min="0"
              value={startMs}
              onChange={(event) => setStartMs(Number(event.target.value))}
            />
          </label>
          <label>
            End (ms)
            <input
              type="number"
              min="1"
              value={endMs}
              onChange={(event) => setEndMs(Number(event.target.value))}
            />
          </label>
          <button
            disabled={
              startMs === segment.start_ms &&
              endMs === segment.end_ms &&
              mediaId === (segment.media_id ?? "")
            }
            onClick={() =>
              request(
                `/segments/${segment.id}`,
                { start_ms: startMs, end_ms: endMs, media_id: mediaId },
                "Segment boundary saved; prior renders remain as history.",
              )
            }
          >
            SAVE BOUNDARY
          </button>
        </div>
        <label>
          SOURCE · {segment.source_language.toUpperCase()}
          <textarea
            value={sourceText}
            onChange={(event) => setSourceText(event.target.value)}
            placeholder="Run transcription or enter a corrected source line."
          />
        </label>
        <label>
          TARGET · {segment.target_language.toUpperCase()}
          <textarea
            value={translation}
            onChange={(event) => setTranslation(event.target.value)}
            placeholder="Choose or write a duration-conscious translation."
          />
        </label>
        {candidates.length > 0 && (
          <div className="candidate-strip" aria-label="Translation candidates">
            {candidates.map((candidate, index) => {
              const evaluation = artifacts.translation_bundle?.evaluations.find(
                (item) => item.candidate_index === index,
              );
              return (
                <button
                  key={candidate.text}
                  onClick={() => {
                    setTranslation(candidate.text);
                    setEmphasisWords(candidate.emphasis_words.join(", "));
                  }}
                >
                  <strong>{candidate.estimated_duration_ms} ms</strong>
                  {candidate.text}
                  <small>
                    {candidate.register} ·{" "}
                    {evaluation?.hard_failures.length
                      ? evaluation.hard_failures.join(", ")
                      : evaluation?.score != null
                        ? `independent score ${evaluation.score.toFixed(2)}`
                        : "awaiting independent evaluation"}
                  </small>
                </button>
              );
            })}
          </div>
        )}
        {artifacts.translation_bundle?.terminology.length ? (
          <div className="terminology-findings" role="alert">
            {artifacts.translation_bundle.terminology.map((finding, index) => (
              <span key={`${finding.term}-${index}`}>
                {finding.severity.toUpperCase()} · {finding.message}
              </span>
            ))}
          </div>
        ) : null}
        <div className="action-row">
          <button disabled={busy} onClick={() => onLaunch(`/segments/${segment.id}/transcribe`)}>
            TRANSCRIBE
          </button>
          <button disabled={busy} onClick={() => onLaunch(`/segments/${segment.id}/analyze`)}>
            ANALYZE
          </button>
          <button
            disabled={busy || !automaticTranslationAvailable}
            title={
              automaticTranslationAvailable
                ? undefined
                : "Automatic translation is unavailable in demo mode; enter and review the target line manually."
            }
            onClick={() =>
              onLaunch(`/segments/${segment.id}/translate`, {
                literal_pack: literalPack,
                quality_pack: qualityPack,
              })
            }
          >
            {automaticTranslationAvailable ? "GENERATE CANDIDATES" : "MANUAL TARGET REQUIRED"}
          </button>
          <label>
            Literal pass
            <select
              value={literalPack}
              onChange={(event) =>
                setLiteralPack(event.target.value as "core" | "translategemma")
              }
            >
              <option value="core">Core Qwen</option>
              <option value="translategemma">TranslateGemma · licensed</option>
            </select>
          </label>
          <label>
            Evaluation
            <select
              value={qualityPack}
              onChange={(event) =>
                setQualityPack(
                  event.target.value as "core" | "cometkiwi" | "xcomet",
                )
              }
            >
              <option value="core">Core deterministic</option>
              <option value="cometkiwi">COMETKiwi · licensed</option>
              <option value="xcomet">XCOMET XL · licensed</option>
            </select>
          </label>
          <button
            disabled={!sourceText.trim() || sourceText === segment.source_text}
            onClick={() =>
              request(
                `/segments/${segment.id}/transcript`,
                { source_text: sourceText },
                "Corrected transcript saved; dependent analysis was invalidated.",
              )
            }
          >
            SAVE SOURCE
          </button>
          <button
            className="primary"
            disabled={
              !translation.trim() ||
              (translation === segment.target_text &&
                splitTerms(emphasisWords).join("|") ===
                  segment.target_emphasis_words.join("|"))
            }
            onClick={() =>
              request(
                `/segments/${segment.id}/translation`,
                {
                  target_text: translation,
                  emphasis_words: splitTerms(emphasisWords),
                },
                "Translation saved",
              )
            }
          >
            SAVE TARGET
          </button>
        </div>
        <div className="context-grid">
          <label>
            Character relationship
            <input
              value={relationship}
              onChange={(event) => setRelationship(event.target.value)}
              placeholder="e.g. manager speaking to trainee"
            />
          </label>
          <label>
            Register
            <input
              value={register}
              onChange={(event) => setRegister(event.target.value)}
              placeholder="neutral, formal, intimate…"
            />
          </label>
          <label>
            Lip constraints
            <input
              value={lipConstraints}
              onChange={(event) => setLipConstraints(event.target.value)}
              placeholder="Visible close-up; match final closure"
            />
          </label>
          <label>
            Proper nouns
            <input
              value={properNouns}
              onChange={(event) => setProperNouns(event.target.value)}
              placeholder="Comma-separated target spellings"
            />
          </label>
          <label>
            Forbidden mistranslations
            <input
              value={forbiddenTerms}
              onChange={(event) => setForbiddenTerms(event.target.value)}
              placeholder="Comma-separated"
            />
          </label>
          <label>
            Target emphasis words
            <input
              value={emphasisWords}
              onChange={(event) => setEmphasisWords(event.target.value)}
              placeholder="Comma-separated target-language words"
            />
          </label>
          <label>
            Scene pan ({dialoguePan.toFixed(2)})
            <input
              type="range"
              min="-1"
              max="1"
              step="0.05"
              value={dialoguePan}
              onChange={(event) => setDialoguePan(Number(event.target.value))}
            />
          </label>
          <button
            onClick={() =>
              request(
                `/segments/${segment.id}`,
                {
                  translation_brief: {
                    relationship,
                    register,
                    lip_constraints: lipConstraints,
                    forbidden_terms: splitTerms(forbiddenTerms),
                    proper_nouns: splitTerms(properNouns),
                  },
                  target_emphasis_words: splitTerms(emphasisWords),
                  dialogue_pan: dialoguePan,
                },
                "Translation brief and scene placement saved",
              )
            }
          >
            SAVE BRIEF &amp; PAN
          </button>
        </div>
      </section>

      <section className="panel performance-panel">
        <div className="panel-title">
          <div>
            <p className="eyebrow">03 · PERFORM</p>
            <h2>Normalized performance</h2>
          </div>
          {performance && (
            <select
              value={performance.delivery_label}
              aria-label="Corrected delivery label"
              onChange={(event) =>
                request(
                  `/segments/${segment.id}/performance`,
                  { delivery_label: event.target.value },
                  "Delivery label corrected",
                )
              }
            >
              {deliveryLabels.map((label) => (
                <option key={label}>{label}</option>
              ))}
            </select>
          )}
        </div>
        {performance ? (
          <>
            <ProsodyPlot
              pitch={performance.relative_f0_st}
              energy={performance.relative_energy_db}
            />
            <div className="metric-grid">
              <span>
                <small>INTENSITY</small>
                {Math.round(performance.intensity * 100)}%
              </span>
              <span>
                <small>RATE</small>
                {performance.speech_rate.toFixed(2)}{" "}
                {pacingUnit[performance.speech_rate_unit] ?? performance.speech_rate_unit}
              </span>
              <span>
                <small>PAUSES</small>
                {performance.pauses.length}
              </span>
              <span>
                <small>ENDING</small>
                {performance.terminal_contour}
              </span>
            </div>
            <div className="pause-editor" aria-label="Editable performance pauses">
              {editedPauses.map((pause, index) => (
                <label key={index}>
                  Pause {index + 1}
                  <input
                    type="number"
                    min="0"
                    value={pause.start_ms}
                    aria-label={`Pause ${index + 1} start milliseconds`}
                    onChange={(event) =>
                      setEditedPauses((values) =>
                        values.map((value, itemIndex) =>
                          itemIndex === index
                            ? { ...value, start_ms: Number(event.target.value) }
                            : value,
                        ),
                      )
                    }
                  />
                  <input
                    type="number"
                    min="0"
                    value={pause.duration_ms}
                    aria-label={`Pause ${index + 1} duration milliseconds`}
                    onChange={(event) =>
                      setEditedPauses((values) =>
                        values.map((value, itemIndex) =>
                          itemIndex === index
                            ? { ...value, duration_ms: Number(event.target.value) }
                            : value,
                        ),
                      )
                    }
                  />
                </label>
              ))}
              <button
                disabled={
                  JSON.stringify(editedPauses) ===
                  JSON.stringify(performance.pauses)
                }
                onClick={() =>
                  request(
                    `/segments/${segment.id}/performance`,
                    { pauses: editedPauses },
                    "Pause anchors saved",
                  )
                }
              >
                SAVE PAUSES
              </button>
              <small>
                F0: {performance.extractor_provenance?.pitch ?? "legacy"} · speech:{" "}
                {performance.extractor_provenance?.speech_mask ?? "legacy"}
              </small>
            </div>
          </>
        ) : (
          <p className="muted">
            Analyze the source to reveal relative pitch, energy, pauses and delivery.
          </p>
        )}
      </section>

      <section className="panel render-panel">
        <div className="panel-title">
          <div>
            <p className="eyebrow">04 · CAST &amp; RENDER</p>
            <h2>Actor identity</h2>
          </div>
          <span>{renders.length} attempts</span>
        </div>
        <div className="cast-row">
          <label>
            Target actor
            <select
              value={segment.target_actor_id ?? ""}
              onChange={(event) => assignActor(event.target.value)}
            >
              <option value="">Select target actor</option>
              {actors.map((actor) => {
                const permitted =
                  actor.consent.granted &&
                  actor.consent.permitted_uses.includes("voice_synthesis") &&
                  (!actor.consent.expires_at ||
                    Date.parse(actor.consent.expires_at) > Date.now());
                return (
                  <option key={actor.id} value={actor.id} disabled={!permitted}>
                    {actor.name}{permitted ? "" : " · consent unavailable"}
                  </option>
                );
              })}
            </select>
          </label>
          <label>
            Actor reference
            <select value={referenceId} onChange={(event) => assignReference(event.target.value)}>
              <option value="">Select reference</option>
              {targetReferences.map((reference) => (
                <option key={reference.id} value={reference.id}>
                  {reference.clip_id} · {reference.style.join(", ")}
                </option>
              ))}
            </select>
          </label>
          <label>
            Synthesis route
            <select
              value={route}
              onChange={(event) =>
                setRoute(
                  event.target.value as
                    | "auto"
                    | "expressive_vc"
                    | "direct_chatterbox"
                    | "direct_moss_local"
                    | "direct_moss_8b",
                )
              }
            >
              <option value="auto">Auto · promoted only</option>
              <option value="expressive_vc">VoiceDesign → VC</option>
              <option value="direct_chatterbox" disabled={!directTtsAvailable}>
                Direct Chatterbox{directTtsAvailable ? "" : " · unavailable"}
              </option>
              <option value="direct_moss_local" disabled={!mossAvailable}>
                MOSS Local · experimental{mossAvailable ? "" : " · unavailable"}
              </option>
              <option value="direct_moss_8b" disabled={!mossAvailable}>
                MOSS 8B · experimental{mossAvailable ? "" : " · unavailable"}
              </option>
            </select>
          </label>
          <button
            className="primary"
            disabled={busy || !referenceId || !translation.trim()}
            onClick={() =>
              onLaunch(`/segments/${segment.id}/render`, {
                actor_reference_id: referenceId,
                route,
                seed: Date.now() % 2_147_483_647,
                expected_revision: segment.revision,
                quality_pack: qualityPack,
              })
            }
          >
            RENDER ALT
          </button>
        </div>
        <div className="render-list">
          {renders.map((render) => (
            <RenderCard
              key={render.id}
              render={render}
              selected={segment.selected_render_id === render.id}
              stale={render.segment_revision !== segment.revision}
              onReload={onReload}
              onNotice={onNotice}
            />
          ))}
          {renders.length === 0 && (
            <p className="muted">Each render appears here as a separate, immutable attempt.</p>
          )}
        </div>
        <BlindABComparison renders={renders} onNotice={onNotice} />
        <div className="provenance-strip">
          <strong>IMMUTABLE LINEAGE</strong>
          {(artifacts.provenance ?? []).map((artifact) => (
            <button
              key={artifact.id}
              title={artifact.sha256}
              onClick={async () => {
                const details = await api.get<{
                  lineage: { parents: unknown[]; children: unknown[] };
                }>(`/artifacts/${artifact.id}`);
                onNotice(
                  `${artifact.kind}: ${details.lineage.parents.length} inputs, ${details.lineage.children.length} outputs`,
                );
              }}
            >
              {artifact.kind} · {artifact.sha256.slice(0, 10)}
            </button>
          ))}
          {renders.at(-1) && (
            <button
              disabled={busy}
              onClick={() =>
                onLaunch(
                  `/segments/${segment.id}/align?render_id=${renders.at(-1)?.id}`,
                )
              }
            >
              ALIGN LATEST
            </button>
          )}
        </div>
      </section>
    </>
  );
}
