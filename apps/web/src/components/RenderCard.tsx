import { useEffect, useState } from "react";

import { api } from "../api";
import type { RenderAttempt, RenderQA, RenderRatings } from "../types";
import { ProtectedMedia } from "./ProtectedMedia";

interface Props {
  render: RenderAttempt;
  selected: boolean;
  stale: boolean;
  onReload: () => Promise<unknown>;
  onNotice: (value: string) => void;
}

const dimensions = [
  ["meaning", "meaning"],
  ["performance", "performance"],
  ["voice_identity", "identity"],
  ["audio_quality", "audio"],
] as const;

export function RenderCard({ render, selected, stale, onReload, onNotice }: Props) {
  const [ratings, setRatings] = useState<RenderRatings>({
    meaning: null,
    performance: null,
    voice_identity: null,
    audio_quality: null,
  });
  const [qa, setQa] = useState<RenderQA | null>(null);

  useEffect(() => {
    api
      .get<RenderRatings>(`/renders/${render.id}/rating`)
      .then((values) => setRatings((current) => ({ ...current, ...values })))
      .catch(() => undefined);
    api
      .get<RenderQA>(`/renders/${render.id}/qa`)
      .then(setQa)
      .catch(() => setQa(null));
  }, [render.id]);

  const select = async () => {
    try {
      await api.post(`/renders/${render.id}/select`);
      await onReload();
    } catch (error) {
      onNotice((error as Error).message);
    }
  };

  const rate = async () => {
    try {
      await api.patch(`/renders/${render.id}/rating`, ratings);
      onNotice("Four-part rating saved");
    } catch (error) {
      onNotice((error as Error).message);
    }
  };

  return (
    <article className={selected ? "render-card selected" : "render-card"}>
      <div>
        <span className="route">{render.route}</span>
        {stale && <span className="stale-badge">OLDER REVISION</span>}
        <strong>{render.translation_candidate.text}</strong>
        <small>
          {render.final_duration_ms} ms · seed {render.seed}
          {render.watermark_present ? " · watermarked" : ""}
          {render.timing_intervention ? ` · ${render.timing_intervention}` : ""}
        </small>
        <details>
          <summary>Route &amp; provenance</summary>
          <small>
            requested {render.requested_route ?? render.route} → resolved{" "}
            {render.resolved_route ?? render.route}
          </small>
          <small>
            consent {render.consent_grant_id?.slice(0, 18) ?? "legacy"} ·{" "}
            {render.artifact_ids.length} artifacts · {render.stage_run_ids.length} stages
          </small>
        </details>
      </div>
      <ProtectedMedia
        kind="audio"
        label={`Playback for render ${render.id}`}
        path={`/renders/${render.id}/audio`}
      />
      {qa && (
        <div className={qa.passed ? "qa-summary pass" : "qa-summary fail"}>
          <strong>{qa.passed ? "QA PASS" : "QA REVIEW"}</strong>
          <small>
            WER {(qa.semantic.word_error_rate * 100).toFixed(0)}% · duration{" "}
            {qa.duration.duration_error_ms > 0 ? "+" : ""}
            {qa.duration.duration_error_ms} ms
          </small>
          {qa.flags.length > 0 && <small>{qa.flags.join(" · ")}</small>}
          {qa.hard_failures.length > 0 && (
            <small>HARD · {qa.hard_failures.join(" · ")}</small>
          )}
          {qa.advisories.length > 0 && (
            <small>ADVISORY · {qa.advisories.join(" · ")}</small>
          )}
        </div>
      )}
      <div className="ratings" aria-label="Render ratings">
        {dimensions.map(([field, label]) => (
          <label key={field}>
            {label}
            <select
              aria-label={`${label} rating`}
              value={ratings[field] ?? ""}
              onChange={(event) =>
                setRatings((value) => ({
                  ...value,
                  [field]: event.target.value ? Number(event.target.value) : null,
                }))
              }
            >
              <option value="">—</option>
              {[1, 2, 3, 4, 5].map((value) => (
                <option key={value}>{value}</option>
              ))}
            </select>
          </label>
        ))}
        <button onClick={rate}>RATE</button>
      </div>
      <button
        className={selected ? "selected-button" : "outline-button"}
        onClick={select}
        disabled={stale}
        title={stale ? "Render a new attempt for the current segment revision" : undefined}
      >
        {selected ? "SELECTED" : stale ? "HISTORY" : "SELECT"}
      </button>
    </article>
  );
}
