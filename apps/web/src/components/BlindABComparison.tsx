import { useMemo, useState } from "react";

import { api } from "../api";
import type { RenderAttempt, RenderRatings } from "../types";
import { ProtectedMedia } from "./ProtectedMedia";

const dimensions = [
  ["meaning", "meaning"],
  ["performance", "performance"],
  ["voice_identity", "identity"],
  ["audio_quality", "audio"],
] as const;

const emptyRatings = (): RenderRatings => ({
  meaning: null,
  performance: null,
  voice_identity: null,
  audio_quality: null,
});

const chooseFirstOrder = () => {
  const value = new Uint32Array(1);
  globalThis.crypto.getRandomValues(value);
  return value[0] < 0x80000000;
};

export function BlindABComparison({
  renders,
  onNotice,
}: {
  renders: RenderAttempt[];
  onNotice: (message: string) => void;
}) {
  const pair = useMemo(() => {
    const values = renders.slice(-2);
    return chooseFirstOrder() ? values : values.reverse();
  }, [renders]);
  const [ratings, setRatings] = useState<[RenderRatings, RenderRatings]>([
    emptyRatings(),
    emptyRatings(),
  ]);
  const [preference, setPreference] = useState<"A" | "B" | "tie" | "">("");

  if (pair.length < 2) return null;

  const save = async () => {
    try {
      await Promise.all(
        pair.map((render, index) =>
          api.patch(`/renders/${render.id}/rating`, ratings[index]),
        ),
      );
      onNotice(`Blind A/B ratings saved · preference ${preference || "not set"}`);
    } catch (error) {
      onNotice((error as Error).message);
    }
  };

  return (
    <section className="blind-ab" aria-label="Blind randomized A/B comparison">
      <div>
        <strong>BLIND A/B</strong>
        <small>Order is randomized; route and model identities stay hidden while rating.</small>
      </div>
      {pair.map((render, index) => (
        <article key={render.id}>
          <b>{index === 0 ? "A" : "B"}</b>
          <ProtectedMedia
            kind="audio"
            label={`Blind sample ${index === 0 ? "A" : "B"}`}
            path={`/renders/${render.id}/audio`}
          />
          <div className="ratings">
            {dimensions.map(([field, label]) => (
              <label key={field}>
                {label}
                <select
                  value={ratings[index][field] ?? ""}
                  aria-label={`${index === 0 ? "A" : "B"} ${label} rating`}
                  onChange={(event) =>
                    setRatings((current) => {
                      const next: [RenderRatings, RenderRatings] = [
                        { ...current[0] },
                        { ...current[1] },
                      ];
                      next[index][field] = event.target.value
                        ? Number(event.target.value)
                        : null;
                      return next;
                    })
                  }
                >
                  <option value="">—</option>
                  {[1, 2, 3, 4, 5].map((value) => (
                    <option key={value}>{value}</option>
                  ))}
                </select>
              </label>
            ))}
          </div>
        </article>
      ))}
      <label>
        Preference
        <select
          value={preference}
          onChange={(event) =>
            setPreference(event.target.value as "A" | "B" | "tie" | "")
          }
        >
          <option value="">Choose after listening</option>
          <option value="A">A</option>
          <option value="B">B</option>
          <option value="tie">Tie</option>
        </select>
      </label>
      <button onClick={save}>SAVE BLIND REVIEW</button>
    </section>
  );
}
