import { FormEvent, useEffect, useState } from "react";
import { open as openDialog } from "@tauri-apps/plugin-dialog";

import { api } from "../api";
import type { Actor, Job, MediaAsset, Project } from "../types";

interface NoticeProps {
  onNotice: (value: string) => void;
}

export function ProjectForm({
  onCreated,
  onNotice,
}: NoticeProps & { onCreated: (project: Project) => Promise<void> }) {
  const [open, setOpen] = useState(false);

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    try {
      const project = await api.post<Project>("/projects", {
        name: data.get("name"),
        source_language: data.get("source"),
        target_language: data.get("target"),
      });
      setOpen(false);
      await onCreated(project);
      onNotice("Project created");
    } catch (error) {
      onNotice((error as Error).message);
    }
  };

  if (!open) {
    return (
      <button className="new-project" onClick={() => setOpen(true)}>
        ＋ NEW PROJECT
      </button>
    );
  }
  return (
    <form className="rail-form" onSubmit={submit}>
      <label>
        Project name
        <input name="name" required autoFocus />
      </label>
      <div className="form-row">
        <label>
          Source language
          <select name="source" defaultValue="ko">
            <option value="ko">KO</option>
            <option value="en">EN</option>
            <option value="ja">JA</option>
          </select>
        </label>
        <span aria-hidden="true">→</span>
        <label>
          Target language
          <select name="target" defaultValue="en">
            <option value="ko">KO</option>
            <option value="en">EN</option>
            <option value="ja">JA</option>
          </select>
        </label>
      </div>
      <button type="submit">CREATE</button>
      <button type="button" onClick={() => setOpen(false)}>
        CANCEL
      </button>
    </form>
  );
}

export function MediaForm({
  projectId,
  onJob,
  onBusy,
  onNotice,
}: NoticeProps & {
  projectId: string;
  onJob: (job: Job) => void;
  onBusy: (value: boolean) => void;
}) {
  const [open, setOpen] = useState(false);
  const [sourcePath, setSourcePath] = useState("");
  const [stemPath, setStemPath] = useState("");

  const chooseFile = async (setter: (path: string) => void) => {
    if (!window.__TAURI_INTERNALS__) return;
    const selected = await openDialog({ multiple: false, directory: false });
    if (typeof selected === "string") setter(selected);
  };

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    onBusy(true);
    try {
      const selectedSource = String(sourcePath || data.get("path"));
      const selectedStem = String(stemPath || data.get("stem") || "");
      await api.post("/path-authorizations", { path: selectedSource });
      if (selectedStem) {
        await api.post("/path-authorizations", { path: selectedStem });
      }
      const next = await api.post<Job>(`/projects/${projectId}/media`, {
        source_path: selectedSource,
        dialogue_source: data.get("source"),
        manual_dialogue_path: selectedStem || null,
      });
      onJob(next);
      setOpen(false);
    } catch (error) {
      onBusy(false);
      onNotice((error as Error).message);
    }
  };

  if (!open) {
    return (
      <button className="outline-button" onClick={() => setOpen(true)}>
        INGEST MEDIA
      </button>
    );
  }
  return (
    <form className="inline-form" onSubmit={submit}>
      <label>
        Source media path
        <span className="native-path-field">
          <input
            name="path"
            placeholder="/path/to/source-media"
            required
            value={sourcePath}
            onChange={(event) => setSourcePath(event.target.value)}
          />
          {Boolean(window.__TAURI_INTERNALS__) && (
            <button type="button" onClick={() => chooseFile(setSourcePath)}>
              CHOOSE
            </button>
          )}
        </span>
      </label>
      <label>
        Dialogue stem path
        <span className="native-path-field">
          <input
            name="stem"
            placeholder="Optional matching stem"
            value={stemPath}
            onChange={(event) => setStemPath(event.target.value)}
          />
          {Boolean(window.__TAURI_INTERNALS__) && (
            <button type="button" onClick={() => chooseFile(setStemPath)}>
              CHOOSE
            </button>
          )}
        </span>
      </label>
      <label>
        Dialogue source
        <select name="source">
          <option value="downmix">Downmix</option>
          <option value="center">Center channel</option>
          <option value="stem">Dialogue stem</option>
          <option value="manual">Manual clip</option>
        </select>
      </label>
      <button>INGEST</button>
      <button type="button" aria-label="Close ingest form" onClick={() => setOpen(false)}>
        ×
      </button>
    </form>
  );
}

export function SegmentForm({
  projectId,
  media,
  actors,
  onCreated,
  onNotice,
}: NoticeProps & {
  projectId: string;
  media: MediaAsset[];
  actors: Actor[];
  onCreated: () => Promise<void>;
}) {
  const [mediaId, setMediaId] = useState(media.at(-1)?.id ?? "");
  useEffect(() => {
    setMediaId((current) =>
      media.some((item) => item.id === current)
        ? current
        : (media.at(-1)?.id ?? ""),
    );
  }, [media]);
  const duration =
    media.find((item) => item.id === mediaId)?.probe.duration_ms ?? 0;

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = event.currentTarget;
    const data = new FormData(form);
    try {
      await api.post(`/projects/${projectId}/segments`, {
        start_ms: Number(data.get("start")),
        end_ms: Number(data.get("end")),
        source_text: data.get("text"),
        target_actor_id: data.get("actor") || null,
        media_id: data.get("media") || null,
      });
      form.reset();
      await onCreated();
    } catch (error) {
      onNotice((error as Error).message);
    }
  };

  return (
    <form className="segment-form" onSubmit={submit}>
      <label>
        Start (ms)
        <input name="start" type="number" min="0" max={duration || undefined} required />
      </label>
      <label>
        End (ms)
        <input name="end" type="number" min="1" max={duration || undefined} required />
      </label>
      <label className="wide-field">
        Source media
        <select
          name="media"
          value={mediaId}
          onChange={(event) => setMediaId(event.target.value)}
          required={media.length > 0}
        >
          <option value="">No media available</option>
          {media.map((item) => (
            <option key={item.id} value={item.id}>
              {item.id} · {(item.probe.duration_ms / 1000).toFixed(1)} s
            </option>
          ))}
        </select>
      </label>
      <label className="wide-field">
        Corrected source line (optional)
        <input name="text" />
      </label>
      <label className="wide-field">
        Target actor
        <select name="actor">
          <option value="">Assign later</option>
          {actors.map((actor) => {
            const permitted =
              actor.consent.granted &&
              actor.consent.permitted_uses.includes("voice_synthesis") &&
              (!actor.consent.expires_at || Date.parse(actor.consent.expires_at) > Date.now());
            return (
              <option key={actor.id} value={actor.id} disabled={!permitted}>
                {actor.name}{permitted ? "" : " · consent unavailable"}
              </option>
            );
          })}
        </select>
      </label>
      <button>ADD LINE</button>
    </form>
  );
}

export function ProjectActions({
  projectId,
  busy,
  directTtsAvailable,
  mossAvailable,
  onLaunch,
  onNotice,
}: {
  projectId: string;
  busy: boolean;
  directTtsAvailable: boolean;
  mossAvailable: boolean;
  onLaunch: (path: string, payload?: unknown) => Promise<void>;
  onNotice: (value: string) => void;
}) {
  const [rights, setRights] = useState("");
  const [background, setBackground] = useState("");
  const [duckOriginal, setDuckOriginal] = useState(true);
  const [deliveryProfile, setDeliveryProfile] = useState<
    "source_match" | "ebu_r128" | "streaming" | "custom"
  >("source_match");
  const [sceneRoute, setSceneRoute] = useState<
    | "auto"
    | "expressive_vc"
    | "direct_chatterbox"
    | "direct_moss_local"
    | "direct_moss_8b"
  >("auto");
  const [speakerMapping, setSpeakerMapping] = useState("");

  const processScene = async () => {
    try {
      const mapping = speakerMapping.trim() ? JSON.parse(speakerMapping) : {};
      if (!mapping || Array.isArray(mapping) || typeof mapping !== "object") {
        throw new Error("Speaker mapping must be a JSON object.");
      }
      await onLaunch(`/projects/${projectId}/process-scene`, {
        steps: ["transcribe", "analyze", "translate", "render"],
        speaker_actor_mapping: mapping,
        route: sceneRoute,
        seed: Date.now() % 2_147_483_647,
      });
    } catch (error) {
      onNotice((error as Error).message);
    }
  };

  return (
    <div className="project-actions">
      <label>
        M&amp;E background path
        <input
          value={background}
          onChange={(event) => setBackground(event.target.value)}
          placeholder="Optional M&E stem"
        />
      </label>
      <label className="checkbox-label">
        <input
          type="checkbox"
          checked={duckOriginal}
          onChange={(event) => setDuckOriginal(event.target.checked)}
        />
        Duck source
      </label>
      <button
        className="outline-button"
        disabled={busy}
        onClick={() =>
          onLaunch(`/projects/${projectId}/mix`, {
            background_path: background || null,
            duck_original: duckOriginal,
            delivery_profile: deliveryProfile,
            integrated_lufs: deliveryProfile === "custom" ? -18 : null,
          })
        }
      >
        MIX
      </button>
      <label>
        Delivery
        <select
          value={deliveryProfile}
          onChange={(event) =>
            setDeliveryProfile(
              event.target.value as
                | "source_match"
                | "ebu_r128"
                | "streaming"
                | "custom",
            )
          }
        >
          <option value="source_match">Source match</option>
          <option value="ebu_r128">EBU R128 · −23 LUFS</option>
          <option value="streaming">Streaming · −16 LUFS</option>
          <option value="custom">Custom · −18 LUFS</option>
        </select>
      </label>
      <label>
        Scene route
        <select
          value={sceneRoute}
          onChange={(event) =>
            setSceneRoute(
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
      <label>
        Speaker → actor JSON
        <input
          value={speakerMapping}
          onChange={(event) => setSpeakerMapping(event.target.value)}
          placeholder={'{"speaker_01":"actor_…"}'}
        />
      </label>
      <button
        className="outline-button"
        disabled={busy}
        onClick={processScene}
      >
        PROCESS SCENE
      </button>
      <label>
        Media-rights statement
        <input value={rights} onChange={(event) => setRights(event.target.value)} />
      </label>
      <button
        className="outline-button"
        disabled={busy || !rights.trim()}
        onClick={() =>
          onLaunch(`/projects/${projectId}/export`, { media_rights_statement: rights })
        }
      >
        EXPORT
      </button>
    </div>
  );
}
