import { FormEvent, useCallback, useEffect, useState } from "react";

import { api } from "../api";
import type {
  AssistedPreview,
  GlossaryEntry,
  MediaAsset,
  TranslationMemoryEntry,
} from "../types";
import { ProtectedMedia } from "./ProtectedMedia";

export function ProjectIntelligencePanel({
  projectId,
  media,
  jobStatus,
  busy,
  onLaunch,
  onNotice,
}: {
  projectId: string;
  media: MediaAsset | null;
  jobStatus: string | null;
  busy: boolean;
  onLaunch: (path: string, payload?: unknown) => Promise<void>;
  onNotice: (value: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [glossary, setGlossary] = useState<GlossaryEntry[]>([]);
  const [memory, setMemory] = useState<TranslationMemoryEntry[]>([]);
  const [previews, setPreviews] = useState<AssistedPreview[]>([]);

  const reload = useCallback(async () => {
    const [terms, memories, assisted] = await Promise.all([
      api.get<GlossaryEntry[]>(`/projects/${projectId}/glossary`),
      api.get<TranslationMemoryEntry[]>(`/projects/${projectId}/translation-memory`),
      api.get<AssistedPreview[]>(`/projects/${projectId}/assisted-previews`),
    ]);
    setGlossary(terms);
    setMemory(memories);
    setPreviews(assisted);
  }, [projectId]);

  useEffect(() => {
    if (open) reload().catch((error) => onNotice(error.message));
  }, [jobStatus, onNotice, open, reload]);

  const addTerm = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = event.currentTarget;
    const data = new FormData(form);
    try {
      await api.post(`/projects/${projectId}/glossary`, {
        source_term: data.get("source"),
        target_term: data.get("target"),
        kind: data.get("kind"),
        notes: "",
      });
      form.reset();
      await reload();
    } catch (error) {
      onNotice((error as Error).message);
    }
  };

  const addMemory = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = event.currentTarget;
    const data = new FormData(form);
    try {
      await api.post(`/projects/${projectId}/translation-memory`, {
        source_text: data.get("source"),
        target_text: data.get("target"),
        register: "neutral",
        approved_by: "local-user",
      });
      form.reset();
      await reload();
    } catch (error) {
      onNotice((error as Error).message);
    }
  };

  const decide = async (previewId: string, approved: boolean) => {
    try {
      await api.post(`/assisted-previews/${previewId}/decision`, {
        approved,
        decided_by: "local-user",
        notes: approved ? "Approved after preview" : "Rejected after preview",
      });
      await reload();
    } catch (error) {
      onNotice((error as Error).message);
    }
  };

  return (
    <section className="panel intelligence-panel">
      <button
        className="outline-button"
        aria-expanded={open}
        onClick={() => setOpen((value) => !value)}
      >
        TERMINOLOGY · MEMORY · ASSISTED PREVIEWS
      </button>
      {open && (
        <div className="intelligence-grid">
          <div>
            <h3>Project terminology</h3>
            <form onSubmit={addTerm}>
              <input name="source" required placeholder="Source term" />
              <input name="target" placeholder="Required target form" />
              <select
                name="kind"
                defaultValue="required"
                aria-label="Terminology kind"
              >
                <option value="required">Required</option>
                <option value="proper_noun">Proper noun</option>
                <option value="forbidden">Forbidden</option>
              </select>
              <button>ADD TERM</button>
            </form>
            <small>
              {glossary
                .map((term) => `${term.source_term}→${term.target_term || "∅"}`)
                .join(" · ") || "No entries"}
            </small>
          </div>
          <div>
            <h3>Approved translation memory</h3>
            <form onSubmit={addMemory}>
              <input name="source" required placeholder="Approved source" />
              <input name="target" required placeholder="Approved target" />
              <button>ADD PAIR</button>
            </form>
            <small>
              {memory.length} approved pair{memory.length === 1 ? "" : "s"}
            </small>
          </div>
          <div>
            <h3>Assisted preparation</h3>
            <div className="button-row">
              {(["diarization", "cleanup", "separation"] as const).map((kind) => (
                <button
                  key={kind}
                  disabled={busy || !media}
                  onClick={() =>
                    onLaunch(`/projects/${projectId}/assisted-previews`, {
                      media_id: media?.id,
                      kind,
                    })
                  }
                >
                  PREVIEW {kind.toUpperCase()}
                </button>
              ))}
            </div>
            {previews.map(({ preview, decision }) => (
              <div className="preview-row" key={preview.id}>
                <span>
                  {preview.kind} · {preview.component_id} ·{" "}
                  {decision?.approved ? "APPROVED" : decision ? "REJECTED" : "PENDING"}
                </span>
                <ProtectedMedia
                  kind="audio"
                  path={`/assisted-previews/${preview.id}/audio`}
                  label={`${preview.kind} preview`}
                />
                <button onClick={() => decide(preview.id, true)}>APPROVE</button>
                <button onClick={() => decide(preview.id, false)}>REJECT</button>
                {decision?.approved && preview.residual_path && (
                  <button
                    disabled={busy}
                    onClick={() =>
                      onLaunch(`/projects/${projectId}/mix`, {
                        assisted_preview_id: preview.id,
                        duck_original: false,
                        delivery_profile: "source_match",
                      })
                    }
                  >
                    MIX APPROVED RESIDUAL
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
