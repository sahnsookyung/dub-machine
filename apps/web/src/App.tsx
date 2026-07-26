import { useCallback, useEffect, useState } from "react";

import { api } from "./api";
import { ActorLibrary } from "./components/ActorLibrary";
import { MediaPreview } from "./components/MediaPreview";
import { ProjectIntelligencePanel } from "./components/ProjectIntelligencePanel";
import {
  MediaForm,
  ProjectActions,
  ProjectForm,
  SegmentForm,
} from "./components/ProjectControls";
import { SegmentEditor } from "./components/SegmentEditor";
import { SystemPanel } from "./components/SystemPanel";
import { formatTime } from "./components/Waveform";
import type {
  Actor,
  ActorReference,
  Artifacts,
  Health,
  Job,
  MediaAsset,
  Project,
  RenderAttempt,
  Segment,
} from "./types";

const emptyArtifacts: Artifacts = {
  transcript: null,
  performance: null,
  translations: null,
};
const terminalStatuses = new Set(["COMPLETE", "FAILED", "CANCELLED"]);

type AppProps = {
  jobPollInitialDelayMs?: number;
  jobPollIntervalMs?: number;
};

export default function App({
  jobPollInitialDelayMs = 250,
  jobPollIntervalMs = 700,
}: AppProps = {}) {
  const [projects, setProjects] = useState<Project[]>([]);
  const [projectId, setProjectId] = useState<string | null>(null);
  const [media, setMedia] = useState<MediaAsset[]>([]);
  const [segments, setSegments] = useState<Segment[]>([]);
  const [segmentId, setSegmentId] = useState<string | null>(null);
  const [actors, setActors] = useState<Actor[]>([]);
  const [references, setReferences] = useState<ActorReference[]>([]);
  const [renders, setRenders] = useState<RenderAttempt[]>([]);
  const [artifacts, setArtifacts] = useState<Artifacts>(emptyArtifacts);
  const [job, setJob] = useState<Job | null>(null);
  const [notice, setNotice] = useState("Ready. All processing stays on this Mac.");
  const [busy, setBusy] = useState(false);
  const [libraryVersion, setLibraryVersion] = useState(0);
  const [health, setHealth] = useState<Health | null>(null);

  const project = projects.find((item) => item.id === projectId) ?? null;
  const segment = segments.find((item) => item.id === segmentId) ?? null;
  const latestMedia = media.at(-1) ?? null;
  const boundMedia = segment?.media_id
    ? (media.find((item) => item.id === segment.media_id) ?? null)
    : latestMedia;

  const loadProjects = useCallback(async (preferredId?: string) => {
    const values = await api.get<Project[]>("/projects");
    setProjects(values);
    setProjectId((current) => {
      if (preferredId && values.some((value) => value.id === preferredId)) return preferredId;
      return values.some((value) => value.id === current) ? current : (values[0]?.id ?? null);
    });
  }, []);

  const loadProject = useCallback(async (id: string) => {
    const [mediaValues, segmentValues] = await Promise.all([
      api.get<MediaAsset[]>(`/projects/${id}/media`),
      api.get<Segment[]>(`/projects/${id}/segments`),
    ]);
    setMedia(mediaValues);
    setSegments(segmentValues);
    setSegmentId((current) =>
      segmentValues.some((value) => value.id === current)
        ? current
        : (segmentValues[0]?.id ?? null),
    );
  }, []);

  const loadActors = useCallback(async () => {
    setActors(await api.get<Actor[]>("/actors"));
    setLibraryVersion((value) => value + 1);
  }, []);

  const loadSegment = useCallback(async (id: string) => {
    const [renderValues, artifactValues] = await Promise.all([
      api.get<RenderAttempt[]>(`/segments/${id}/renders`),
      api.get<Artifacts>(`/segments/${id}/artifacts`),
    ]);
    setRenders(renderValues);
    setArtifacts(artifactValues);
  }, []);

  useEffect(() => {
    Promise.all([
      loadProjects(),
      loadActors(),
      api.get<Health>("/health").then(setHealth),
    ]).catch((error) => setNotice(error.message));
  }, [loadActors, loadProjects]);

  useEffect(() => {
    if (projectId) loadProject(projectId).catch((error) => setNotice(error.message));
  }, [loadProject, projectId]);

  useEffect(() => {
    if (segmentId) loadSegment(segmentId).catch((error) => setNotice(error.message));
    else {
      setArtifacts(emptyArtifacts);
      setRenders([]);
    }
  }, [loadSegment, segmentId]);

  useEffect(() => {
    if (!segment?.target_actor_id) {
      setReferences([]);
      return;
    }
    api
      .get<ActorReference[]>(`/actors/${segment.target_actor_id}/references`)
      .then(setReferences)
      .catch(() => setReferences([]));
  }, [libraryVersion, segment?.target_actor_id]);

  useEffect(() => {
    if (!job || terminalStatuses.has(job.status)) return;
    let cancelled = false;
    let timer: number | undefined;

    const poll = async () => {
      try {
        const next = await api.get<Job>(`/jobs/${job.id}`);
        if (cancelled) return;
        setJob(next);
        const sceneFailures =
          next.kind === "scene" && next.result
            ? ((next.result.failed_segments as unknown[] | undefined)?.length ?? 0)
            : 0;
        setNotice(
          next.error
            ? next.error
            : sceneFailures
              ? `scene complete with ${sceneFailures} failed segment${sceneFailures === 1 ? "" : "s"}; inspect the job result`
              : `${next.kind}: ${next.status.replaceAll("_", " ").toLowerCase()}`,
        );
        if (terminalStatuses.has(next.status)) {
          setBusy(false);
          if (projectId) await loadProject(projectId);
          if (segmentId) await loadSegment(segmentId);
          return;
        }
      } catch (error) {
        if (!cancelled) setNotice((error as Error).message);
      }
      if (!cancelled) timer = window.setTimeout(poll, jobPollIntervalMs);
    };
    timer = window.setTimeout(poll, jobPollInitialDelayMs);
    return () => {
      cancelled = true;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [
    job?.id,
    job?.status,
    jobPollInitialDelayMs,
    jobPollIntervalMs,
    loadProject,
    loadSegment,
    projectId,
    segmentId,
  ]);

  const launch = async (path: string, payload: unknown = {}) => {
    setBusy(true);
    try {
      const next = await api.post<Job>(path, payload);
      setJob(next);
      setNotice(`${next.kind} queued`);
    } catch (error) {
      setBusy(false);
      setNotice((error as Error).message);
    }
  };

  const cancelJob = async () => {
    if (!job || terminalStatuses.has(job.status)) return;
    try {
      const next = await api.post<Job>(`/jobs/${job.id}/cancel`);
      setJob(next);
      setNotice(
        next.status === "CANCELLED"
          ? "Job cancelled"
          : "Cancellation requested; the current model stage will stop at its next boundary.",
      );
    } catch (error) {
      setNotice((error as Error).message);
    }
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark">D/M</span>
          <div>
            <strong>DUB MACHINE</strong>
            <small>LOCAL EXPRESSIVE WORKSTATION</small>
          </div>
        </div>
        <div className="privacy">
          <span className="status-dot" /> OFFLINE-FIRST · ONE MODEL AT A TIME
          <SystemPanel job={job} />
        </div>
        <div className="notice" role="status">
          {busy && <span className="spinner" />}
          <span>{notice}</span>
          {job && !terminalStatuses.has(job.status) && (
            <button className="cancel-job" onClick={cancelJob}>
              {job.cancel_requested ? "CANCELLING" : "CANCEL"}
            </button>
          )}
        </div>
      </header>

      <aside className="project-rail">
        <p className="eyebrow">PROJECTS</p>
        <nav aria-label="Dubbing projects">
          {projects.map((item, index) => (
            <button
              key={item.id}
              className={item.id === projectId ? "project active" : "project"}
              onClick={() => setProjectId(item.id)}
            >
              <span>{String(index + 1).padStart(2, "0")}</span>
              <strong>{item.name}</strong>
              <small>
                {item.source_language.toUpperCase()} → {item.target_language.toUpperCase()}
              </small>
            </button>
          ))}
        </nav>
        <ProjectForm
          onCreated={async (created) => loadProjects(created.id)}
          onNotice={setNotice}
        />
      </aside>

      <main>
        {!project ? (
          <section className="empty-state">
            <p className="eyebrow">BEGIN HERE</p>
            <h1>Build a dub one performance at a time.</h1>
            <p>Create a project, ingest a clean dialogue source, then mark the first line.</p>
          </section>
        ) : (
          <>
            <section className="session-head">
              <div>
                <p className="eyebrow">ACTIVE SESSION</p>
                <h1>{project.name}</h1>
              </div>
              <div className="session-actions">
                <MediaForm
                  projectId={project.id}
                  onJob={setJob}
                  onBusy={setBusy}
                  onNotice={setNotice}
                />
                <ProjectActions
                  projectId={project.id}
                  busy={busy}
                  directTtsAvailable={health?.capabilities.direct_tts ?? false}
                  mossAvailable={health?.capabilities.moss_tts ?? false}
                  onLaunch={launch}
                  onNotice={setNotice}
                />
              </div>
            </section>
            <ProjectIntelligencePanel
              projectId={project.id}
              media={latestMedia}
              jobStatus={job?.status ?? null}
              busy={busy}
              onLaunch={launch}
              onNotice={setNotice}
            />
            <MediaPreview media={boundMedia} segment={segment} />
            <section className="workspace-grid">
              <div className="segment-column">
                <div className="panel-title">
                  <div>
                    <p className="eyebrow">01 · CUT</p>
                    <h2>Dialogue segments</h2>
                  </div>
                  <span>{segments.length} lines</span>
                </div>
                <div className="segment-list">
                  {segments.map((item, index) => (
                    <button
                      key={item.id}
                      className={item.id === segmentId ? "segment-row active" : "segment-row"}
                      onClick={() => setSegmentId(item.id)}
                    >
                      <span className="take">{String(index + 1).padStart(2, "0")}</span>
                      <span>
                        <strong>{item.source_text || "Untitled dialogue"}</strong>
                        <small>
                          {formatTime(item.start_ms)} — {formatTime(item.end_ms)}
                        </small>
                      </span>
                      <i className={item.selected_render_id ? "take-state selected" : "take-state"}>
                        {item.selected_render_id ? "●" : "○"}
                      </i>
                    </button>
                  ))}
                </div>
                <SegmentForm
                  projectId={project.id}
                  media={media}
                  actors={actors}
                  onCreated={() => loadProject(project.id)}
                  onNotice={setNotice}
                />
              </div>

              <div className="editor-column">
                {segment ? (
                  <SegmentEditor
                    segment={segment}
                    actors={actors}
                    references={references}
                    artifacts={artifacts}
                    renders={renders}
                    media={media}
                    directTtsAvailable={health?.capabilities.direct_tts ?? false}
                    mossAvailable={health?.capabilities.moss_tts ?? false}
                    automaticTranslationAvailable={
                      health?.capabilities.automatic_translation ?? false
                    }
                    busy={busy}
                    onLaunch={launch}
                    onReload={() =>
                      Promise.all([loadProject(project.id), loadSegment(segment.id)])
                    }
                    onNotice={setNotice}
                  />
                ) : (
                  <div className="panel empty-panel">Create or select a segment to begin.</div>
                )}
              </div>
            </section>
          </>
        )}
      </main>
      <aside className="actor-rail">
        <ActorLibrary actors={actors} onReload={loadActors} onNotice={setNotice} />
      </aside>
    </div>
  );
}
