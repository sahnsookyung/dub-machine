import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import App from "./App";
import { api } from "./api";
import type {
  Actor,
  Artifacts,
  Health,
  Job,
  MediaAsset,
  Project,
  Segment,
} from "./types";

vi.mock("./api", () => ({
  api: { get: vi.fn(), post: vi.fn(), patch: vi.fn() },
}));
vi.mock("./components/ActorLibrary", () => ({
  ActorLibrary: ({
    onReload,
    onNotice,
  }: {
    onReload: () => Promise<void>;
    onNotice: (value: string) => void;
  }) => (
    <div>
      <button onClick={onReload}>RELOAD ACTORS</button>
      <button onClick={() => onNotice("actor notice")}>ACTOR NOTICE</button>
    </div>
  ),
}));
vi.mock("./components/MediaPreview", () => ({
  MediaPreview: () => <div>media preview</div>,
}));
vi.mock("./components/ProjectIntelligencePanel", () => ({
  ProjectIntelligencePanel: ({
    onLaunch,
    onNotice,
  }: {
    onLaunch: (path: string) => Promise<void>;
    onNotice: (value: string) => void;
  }) => (
    <div>
      <button onClick={() => onLaunch("/projects/project_1/assisted-previews")}>
        INTELLIGENCE LAUNCH
      </button>
      <button onClick={() => onNotice("intelligence notice")}>INTELLIGENCE NOTICE</button>
    </div>
  ),
}));
vi.mock("./components/ProjectControls", () => ({
  ProjectForm: ({
    onCreated,
    onNotice,
  }: {
    onCreated: (project: Project) => Promise<void>;
    onNotice: (value: string) => void;
  }) => (
    <div>
      <button onClick={() => onCreated({ id: "project_2" } as Project)}>
        MOCK CREATE PROJECT
      </button>
      <button onClick={() => onNotice("project notice")}>PROJECT NOTICE</button>
    </div>
  ),
  MediaForm: ({
    onJob,
    onBusy,
    onNotice,
  }: {
    onJob: (job: Job) => void;
    onBusy: (value: boolean) => void;
    onNotice: (value: string) => void;
  }) => (
    <div>
      <button
        onClick={() => {
          onBusy(true);
          onJob({ id: "job_media", kind: "ingest", status: "QUEUED" } as Job);
        }}
      >
        MOCK MEDIA JOB
      </button>
      <button onClick={() => onNotice("media notice")}>MEDIA NOTICE</button>
    </div>
  ),
  ProjectActions: ({
    onLaunch,
    onNotice,
  }: {
    onLaunch: (path: string) => Promise<void>;
    onNotice: (value: string) => void;
  }) => (
    <div>
      <button onClick={() => onLaunch("/projects/project_1/mix")}>MOCK LAUNCH</button>
      <button onClick={() => onNotice("action notice")}>ACTION NOTICE</button>
    </div>
  ),
  SegmentForm: ({
    onCreated,
    onNotice,
  }: {
    onCreated: () => Promise<void>;
    onNotice: (value: string) => void;
  }) => (
    <div>
      <button onClick={onCreated}>MOCK CREATE SEGMENT</button>
      <button onClick={() => onNotice("segment notice")}>SEGMENT NOTICE</button>
    </div>
  ),
}));
vi.mock("./components/SegmentEditor", () => ({
  SegmentEditor: ({
    onLaunch,
    onReload,
    onNotice,
  }: {
    onLaunch: (path: string) => Promise<void>;
    onReload: () => Promise<unknown>;
    onNotice: (value: string) => void;
  }) => (
    <div>
      segment editor
      <button onClick={() => onLaunch("/segments/segment_1/render")}>EDITOR LAUNCH</button>
      <button onClick={onReload}>EDITOR RELOAD</button>
      <button onClick={() => onNotice("editor notice")}>EDITOR NOTICE</button>
    </div>
  ),
}));
vi.mock("./components/SystemPanel", () => ({
  SystemPanel: () => <span>system panel</span>,
}));

const projects = [
  {
    id: "project_1",
    name: "Scene One",
    source_language: "ko",
    target_language: "en",
  },
  {
    id: "project_2",
    name: "Scene Two",
    source_language: "ja",
    target_language: "ko",
  },
] as Project[];
const media = [{ id: "media_1" }] as MediaAsset[];
const segments = [
  {
    id: "segment_1",
    media_id: "media_1",
    source_text: "기다려",
    start_ms: 100,
    end_ms: 900,
    selected_render_id: null,
    target_actor_id: "actor_1",
  },
] as Segment[];
const actors = [{ id: "actor_1", name: "Anna" }] as Actor[];
const artifacts = {
  transcript: null,
  performance: null,
  translations: null,
} as Artifacts;
const health = {
  capabilities: {
    direct_tts: true,
    moss_tts: true,
    automatic_translation: true,
  },
} as Health;

beforeEach(() => {
  vi.mocked(api.get).mockReset();
  vi.mocked(api.post).mockReset();
  vi.mocked(api.get).mockImplementation(async (path: string) => {
    if (path === "/projects") return projects;
    if (path === "/actors") return actors;
    if (path === "/health") return health;
    if (path.endsWith("/media")) return media;
    if (path.endsWith("/segments")) return segments;
    if (path.endsWith("/renders")) return [];
    if (path.endsWith("/artifacts")) return artifacts;
    if (path.endsWith("/references")) return [];
    if (path.startsWith("/jobs/")) {
      return { id: path.split("/").at(-1), kind: "render", status: "COMPLETE" } as Job;
    }
    throw new Error(`unexpected GET ${path}`);
  });
  vi.mocked(api.post).mockResolvedValue({
    id: "job_1",
    kind: "render",
    status: "QUEUED",
    cancel_requested: false,
  } as Job);
});

afterEach(() => {
  vi.useRealTimers();
});

describe("App", () => {
  it("loads workstation state and completes launched jobs", async () => {
    render(<App />);
    await screen.findByRole("heading", { name: "Scene One", level: 1 });
    await screen.findByText("segment editor");
    expect(screen.getByText("media preview")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "MOCK LAUNCH" }));
    await waitFor(() => expect(api.post).toHaveBeenCalledWith("/projects/project_1/mix", {}));
    expect(screen.getByText("render queued")).toBeInTheDocument();
    await waitFor(
      () => expect(api.get).toHaveBeenCalledWith("/jobs/job_1"),
      { timeout: 2_000 },
    );
    await screen.findByText("render: complete", {}, { timeout: 2_000 });

    fireEvent.click(screen.getByRole("button", { name: /Scene Two/ }));
    await waitFor(() =>
      expect(api.get).toHaveBeenCalledWith("/projects/project_2/media"),
    );
    fireEvent.click(screen.getByRole("button", { name: "MOCK CREATE PROJECT" }));
    fireEvent.click(screen.getByRole("button", { name: "RELOAD ACTORS" }));
    fireEvent.click(screen.getByRole("button", { name: "EDITOR RELOAD" }));
    fireEvent.click(screen.getByRole("button", { name: "MOCK CREATE SEGMENT" }));
  });

  it("cancels active jobs and surfaces child notices", async () => {
    render(<App />);
    await screen.findByRole("heading", { name: "Scene One", level: 1 });
    fireEvent.click(screen.getByRole("button", { name: "MOCK MEDIA JOB" }));
    expect(screen.getByRole("button", { name: "CANCEL" })).toBeInTheDocument();
    vi.mocked(api.post).mockResolvedValueOnce({
      id: "job_media",
      kind: "ingest",
      status: "CANCELLED",
    } as Job);
    fireEvent.click(screen.getByRole("button", { name: "CANCEL" }));
    await waitFor(() => expect(screen.getByText("Job cancelled")).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: "ACTOR NOTICE" }));
    expect(screen.getByText("actor notice")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "INTELLIGENCE NOTICE" }));
    expect(screen.getByText("intelligence notice")).toBeInTheDocument();
  });

  it("shows launch and startup failures and the empty project state", async () => {
    vi.mocked(api.get).mockImplementation(async (path: string) => {
      if (path === "/projects") return [];
      if (path === "/actors") return [];
      if (path === "/health") return health;
      throw new Error("load failed");
    });
    const { unmount } = render(<App />);
    await screen.findByText("Build a dub one performance at a time.");

    vi.mocked(api.get).mockRejectedValue(new Error("startup failed"));
    unmount();
    render(<App />);
    await waitFor(() => expect(screen.getByText("startup failed")).toBeInTheDocument());
  });

  it("recovers from launch, cancellation, and polling errors", async () => {
    render(<App />);
    await screen.findByRole("heading", { name: "Scene One", level: 1 });
    const editorLaunch = await screen.findByRole("button", { name: "EDITOR LAUNCH" });
    vi.mocked(api.post).mockRejectedValueOnce(new Error("launch failed"));
    fireEvent.click(editorLaunch);
    await waitFor(() => expect(screen.getByText("launch failed")).toBeInTheDocument());

    fireEvent.click(screen.getByRole("button", { name: "MOCK MEDIA JOB" }));
    vi.mocked(api.post).mockRejectedValueOnce(new Error("cancel failed"));
    fireEvent.click(screen.getByRole("button", { name: "CANCEL" }));
    await waitFor(() => expect(screen.getByText("cancel failed")).toBeInTheDocument());

    vi.mocked(api.get).mockRejectedValueOnce(new Error("poll failed"));
    await screen.findByText("poll failed", {}, { timeout: 2_000 });
  });
});
