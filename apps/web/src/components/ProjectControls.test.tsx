import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { api } from "../api";
import type { Actor, Job, MediaAsset, Project } from "../types";
import {
  MediaForm,
  ProjectActions,
  ProjectForm,
  SegmentForm,
} from "./ProjectControls";

const openDialog = vi.hoisted(() => vi.fn());

vi.mock("@tauri-apps/plugin-dialog", () => ({ open: openDialog }));
vi.mock("../api", () => ({
  api: { get: vi.fn(), post: vi.fn(), patch: vi.fn() },
}));

const project = {
  id: "project_1",
  name: "Scene",
  source_language: "ko",
  target_language: "en",
} as Project;
const job = { id: "job_1", kind: "ingest", status: "QUEUED" } as Job;
const media = [
  {
    id: "media_1",
    probe: { duration_ms: 5_000 },
  },
] as MediaAsset[];
const actors = [
  {
    id: "actor_1",
    name: "Anna",
    consent: {
      granted: true,
      permitted_uses: ["voice_synthesis"],
      granted_by: "Anna",
      granted_at: "2026-01-01T00:00:00Z",
    },
  },
  {
    id: "actor_2",
    name: "Expired",
    consent: {
      granted: true,
      permitted_uses: ["voice_synthesis"],
      expires_at: "2020-01-01T00:00:00Z",
    },
  },
] as unknown as Actor[];

beforeEach(() => {
  vi.mocked(api.post).mockReset();
  vi.mocked(api.post).mockResolvedValue(project);
  openDialog.mockReset();
  delete window.__TAURI_INTERNALS__;
});

afterEach(() => {
  delete window.__TAURI_INTERNALS__;
});

describe("project controls", () => {
  it("creates and cancels projects and reports request failures", async () => {
    const onCreated = vi.fn().mockResolvedValue(undefined);
    const onNotice = vi.fn();
    const { rerender } = render(
      <ProjectForm onCreated={onCreated} onNotice={onNotice} />,
    );
    fireEvent.click(screen.getByRole("button", { name: /new project/i }));
    fireEvent.change(screen.getByLabelText("Project name"), {
      target: { value: "Scene" },
    });
    fireEvent.submit(screen.getByRole("button", { name: "CREATE" }).closest("form")!);
    await waitFor(() => expect(onCreated).toHaveBeenCalledWith(project));
    expect(onNotice).toHaveBeenCalledWith("Project created");

    fireEvent.click(screen.getByRole("button", { name: /new project/i }));
    fireEvent.click(screen.getByRole("button", { name: "CANCEL" }));
    expect(screen.getByRole("button", { name: /new project/i })).toBeInTheDocument();

    vi.mocked(api.post).mockRejectedValueOnce(new Error("create failed"));
    rerender(<ProjectForm onCreated={onCreated} onNotice={onNotice} />);
    fireEvent.click(screen.getByRole("button", { name: /new project/i }));
    fireEvent.change(screen.getByLabelText("Project name"), {
      target: { value: "Broken" },
    });
    fireEvent.submit(screen.getByRole("button", { name: "CREATE" }).closest("form")!);
    await waitFor(() => expect(onNotice).toHaveBeenCalledWith("create failed"));
  });

  it("ingests browser and Tauri-selected media paths", async () => {
    const onJob = vi.fn();
    const onBusy = vi.fn();
    const onNotice = vi.fn();
    vi.mocked(api.post).mockResolvedValue(job);
    const { unmount } = render(
      <MediaForm
        projectId="project_1"
        onJob={onJob}
        onBusy={onBusy}
        onNotice={onNotice}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "INGEST MEDIA" }));
    fireEvent.change(screen.getByLabelText("Source media path"), {
      target: { value: "/tmp/source.wav" },
    });
    fireEvent.change(screen.getByLabelText("Dialogue stem path"), {
      target: { value: "/tmp/stem.wav" },
    });
    fireEvent.submit(screen.getByRole("button", { name: "INGEST" }).closest("form")!);
    await waitFor(() => expect(onJob).toHaveBeenCalledWith(job));
    expect(api.post).toHaveBeenCalledWith("/path-authorizations", {
      path: "/tmp/source.wav",
    });
    expect(api.post).toHaveBeenCalledWith("/path-authorizations", {
      path: "/tmp/stem.wav",
    });
    expect(onBusy).toHaveBeenCalledWith(true);
    unmount();

    window.__TAURI_INTERNALS__ = {};
    openDialog
      .mockResolvedValueOnce("/native/source.wav")
      .mockResolvedValueOnce("/native/stem.wav");
    render(
      <MediaForm
        projectId="project_1"
        onJob={onJob}
        onBusy={onBusy}
        onNotice={onNotice}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "INGEST MEDIA" }));
    const choose = screen.getAllByRole("button", { name: "CHOOSE" });
    fireEvent.click(choose[0]);
    fireEvent.click(choose[1]);
    await waitFor(() =>
      expect(screen.getByLabelText("Source media path")).toHaveValue(
        "/native/source.wav",
      ),
    );
    openDialog.mockResolvedValueOnce(null);
    fireEvent.click(choose[0]);
    await waitFor(() => expect(openDialog).toHaveBeenCalledTimes(3));
    fireEvent.click(screen.getByRole("button", { name: "Close ingest form" }));
  });

  it("recovers from an ingest error", async () => {
    vi.mocked(api.post).mockRejectedValueOnce(new Error("authorization failed"));
    const onBusy = vi.fn();
    const onNotice = vi.fn();
    render(
      <MediaForm
        projectId="project_1"
        onJob={vi.fn()}
        onBusy={onBusy}
        onNotice={onNotice}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "INGEST MEDIA" }));
    fireEvent.change(screen.getByLabelText("Source media path"), {
      target: { value: "/tmp/source.wav" },
    });
    fireEvent.submit(screen.getByRole("button", { name: "INGEST" }).closest("form")!);
    await waitFor(() => expect(onBusy).toHaveBeenLastCalledWith(false));
    expect(onNotice).toHaveBeenCalledWith("authorization failed");
  });

  it("creates segments and reflects media and consent state", async () => {
    const onCreated = vi.fn().mockResolvedValue(undefined);
    const onNotice = vi.fn();
    vi.mocked(api.post).mockResolvedValue({});
    const { rerender } = render(
      <SegmentForm
        projectId="project_1"
        media={media}
        actors={actors}
        onCreated={onCreated}
        onNotice={onNotice}
      />,
    );
    expect(screen.getByRole("option", { name: /Expired/ })).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Start (ms)"), { target: { value: "100" } });
    fireEvent.change(screen.getByLabelText("End (ms)"), { target: { value: "900" } });
    fireEvent.change(screen.getByLabelText("Corrected source line (optional)"), {
      target: { value: "Line" },
    });
    fireEvent.change(screen.getByLabelText("Target actor"), {
      target: { value: "actor_1" },
    });
    fireEvent.submit(screen.getByRole("button", { name: "ADD LINE" }).closest("form")!);
    await waitFor(() => expect(onCreated).toHaveBeenCalled());
    expect(api.post).toHaveBeenCalledWith(
      "/projects/project_1/segments",
      expect.objectContaining({ start_ms: 100, end_ms: 900 }),
    );

    rerender(
      <SegmentForm
        projectId="project_1"
        media={[]}
        actors={actors}
        onCreated={onCreated}
        onNotice={onNotice}
      />,
    );
    expect(screen.getByRole("option", { name: "No media available" })).toBeInTheDocument();
    vi.mocked(api.post).mockRejectedValueOnce(new Error("segment failed"));
    fireEvent.change(screen.getByLabelText("Start (ms)"), { target: { value: "0" } });
    fireEvent.change(screen.getByLabelText("End (ms)"), { target: { value: "10" } });
    fireEvent.submit(screen.getByRole("button", { name: "ADD LINE" }).closest("form")!);
    await waitFor(() => expect(onNotice).toHaveBeenCalledWith("segment failed"));
  });

  it("launches mix, scene, and export with validated settings", async () => {
    const onLaunch = vi.fn().mockResolvedValue(undefined);
    const onNotice = vi.fn();
    const { rerender } = render(
      <ProjectActions
        projectId="project_1"
        busy={false}
        directTtsAvailable
        mossAvailable
        onLaunch={onLaunch}
        onNotice={onNotice}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "MIX" }));
    expect(onLaunch).toHaveBeenCalledWith(
      "/projects/project_1/mix",
      expect.objectContaining({
        background_path: null,
        delivery_profile: "source_match",
        integrated_lufs: null,
      }),
    );
    fireEvent.click(screen.getByRole("button", { name: "PROCESS SCENE" }));
    await waitFor(() =>
      expect(onLaunch).toHaveBeenCalledWith(
        "/projects/project_1/process-scene",
        expect.objectContaining({ speaker_actor_mapping: {} }),
      ),
    );
    fireEvent.change(screen.getByLabelText("M&E background path"), {
      target: { value: "/tmp/background.wav" },
    });
    fireEvent.change(screen.getByLabelText("Delivery"), {
      target: { value: "custom" },
    });
    fireEvent.click(screen.getByRole("button", { name: "MIX" }));
    expect(onLaunch).toHaveBeenCalledWith(
      "/projects/project_1/mix",
      expect.objectContaining({
        background_path: "/tmp/background.wav",
        delivery_profile: "custom",
        integrated_lufs: -18,
      }),
    );

    fireEvent.change(screen.getByLabelText("Speaker → actor JSON"), {
      target: { value: "[]" },
    });
    fireEvent.click(screen.getByRole("button", { name: "PROCESS SCENE" }));
    expect(onNotice).toHaveBeenCalledWith("Speaker mapping must be a JSON object.");

    fireEvent.change(screen.getByLabelText("Speaker → actor JSON"), {
      target: { value: '{"speaker_1":"actor_1"}' },
    });
    fireEvent.change(screen.getByLabelText("Scene route"), {
      target: { value: "direct_moss_local" },
    });
    fireEvent.click(screen.getByRole("button", { name: "PROCESS SCENE" }));
    await waitFor(() =>
      expect(onLaunch).toHaveBeenCalledWith(
        "/projects/project_1/process-scene",
        expect.objectContaining({
          speaker_actor_mapping: { speaker_1: "actor_1" },
          route: "direct_moss_local",
        }),
      ),
    );

    const exportButton = screen.getByRole("button", { name: "EXPORT" });
    expect(exportButton).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Media-rights statement"), {
      target: { value: "Licensed" },
    });
    fireEvent.click(exportButton);
    expect(onLaunch).toHaveBeenCalledWith("/projects/project_1/export", {
      media_rights_statement: "Licensed",
    });

    rerender(
      <ProjectActions
        projectId="project_1"
        busy={false}
        directTtsAvailable={false}
        mossAvailable={false}
        onLaunch={onLaunch}
        onNotice={onNotice}
      />,
    );
    expect(screen.getByRole("option", { name: /Direct Chatterbox · unavailable/ })).toBeDisabled();
    expect(screen.getByRole("option", { name: /MOSS Local · experimental · unavailable/ })).toBeDisabled();
    expect(screen.getByRole("option", { name: /MOSS 8B · experimental · unavailable/ })).toBeDisabled();
  });
});
