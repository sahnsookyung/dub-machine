import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { api } from "../api";
import type {
  AssistedPreview,
  GlossaryEntry,
  MediaAsset,
  TranslationMemoryEntry,
} from "../types";
import { ProjectIntelligencePanel } from "./ProjectIntelligencePanel";

vi.mock("../api", () => ({
  api: { get: vi.fn(), post: vi.fn(), patch: vi.fn() },
}));
vi.mock("./ProtectedMedia", () => ({
  ProtectedMedia: ({ label }: { label: string }) => <span>{label}</span>,
}));

const term = {
  id: "term_1",
  source_term: "Seoul",
  target_term: "서울",
} as GlossaryEntry;
const memory = { id: "tm_1" } as TranslationMemoryEntry;
const previews = [
  {
    preview: {
      id: "preview_1",
      kind: "separation",
      component_id: "separation.sam_audio",
      residual_path: "/tmp/residual.wav",
    },
    decision: { approved: true },
  },
  {
    preview: {
      id: "preview_2",
      kind: "cleanup",
      component_id: "cleanup.deepfilter",
    },
    decision: null,
  },
] as AssistedPreview[];

beforeEach(() => {
  vi.mocked(api.get).mockReset();
  vi.mocked(api.post).mockReset();
  vi.mocked(api.get)
    .mockResolvedValueOnce([term])
    .mockResolvedValueOnce([memory])
    .mockResolvedValueOnce(previews);
  vi.mocked(api.post).mockResolvedValue({});
});

describe("ProjectIntelligencePanel", () => {
  it("manages terminology, memory, previews, and approved residuals", async () => {
    const onLaunch = vi.fn().mockResolvedValue(undefined);
    const onNotice = vi.fn();
    render(
      <ProjectIntelligencePanel
        projectId="project_1"
        media={{ id: "media_1" } as MediaAsset}
        jobStatus="COMPLETE"
        busy={false}
        onLaunch={onLaunch}
        onNotice={onNotice}
      />,
    );
    fireEvent.click(
      screen.getByRole("button", {
        name: "TERMINOLOGY · MEMORY · ASSISTED PREVIEWS",
      }),
    );
    await screen.findByText("Seoul→서울");
    expect(screen.getByText("1 approved pair")).toBeInTheDocument();

    vi.mocked(api.get)
      .mockResolvedValueOnce([term])
      .mockResolvedValueOnce([memory])
      .mockResolvedValueOnce(previews);
    fireEvent.change(screen.getByPlaceholderText("Source term"), {
      target: { value: "Busan" },
    });
    fireEvent.change(screen.getByPlaceholderText("Required target form"), {
      target: { value: "부산" },
    });
    fireEvent.submit(screen.getByRole("button", { name: "ADD TERM" }).closest("form")!);
    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith(
        "/projects/project_1/glossary",
        expect.objectContaining({ source_term: "Busan", target_term: "부산" }),
      ),
    );

    vi.mocked(api.get)
      .mockResolvedValueOnce([term])
      .mockResolvedValueOnce([memory])
      .mockResolvedValueOnce(previews);
    fireEvent.change(screen.getByPlaceholderText("Approved source"), {
      target: { value: "Hello" },
    });
    fireEvent.change(screen.getByPlaceholderText("Approved target"), {
      target: { value: "안녕" },
    });
    fireEvent.submit(screen.getByRole("button", { name: "ADD PAIR" }).closest("form")!);
    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith(
        "/projects/project_1/translation-memory",
        expect.objectContaining({ source_text: "Hello", target_text: "안녕" }),
      ),
    );

    fireEvent.click(screen.getByRole("button", { name: "PREVIEW DIARIZATION" }));
    expect(onLaunch).toHaveBeenCalledWith(
      "/projects/project_1/assisted-previews",
      { media_id: "media_1", kind: "diarization" },
    );

    vi.mocked(api.get)
      .mockResolvedValueOnce([term])
      .mockResolvedValueOnce([memory])
      .mockResolvedValueOnce(previews);
    fireEvent.click(screen.getAllByRole("button", { name: "APPROVE" })[0]);
    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith(
        "/assisted-previews/preview_1/decision",
        expect.objectContaining({ approved: true }),
      ),
    );
    vi.mocked(api.get)
      .mockResolvedValueOnce([term])
      .mockResolvedValueOnce([memory])
      .mockResolvedValueOnce(previews);
    fireEvent.click(screen.getAllByRole("button", { name: "REJECT" })[1]);
    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith(
        "/assisted-previews/preview_2/decision",
        expect.objectContaining({ approved: false }),
      ),
    );

    fireEvent.click(
      screen.getByRole("button", { name: "MIX APPROVED RESIDUAL" }),
    );
    expect(onLaunch).toHaveBeenCalledWith(
      "/projects/project_1/mix",
      expect.objectContaining({ assisted_preview_id: "preview_1" }),
    );
  });

  it("reports reload and mutation errors", async () => {
    const onNotice = vi.fn();
    vi.mocked(api.get).mockReset();
    vi.mocked(api.get).mockRejectedValue(new Error("reload failed"));
    render(
      <ProjectIntelligencePanel
        projectId="project_1"
        media={null}
        jobStatus={null}
        busy
        onLaunch={vi.fn()}
        onNotice={onNotice}
      />,
    );
    fireEvent.click(
      screen.getByRole("button", {
        name: "TERMINOLOGY · MEMORY · ASSISTED PREVIEWS",
      }),
    );
    await waitFor(() => expect(onNotice).toHaveBeenCalledWith("reload failed"));
    expect(screen.getByRole("button", { name: "PREVIEW CLEANUP" })).toBeDisabled();

    vi.mocked(api.get).mockResolvedValue([]);
    vi.mocked(api.post).mockRejectedValue(new Error("save failed"));
    fireEvent.change(screen.getByPlaceholderText("Source term"), {
      target: { value: "Term" },
    });
    fireEvent.submit(screen.getByRole("button", { name: "ADD TERM" }).closest("form")!);
    await waitFor(() => expect(onNotice).toHaveBeenCalledWith("save failed"));
  });
});
