import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { api } from "../api";
import type {
  CapabilityReport,
  Job,
  RenderAttempt,
  RenderQA,
} from "../types";
import { BlindABComparison } from "./BlindABComparison";
import { RenderCard } from "./RenderCard";
import { SystemPanel } from "./SystemPanel";

vi.mock("../api", () => ({
  api: { get: vi.fn(), post: vi.fn(), patch: vi.fn() },
}));
vi.mock("./ProtectedMedia", () => ({
  ProtectedMedia: ({ label }: { label: string }) => <span>{label}</span>,
}));

function attempt(id: string, revision = 2): RenderAttempt {
  return {
    id,
    segment_id: "segment_1",
    segment_revision: revision,
    route: "expressive_vc",
    requested_route: "auto",
    resolved_route: "expressive_vc",
    seed: 7,
    translation_candidate: {
      text: `Line ${id}`,
      meaning_risk: "low",
      estimated_duration_ms: 1_000,
    },
    final_duration_ms: 1_020,
    watermark_present: true,
    output_sha256: "abc",
    artifact_ids: ["artifact_1"],
    stage_run_ids: ["stage_1"],
    consent_grant_id: "consent_123456789012345",
    timing_intervention: "atempo",
    qa_passed: false,
    created_at: "2026-01-01T00:00:00Z",
    generations: [],
  } as RenderAttempt;
}

const qa = {
  passed: false,
  semantic: { word_error_rate: 0.1 },
  duration: { duration_error_ms: 20 },
  flags: ["timing"],
  hard_failures: ["wrong language"],
  advisories: ["listen"],
} as RenderQA;

beforeEach(() => {
  vi.mocked(api.get).mockReset();
  vi.mocked(api.post).mockReset();
  vi.mocked(api.patch).mockReset();
  vi.mocked(api.post).mockResolvedValue({});
  vi.mocked(api.patch).mockResolvedValue({});
});

describe("render review panels", () => {
  it("loads QA, rates, and selects a render", async () => {
    vi.mocked(api.get)
      .mockResolvedValueOnce({ meaning: 4 })
      .mockResolvedValueOnce(qa);
    const onReload = vi.fn().mockResolvedValue(undefined);
    const onNotice = vi.fn();
    render(
      <RenderCard
        render={attempt("render_1")}
        selected={false}
        stale={false}
        onReload={onReload}
        onNotice={onNotice}
      />,
    );
    await screen.findByText("QA REVIEW");
    expect(screen.getByText(/HARD · wrong language/)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("meaning rating"), {
      target: { value: "5" },
    });
    fireEvent.change(screen.getByLabelText("audio rating"), {
      target: { value: "4" },
    });
    fireEvent.click(screen.getByRole("button", { name: "RATE" }));
    await waitFor(() =>
      expect(api.patch).toHaveBeenCalledWith(
        "/renders/render_1/rating",
        expect.objectContaining({ meaning: 5, audio_quality: 4 }),
      ),
    );
    expect(onNotice).toHaveBeenCalledWith("Four-part rating saved");
    fireEvent.click(screen.getByRole("button", { name: "SELECT" }));
    await waitFor(() => expect(onReload).toHaveBeenCalled());
  });

  it("shows stale/selected states and reports render action errors", async () => {
    vi.mocked(api.get).mockRejectedValue(new Error("missing"));
    vi.mocked(api.patch).mockRejectedValue(new Error("rating failed"));
    const onNotice = vi.fn();
    const { rerender } = render(
      <RenderCard
        render={attempt("render_2", 1)}
        selected
        stale
        onReload={vi.fn()}
        onNotice={onNotice}
      />,
    );
    expect(screen.getByText("OLDER REVISION")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "SELECTED" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "RATE" }));
    await waitFor(() => expect(onNotice).toHaveBeenCalledWith("rating failed"));

    vi.mocked(api.post).mockRejectedValue(new Error("select failed"));
    rerender(
      <RenderCard
        render={attempt("render_2")}
        selected={false}
        stale={false}
        onReload={vi.fn()}
        onNotice={onNotice}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "SELECT" }));
    await waitFor(() => expect(onNotice).toHaveBeenCalledWith("select failed"));
  });

  it("records randomized blind ratings and handles a failed save", async () => {
    const onNotice = vi.fn();
    const { rerender } = render(
      <BlindABComparison renders={[attempt("only")]} onNotice={onNotice} />,
    );
    expect(
      screen.queryByLabelText("Blind randomized A/B comparison"),
    ).not.toBeInTheDocument();
    rerender(
      <BlindABComparison
        renders={[attempt("render_a"), attempt("render_b")]}
        onNotice={onNotice}
      />,
    );
    fireEvent.change(screen.getByLabelText("A meaning rating"), {
      target: { value: "5" },
    });
    fireEvent.change(screen.getByLabelText("B audio rating"), {
      target: { value: "4" },
    });
    fireEvent.change(screen.getByLabelText("Preference"), {
      target: { value: "A" },
    });
    fireEvent.click(screen.getByRole("button", { name: "SAVE BLIND REVIEW" }));
    await waitFor(() => expect(api.patch).toHaveBeenCalledTimes(2));
    expect(onNotice).toHaveBeenCalledWith(
      "Blind A/B ratings saved · preference A",
    );

    vi.mocked(api.patch).mockRejectedValue(new Error("blind failed"));
    fireEvent.click(screen.getByRole("button", { name: "SAVE BLIND REVIEW" }));
    await waitFor(() => expect(onNotice).toHaveBeenCalledWith("blind failed"));
  });
});

describe("SystemPanel", () => {
  const report = {
    offline: true,
    resource_limit_gb: 48,
    manifest_hash: "0123456789abcdef",
    routes: {
      expressive_vc: {
        available: true,
        estimated_peak_memory_gb: 12,
        experimental: false,
        resource_admitted: true,
      },
      direct_moss_8b: {
        available: false,
        estimated_peak_memory_gb: 52,
        experimental: true,
        resource_admitted: false,
      },
    },
    components: {
      "tts.moss": {
        repository: "OpenMOSS/MOSS-TTS",
        revision: "abcdef0123456789",
        license: "Apache-2.0",
        runtime: "moss",
        available: false,
        requires_acceptance: true,
        license_accepted: false,
        terms_url: "https://example.test/terms",
        terms_digest: "digest",
      },
    },
  } as unknown as CapabilityReport;

  it("shows capabilities and records model terms acceptance", async () => {
    vi.mocked(api.get).mockResolvedValue(report);
    render(
      <SystemPanel
        job={{ kind: "render", status: "RUNNING_TTS", attempt_count: 2 } as Job}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "MODELS & JOB" }));
    await screen.findByText(/OFFLINE · limit 48 GB/);
    expect(screen.getByText(/OVER LIMIT/)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("License acceptance name"), {
      target: { value: "Reviewer" },
    });
    fireEvent.click(screen.getByRole("button", { name: "RECORD ACCEPTANCE" }));
    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith("/model-packs/licenses", {
        component_id: "tts.moss",
        terms_digest: "digest",
        accepted_by: "Reviewer",
      }),
    );
    expect(api.get).toHaveBeenCalledTimes(2);
  });

  it("tolerates capability load failures", async () => {
    vi.mocked(api.get).mockRejectedValue(new Error("offline"));
    render(<SystemPanel job={null} />);
    fireEvent.click(screen.getByRole("button", { name: "MODELS & JOB" }));
    await waitFor(() => expect(api.get).toHaveBeenCalled());
    expect(screen.getByText(/ONLINE · limit — GB/)).toBeInTheDocument();
  });
});
