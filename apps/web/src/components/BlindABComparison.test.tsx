import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { RenderAttempt } from "../types";
import { BlindABComparison } from "./BlindABComparison";

vi.mock("./ProtectedMedia", () => ({
  ProtectedMedia: ({ label }: { label: string }) => <span>{label}</span>,
}));

function attempt(id: string, route: string): RenderAttempt {
  return {
    id,
    segment_id: "segment_1",
    segment_revision: 1,
    route,
    requested_route: route,
    resolved_route: route,
    seed: 1,
    translation_candidate: {
      text: "Line",
      meaning_risk: "medium",
      estimated_duration_ms: 1000,
    },
    final_duration_ms: 1000,
    watermark_present: false,
    output_sha256: null,
    artifact_ids: [],
    stage_run_ids: [],
    consent_grant_id: "consent_1",
    timing_intervention: "accept",
    qa_passed: true,
    created_at: "2026-07-23T00:00:00Z",
    generations: [],
  };
}

describe("BlindABComparison", () => {
  it("randomizes labels without revealing route names", () => {
    render(
      <BlindABComparison
        renders={[
          attempt("render_1", "expressive_vc"),
          attempt("render_2", "direct_moss_local"),
        ]}
        onNotice={vi.fn()}
      />,
    );
    expect(screen.getByText("BLIND A/B")).toBeInTheDocument();
    expect(screen.getByLabelText("A meaning rating")).toBeInTheDocument();
    expect(screen.getByLabelText("B audio rating")).toBeInTheDocument();
    expect(screen.queryByText("expressive_vc")).not.toBeInTheDocument();
    expect(screen.queryByText("direct_moss_local")).not.toBeInTheDocument();
  });
});
