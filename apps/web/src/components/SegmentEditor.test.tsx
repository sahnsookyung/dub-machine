import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { api } from "../api";
import type {
  Actor,
  ActorReference,
  Artifacts,
  MediaAsset,
  RenderAttempt,
  Segment,
} from "../types";
import { SegmentEditor } from "./SegmentEditor";

vi.mock("../api", () => ({
  api: { get: vi.fn(), post: vi.fn(), patch: vi.fn() },
}));
vi.mock("./ProsodyPlot", () => ({
  ProsodyPlot: () => <div>prosody plot</div>,
}));
vi.mock("./BlindABComparison", () => ({
  BlindABComparison: () => <div>blind comparison</div>,
}));
vi.mock("./RenderCard", () => ({
  RenderCard: ({ render }: { render: RenderAttempt }) => (
    <div>render card {render.id}</div>
  ),
}));
vi.mock("./TimelineWorkstation", () => ({
  TimelineWorkstation: ({
    onBoundarySave,
  }: {
    onBoundarySave: (boundary: { startMs: number; endMs: number }) => Promise<boolean>;
  }) => (
    <button onClick={() => onBoundarySave({ startMs: 120, endMs: 880 })}>
      MOCK TIMELINE SAVE
    </button>
  ),
}));

const actor = {
  id: "actor_1",
  name: "Anna",
  consent: {
    granted: true,
    granted_by: "Anna",
    granted_at: "2026-01-01T00:00:00Z",
    permitted_uses: ["voice_synthesis"],
  },
} as unknown as Actor;
const blockedActor = {
  id: "actor_2",
  name: "Blocked",
  consent: {
    granted: false,
    permitted_uses: [],
  },
} as unknown as Actor;
const reference = {
  id: "reference_1",
  actor_id: "actor_1",
  clip_id: "warm",
  language: "en",
  style: ["warm"],
} as ActorReference;
const media = [{ id: "media_1" }, { id: "media_2" }] as MediaAsset[];
const renderAttempt = {
  id: "render_1",
  segment_revision: 2,
} as RenderAttempt;
const segment = {
  id: "segment_1",
  project_id: "project_1",
  media_id: "media_1",
  start_ms: 100,
  end_ms: 900,
  target_duration_ms: 800,
  revision: 2,
  source_language: "ko",
  target_language: "en",
  source_text: "기다려",
  target_text: "Wait.",
  target_actor_id: "actor_1",
  selected_actor_reference_id: "reference_1",
  selected_render_id: "render_1",
  target_emphasis_words: ["Wait"],
  dialogue_pan: 0,
  translation_brief: {
    relationship: "friends",
    register: "neutral",
    lip_constraints: "",
    forbidden_terms: [],
    proper_nouns: [],
  },
} as unknown as Segment;
const artifacts = {
  transcript: {
    text: "기다려",
    language: "ko",
    words: [],
  },
  performance: {
    duration_ms: 800,
    frame_hop_ms: 10,
    relative_f0_st: [0, 1],
    relative_energy_db: [0, 1],
    f0_confidence: [1, 1],
    speech_mask_confidence: [1, 1],
    pauses: [{ start_ms: 300, duration_ms: 100, after_word_index: 0 }],
    emphasis: [],
    voiced_ratio: 0.8,
    voiced_duration_ms: 640,
    speech_rate: 2,
    speech_rate_unit: "words_per_second",
    intensity: 0.5,
    terminal_contour: "level",
    delivery_label: "neutral",
    extractor_provenance: { pitch: "autocorrelation", speech_mask: "energy" },
  },
  translations: {
    literal_translation: "Wait.",
    candidates: [
      {
        text: "Wait for me.",
        register: "neutral",
        estimated_duration_ms: 790,
        emphasis_words: ["Wait"],
        meaning_risk: "low",
      },
    ],
  },
  translation_bundle: {
    literal_translation: "Wait.",
    candidates: [],
    evaluations: [
      {
        candidate_index: 0,
        evaluator: "deterministic",
        score: 0.9,
        hard_failures: [],
      },
    ],
    terminology: [
      { term: "name", severity: "warning", message: "Check name" },
    ],
  },
  alignment: null,
  provenance: [
    {
      id: "artifact_1",
      kind: "performance",
      sha256: "abcdef0123456789",
    },
  ],
} as unknown as Artifacts;

beforeEach(() => {
  vi.mocked(api.patch).mockReset();
  vi.mocked(api.get).mockReset();
  vi.mocked(api.patch).mockResolvedValue({});
  vi.mocked(api.get).mockResolvedValue({
    lineage: { parents: [{}], children: [{}, {}] },
  });
});

function setup(overrides: Partial<Parameters<typeof SegmentEditor>[0]> = {}) {
  const props = {
    segment,
    actors: [actor, blockedActor],
    references: [reference],
    artifacts,
    renders: [renderAttempt],
    media,
    directTtsAvailable: true,
    mossAvailable: true,
    automaticTranslationAvailable: true,
    busy: false,
    onLaunch: vi.fn().mockResolvedValue(undefined),
    onReload: vi.fn().mockResolvedValue(undefined),
    onNotice: vi.fn(),
    ...overrides,
  };
  render(<SegmentEditor {...props} />);
  return props;
}

describe("SegmentEditor", () => {
  it("edits boundaries, text, translation context, and performance", async () => {
    const props = setup();
    fireEvent.click(screen.getByRole("button", { name: "MOCK TIMELINE SAVE" }));
    await waitFor(() =>
      expect(api.patch).toHaveBeenCalledWith(
        "/segments/segment_1",
        expect.objectContaining({ start_ms: 120, end_ms: 880 }),
      ),
    );

    fireEvent.change(screen.getByLabelText("Start (ms)"), {
      target: { value: "130" },
    });
    fireEvent.change(screen.getByLabelText("End (ms)"), {
      target: { value: "870" },
    });
    fireEvent.change(screen.getByLabelText("Source media"), {
      target: { value: "media_2" },
    });
    fireEvent.click(screen.getByRole("button", { name: "SAVE BOUNDARY" }));

    fireEvent.change(screen.getByLabelText(/SOURCE · KO/), {
      target: { value: "잠깐 기다려" },
    });
    fireEvent.click(screen.getByRole("button", { name: "SAVE SOURCE" }));
    fireEvent.click(screen.getByRole("button", { name: /Wait for me/ }));
    fireEvent.click(screen.getByRole("button", { name: "SAVE TARGET" }));

    fireEvent.change(screen.getByLabelText("Character relationship"), {
      target: { value: "manager to trainee" },
    });
    fireEvent.change(screen.getByLabelText("Register"), {
      target: { value: "formal" },
    });
    fireEvent.change(screen.getByLabelText("Lip constraints"), {
      target: { value: "close-up" },
    });
    fireEvent.change(screen.getByLabelText("Proper nouns"), {
      target: { value: "Seoul, Mina" },
    });
    fireEvent.change(screen.getByLabelText("Forbidden mistranslations"), {
      target: { value: "wrong" },
    });
    fireEvent.change(screen.getByLabelText(/Scene pan/), {
      target: { value: "0.25" },
    });
    fireEvent.click(screen.getByRole("button", { name: "SAVE BRIEF & PAN" }));

    fireEvent.change(screen.getByLabelText("Corrected delivery label"), {
      target: { value: "urgent" },
    });
    fireEvent.change(screen.getByLabelText("Pause 1 start milliseconds"), {
      target: { value: "320" },
    });
    fireEvent.change(screen.getByLabelText("Pause 1 duration milliseconds"), {
      target: { value: "120" },
    });
    fireEvent.click(screen.getByRole("button", { name: "SAVE PAUSES" }));

    await waitFor(() => expect(props.onReload).toHaveBeenCalled());
    expect(api.patch).toHaveBeenCalledWith(
      "/segments/segment_1",
      expect.objectContaining({
        translation_brief: expect.objectContaining({
          proper_nouns: ["Seoul", "Mina"],
          forbidden_terms: ["wrong"],
        }),
      }),
    );
  });

  it("launches analysis, translation, rendering, alignment, and lineage inspection", async () => {
    const props = setup();
    fireEvent.click(screen.getByRole("button", { name: "TRANSCRIBE" }));
    fireEvent.click(screen.getByRole("button", { name: "ANALYZE" }));
    fireEvent.change(screen.getByLabelText("Literal pass"), {
      target: { value: "translategemma" },
    });
    fireEvent.change(screen.getByLabelText("Evaluation"), {
      target: { value: "xcomet" },
    });
    fireEvent.click(screen.getByRole("button", { name: "GENERATE CANDIDATES" }));
    expect(props.onLaunch).toHaveBeenCalledWith(
      "/segments/segment_1/translate",
      { literal_pack: "translategemma", quality_pack: "xcomet" },
    );

    fireEvent.change(screen.getByLabelText("Target actor"), {
      target: { value: "actor_1" },
    });
    fireEvent.change(screen.getByLabelText("Actor reference"), {
      target: { value: "reference_1" },
    });
    fireEvent.change(screen.getByLabelText("Synthesis route"), {
      target: { value: "direct_moss_8b" },
    });
    fireEvent.click(screen.getByRole("button", { name: "RENDER ALT" }));
    expect(props.onLaunch).toHaveBeenCalledWith(
      "/segments/segment_1/render",
      expect.objectContaining({
        actor_reference_id: "reference_1",
        route: "direct_moss_8b",
      }),
    );

    fireEvent.click(screen.getByRole("button", { name: /performance · abcdef/ }));
    await waitFor(() =>
      expect(props.onNotice).toHaveBeenCalledWith(
        "performance: 1 inputs, 2 outputs",
      ),
    );
    fireEvent.click(screen.getByRole("button", { name: "ALIGN LATEST" }));
    expect(props.onLaunch).toHaveBeenCalledWith(
      "/segments/segment_1/align?render_id=render_1",
    );
  });

  it("recovers optimistic concurrency conflicts and supports empty manual state", async () => {
    const conflict = Object.assign(new Error("stale"), { status: 409 });
    vi.mocked(api.patch).mockRejectedValue(conflict);
    const onReload = vi.fn().mockRejectedValue(new Error("reload unavailable"));
    const onNotice = vi.fn();
    setup({
      segment: {
        ...segment,
        media_id: null,
        target_actor_id: null,
        selected_actor_reference_id: null,
      },
      artifacts: {
        transcript: null,
        performance: null,
        translations: null,
      } as Artifacts,
      references: [],
      renders: [],
      automaticTranslationAvailable: false,
      directTtsAvailable: false,
      mossAvailable: false,
      onReload,
      onNotice,
    });
    fireEvent.change(screen.getByLabelText(/SOURCE · KO/), {
      target: { value: "changed" },
    });
    fireEvent.click(screen.getByRole("button", { name: "SAVE SOURCE" }));
    await waitFor(() =>
      expect(onNotice).toHaveBeenCalledWith(
        "Revision conflict; reload failed: reload unavailable",
      ),
    );
    expect(
      screen.getByText(/Analyze the source to reveal relative pitch/),
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "MANUAL TARGET REQUIRED" })).toBeDisabled();
    expect(screen.getByText(/immutable attempt/)).toBeInTheDocument();
  });
});
