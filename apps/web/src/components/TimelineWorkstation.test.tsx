import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { Artifacts } from "../types";
import { TimelineWorkstation } from "./TimelineWorkstation";

const mocks = vi.hoisted(() => ({
  regionUpdated: undefined as
    | ((region: { start: number; end: number }) => void)
    | undefined,
  timeUpdated: undefined as ((seconds: number) => void) | undefined,
  finished: undefined as (() => void) | undefined,
  regionOptions: vi.fn(),
  pause: vi.fn(),
  play: vi.fn(),
  setTime: vi.fn(),
  getCurrentTime: vi.fn(() => 0.5),
  destroy: vi.fn(),
  registerPlugin: vi.fn(),
}));

vi.mock("wavesurfer.js", () => ({
  default: {
    create: () => ({
      destroy: mocks.destroy,
      getCurrentTime: mocks.getCurrentTime,
      on: (event: string, callback: () => void) => {
        if (event === "decode") callback();
        if (event === "timeupdate") mocks.timeUpdated = callback as (seconds: number) => void;
        if (event === "finish") mocks.finished = callback;
      },
      pause: mocks.pause,
      play: mocks.play,
      registerPlugin: mocks.registerPlugin,
      setTime: mocks.setTime,
    }),
  },
}));

vi.mock("wavesurfer.js/dist/plugins/regions.esm.js", () => ({
  default: {
    create: () => ({
      addRegion: vi.fn(),
      getRegions: () => [{ setOptions: mocks.regionOptions }],
      on: (
        event: string,
        callback: (region: { start: number; end: number }) => void,
      ) => {
        if (event === "region-updated") mocks.regionUpdated = callback;
      },
    }),
  },
}));

vi.mock("wavesurfer.js/dist/plugins/spectrogram.esm.js", () => ({
  default: { create: () => ({}) },
}));

vi.mock("wavesurfer.js/dist/plugins/timeline.esm.js", () => ({
  default: { create: () => ({}) },
}));

const artifacts: Artifacts = {
  transcript: null,
  performance: null,
  translations: null,
};

afterEach(() => {
  vi.useRealTimers();
  mocks.regionUpdated = undefined;
  mocks.timeUpdated = undefined;
  mocks.finished = undefined;
  vi.clearAllMocks();
});

describe("TimelineWorkstation", () => {
  it("keeps a failed optimistic autosave visibly unsaved", async () => {
    vi.useFakeTimers();
    const onBoundarySave = vi.fn().mockResolvedValue(false);
    render(
      <TimelineWorkstation
        sourceUrl="/api/media/media_1/audio"
        targetUrl={null}
        startMs={0}
        endMs={1000}
        artifacts={artifacts}
        onBoundarySave={onBoundarySave}
      />,
    );

    act(() => mocks.regionUpdated?.({ start: 0.1, end: 0.9 }));
    expect(screen.getByText(/autosave pending/)).toBeInTheDocument();

    await act(async () => {
      vi.advanceTimersByTime(1400);
      await Promise.resolve();
    });

    expect(onBoundarySave).toHaveBeenCalledWith({ startMs: 100, endMs: 900 });
    expect(screen.getByText(/save failed/)).toBeInTheDocument();
    expect(screen.queryByText(/ · saved/)).not.toBeInTheDocument();
  });

  it("supports transport, keyboard seeking, history, spectrogram, and successful save", async () => {
    vi.useFakeTimers();
    const onBoundarySave = vi.fn().mockResolvedValue(true);
    render(
      <TimelineWorkstation
        sourceUrl="/api/media/media_1/audio"
        targetUrl="/api/renders/render_1/audio"
        startMs={100}
        endMs={1000}
        artifacts={{
          ...artifacts,
          alignment: {
            anchors: [
              {
                text: "hello",
                start_ms: 100,
                end_ms: 400,
                unit: "word",
                confidence: 1,
              },
            ],
          },
          performance: {
            relative_f0_st: [0],
            relative_energy_db: [0],
            f0_confidence: [1],
            speech_mask_confidence: [1],
            pauses: [{ start_ms: 450, duration_ms: 100 }],
            emphasis: [],
            speech_rate: 2,
            speech_rate_unit: "words_per_second",
            intensity: 0.5,
            terminal_contour: "level",
            delivery_label: "neutral",
            extractor_provenance: {},
          },
        }}
        onBoundarySave={onBoundarySave}
      />,
    );
    expect(screen.getByText("hello")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Play timeline" }));
    expect(mocks.setTime).toHaveBeenCalledWith(0.1);
    expect(mocks.play).toHaveBeenCalled();
    fireEvent.keyDown(screen.getByLabelText("Synchronized source and target timeline"), {
      key: "ArrowRight",
      shiftKey: true,
    });
    expect(mocks.setTime).toHaveBeenCalledWith(1);
    fireEvent.keyDown(screen.getByLabelText("Synchronized source and target timeline"), {
      key: "ArrowLeft",
    });
    fireEvent.keyDown(screen.getByLabelText("Synchronized source and target timeline"), {
      key: " ",
    });
    expect(mocks.pause).toHaveBeenCalled();

    act(() => mocks.regionUpdated?.({ start: 0.2, end: 0.8 }));
    fireEvent.click(screen.getByRole("button", { name: "UNDO" }));
    expect(mocks.regionOptions).toHaveBeenCalledWith({ start: 0.1, end: 1 });
    fireEvent.click(screen.getByRole("button", { name: "REDO" }));
    fireEvent.click(screen.getByLabelText("SPECTROGRAM"));
    expect(mocks.registerPlugin).toHaveBeenCalled();

    await act(async () => {
      vi.advanceTimersByTime(1400);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(onBoundarySave).toHaveBeenCalled();
    expect(screen.getByText(/saved/)).toBeInTheDocument();

    act(() => mocks.timeUpdated?.(2));
    act(() => mocks.finished?.());
    expect(mocks.pause).toHaveBeenCalled();
  });

  it("marks rejected saves and promise failures without losing edits", async () => {
    vi.useFakeTimers();
    const onBoundarySave = vi
      .fn()
      .mockRejectedValueOnce(new Error("network"))
      .mockResolvedValueOnce(true);
    render(
      <TimelineWorkstation
        sourceUrl="/api/media/media_1/audio"
        targetUrl={null}
        startMs={0}
        endMs={1000}
        artifacts={artifacts}
        onBoundarySave={onBoundarySave}
      />,
    );
    expect(
      screen.getByText("Render or select a take to populate the synchronized target lane."),
    ).toBeInTheDocument();
    act(() => mocks.regionUpdated?.({ start: 0.1, end: 0.9 }));
    await act(async () => {
      vi.advanceTimersByTime(1400);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(screen.getByText(/save failed/)).toBeInTheDocument();
  });
});
