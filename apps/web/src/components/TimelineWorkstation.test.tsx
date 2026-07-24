import { act, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { Artifacts } from "../types";
import { TimelineWorkstation } from "./TimelineWorkstation";

const mocks = vi.hoisted(() => ({
  regionUpdated: undefined as
    | ((region: { start: number; end: number }) => void)
    | undefined,
}));

vi.mock("wavesurfer.js", () => ({
  default: {
    create: () => ({
      destroy: vi.fn(),
      getCurrentTime: () => 0,
      on: (event: string, callback: () => void) => {
        if (event === "decode") callback();
      },
      pause: vi.fn(),
      play: vi.fn(),
      registerPlugin: vi.fn(),
      setTime: vi.fn(),
    }),
  },
}));

vi.mock("wavesurfer.js/dist/plugins/regions.esm.js", () => ({
  default: {
    create: () => ({
      addRegion: vi.fn(),
      getRegions: () => [],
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
});
