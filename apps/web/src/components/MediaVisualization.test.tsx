import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { MediaAsset, Segment } from "../types";
import { MediaPreview } from "./MediaPreview";
import { ProsodyPlot } from "./ProsodyPlot";
import { ProtectedMedia } from "./ProtectedMedia";
import { Waveform, formatTime } from "./Waveform";

const waves = vi.hoisted(() => ({
  callbacks: {} as Record<string, (...args: unknown[]) => void>,
  destroy: vi.fn(),
  pause: vi.fn(),
  playPause: vi.fn(),
  setTime: vi.fn(),
}));

vi.mock("wavesurfer.js", () => ({
  default: {
    create: vi.fn(() => ({
      destroy: waves.destroy,
      on: (event: string, callback: (...args: unknown[]) => void) => {
        waves.callbacks[event] = callback;
      },
      pause: waves.pause,
      playPause: waves.playPause,
      setTime: waves.setTime,
    })),
  },
}));

beforeEach(() => {
  waves.callbacks = {};
  waves.destroy.mockReset();
  waves.pause.mockReset();
  waves.playPause.mockReset();
  waves.setTime.mockReset();
  vi.stubGlobal(
    "fetch",
    vi.fn().mockResolvedValue({
      ok: true,
      blob: vi.fn().mockResolvedValue(new Blob(["audio"])),
    }),
  );
  Object.defineProperty(URL, "createObjectURL", {
    value: vi.fn(() => "blob:media"),
    configurable: true,
  });
  Object.defineProperty(URL, "revokeObjectURL", {
    value: vi.fn(),
    configurable: true,
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("media visualization", () => {
  it("loads protected audio/video and revokes object URLs", async () => {
    const { rerender, unmount } = render(
      <ProtectedMedia path="/renders/one/audio" kind="audio" label="Audio" />,
    );
    await waitFor(() => expect(screen.getByLabelText("Audio")).toHaveAttribute("src", "blob:media"));
    rerender(
      <ProtectedMedia path="/media/one/original" kind="video" label="Video" />,
    );
    await waitFor(() => expect(screen.getByLabelText("Video")).toHaveAttribute("src", "blob:media"));
    unmount();
    expect(URL.revokeObjectURL).toHaveBeenCalled();
  });

  it("hides failed video requests and leaves audio recoverable", async () => {
    vi.mocked(fetch).mockResolvedValueOnce({
      ok: false,
      status: 404,
    } as Response);
    const { rerender } = render(
      <ProtectedMedia path="/missing" kind="video" label="Missing video" />,
    );
    await waitFor(() =>
      expect(screen.queryByLabelText("Missing video")).not.toBeInTheDocument(),
    );
    rerender(<ProtectedMedia path="/missing" kind="audio" label="Missing audio" />);
    expect(screen.getByLabelText("Missing audio")).not.toHaveAttribute("src");
  });

  it("previews video and selectable channel waveforms", () => {
    const media = {
      id: "media_1",
      channel_paths: ["/one.wav", "/two.wav"],
      probe: { video_frame_rate: 24 },
    } as unknown as MediaAsset;
    render(
      <MediaPreview
        media={media}
        segment={{ start_ms: 100, end_ms: 900 } as Segment}
      />,
    );
    expect(screen.getByLabelText("Source media preview")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Preview audio"), {
      target: { value: "2" },
    });
    expect(screen.getByText("0:00.100 — 0:00.900")).toBeInTheDocument();
  });

  it("draws finite prosody contours on a scaled canvas", () => {
    const context = {
      scale: vi.fn(),
      clearRect: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      stroke: vi.fn(),
      strokeStyle: "",
      globalAlpha: 1,
      lineWidth: 1,
    } as unknown as CanvasRenderingContext2D;
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(context);
    vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(400);
    vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(100);
    render(
      <ProsodyPlot
        pitch={[null, 0, 1, Number.NaN, -1]}
        energy={[0, 1, -1, 0]}
      />,
    );
    expect(context.lineTo).toHaveBeenCalled();
    expect(context.stroke).toHaveBeenCalled();
  });

  it("skips unavailable canvases and contours with fewer than two points", () => {
    const getContext = vi
      .spyOn(HTMLCanvasElement.prototype, "getContext")
      .mockReturnValueOnce(null);
    const { rerender } = render(<ProsodyPlot pitch={[]} energy={[]} />);
    expect(getContext).toHaveBeenCalled();

    const context = {
      scale: vi.fn(),
      clearRect: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      stroke: vi.fn(),
      strokeStyle: "",
      globalAlpha: 1,
      lineWidth: 1,
    } as unknown as CanvasRenderingContext2D;
    getContext.mockReturnValue(context);
    vi.stubGlobal("devicePixelRatio", 0);
    rerender(<ProsodyPlot pitch={[null]} energy={[0]} />);
    expect(context.scale).toHaveBeenCalledWith(1, 1);
    expect(context.lineTo).toHaveBeenCalledTimes(1);
  });

  it("controls waveform playback, selection bounds, and cleanup", () => {
    const { unmount } = render(
      <Waveform url="/api/media/one/audio" startMs={100} endMs={900} />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Play" }));
    expect(waves.setTime).toHaveBeenCalledWith(0.1);
    expect(waves.playPause).toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Pause" })).toBeInTheDocument();
    waves.callbacks.timeupdate?.(1);
    expect(waves.pause).toHaveBeenCalled();
    waves.callbacks.finish?.();
    unmount();
    expect(waves.destroy).toHaveBeenCalled();
  });

  it("renders an empty waveform and formats long timecodes", () => {
    render(<Waveform url={null} />);
    expect(
      screen.getByText("Ingest media to load its dialogue waveform."),
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Play" })).toBeDisabled();
    expect(formatTime(61_007)).toBe("1:01.007");
  });
});
