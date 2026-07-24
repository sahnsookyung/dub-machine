import { useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import RegionsPlugin from "wavesurfer.js/dist/plugins/regions.esm.js";
import SpectrogramPlugin from "wavesurfer.js/dist/plugins/spectrogram.esm.js";
import TimelinePlugin from "wavesurfer.js/dist/plugins/timeline.esm.js";

import { apiUrl, authenticatedFetchParams } from "../api";
import type { Artifacts } from "../types";
import { formatTime } from "./Waveform";

interface Boundary {
  startMs: number;
  endMs: number;
}

interface Props {
  sourceUrl: string;
  targetUrl: string | null;
  startMs: number;
  endMs: number;
  artifacts: Artifacts;
  onBoundarySave: (boundary: Boundary) => Promise<boolean>;
}

export function TimelineWorkstation({
  sourceUrl,
  targetUrl,
  startMs,
  endMs,
  artifacts,
  onBoundarySave,
}: Props) {
  const sourceContainer = useRef<HTMLDivElement>(null);
  const sourceSpectrogram = useRef<HTMLDivElement>(null);
  const targetContainer = useRef<HTMLDivElement>(null);
  const sourceWave = useRef<WaveSurfer | null>(null);
  const targetWave = useRef<WaveSurfer | null>(null);
  const regionsPlugin = useRef<ReturnType<typeof RegionsPlugin.create> | null>(null);
  const boundaryRef = useRef<Boundary>({ startMs, endMs });
  const historyIndexRef = useRef(0);
  const [showSpectrogram, setShowSpectrogram] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [boundary, setBoundary] = useState<Boundary>({ startMs, endMs });
  const [history, setHistory] = useState<Boundary[]>([{ startMs, endMs }]);
  const [historyIndex, setHistoryIndex] = useState(0);
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [saveFailed, setSaveFailed] = useState(false);

  useEffect(() => {
    setBoundary({ startMs, endMs });
    boundaryRef.current = { startMs, endMs };
    setHistory([{ startMs, endMs }]);
    setHistoryIndex(0);
    historyIndexRef.current = 0;
    setDirty(false);
    setSaving(false);
    setSaveFailed(false);
  }, [startMs, endMs, sourceUrl]);

  useEffect(() => {
    if (!sourceContainer.current) return;
    const regions = RegionsPlugin.create();
    regionsPlugin.current = regions;
    const plugins = [
      regions,
      TimelinePlugin.create({
        height: 18,
        style: { color: "#858b80", fontSize: "8px" },
      }),
    ];
    const wave = WaveSurfer.create({
      container: sourceContainer.current,
      url: apiUrl(sourceUrl.replace(/^\/api/, "")),
      height: 92,
      waveColor: "#60685d",
      progressColor: "#d9ff56",
      cursorColor: "#fff",
      normalize: true,
      fetchParams: authenticatedFetchParams(),
      plugins,
    });
    if (showSpectrogram && sourceSpectrogram.current) {
      wave.registerPlugin(
        SpectrogramPlugin.create({
          container: sourceSpectrogram.current,
          height: 72,
          labels: true,
          scale: "mel",
          fftSamples: 512,
          frequencyMax: 8000,
        }),
      );
    }
    sourceWave.current = wave;
    wave.on("decode", () => {
      regions.addRegion({
        id: "active-segment",
        start: startMs / 1000,
        end: endMs / 1000,
        drag: true,
        resize: true,
        minLength: 0.15,
        color: "rgba(217,255,86,.16)",
        content: "ACTIVE LINE",
      });
    });
    regions.on("region-updated", (region) => {
      const next = {
        startMs: Math.round(region.start * 1000),
        endMs: Math.round(region.end * 1000),
      };
      setBoundary(next);
      boundaryRef.current = next;
      setHistory((values) => {
        const trimmed = values.slice(0, historyIndexRef.current + 1);
        return [...trimmed, next];
      });
      historyIndexRef.current += 1;
      setHistoryIndex(historyIndexRef.current);
      setDirty(true);
      setSaveFailed(false);
    });
    wave.on("timeupdate", (seconds) => {
      if (seconds >= boundaryRef.current.endMs / 1000) {
        wave.pause();
        targetWave.current?.pause();
        setPlaying(false);
      }
    });
    return () => {
      sourceWave.current = null;
      regionsPlugin.current = null;
      wave.destroy();
    };
  }, [endMs, showSpectrogram, sourceUrl, startMs]);

  useEffect(() => {
    if (!targetContainer.current || !targetUrl) {
      targetWave.current?.destroy();
      targetWave.current = null;
      return;
    }
    const wave = WaveSurfer.create({
      container: targetContainer.current,
      url: apiUrl(targetUrl.replace(/^\/api/, "")),
      height: 74,
      waveColor: "#756f63",
      progressColor: "#ffb66e",
      cursorColor: "#fff",
      normalize: true,
      fetchParams: authenticatedFetchParams(),
    });
    targetWave.current = wave;
    wave.on("finish", () => setPlaying(false));
    return () => {
      targetWave.current = null;
      wave.destroy();
    };
  }, [targetUrl]);

  useEffect(() => {
    if (!dirty) return;
    const timer = window.setTimeout(() => {
      const pending = boundary;
      setSaving(true);
      onBoundarySave(boundary)
        .then((saved) => {
          const current = boundaryRef.current;
          if (
            saved &&
            current.startMs === pending.startMs &&
            current.endMs === pending.endMs
          ) {
            setDirty(false);
          }
          setSaveFailed(!saved);
        })
        .catch(() => setSaveFailed(true))
        .finally(() => setSaving(false));
    }, 1400);
    return () => window.clearTimeout(timer);
  }, [boundary, dirty, onBoundarySave]);

  const applyHistory = (index: number) => {
    const next = history[index];
    if (!next) return;
    setHistoryIndex(index);
    historyIndexRef.current = index;
    setBoundary(next);
    boundaryRef.current = next;
    setDirty(true);
    const region = regionsPlugin.current?.getRegions()[0];
    region?.setOptions({ start: next.startMs / 1000, end: next.endMs / 1000 });
  };

  const toggle = () => {
    const source = sourceWave.current;
    if (!source) return;
    if (playing) {
      source.pause();
      targetWave.current?.pause();
      setPlaying(false);
      return;
    }
    source.setTime(boundary.startMs / 1000);
    targetWave.current?.setTime(0);
    void source.play();
    void targetWave.current?.play();
    setPlaying(true);
  };

  const seek = (deltaMs: number) => {
    const wave = sourceWave.current;
    if (!wave) return;
    wave.setTime(
      Math.max(
        boundary.startMs / 1000,
        Math.min(boundary.endMs / 1000, wave.getCurrentTime() + deltaMs / 1000),
      ),
    );
  };

  const anchors = artifacts.alignment?.anchors ?? [];
  const pauses = artifacts.performance?.pauses ?? [];
  return (
    <section
      className="timeline-workstation"
      tabIndex={0}
      aria-label="Synchronized source and target timeline"
      onKeyDown={(event) => {
        if (event.key === " ") {
          event.preventDefault();
          toggle();
        } else if (event.key === "ArrowLeft") {
          seek(event.shiftKey ? -1000 : -100);
        } else if (event.key === "ArrowRight") {
          seek(event.shiftKey ? 1000 : 100);
        }
      }}
    >
      <div className="timeline-toolbar">
        <button onClick={toggle} aria-label={playing ? "Pause timeline" : "Play timeline"}>
          {playing ? "Ⅱ" : "▶"}
        </button>
        <button disabled={historyIndex === 0} onClick={() => applyHistory(historyIndex - 1)}>
          UNDO
        </button>
        <button
          disabled={historyIndex >= history.length - 1}
          onClick={() => applyHistory(historyIndex + 1)}
        >
          REDO
        </button>
        <label>
          <input
            type="checkbox"
            checked={showSpectrogram}
            onChange={(event) => setShowSpectrogram(event.target.checked)}
          />
          SPECTROGRAM
        </label>
        <span>
          {formatTime(boundary.startMs)} — {formatTime(boundary.endMs)}
          {saveFailed
            ? " · save failed"
            : saving
              ? " · saving"
              : dirty
                ? " · autosave pending"
                : " · saved"}
        </span>
      </div>
      <div className="timeline-lane">
        <strong>SOURCE PERFORMANCE</strong>
        <div ref={sourceContainer} />
        <div ref={sourceSpectrogram} className="spectrogram-lane" />
        <div className="anchor-overlay" aria-label="Source phrase anchors">
          {anchors.map((anchor, index) => (
            <span
              key={`${anchor.text}-${index}`}
              style={{
                left: `${(anchor.start_ms / Math.max(1, endMs - startMs)) * 100}%`,
                width: `${((anchor.end_ms - anchor.start_ms) / Math.max(1, endMs - startMs)) * 100}%`,
              }}
              title={`${anchor.text} · ${anchor.start_ms}–${anchor.end_ms} ms`}
            >
              {anchor.text}
            </span>
          ))}
          {pauses.map((pause, index) => (
            <i
              key={`pause-${index}`}
              style={{
                left: `${(pause.start_ms / Math.max(1, endMs - startMs)) * 100}%`,
                width: `${(pause.duration_ms / Math.max(1, endMs - startMs)) * 100}%`,
              }}
              title={`Pause ${pause.duration_ms} ms`}
            />
          ))}
        </div>
      </div>
      <div className="timeline-lane target-lane">
        <strong>TARGET ACTOR</strong>
        <div ref={targetContainer}>
          {!targetUrl && <p>Render or select a take to populate the synchronized target lane.</p>}
        </div>
      </div>
      <small className="timeline-help">
        Space: play/pause · ←/→: 100 ms · Shift + ←/→: 1 s · drag or resize the lime
        region to edit.
      </small>
    </section>
  );
}
