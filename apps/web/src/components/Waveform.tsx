import { useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";

import { apiUrl, authenticatedFetchParams } from "../api";

interface Props {
  url: string | null;
  startMs?: number;
  endMs?: number;
}

export function Waveform({ url, startMs, endMs }: Props) {
  const container = useRef<HTMLDivElement>(null);
  const instance = useRef<WaveSurfer | null>(null);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);

  useEffect(() => {
    if (!container.current || !url) return;
    const wave = WaveSurfer.create({
      container: container.current,
      url: apiUrl(url.replace(/^\/api/, "")),
      height: 112,
      waveColor: "#697067",
      progressColor: "#d9ff56",
      cursorColor: "#f0eee6",
      cursorWidth: 1,
      barWidth: 2,
      barGap: 2,
      barRadius: 2,
      normalize: true,
      fetchParams: authenticatedFetchParams(),
    });
    instance.current = wave;
    wave.on("timeupdate", (currentTime) => {
      setTime(currentTime);
      if (endMs !== undefined && currentTime >= endMs / 1000) {
        wave.pause();
        setPlaying(false);
      }
    });
    wave.on("finish", () => setPlaying(false));
    return () => {
      instance.current = null;
      wave.destroy();
    };
  }, [endMs, url]);

  const toggle = () => {
    const wave = instance.current;
    if (!wave) return;
    if (!playing && startMs !== undefined) wave.setTime(startMs / 1000);
    wave.playPause();
    setPlaying(!playing);
  };

  return (
    <div className="waveform-shell">
      <button className="transport" onClick={toggle} disabled={!url} aria-label={playing ? "Pause" : "Play"}>
        {playing ? "Ⅱ" : "▶"}
      </button>
      <div className="waveform" ref={container} aria-label="Source audio waveform">
        {!url && <p>Ingest media to load its dialogue waveform.</p>}
        {url && startMs !== undefined && endMs !== undefined && (
          <div className="selection-readout">
            {formatTime(startMs)} — {formatTime(endMs)}
          </div>
        )}
      </div>
      <span className="timecode">{formatTime(Math.round(time * 1000))}</span>
    </div>
  );
}

export function formatTime(milliseconds: number) {
  const minutes = Math.floor(milliseconds / 60_000);
  const seconds = Math.floor((milliseconds % 60_000) / 1000);
  const millis = milliseconds % 1000;
  return `${minutes}:${seconds.toString().padStart(2, "0")}.${millis.toString().padStart(3, "0")}`;
}
