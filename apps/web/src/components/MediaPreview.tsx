import { useEffect, useState } from "react";

import type { MediaAsset, Segment } from "../types";
import { ProtectedMedia } from "./ProtectedMedia";
import { Waveform } from "./Waveform";

export function MediaPreview({
  media,
  segment,
}: {
  media: MediaAsset | null;
  segment: Segment | null;
}) {
  const [channel, setChannel] = useState(0);

  useEffect(() => setChannel(0), [media?.id]);

  const waveformUrl = media
    ? channel === 0
      ? `/api/media/${media.id}/audio`
      : `/api/media/${media.id}/channels/${channel}`
    : null;

  return (
    <section className="media-preview" aria-label="Source media preview">
      {media?.probe.video_frame_rate && (
        <ProtectedMedia
          kind="video"
          label="Source media preview"
          path={`/media/${media.id}/original`}
        />
      )}
      {media && media.channel_paths.length > 0 && (
        <label className="channel-preview">
          Preview audio
          <select value={channel} onChange={(event) => setChannel(Number(event.target.value))}>
            <option value={0}>Selected dialogue source</option>
            {media.channel_paths.map((_, index) => (
              <option key={index} value={index + 1}>
                Channel {index + 1}
              </option>
            ))}
          </select>
        </label>
      )}
      <Waveform
        url={waveformUrl}
        startMs={segment?.start_ms}
        endMs={segment?.end_ms}
      />
    </section>
  );
}
