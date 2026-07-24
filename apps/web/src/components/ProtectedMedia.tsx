import { useEffect, useState } from "react";

import { apiUrl, authenticatedFetchParams } from "../api";

interface Props {
  path: string;
  kind: "audio" | "video";
  label?: string;
}

export function ProtectedMedia({ path, kind, label }: Props) {
  const [url, setUrl] = useState<string | null>(null);

  useEffect(() => {
    let objectUrl: string | null = null;
    const controller = new AbortController();
    fetch(apiUrl(path), {
      ...authenticatedFetchParams(),
      signal: controller.signal,
    })
      .then((response) => {
        if (!response.ok) throw new Error(`media request failed (${response.status})`);
        return response.blob();
      })
      .then((blob) => {
        objectUrl = URL.createObjectURL(blob);
        setUrl(objectUrl);
      })
      .catch(() => setUrl(null));
    return () => {
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [path]);

  if (kind === "video") {
    return url ? <video controls preload="metadata" src={url} aria-label={label} /> : null;
  }
  return (
    <audio
      aria-label={label}
      controls
      preload="none"
      src={url ?? undefined}
    />
  );
}
