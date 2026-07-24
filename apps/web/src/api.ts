const API = "/api";

export function apiUrl(path: string) {
  const base =
    window.__DUB_API_BASE__ ??
    window.sessionStorage.getItem("dub-machine-api-base") ??
    "";
  return `${base}${API}${path}`;
}

export function launchToken() {
  return (
    window.__DUB_API_TOKEN__ ??
    window.sessionStorage.getItem("dub-machine-api-token") ??
    ""
  );
}

export function authenticatedFetchParams(): RequestInit {
  const token = launchToken();
  return token ? { headers: { Authorization: `Bearer ${token}` } } : {};
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const token = launchToken();
  const response = await fetch(apiUrl(path), {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...options?.headers,
    },
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({ detail: response.statusText }));
    const detail =
      typeof body.detail === "string"
        ? body.detail
        : body.detail?.message ?? JSON.stringify(body.detail);
    const error = new Error(detail ?? `Request failed (${response.status})`);
    Object.assign(error, { status: response.status, detail: body.detail });
    throw error;
  }
  return response.json() as Promise<T>;
}

export const api = {
  get: <T>(path: string) => request<T>(path),
  post: <T>(path: string, body: unknown = {}) =>
    request<T>(path, { method: "POST", body: JSON.stringify(body) }),
  patch: <T>(path: string, body: unknown) =>
    request<T>(path, { method: "PATCH", body: JSON.stringify(body) }),
};
