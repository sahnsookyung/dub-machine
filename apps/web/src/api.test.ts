import { afterEach, describe, expect, it, vi } from "vitest";

import {
  api,
  apiUrl,
  authenticatedFetchParams,
  launchToken,
} from "./api";

afterEach(() => {
  vi.unstubAllGlobals();
  window.sessionStorage.clear();
  delete window.__DUB_API_BASE__;
  delete window.__DUB_API_TOKEN__;
});

describe("API client", () => {
  it("resolves injected and session launch configuration", () => {
    window.sessionStorage.setItem("dub-machine-api-base", "http://session");
    window.sessionStorage.setItem("dub-machine-api-token", "session-token");
    expect(apiUrl("/health")).toBe("http://session/api/health");
    expect(launchToken()).toBe("session-token");

    window.__DUB_API_BASE__ = "http://injected";
    window.__DUB_API_TOKEN__ = "injected-token";
    expect(apiUrl("/health")).toBe("http://injected/api/health");
    expect(authenticatedFetchParams()).toEqual({
      headers: { Authorization: "Bearer injected-token" },
    });

    delete window.__DUB_API_TOKEN__;
    window.sessionStorage.removeItem("dub-machine-api-token");
    expect(authenticatedFetchParams()).toEqual({});
  });

  it("sends authenticated JSON requests for every method", async () => {
    window.__DUB_API_TOKEN__ = "secret";
    const fetchMock = vi
      .fn()
      .mockResolvedValue({ ok: true, json: vi.fn().mockResolvedValue({ ok: true }) });
    vi.stubGlobal("fetch", fetchMock);

    await expect(api.get("/health")).resolves.toEqual({ ok: true });
    await api.post("/projects", { name: "Demo" });
    await api.post("/jobs");
    await api.patch("/segments/one", { start_ms: 1 });

    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      "/api/health",
      expect.objectContaining({
        headers: expect.objectContaining({ Authorization: "Bearer secret" }),
      }),
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      2,
      "/api/projects",
      expect.objectContaining({ method: "POST", body: '{"name":"Demo"}' }),
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      4,
      "/api/segments/one",
      expect.objectContaining({ method: "PATCH", body: '{"start_ms":1}' }),
    );
  });

  it.each([
    [{ detail: "plain failure" }, "plain failure"],
    [{ detail: { message: "structured failure" } }, "structured failure"],
    [{ detail: { code: "broken" } }, '{"code":"broken"}'],
  ])("normalizes API errors", async (body, message) => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: false,
        status: 409,
        statusText: "Conflict",
        json: vi.fn().mockResolvedValue(body),
      }),
    );
    await expect(api.get("/broken")).rejects.toMatchObject({
      message,
      status: 409,
      detail: body.detail,
    });
  });

  it("falls back to the response status when an error body is invalid", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: false,
        status: 500,
        statusText: "Server Error",
        json: vi.fn().mockRejectedValue(new Error("invalid JSON")),
      }),
    );
    await expect(api.get("/broken")).rejects.toThrow("Server Error");
  });
});
