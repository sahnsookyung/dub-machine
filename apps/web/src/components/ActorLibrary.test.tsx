import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { api } from "../api";
import type { Actor } from "../types";
import { ActorLibrary } from "./ActorLibrary";

vi.mock("../api", () => ({
  api: { get: vi.fn(), post: vi.fn(), patch: vi.fn() },
}));

const current = {
  id: "actor_1",
  name: "Anna",
  consent: {
    granted: true,
    granted_by: "Anna",
    granted_at: "2026-01-01T00:00:00Z",
    permitted_uses: ["voice_synthesis"],
    evidence_uri: "file:///consent",
  },
} as unknown as Actor;
const blocked = {
  id: "actor_2",
  name: "Blocked",
  consent: {
    granted: false,
    permitted_uses: [],
  },
} as unknown as Actor;

beforeEach(() => {
  vi.mocked(api.post).mockReset();
  vi.mocked(api.patch).mockReset();
  vi.mocked(api.post).mockResolvedValue({});
  vi.mocked(api.patch).mockResolvedValue({});
});

describe("ActorLibrary", () => {
  it("creates actors, references, and revokes consent", async () => {
    const onReload = vi.fn().mockResolvedValue(undefined);
    const onNotice = vi.fn();
    render(
      <ActorLibrary
        actors={[current, blocked]}
        onReload={onReload}
        onNotice={onNotice}
      />,
    );
    expect(screen.getByText("CONSENT CURRENT")).toBeInTheDocument();
    expect(screen.getByText("BLOCKED / EXPIRED")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /add actor/i }));
    fireEvent.change(screen.getByLabelText("Actor name"), {
      target: { value: "Mina" },
    });
    fireEvent.change(screen.getByLabelText("Consent granted by"), {
      target: { value: "Mina" },
    });
    fireEvent.change(screen.getByLabelText("Evidence URI (optional)"), {
      target: { value: "file:///proof" },
    });
    fireEvent.click(
      screen.getByLabelText(/confirm documented consent/i),
    );
    fireEvent.submit(screen.getByRole("button", { name: "ADD ACTOR" }).closest("form")!);
    await waitFor(() => expect(onReload).toHaveBeenCalledTimes(1));
    expect(api.post).toHaveBeenCalledWith(
      "/actors",
      expect.objectContaining({
        name: "Mina",
        consent_granted: true,
        evidence_uri: "file:///proof",
      }),
    );

    fireEvent.click(screen.getByRole("button", { name: /add reference/i }));
    fireEvent.change(screen.getByLabelText("Clean reference path"), {
      target: { value: "/tmp/reference.wav" },
    });
    fireEvent.change(screen.getByLabelText("Styles, comma-separated"), {
      target: { value: "warm, tense" },
    });
    fireEvent.change(screen.getByLabelText("Exact transcript"), {
      target: { value: "Reference words" },
    });
    fireEvent.submit(
      screen.getByRole("button", { name: "ADD REFERENCE" }).closest("form")!,
    );
    await waitFor(() => expect(onNotice).toHaveBeenCalledWith("Actor reference added"));
    expect(api.post).toHaveBeenCalledWith("/path-authorizations", {
      path: "/tmp/reference.wav",
    });
    expect(api.post).toHaveBeenCalledWith(
      "/actors/actor_1/references",
      expect.objectContaining({
        styles: ["warm", "tense"],
        transcript: expect.objectContaining({ corrected_by_user: true }),
      }),
    );

    fireEvent.click(screen.getByRole("button", { name: "REVOKE" }));
    await waitFor(() =>
      expect(api.patch).toHaveBeenCalledWith(
        "/actors/actor_1/consent",
        expect.objectContaining({ consent_granted: false }),
      ),
    );
    expect(onNotice).toHaveBeenCalledWith(
      expect.stringContaining("Consent revoked for Anna"),
    );
  });

  it("closes forms and reports API failures", async () => {
    const onNotice = vi.fn();
    vi.mocked(api.post).mockRejectedValue(new Error("actor failure"));
    render(
      <ActorLibrary
        actors={[current]}
        onReload={vi.fn().mockResolvedValue(undefined)}
        onNotice={onNotice}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /add actor/i }));
    fireEvent.click(screen.getByRole("button", { name: "CANCEL" }));
    fireEvent.click(screen.getByRole("button", { name: /add actor/i }));
    fireEvent.change(screen.getByLabelText("Actor name"), {
      target: { value: "Bad" },
    });
    fireEvent.change(screen.getByLabelText("Consent granted by"), {
      target: { value: "Bad" },
    });
    fireEvent.click(screen.getByLabelText(/confirm documented consent/i));
    fireEvent.submit(screen.getByRole("button", { name: "ADD ACTOR" }).closest("form")!);
    await waitFor(() => expect(onNotice).toHaveBeenCalledWith("actor failure"));

    fireEvent.click(screen.getByRole("button", { name: /add reference/i }));
    fireEvent.click(screen.getAllByRole("button", { name: "CANCEL" })[1]);

    vi.mocked(api.patch).mockRejectedValue(new Error("revoke failure"));
    fireEvent.click(screen.getByRole("button", { name: "REVOKE" }));
    await waitFor(() => expect(onNotice).toHaveBeenCalledWith("revoke failure"));
  });
});
