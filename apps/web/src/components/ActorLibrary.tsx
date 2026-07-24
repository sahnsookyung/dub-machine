import { FormEvent, useState } from "react";

import { api } from "../api";
import type { Actor } from "../types";

interface Props {
  actors: Actor[];
  onReload: () => Promise<void>;
  onNotice: (value: string) => void;
}

function consentPermits(actor: Actor): boolean {
  return (
    actor.consent.granted &&
    actor.consent.permitted_uses.includes("voice_synthesis") &&
    (!actor.consent.expires_at || Date.parse(actor.consent.expires_at) > Date.now())
  );
}

export function ActorLibrary({ actors, onReload, onNotice }: Props) {
  const [open, setOpen] = useState(false);
  const [referenceOpen, setReferenceOpen] = useState(false);
  const permittedActors = actors.filter(consentPermits);

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = event.currentTarget;
    const data = new FormData(form);
    const expiry = String(data.get("expiresAt") || "");
    try {
      await api.post("/actors", {
        name: data.get("name"),
        consent_granted: data.get("consent") === "on",
        consent_granted_by: data.get("grantedBy"),
        consent_granted_at: new Date().toISOString(),
        permitted_uses: ["voice_synthesis"],
        consent_expires_at: expiry ? new Date(expiry).toISOString() : null,
        evidence_uri: data.get("evidence") || null,
      });
      form.reset();
      setOpen(false);
      await onReload();
    } catch (error) {
      onNotice((error as Error).message);
    }
  };

  const addReference = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = event.currentTarget;
    const data = new FormData(form);
    const language = String(data.get("language"));
    const sourcePath = String(data.get("path"));
    try {
      await api.post("/path-authorizations", { path: sourcePath });
      await api.post(`/actors/${data.get("actor")}/references`, {
        source_path: sourcePath,
        language,
        styles: String(data.get("styles"))
          .split(",")
          .map((value) => value.trim())
          .filter(Boolean),
        transcript: {
          text: data.get("transcript"),
          language,
          words: [],
          corrected_by_user: true,
        },
      });
      form.reset();
      setReferenceOpen(false);
      await onReload();
      onNotice("Actor reference added");
    } catch (error) {
      onNotice((error as Error).message);
    }
  };

  const revoke = async (actor: Actor) => {
    try {
      await api.patch(`/actors/${actor.id}/consent`, {
        consent_granted: false,
        consent_granted_by: actor.consent.granted_by,
        consent_granted_at: actor.consent.granted_at,
        permitted_uses: actor.consent.permitted_uses,
        consent_expires_at: actor.consent.expires_at,
        evidence_uri: actor.consent.evidence_uri,
      });
      await onReload();
      onNotice(`Consent revoked for ${actor.name}; future renders and exports are blocked.`);
    } catch (error) {
      onNotice((error as Error).message);
    }
  };

  return (
    <div>
      <p className="eyebrow">ACTOR LIBRARY</p>
      {actors.map((actor) => (
        <div className="actor-chip" key={actor.id}>
          <span>{actor.name.slice(0, 2).toUpperCase()}</span>
          <div>
            <strong>{actor.name}</strong>
            <small>{consentPermits(actor) ? "CONSENT CURRENT" : "BLOCKED / EXPIRED"}</small>
          </div>
          {consentPermits(actor) && (
            <button className="danger-link" onClick={() => revoke(actor)}>
              REVOKE
            </button>
          )}
        </div>
      ))}

      {open ? (
        <form className="rail-form" onSubmit={submit}>
          <label>
            Actor name
            <input name="name" required />
          </label>
          <label>
            Consent granted by
            <input name="grantedBy" required />
          </label>
          <label>
            Evidence URI (optional)
            <input name="evidence" />
          </label>
          <label>
            Expires at (optional)
            <input name="expiresAt" type="datetime-local" />
          </label>
          <label className="checkbox-label consent-check">
            <input name="consent" type="checkbox" required /> I confirm documented consent for
            voice synthesis.
          </label>
          <button>ADD ACTOR</button>
          <button type="button" onClick={() => setOpen(false)}>
            CANCEL
          </button>
        </form>
      ) : (
        <button className="new-project" onClick={() => setOpen(true)}>
          ＋ ADD ACTOR
        </button>
      )}

      {permittedActors.length > 0 &&
        (referenceOpen ? (
          <form className="rail-form" onSubmit={addReference}>
            <label>
              Actor
              <select name="actor" required>
                {permittedActors.map((actor) => (
                  <option key={actor.id} value={actor.id}>
                    {actor.name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Clean reference path
              <input name="path" required />
            </label>
            <label>
              Language
              <select name="language" defaultValue="en">
                <option value="en">English</option>
                <option value="ko">Korean</option>
                <option value="ja">Japanese</option>
              </select>
            </label>
            <label>
              Styles, comma-separated
              <input name="styles" placeholder="tense, restrained" required />
            </label>
            <label>
              Exact transcript
              <input name="transcript" required />
            </label>
            <button>ADD REFERENCE</button>
            <button type="button" onClick={() => setReferenceOpen(false)}>
              CANCEL
            </button>
          </form>
        ) : (
          <button className="new-project" onClick={() => setReferenceOpen(true)}>
            ＋ ADD REFERENCE
          </button>
        ))}
      <div className="rights-note">
        <strong>Identity stays separate.</strong>
        <p>
          Source audio supplies content and performance only. Actor references supply the final
          voice identity.
        </p>
      </div>
    </div>
  );
}
