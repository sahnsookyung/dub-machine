import { useEffect, useState } from "react";

import { api } from "../api";
import type { CapabilityReport, Job } from "../types";

export function SystemPanel({ job }: { job: Job | null }) {
  const [report, setReport] = useState<CapabilityReport | null>(null);
  const [open, setOpen] = useState(false);
  const [acceptedBy, setAcceptedBy] = useState("local-user");

  const load = () =>
    api
      .get<CapabilityReport>("/capabilities")
      .then(setReport)
      .catch(() => setReport(null));

  useEffect(() => {
    if (!open) return;
    load();
  }, [open, job?.status]);

  return (
    <div className="system-panel">
      <button
        className="outline-button"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
      >
        MODELS &amp; JOB
      </button>
      {open && (
        <div className="system-popover">
          <strong>RESOURCE ADMISSION</strong>
          <small>
            {report?.offline ? "OFFLINE" : "ONLINE"} · limit{" "}
            {report?.resource_limit_gb ?? "—"} GB · manifest{" "}
            {report?.manifest_hash.slice(0, 10) ?? "loading"}
          </small>
          {job && (
            <p>
              {job.kind} · {job.status} · attempt {job.attempt_count}
            </p>
          )}
          <div className="route-capabilities">
            {Object.entries(report?.routes ?? {}).map(([id, route]) => (
              <span className={route.available ? "available" : "unavailable"} key={id}>
                {id} · {route.estimated_peak_memory_gb ?? "?"} GB
                {route.experimental ? " · EXP" : ""}
                {route.resource_admitted ? "" : " · OVER LIMIT"}
              </span>
            ))}
          </div>
          <details>
            <summary>Model revisions &amp; licenses</summary>
            <label>
              License acceptance name
              <input
                value={acceptedBy}
                onChange={(event) => setAcceptedBy(event.target.value)}
              />
            </label>
            {Object.entries(report?.components ?? {}).map(([id, component]) => (
              <p key={id}>
                <b>{id}</b>
                <small>
                  {component.repository}@{component.revision.slice(0, 10)} ·{" "}
                  {component.license} · {component.runtime} ·{" "}
                  {component.available ? "READY" : "NOT INSTALLED"}
                </small>
                {component.requires_acceptance && !component.license_accepted && (
                  <span className="license-actions">
                    {component.terms_url && (
                      <a href={component.terms_url} target="_blank" rel="noreferrer">
                        REVIEW TERMS
                      </a>
                    )}
                    <button
                      disabled={!acceptedBy.trim() || !component.terms_digest}
                      onClick={() =>
                        api
                          .post("/model-packs/licenses", {
                            component_id: id,
                            terms_digest: component.terms_digest,
                            accepted_by: acceptedBy.trim(),
                          })
                          .then(() => load())
                      }
                    >
                      RECORD ACCEPTANCE
                    </button>
                  </span>
                )}
              </p>
            ))}
          </details>
        </div>
      )}
    </div>
  );
}
