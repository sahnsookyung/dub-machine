import { useEffect, useState } from "react";

import { api } from "../api";
import type { CapabilityReport, Job } from "../types";

interface CleanupReport {
  candidate_count: number;
  candidate_bytes: number;
  removed: string[];
}

export function SystemPanel({ job }: { job: Job | null }) {
  const [report, setReport] = useState<CapabilityReport | null>(null);
  const [open, setOpen] = useState(false);
  const [acceptedBy, setAcceptedBy] = useState("local-user");
  const [cleanup, setCleanup] = useState<CleanupReport | null>(null);
  const [cleanupError, setCleanupError] = useState("");

  const load = () =>
    api
      .get<CapabilityReport>("/capabilities")
      .then(setReport)
      .catch(() => setReport(null));

  const runCleanup = (dryRun: boolean) => {
    setCleanupError("");
    return api
      .post<CleanupReport>("/maintenance/storage-cleanup", {
        dry_run: dryRun,
        older_than_hours: 24,
      })
      .then(setCleanup)
      .catch((error: Error) => setCleanupError(error.message));
  };

  useEffect(() => {
    if (!open) return;
    load();
  }, [open, job?.status]);

  return (
    <div className="system-panel">
      <button
        type="button"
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
          <small>
            {report?.promotions?.length ?? 0} route promotions ·{" "}
            {report?.component_promotions?.length ?? 0} component promotions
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
                      type="button"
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
          <details>
            <summary>Temporary storage maintenance</summary>
            <p>
              Only abandoned staging paths older than 24 hours are eligible. Immutable
              artifact paths are always excluded.
            </p>
            <button
              type="button"
              onClick={() => runCleanup(true)}
            >
              SCAN TEMP STORAGE
            </button>
            {cleanup && (
              <p>
                {cleanup.candidate_count} candidates · {cleanup.candidate_bytes} bytes
              </p>
            )}
            {cleanup && cleanup.candidate_count > 0 && (
              <button
                type="button"
                onClick={() => runCleanup(false)}
              >
                REMOVE {cleanup.candidate_count} ABANDONED TEMP ITEMS
              </button>
            )}
            {cleanup && cleanup.removed.length > 0 && (
              <small>{cleanup.removed.length} temporary items removed.</small>
            )}
            {cleanupError && <small role="alert">{cleanupError}</small>}
          </details>
        </div>
      )}
    </div>
  );
}
