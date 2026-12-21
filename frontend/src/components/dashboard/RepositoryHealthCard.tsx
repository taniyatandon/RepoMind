import React from "react";
import { ArrowUpRight, CheckCircle2, Database } from "lucide-react";
import { CodeIndexStatus, Repository } from "../../types";

interface RepositoryHealthCardProps {
  repositories: Repository[];
  activeRepo: Repository | null;
  indexStatus: CodeIndexStatus | null;
  onOpenRepositories: () => void;
}

export const RepositoryHealthCard: React.FC<RepositoryHealthCardProps> = ({
  repositories,
  activeRepo,
  indexStatus,
  onOpenRepositories,
}) => {
  const totalStoredIssues = repositories.reduce(
    (sum, r) => sum + (r.stored_issues_count ?? 0),
    0
  );
  const totalClosedIssues = repositories.reduce(
    (sum, r) => sum + (r.stored_closed_issues_count ?? 0),
    0
  );
  const indexedRepoCount = repositories.filter(
    (r) => r.indexing_status === "indexed" || r.indexing_status === "ready"
  ).length;
  const totalChunks = repositories.reduce(
    (sum, r) => sum + (r.indexed_chunks ?? 0),
    0
  );

  // Compute only real, non-fabricated metrics from actual API data
  let headlineValue = "0";
  let headlineLabel = "Connected Repositories";
  let headlineDetail = "Connect a repository to start tracking issues and code intelligence.";
  let progressPercent = 0;

  if (repositories.length > 0) {
    if (totalStoredIssues > 0) {
      const resolutionRate = Math.round((totalClosedIssues / totalStoredIssues) * 100);
      headlineValue = `${resolutionRate}%`;
      headlineLabel = "Issue Resolution Rate";
      headlineDetail = `${totalClosedIssues.toLocaleString()} of ${totalStoredIssues.toLocaleString()} ingested issues closed`;
      progressPercent = resolutionRate;
    } else {
      const indexCoverage = Math.round((indexedRepoCount / repositories.length) * 100);
      headlineValue = `${indexCoverage}%`;
      headlineLabel = "Code Index Coverage";
      headlineDetail = `${indexedRepoCount} of ${repositories.length} repositories indexed for search`;
      progressPercent = indexCoverage;
    }
  }

  const activeRepoChunks =
    indexStatus?.indexed_chunks ?? activeRepo?.indexed_chunks ?? 0;

  return (
    <div className="lisso-card lisso-card-interactive">
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "1rem" }}>
        <span className="lisso-card-kicker">{headlineLabel}</span>
        <button
          type="button"
          className="nav-icon-btn"
          style={{ width: "30px", height: "30px" }}
          onClick={onOpenRepositories}
          title="Open Repositories"
          aria-label="Open Repositories"
        >
          <ArrowUpRight size={14} />
        </button>
      </div>

      <div style={{ display: "flex", alignItems: "baseline", gap: "0.75rem", marginBottom: "0.55rem" }}>
        <span className="hero-metric-value">{headlineValue}</span>
        {repositories.length > 0 && (
          <span className="badge badge-amber">
            {indexedRepoCount}/{repositories.length} Indexed
          </span>
        )}
      </div>

      <p style={{ fontSize: "0.84rem", color: "var(--text-secondary)", marginBottom: "1.1rem", lineHeight: 1.45 }}>
        {headlineDetail}
      </p>

      {repositories.length > 0 && (
        <div className="progress-track" style={{ marginBottom: "1rem" }}>
          <div className="progress-fill" style={{ width: `${Math.max(4, progressPercent)}%` }} />
        </div>
      )}

      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "0.75rem",
          paddingTop: "0.9rem",
          borderTop: "1px solid var(--border-subtle)",
          fontSize: "0.78rem",
          color: "var(--text-secondary)",
        }}
      >
        <span style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
          <Database size={13} color="var(--accent-primary-hover)" />
          <strong>{(activeRepo ? activeRepoChunks : totalChunks).toLocaleString()}</strong>
          <span>{activeRepo ? "active chunks" : "total code chunks"}</span>
        </span>

        <span style={{ display: "inline-flex", alignItems: "center", gap: "0.3rem", color: "var(--success-text)", fontWeight: 600 }}>
          <CheckCircle2 size={13} />
          <span>{repositories.filter((r) => Boolean(r.last_synced_at)).length} synced</span>
        </span>
      </div>
    </div>
  );
};
