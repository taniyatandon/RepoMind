import React from "react";
import {
  ArrowRight,
  CheckCircle2,
  CircleDot,
  Clock,
  ExternalLink,
  FileCode2,
  FolderGit2,
  GitPullRequest,
  Loader2,
  Network,
  RefreshCw,
  Sparkles,
} from "lucide-react";
import {
  CodeIndexStatus,
  IngestionJob,
  Issue,
  Repository,
  SearchResultInvestigation,
} from "../../types";

interface IntelligenceOverviewProps {
  activeRepo: Repository | null;
  latestInvestigation: SearchResultInvestigation | null;
  latestIssue: Issue | null;
  indexStatus: CodeIndexStatus | null;
  activeSyncJob: IngestionJob | null;
  syncingRepoId: number | null;
  indexingRepoId: number | null;
  loadingInsights: boolean;
  onOpenAddRepo: () => void;
  onOpenIssues: (repo: Repository) => void;
  onOpenPulls: (repo: Repository) => void;
  onOpenArchitecture: (repo: Repository) => void;
  onInspectIssueById: (issueId: number, repo: Repository) => void;
  onInspectIssue: (issue: Issue) => void;
  onSyncRepo: (repo: Repository) => void;
  onIndexCode: (repo: Repository) => void;
}

function getPriorityTone(priority?: string | null) {
  switch (priority) {
    case "P0_CRITICAL":
      return { className: "badge badge-danger", label: "P0 Critical" };
    case "P1_HIGH":
      return { className: "badge badge-warning", label: "P1 High" };
    case "P2_MEDIUM":
      return { className: "badge badge-amber", label: "P2 Medium" };
    default:
      return { className: "badge badge-label", label: priority || "Triaged" };
  }
}

export const IntelligenceOverview: React.FC<IntelligenceOverviewProps> = ({
  activeRepo,
  latestInvestigation,
  latestIssue,
  indexStatus,
  activeSyncJob,
  syncingRepoId,
  indexingRepoId,
  loadingInsights,
  onOpenAddRepo,
  onOpenIssues,
  onOpenPulls,
  onOpenArchitecture,
  onInspectIssueById,
  onInspectIssue,
  onSyncRepo,
  onIndexCode,
}) => {
  if (!activeRepo) {
    return (
      <div className="lisso-card" style={{ padding: "2.5rem 2rem", textAlign: "center" }}>
        <div
          style={{
            width: "56px",
            height: "56px",
            borderRadius: "18px",
            background: "var(--accent-soft)",
            color: "var(--accent-primary-hover)",
            display: "inline-flex",
            alignItems: "center",
            justifyContent: "center",
            marginBottom: "1rem",
          }}
        >
          <FolderGit2 size={26} />
        </div>
        <h2 style={{ fontFamily: "var(--font-display)", fontSize: "1.35rem", fontWeight: 700, marginBottom: "0.5rem" }}>
          Connect your first GitHub repository
        </h2>
        <p style={{ color: "var(--text-secondary)", fontSize: "0.9rem", maxWidth: "460px", margin: "0 auto 1.5rem auto", lineHeight: 1.6 }}>
          Ingest any public GitHub project to unlock automated issue triage, pull request diff inspection, architecture diagrams, and semantic codebase search.
        </p>
        <button className="btn btn-primary btn-lg" onClick={onOpenAddRepo}>
          <span>Connect GitHub Repository</span>
          <ArrowRight size={16} />
        </button>
      </div>
    );
  }

  const isSyncing = syncingRepoId === activeRepo.id || activeSyncJob?.status === "running" || activeSyncJob?.status === "pending";
  const effectiveIndexStatus = indexStatus?.status || activeRepo.indexing_status || "not_indexed";
  const isIndexing =
    indexingRepoId === activeRepo.id ||
    effectiveIndexStatus === "indexing" ||
    effectiveIndexStatus === "pending";
  const isCodeIndexed = effectiveIndexStatus === "indexed" || effectiveIndexStatus === "ready";
  const isIndexFailed = effectiveIndexStatus === "failed";
  const indexErrorMessage = indexStatus?.error_message || activeRepo.indexing_error || null;
  const effectiveChunks = indexStatus?.indexed_chunks ?? activeRepo.indexed_chunks ?? 0;
  const totalFiles = indexStatus?.total_files ?? activeRepo.indexing_total_files ?? 0;
  const syncProgress =
    activeSyncJob?.status === "running"
      ? 45
      : activeSyncJob?.status === "pending"
      ? 20
      : activeRepo.last_synced_at && isCodeIndexed
      ? 100
      : activeRepo.last_synced_at && isIndexing
      ? 70
      : activeRepo.last_synced_at
      ? 60
      : 0;

  const priorityTone = getPriorityTone(latestInvestigation?.priority);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.5rem" }}>
      {/* CARD 1: Repository Intelligence */}
      <div className="lisso-card lisso-card-interactive">
        <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: "1rem", marginBottom: "1rem" }}>
          <div>
            <span className="lisso-card-kicker">Repository Intelligence</span>
            <h2 style={{ fontFamily: "var(--font-display)", fontSize: "1.35rem", fontWeight: 800, marginTop: "0.35rem", letterSpacing: "-0.025em" }}>
              {activeRepo.full_name}
            </h2>
          </div>

          <a
            href={activeRepo.html_url}
            target="_blank"
            rel="noreferrer"
            className="btn btn-secondary btn-sm"
            title="View repository on GitHub"
          >
            <span>GitHub</span>
            <ExternalLink size={13} />
          </a>
        </div>

        <p style={{ fontSize: "0.89rem", color: "var(--text-secondary)", lineHeight: 1.6, marginBottom: "1.25rem" }}>
          {activeRepo.description || "No repository description provided on GitHub."}
        </p>

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(120px, 1fr))",
            gap: "0.75rem",
            marginBottom: "1.25rem",
          }}
        >
          <div style={{ padding: "0.85rem", borderRadius: "var(--radius-md)", background: "#FAF6F4" }}>
            <span style={{ fontSize: "0.72rem", color: "var(--text-muted)", display: "block" }}>Language</span>
            <strong style={{ fontSize: "0.95rem", color: "var(--text-primary)" }}>
              {activeRepo.language || "Mixed"}
            </strong>
          </div>

          <div style={{ padding: "0.85rem", borderRadius: "var(--radius-md)", background: "#FAF6F4" }}>
            <span style={{ fontSize: "0.72rem", color: "var(--text-muted)", display: "block" }}>Total Issues</span>
            <strong style={{ fontSize: "0.95rem", color: "var(--text-primary)" }}>
              {(activeRepo.stored_issues_count ?? activeRepo.open_issues_count).toLocaleString()}
            </strong>
          </div>

          <div style={{ padding: "0.85rem", borderRadius: "var(--radius-md)", background: "#FAF6F4" }}>
            <span style={{ fontSize: "0.72rem", color: "var(--text-muted)", display: "block" }}>Open PRs</span>
            <strong style={{ fontSize: "0.95rem", color: "var(--text-primary)" }}>
              {(activeRepo.stored_open_prs_count ?? 0).toLocaleString()}
            </strong>
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: "0.75rem", paddingTop: "0.9rem", borderTop: "1px solid var(--border-subtle)" }}>
          <span style={{ fontSize: "0.78rem", color: "var(--text-muted)", display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
            <Clock size={13} />
            {activeRepo.last_synced_at
              ? `Last synced ${new Date(activeRepo.last_synced_at).toLocaleString()}`
              : "Awaiting initial sync"}
          </span>

          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
            <button className="btn btn-secondary btn-sm" onClick={() => onOpenPulls(activeRepo)}>
              <GitPullRequest size={13} />
              <span>Pull Requests</span>
            </button>
            <button className="btn btn-secondary btn-sm" onClick={() => onOpenArchitecture(activeRepo)}>
              <Network size={13} />
              <span>Architecture</span>
            </button>
            <button className="btn btn-primary btn-sm" onClick={() => onOpenIssues(activeRepo)}>
              <CircleDot size={13} />
              <span>Explore Issues</span>
            </button>
          </div>
        </div>
      </div>

      {/* CARD 2: AI Issue Triage */}
      <div className="lisso-card lisso-card-interactive">
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "0.75rem", marginBottom: "0.95rem", flexWrap: "wrap" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
            <Sparkles size={15} color="var(--accent-primary-hover)" />
            <span className="lisso-card-kicker">AI Issue Triage</span>
          </div>

          {latestInvestigation ? (
            <span className={priorityTone.className}>{priorityTone.label}</span>
          ) : latestIssue ? (
            <span className="badge badge-open">Open Issue</span>
          ) : null}
        </div>

        {loadingInsights ? (
          <div style={{ display: "flex", flexDirection: "column", gap: "0.65rem" }}>
            <div className="skeleton" style={{ width: "70%", height: "20px" }} />
            <div className="skeleton" style={{ width: "100%", height: "14px" }} />
            <div className="skeleton" style={{ width: "85%", height: "14px" }} />
          </div>
        ) : latestInvestigation ? (
          <>
            <div style={{ display: "flex", alignItems: "baseline", gap: "0.5rem", marginBottom: "0.5rem", flexWrap: "wrap" }}>
              <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.82rem", fontWeight: 700, color: "var(--text-muted)" }}>
                #{latestInvestigation.issue_number}
              </span>
              <h3 style={{ fontSize: "1.05rem", fontWeight: 700, color: "var(--text-primary)", lineHeight: 1.35 }}>
                {latestInvestigation.issue_title}
              </h3>
            </div>

            <p style={{ fontSize: "0.86rem", color: "var(--text-secondary)", lineHeight: 1.55, marginBottom: "1rem" }}>
              {latestInvestigation.root_cause_hypothesis}
            </p>

            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: "0.75rem",
                flexWrap: "wrap",
                padding: "0.8rem 1rem",
                borderRadius: "var(--radius-md)",
                background: "#FAF6F4",
              }}
            >
              <div style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>
                <strong style={{ color: "var(--text-primary)", display: "block", fontSize: "0.75rem" }}>
                  Suggested Focus
                </strong>
                <span>
                  {latestInvestigation.fix_target_file
                    ? `Inspect ${latestInvestigation.fix_target_file}`
                    : `${latestInvestigation.error_type} — open full diagnostic report`}
                </span>
              </div>

              <button
                className="btn btn-primary btn-sm"
                onClick={() => onInspectIssueById(latestInvestigation.issue_id, activeRepo)}
              >
                <span>View AI Analysis</span>
                <ArrowRight size={13} />
              </button>
            </div>
          </>
        ) : latestIssue ? (
          <>
            <div style={{ display: "flex", alignItems: "baseline", gap: "0.5rem", marginBottom: "0.5rem", flexWrap: "wrap" }}>
              <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.82rem", fontWeight: 700, color: "var(--text-muted)" }}>
                #{latestIssue.issue_number}
              </span>
              <h3 style={{ fontSize: "1.02rem", fontWeight: 700, color: "var(--text-primary)", lineHeight: 1.35 }}>
                {latestIssue.title}
              </h3>
            </div>

            <p style={{ fontSize: "0.85rem", color: "var(--text-secondary)", lineHeight: 1.55, marginBottom: "1rem" }}>
              No AI diagnosis has been saved for {activeRepo.name} yet. Select this latest issue to run repository-grounded root-cause analysis and patch generation.
            </p>

            <div style={{ display: "flex", justifyContent: "flex-end" }}>
              <button className="btn btn-accent btn-sm" onClick={() => onInspectIssue(latestIssue)}>
                <Sparkles size={13} />
                <span>Analyze Issue #{latestIssue.issue_number}</span>
              </button>
            </div>
          </>
        ) : (
          <p style={{ fontSize: "0.86rem", color: "var(--text-secondary)" }}>
            No ingested issues found for {activeRepo.full_name} yet. Synchronize the repository to fetch GitHub issues for AI triage.
          </p>
        )}
      </div>

      {/* CARD 3: Synchronization Activity */}
      <div className="lisso-card">
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "0.75rem", marginBottom: "1rem", flexWrap: "wrap" }}>
          <div>
            <span className="lisso-card-kicker">Synchronization Activity</span>
            <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginTop: "0.35rem" }}>
              <strong style={{ fontSize: "1rem", color: "var(--text-primary)" }}>
                {isSyncing
                  ? "Synchronizing repository..."
                  : isIndexing
                  ? "Indexing source code..."
                  : isIndexFailed
                  ? "Source code indexing failed"
                  : activeRepo.last_synced_at
                  ? isCodeIndexed
                    ? "Repository & Code Ready"
                    : "Repository Sync Completed"
                  : "Pending Synchronization"}
              </strong>
              <span
                className={`badge ${
                  isSyncing || isIndexing
                    ? "badge-warning"
                    : isIndexFailed
                    ? "badge-danger"
                    : activeRepo.last_synced_at && isCodeIndexed
                    ? "badge-open"
                    : "badge-label"
                }`}
              >
                {(isSyncing || isIndexing) && <Loader2 size={11} className="spin" />}
                {isSyncing
                  ? activeSyncJob?.status || "running"
                  : effectiveIndexStatus === "pending"
                  ? "Indexing queued"
                  : isIndexing
                  ? "Indexing code"
                  : isIndexFailed
                  ? "Index failed"
                  : activeRepo.last_synced_at && isCodeIndexed
                  ? "Indexed & ready"
                  : activeRepo.last_synced_at
                  ? "Awaiting code index"
                  : "Not synced"}
              </span>
            </div>
          </div>

          <div style={{ display: "flex", gap: "0.45rem" }}>
            <button
              className="btn btn-secondary btn-sm"
              onClick={() => onIndexCode(activeRepo)}
              disabled={isIndexing || isSyncing}
            >
              <FileCode2 size={13} />
              <span>
                {isIndexing
                  ? effectiveIndexStatus === "pending"
                    ? "Queued..."
                    : "Indexing..."
                  : isIndexFailed
                  ? "Retry Indexing"
                  : isCodeIndexed
                  ? "Re-index Code"
                  : "Index Code"}
              </span>
            </button>
            <button
              className="btn btn-secondary btn-sm"
              onClick={() => onSyncRepo(activeRepo)}
              disabled={isSyncing}
            >
              <RefreshCw size={13} className={isSyncing ? "spin" : ""} />
              <span>{isSyncing ? "Syncing..." : "Sync"}</span>
            </button>
          </div>
        </div>

        {/* Live Progress Bar */}
        <div style={{ marginBottom: "1rem" }}>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.76rem", color: "var(--text-secondary)", marginBottom: "0.4rem" }}>
            <span>
              {isSyncing
                ? `Fetching issues & pull requests${activeSyncJob?.total_issues_ingested ? ` (${activeSyncJob.total_issues_ingested} stored)` : ""}`
                : isIndexing
                ? "Repository sync completed — automatic source code indexing in progress"
                : isIndexFailed
                ? `Repository sync completed — code indexing failed${indexErrorMessage ? `: ${indexErrorMessage}` : ""}`
                : isCodeIndexed
                ? "GitHub metadata & semantic code index ready"
                : "GitHub metadata synchronized (source code not indexed)"}
            </span>
            <strong style={{ fontFamily: "var(--font-mono)", color: "var(--text-primary)" }}>
              {syncProgress}%
            </strong>
          </div>
          <div className="progress-track">
            <div
              className={`progress-fill ${isSyncing ? "progress-fill-animated" : ""}`}
              style={{ width: `${syncProgress}%` }}
            />
          </div>
        </div>

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(3, 1fr)",
            gap: "0.75rem",
            fontSize: "0.8rem",
          }}
        >
          <div style={{ padding: "0.7rem 0.85rem", borderRadius: "var(--radius-sm)", background: "#FAF6F4" }}>
            <span style={{ fontSize: "0.71rem", color: "var(--text-muted)", display: "block" }}>Files / Chunks</span>
            <strong style={{ color: "var(--text-primary)" }}>
              {totalFiles > 0 ? `${totalFiles} files (${effectiveChunks} chunks)` : `${effectiveChunks} chunks`}
            </strong>
          </div>

          <div style={{ padding: "0.7rem 0.85rem", borderRadius: "var(--radius-sm)", background: "#FAF6F4" }}>
            <span style={{ fontSize: "0.71rem", color: "var(--text-muted)", display: "block" }}>Issues Synced</span>
            <strong style={{ color: "var(--text-primary)" }}>
              {(activeRepo.stored_issues_count ?? 0).toLocaleString()}
            </strong>
          </div>

          <div style={{ padding: "0.7rem 0.85rem", borderRadius: "var(--radius-sm)", background: "#FAF6F4" }}>
            <span style={{ fontSize: "0.71rem", color: "var(--text-muted)", display: "block" }}>Index State</span>
            <strong style={{ color: isCodeIndexed ? "var(--success-text)" : "var(--text-primary)", display: "inline-flex", alignItems: "center", gap: "0.25rem", textTransform: "capitalize" }}>
              {isCodeIndexed && <CheckCircle2 size={12} />}
              {effectiveIndexStatus.replace(/_/g, " ")}
            </strong>
          </div>
        </div>
      </div>
    </div>
  );
};
