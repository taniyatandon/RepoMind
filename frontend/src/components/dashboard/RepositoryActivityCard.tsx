import React from "react";
import {
  CircleDot,
  Clock,
  FileCode2,
  FolderGit2,
  GitPullRequest,
  Star,
} from "lucide-react";
import { CodeIndexStatus, Repository } from "../../types";
import { RepositorySelector } from "./RepositorySelector";

interface RepositoryActivityCardProps {
  repositories: Repository[];
  activeRepo: Repository | null;
  indexStatus: CodeIndexStatus | null;
  onSelectRepo: (repo: Repository | null) => void;
  onOpenRepoIssues: (repo: Repository) => void;
}

export const RepositoryActivityCard: React.FC<RepositoryActivityCardProps> = ({
  repositories,
  activeRepo,
  indexStatus,
  onSelectRepo,
  onOpenRepoIssues,
}) => {
  const totalOpenIssues = repositories.reduce(
    (sum, r) => sum + (r.stored_open_issues_count ?? r.open_issues_count ?? 0),
    0
  );
  const totalPRs = repositories.reduce(
    (sum, r) => sum + (r.stored_prs_count ?? 0),
    0
  );
  const totalChunks = repositories.reduce(
    (sum, r) => sum + (r.indexed_chunks ?? 0),
    0
  );

  const displayFiles = indexStatus?.total_files ?? 0;

  return (
    <div className="lisso-card">
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "1rem" }}>
        <span className="lisso-card-kicker">Repository Activity</span>
        <span style={{ fontSize: "0.74rem", color: "var(--text-muted)", fontWeight: 600 }}>
          Live Workspace
        </span>
      </div>

      {/* Lisso-style project selector */}
      <div style={{ marginBottom: "1.15rem" }}>
        <RepositorySelector
          repositories={repositories}
          selectedRepo={activeRepo}
          onSelectRepo={onSelectRepo}
        />
      </div>

      {/* Real Workspace Metrics */}
      <div style={{ display: "flex", flexDirection: "column", gap: "0.55rem", marginBottom: "1.2rem" }}>
        <div className="metric-row-item">
          <span style={{ display: "inline-flex", alignItems: "center", gap: "0.55rem", fontSize: "0.84rem", color: "var(--text-secondary)" }}>
            <FolderGit2 size={15} color="var(--text-primary)" />
            Connected repositories
          </span>
          <strong style={{ fontFamily: "var(--font-display)", fontSize: "0.98rem", color: "var(--text-primary)" }}>
            {repositories.length}
          </strong>
        </div>

        <div className="metric-row-item">
          <span style={{ display: "inline-flex", alignItems: "center", gap: "0.55rem", fontSize: "0.84rem", color: "var(--text-secondary)" }}>
            <CircleDot size={15} color="var(--success)" />
            Open issues
          </span>
          <strong style={{ fontFamily: "var(--font-display)", fontSize: "0.98rem", color: "var(--text-primary)" }}>
            {(activeRepo ? (activeRepo.stored_open_issues_count ?? activeRepo.open_issues_count) : totalOpenIssues).toLocaleString()}
          </strong>
        </div>

        <div className="metric-row-item">
          <span style={{ display: "inline-flex", alignItems: "center", gap: "0.55rem", fontSize: "0.84rem", color: "var(--text-secondary)" }}>
            <GitPullRequest size={15} color="var(--accent-primary-hover)" />
            Pull requests
          </span>
          <strong style={{ fontFamily: "var(--font-display)", fontSize: "0.98rem", color: "var(--text-primary)" }}>
            {(activeRepo ? (activeRepo.stored_prs_count ?? 0) : totalPRs).toLocaleString()}
          </strong>
        </div>

        <div className="metric-row-item">
          <span style={{ display: "inline-flex", alignItems: "center", gap: "0.55rem", fontSize: "0.84rem", color: "var(--text-secondary)" }}>
            <FileCode2 size={15} color="var(--text-secondary)" />
            {displayFiles > 0 ? "Indexed source files" : "Indexed code chunks"}
          </span>
          <strong style={{ fontFamily: "var(--font-display)", fontSize: "0.98rem", color: "var(--text-primary)" }}>
            {(displayFiles > 0
              ? displayFiles
              : activeRepo
              ? activeRepo.indexed_chunks ?? 0
              : totalChunks
            ).toLocaleString()}
          </strong>
        </div>
      </div>

      {/* Selected Repository Mini Card */}
      {activeRepo && (
        <div
          onClick={() => onOpenRepoIssues(activeRepo)}
          style={{
            padding: "1rem",
            borderRadius: "var(--radius-md)",
            background: "linear-gradient(180deg, #FAF6F4 0%, #F4ECE9 100%)",
            border: "1px solid var(--border-subtle)",
            cursor: "pointer",
            transition: "all var(--transition-fast)",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "0.5rem", marginBottom: "0.4rem" }}>
            <strong style={{ fontSize: "0.92rem", color: "var(--text-primary)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
              {activeRepo.name}
            </strong>
            <span className={`badge ${activeRepo.last_synced_at ? "badge-open" : "badge-warning"}`} style={{ fontSize: "0.68rem" }}>
              {activeRepo.last_synced_at ? "Synced" : "Pending"}
            </span>
          </div>

          <div style={{ fontSize: "0.76rem", color: "var(--text-muted)", fontFamily: "var(--font-mono)", marginBottom: "0.65rem" }}>
            {activeRepo.full_name}
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: "0.9rem", flexWrap: "wrap", fontSize: "0.76rem", color: "var(--text-secondary)" }}>
            {activeRepo.language && (
              <span style={{ fontWeight: 600 }}>{activeRepo.language}</span>
            )}
            <span style={{ display: "inline-flex", alignItems: "center", gap: "0.25rem" }}>
              <Star size={12} color="#E19B38" fill="#E19B38" />
              {activeRepo.stargazers_count.toLocaleString()}
            </span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: "0.25rem" }}>
              <Clock size={12} />
              {activeRepo.last_synced_at
                ? new Date(activeRepo.last_synced_at).toLocaleDateString()
                : "Not synced"}
            </span>
          </div>
        </div>
      )}
    </div>
  );
};
