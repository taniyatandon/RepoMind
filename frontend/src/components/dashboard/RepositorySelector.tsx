import React from "react";
import { ChevronDown, FolderGit2 } from "lucide-react";
import { Repository } from "../../types";

interface RepositorySelectorProps {
  repositories: Repository[];
  selectedRepo: Repository | null;
  onSelectRepo: (repo: Repository | null) => void;
}

export const RepositorySelector: React.FC<RepositorySelectorProps> = ({
  repositories,
  selectedRepo,
  onSelectRepo,
}) => {
  return (
    <div style={{ position: "relative" }}>
      <FolderGit2
        size={15}
        style={{
          position: "absolute",
          left: "0.9rem",
          top: "50%",
          transform: "translateY(-50%)",
          color: "var(--accent-primary-hover)",
          pointerEvents: "none",
        }}
      />
      <select
        aria-label="Select active repository"
        className="repo-selector-pill"
        style={{ paddingLeft: "2.45rem" }}
        value={selectedRepo?.id ?? ""}
        onChange={(e) => {
          const val = e.target.value ? Number(e.target.value) : null;
          const found = repositories.find((r) => r.id === val) || null;
          onSelectRepo(found);
        }}
        disabled={repositories.length === 0}
      >
        {repositories.length === 0 ? (
          <option value="">No repositories connected yet</option>
        ) : (
          repositories.map((repo) => (
            <option key={repo.id} value={repo.id}>
              {repo.full_name}
            </option>
          ))
        )}
      </select>
      <ChevronDown
        size={15}
        style={{
          position: "absolute",
          right: "0.9rem",
          top: "50%",
          transform: "translateY(-50%)",
          color: "var(--text-muted)",
          pointerEvents: "none",
        }}
      />
    </div>
  );
};
