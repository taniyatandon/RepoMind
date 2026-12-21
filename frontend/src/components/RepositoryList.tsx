import React, { useEffect, useState } from "react";
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  Clock,
  ExternalLink,
  FileCode,
  FolderGit2,
  GitFork,
  Plus,
  RefreshCw,
  Search,
  Shield,
  Sparkles,
  Star,
  Trash2,
  X,
} from "lucide-react";
import { apiIndexRepoCode } from "../api";
import { CodeIndexStatus, Repository } from "../types";
import { useFeedback } from "./FeedbackContext";

interface RepositoryListProps {
  repositories: Repository[];
  loading: boolean;
  onSelectRepo: (repo: Repository) => void;
  onDeleteRepo: (repo: Repository) => void;
  onSyncRepo: (repo: Repository) => Promise<void> | void;
  onOpenAddRepo: () => void;
  onQuickIngest?: (repoUrlOrName: string) => void;
  onRefreshRepositories?: () => Promise<void> | void;
  onNotify?: (type: "success" | "error", message: string) => void;
}

const isRepoIndexed = (status?: string | null): boolean =>
  status === "indexed" || status === "ready";

const getLanguageColor = (lang: string | null): string => {
  if (!lang) return "#847772";
  switch (lang.toLowerCase()) {
    case "python":
      return "#3572A5";
    case "typescript":
      return "#3178C6";
    case "javascript":
      return "#D4A72C";
    case "rust":
      return "#B76E51";
    case "go":
      return "#00ADD8";
    case "java":
      return "#B07219";
    case "c++":
    case "cpp":
      return "#C84B6E";
    case "c#":
    case "csharp":
      return "#1F8A5B";
    case "ruby":
      return "#8A2B2B";
    default:
      return "#E19B38";
  }
};

export const RepositoryList: React.FC<RepositoryListProps> = ({
  repositories,
  loading,
  onSelectRepo,
  onDeleteRepo,
  onSyncRepo,
  onOpenAddRepo,
  onQuickIngest,
  onRefreshRepositories,
  onNotify,
}) => {
  const { confirm } = useFeedback();
  const [searchTerm, setSearchTerm] = useState("");
  const [syncingId, setSyncingId] = useState<number | null>(null);
  const [indexingIds, setIndexingIds] = useState<Set<number>>(new Set());
  const [indexStatuses, setIndexStatuses] = useState<Record<number, CodeIndexStatus>>({});
  const [indexError, setIndexError] = useState<string | null>(null);
  const [onboardingInput, setOnboardingInput] = useState("");
  const [inputError, setInputError] = useState<string | null>(null);

  useEffect(() => {
    if (repositories.length === 0) {
      setIndexStatuses({});
      return;
    }
    setIndexStatuses((prev) => {
      const nextMap: Record<number, CodeIndexStatus> = {};
      repositories.forEach((repo) => {
        if (repo.indexing_status) {
          nextMap[repo.id] = {
            repository_id: repo.id,
            status: repo.indexing_status,
            total_files: repo.indexing_total_files ?? prev[repo.id]?.total_files ?? 0,
            indexed_chunks: repo.indexed_chunks || 0,
            last_indexed_at: repo.last_indexed_at ?? repo.last_synced_at,
            error_message: repo.indexing_error ?? prev[repo.id]?.error_message ?? null,
          };
        }
      });
      return nextMap;
    });
  }, [repositories]);

  const handleIndexCode = async (repo: Repository, e: React.MouseEvent) => {
    e.stopPropagation();
    setIndexError(null);
    setIndexingIds((prev) => new Set(prev).add(repo.id));
    try {
      const res = await apiIndexRepoCode(repo.id);
      setIndexStatuses((prev) => ({
        ...prev,
        [repo.id]: {
          repository_id: repo.id,
          status: res.status,
          total_files: res.total_files,
          indexed_chunks: res.indexed_chunks,
          commit_sha: res.commit_sha ?? null,
          last_indexed_at: res.last_indexed_at || new Date().toISOString(),
          error_message: res.error_message ?? null,
        },
      }));
      if (res.status === "failed") {
        const msg = res.error_message || `Code indexing failed for ${repo.full_name}.`;
        setIndexError(msg);
        onNotify?.("error", msg);
      } else if (res.status === "partially_indexed" && res.error_message) {
        onNotify?.("error", `${repo.full_name}: ${res.error_message}`);
      } else if (res.status === "indexed") {
        onNotify?.("success", `Indexed ${res.total_files} files (${res.indexed_chunks} chunks) for ${repo.full_name}.`);
      }
      await onRefreshRepositories?.();
    } catch (err: any) {
      const msg = err?.message || `Failed to index repository source code for ${repo.full_name}.`;
      console.warn("Failed to index repository source code:", err);
      setIndexError(msg);
      setIndexStatuses((prev) => ({
        ...prev,
        [repo.id]: {
          repository_id: repo.id,
          status: "failed",
          total_files: prev[repo.id]?.total_files ?? 0,
          indexed_chunks: prev[repo.id]?.indexed_chunks ?? repo.indexed_chunks ?? 0,
          last_indexed_at: prev[repo.id]?.last_indexed_at ?? repo.last_synced_at,
          error_message: msg,
        },
      }));
      onNotify?.("error", msg);
    } finally {
      setIndexingIds((prev) => {
        const next = new Set(prev);
        next.delete(repo.id);
        return next;
      });
    }
  };

  const isFirstTimeUser = !loading && repositories.length === 0;

  const filteredRepos = repositories.filter(
    (r) =>
      r.full_name.toLowerCase().includes(searchTerm.toLowerCase()) ||
      (r.description && r.description.toLowerCase().includes(searchTerm.toLowerCase())) ||
      (r.language && r.language.toLowerCase().includes(searchTerm.toLowerCase()))
  );

  const handleSync = async (repo: Repository, e: React.MouseEvent) => {
    e.stopPropagation();
    setSyncingId(repo.id);
    try {
      await onSyncRepo(repo);
    } finally {
      setSyncingId(null);
    }
  };

  const handleDelete = async (repo: Repository, e: React.MouseEvent) => {
    e.stopPropagation();
    const confirmed = await confirm({
      title: `Remove "${repo.full_name}"?`,
      message: `All locally stored issues, pull request diffs, code chunks, and AI analyses for "${repo.full_name}" will be permanently removed from RepoMind.`,
      confirmLabel: "Remove Repository",
      cancelLabel: "Cancel",
      variant: "danger",
    });
    if (confirmed) {
      onDeleteRepo(repo);
    }
  };

  const handleOnboardingSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setInputError(null);
    const trimmed = onboardingInput.trim();
    if (!trimmed) {
      setInputError("Please enter a GitHub repository name (e.g. pallets/flask) or URL.");
      return;
    }

    if (onQuickIngest) {
      onQuickIngest(trimmed);
    } else {
      onOpenAddRepo();
    }
    setOnboardingInput("");
  };

  const handleSelectExample = (example: string) => {
    if (onQuickIngest) {
      onQuickIngest(example);
    } else {
      onOpenAddRepo();
    }
  };

  const totalIssuesTracked = repositories.reduce(
    (acc, r) => acc + (r.stored_issues_count ?? r.open_issues_count ?? 0),
    0
  );

  return (
    <div>
      {isFirstTimeUser ? (
        <div style={{ maxWidth: "880px", margin: "1.25rem auto 2.5rem auto" }}>
          <div style={{ textAlign: "center", marginBottom: "2.25rem" }}>
            <span className="badge badge-amber" style={{ marginBottom: "1rem" }}>
              <Sparkles size={13} />
              <span>AI-Powered Repository Intelligence</span>
            </span>

            <h1 style={{ fontFamily: "var(--font-display)", fontSize: "clamp(1.85rem, 3vw, 2.4rem)", fontWeight: 800, letterSpacing: "-0.03em", lineHeight: 1.2, color: "var(--text-primary)" }}>
              Connect your first GitHub repository
            </h1>

            <p style={{ color: "var(--text-secondary)", fontSize: "0.96rem", margin: "0.75rem auto 0 auto", maxWidth: "600px", lineHeight: 1.6 }}>
              RepoMind synchronizes GitHub issues and pull requests, isolates stack traces, builds architecture graphs, and generates grounded root-cause analyses.
            </p>
          </div>

          <div className="lisso-card" style={{ padding: "2rem", marginBottom: "2rem" }}>
            <form onSubmit={handleOnboardingSubmit}>
              <label className="form-label" style={{ fontSize: "0.86rem", color: "var(--text-primary)", marginBottom: "0.65rem" }}>
                GitHub Repository URL or Identifier
              </label>

              <div style={{ display: "flex", gap: "0.75rem", alignItems: "center", flexWrap: "wrap" }}>
                <div style={{ position: "relative", flex: 1, minWidth: "260px" }}>
                  <input
                    type="text"
                    className="form-input"
                    style={{
                      paddingLeft: "2.5rem",
                      height: "46px",
                      fontSize: "0.925rem",
                      borderRadius: "var(--radius-full)",
                    }}
                    placeholder="e.g. pallets/flask or https://github.com/pallets/flask"
                    value={onboardingInput}
                    onChange={(e) => {
                      setOnboardingInput(e.target.value);
                      setInputError(null);
                    }}
                  />
                  <FolderGit2
                    size={16}
                    style={{
                      position: "absolute",
                      left: "0.95rem",
                      top: "50%",
                      transform: "translateY(-50%)",
                      color: "var(--text-muted)",
                    }}
                  />
                </div>

                <button type="submit" className="btn btn-primary btn-lg" style={{ height: "46px", padding: "0 1.45rem" }}>
                  <span>Connect &amp; Analyze</span>
                  <ArrowRight size={15} />
                </button>
              </div>

              {inputError && (
                <p style={{ color: "var(--danger-text)", fontSize: "0.8rem", marginTop: "0.55rem" }}>
                  {inputError}
                </p>
              )}

              <div style={{ marginTop: "1.25rem", display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
                <span style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                  Try example projects:
                </span>
                {[
                  { name: "pallets/flask", desc: "Python Web Framework" },
                  { name: "psf/requests", desc: "HTTP Library" },
                  { name: "tiangolo/fastapi", desc: "API Framework" },
                ].map((ex) => (
                  <button
                    key={ex.name}
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => handleSelectExample(ex.name)}
                    title={`Click to analyze ${ex.name} (${ex.desc})`}
                  >
                    <FolderGit2 size={12} color="var(--accent-primary-hover)" />
                    <span>{ex.name}</span>
                  </button>
                ))}
              </div>
            </form>
          </div>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))",
              gap: "1.25rem",
            }}
          >
            {[
              {
                num: "1",
                title: "Connect Repository",
                desc: "Provide any public repository in owner/repo or GitHub URL format with duplicate-safe validation.",
              },
              {
                num: "2",
                title: "Ingest Issues & PRs",
                desc: "Background worker retrieves issues, comments, labels, commits, and pull request diffs via GitHub API.",
              },
              {
                num: "3",
                title: "AI Triage & Architecture",
                desc: "Diagnose root causes, generate verified patches, map dependencies, and inspect diffs side-by-side.",
              },
            ].map((step) => (
              <div key={step.num} className="lisso-card" style={{ padding: "1.4rem" }}>
                <div
                  style={{
                    width: "32px",
                    height: "32px",
                    borderRadius: "10px",
                    backgroundColor: "var(--accent-soft)",
                    color: "#9A5F0D",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    fontWeight: 800,
                    fontSize: "0.85rem",
                    marginBottom: "0.8rem",
                  }}
                >
                  {step.num}
                </div>
                <h4 style={{ fontSize: "0.96rem", fontWeight: 700, color: "var(--text-primary)" }}>
                  {step.title}
                </h4>
                <p style={{ fontSize: "0.83rem", color: "var(--text-secondary)", marginTop: "0.4rem", lineHeight: 1.55 }}>
                  {step.desc}
                </p>
              </div>
            ))}
          </div>

          <div
            style={{
              marginTop: "1.5rem",
              padding: "0.85rem 1.1rem",
              borderRadius: "var(--radius-md)",
              backgroundColor: "rgba(255, 255, 255, 0.72)",
              border: "1px solid var(--border-subtle)",
              display: "flex",
              alignItems: "center",
              gap: "0.55rem",
              fontSize: "0.78rem",
              color: "var(--text-secondary)",
            }}
          >
            <Shield size={14} color="var(--success)" style={{ flexShrink: 0 }} />
            <span>
              Public repositories do not require a GitHub token. All workspace records remain isolated to your account.
            </span>
          </div>
        </div>
      ) : (
        <div>
          {/* Workspace Header */}
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              flexWrap: "wrap",
              gap: "1rem",
              marginBottom: "1.75rem",
            }}
          >
            <div>
              <div style={{ display: "flex", alignItems: "center", gap: "0.65rem" }}>
                <h1 style={{ fontFamily: "var(--font-display)", fontSize: "1.65rem", fontWeight: 800, color: "var(--text-primary)", letterSpacing: "-0.03em" }}>
                  Repositories
                </h1>
                <span className="badge badge-amber">{repositories.length}</span>
              </div>
              <p style={{ color: "var(--text-secondary)", fontSize: "0.88rem", marginTop: "0.25rem" }}>
                Select a repository to explore issues, pull request diffs, and code intelligence.
              </p>
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
              <div style={{ position: "relative", minWidth: "250px" }}>
                <input
                  type="text"
                  className="form-input"
                  style={{
                    paddingLeft: "2.35rem",
                    paddingRight: searchTerm ? "2.1rem" : "0.95rem",
                    borderRadius: "var(--radius-full)",
                    background: "#FFFFFF",
                  }}
                  placeholder="Filter repositories..."
                  value={searchTerm}
                  onChange={(e) => setSearchTerm(e.target.value)}
                />
                <Search
                  size={15}
                  style={{
                    position: "absolute",
                    left: "0.9rem",
                    top: "50%",
                    transform: "translateY(-50%)",
                    color: "var(--text-muted)",
                  }}
                />
                {searchTerm && (
                  <button
                    type="button"
                    onClick={() => setSearchTerm("")}
                    style={{
                      position: "absolute",
                      right: "0.7rem",
                      top: "50%",
                      transform: "translateY(-50%)",
                      background: "none",
                      border: "none",
                      color: "var(--text-muted)",
                      cursor: "pointer",
                    }}
                  >
                    <X size={14} />
                  </button>
                )}
              </div>

              <button className="btn btn-primary" onClick={onOpenAddRepo}>
                <Plus size={15} />
                <span>Add Repository</span>
              </button>
            </div>
          </div>

          {/* Summary Strip */}
          <div
            className="lisso-card"
            style={{
              display: "flex",
              alignItems: "center",
              gap: "1.5rem",
              marginBottom: "1.75rem",
              padding: "0.9rem 1.35rem",
              flexWrap: "wrap",
              fontSize: "0.84rem",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
              <span style={{ color: "var(--text-muted)" }}>Connected Repositories</span>
              <strong style={{ color: "var(--text-primary)", fontFamily: "var(--font-display)" }}>
                {repositories.length}
              </strong>
            </div>

            <div style={{ width: "1px", height: "16px", backgroundColor: "var(--border-subtle)" }} />

            <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
              <span style={{ color: "var(--text-muted)" }}>Ingested Issues</span>
              <strong style={{ color: "var(--text-primary)", fontFamily: "var(--font-display)" }}>
                {totalIssuesTracked.toLocaleString()}
              </strong>
            </div>

            <div style={{ width: "1px", height: "16px", backgroundColor: "var(--border-subtle)" }} />

            <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
              <span style={{ color: "var(--text-muted)" }}>Indexed for Search</span>
              <strong style={{ color: "var(--success-text)", fontFamily: "var(--font-display)" }}>
                {repositories.filter((r) => isRepoIndexed(r.indexing_status)).length} / {repositories.length}
              </strong>
            </div>
          </div>

          {indexError && (
            <div className="alert alert-danger" style={{ marginBottom: "1.25rem", display: "flex", alignItems: "center", justifyContent: "space-between", gap: "0.75rem" }}>
              <div style={{ display: "flex", alignItems: "center", gap: "0.55rem" }}>
                <AlertCircle size={16} style={{ flexShrink: 0 }} />
                <span style={{ fontSize: "0.84rem" }}>{indexError}</span>
              </div>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setIndexError(null)}
                aria-label="Dismiss indexing error"
              >
                <X size={13} />
              </button>
            </div>
          )}

          {loading && (
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fill, minmax(360px, 1fr))",
                gap: "1.4rem",
              }}
            >
              {[1, 2, 3].map((n) => (
                <div key={n} className="lisso-card" style={{ height: "210px" }}>
                  <div className="skeleton" style={{ width: "60%", height: "20px", marginBottom: "1rem" }} />
                  <div className="skeleton" style={{ width: "90%", height: "14px", marginBottom: "0.5rem" }} />
                  <div className="skeleton" style={{ width: "75%", height: "14px", marginBottom: "1.5rem" }} />
                  <div style={{ display: "flex", gap: "0.75rem" }}>
                    <div className="skeleton" style={{ width: "70px", height: "22px" }} />
                    <div className="skeleton" style={{ width: "60px", height: "22px" }} />
                  </div>
                </div>
              ))}
            </div>
          )}

          {!loading && repositories.length > 0 && filteredRepos.length === 0 && (
            <div className="empty-state">
              <Search size={36} className="empty-state-icon" />
              <h3 className="empty-state-title">No Repositories Found</h3>
              <p className="empty-state-desc">
                No synchronized repositories match the filter &ldquo;<strong>{searchTerm}</strong>&rdquo;.
              </p>
              <button className="btn btn-secondary btn-sm" onClick={() => setSearchTerm("")}>
                Clear Filter
              </button>
            </div>
          )}

          {!loading && filteredRepos.length > 0 && (
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fill, minmax(360px, 1fr))",
                gap: "1.4rem",
              }}
            >
              {filteredRepos.map((repo) => {
                const langColor = getLanguageColor(repo.language);
                const isSyncing = syncingId === repo.id;

                return (
                  <div
                    key={repo.id}
                    className="lisso-card lisso-card-interactive"
                    onClick={() => onSelectRepo(repo)}
                    style={{
                      cursor: "pointer",
                      display: "flex",
                      flexDirection: "column",
                      justifyContent: "space-between",
                    }}
                  >
                    <div>
                      <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: "0.5rem", marginBottom: "0.55rem" }}>
                        <div style={{ display: "flex", alignItems: "center", gap: "0.65rem", minWidth: 0 }}>
                          <div
                            style={{
                              width: "34px",
                              height: "34px",
                              borderRadius: "11px",
                              backgroundColor: "#FAF6F4",
                              display: "flex",
                              alignItems: "center",
                              justifyContent: "center",
                              color: "var(--accent-primary-hover)",
                              flexShrink: 0,
                              border: "1px solid var(--border-subtle)",
                            }}
                          >
                            <FolderGit2 size={16} />
                          </div>
                          <div style={{ minWidth: 0 }}>
                            <h3
                              style={{
                                fontFamily: "var(--font-display)",
                                fontSize: "1.05rem",
                                fontWeight: 700,
                                color: "var(--text-primary)",
                                whiteSpace: "nowrap",
                                overflow: "hidden",
                                textOverflow: "ellipsis",
                              }}
                              title={repo.full_name}
                            >
                              {repo.name}
                            </h3>
                            <span style={{ fontSize: "0.74rem", color: "var(--text-muted)", fontFamily: "var(--font-mono)" }}>
                              {repo.full_name}
                            </span>
                          </div>
                        </div>

                        <a
                          href={repo.html_url}
                          target="_blank"
                          rel="noreferrer"
                          onClick={(e) => e.stopPropagation()}
                          title="Open on GitHub"
                          className="nav-icon-btn"
                          style={{ width: "30px", height: "30px" }}
                        >
                          <ExternalLink size={13} />
                        </a>
                      </div>

                      <p
                        style={{
                          color: "var(--text-secondary)",
                          fontSize: "0.84rem",
                          lineHeight: 1.55,
                          margin: "0.6rem 0 1.1rem 0",
                          display: "-webkit-box",
                          WebkitLineClamp: 2,
                          WebkitBoxOrient: "vertical",
                          overflow: "hidden",
                          minHeight: "2.6rem",
                        }}
                      >
                        {repo.description || "No description provided on GitHub."}
                      </p>

                      <div style={{ display: "flex", alignItems: "center", gap: "0.75rem", flexWrap: "wrap", fontSize: "0.78rem", color: "var(--text-secondary)" }}>
                        {repo.language && (
                          <span style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
                            <span
                              style={{
                                width: "8px",
                                height: "8px",
                                borderRadius: "50%",
                                backgroundColor: langColor,
                                display: "inline-block",
                              }}
                            />
                            <span style={{ fontWeight: 600 }}>{repo.language}</span>
                          </span>
                        )}

                        <span style={{ display: "inline-flex", alignItems: "center", gap: "0.25rem" }}>
                          <Star size={12} color="#E19B38" fill="#E19B38" />
                          <span>{repo.stargazers_count.toLocaleString()}</span>
                        </span>

                        <span style={{ display: "inline-flex", alignItems: "center", gap: "0.25rem" }}>
                          <GitFork size={12} color="var(--text-muted)" />
                          <span>{repo.forks_count.toLocaleString()}</span>
                        </span>

                        <span className="badge badge-open">
                          {(repo.stored_issues_count !== undefined ? repo.stored_issues_count : repo.open_issues_count).toLocaleString()} issues
                        </span>

                        {repo.stored_prs_count !== undefined && repo.stored_prs_count > 0 && (
                          <span className="badge badge-merged">
                            {repo.stored_prs_count.toLocaleString()} PRs
                          </span>
                        )}

                        {indexingIds.has(repo.id) || indexStatuses[repo.id]?.status === "indexing" ? (
                          <span className="badge badge-amber">
                            <FileCode size={10} className="spin" />
                            <span>Indexing Code...</span>
                          </span>
                        ) : indexStatuses[repo.id]?.status === "pending" ? (
                          <span className="badge badge-amber">
                            <Clock size={10} />
                            <span>Code Index Queued</span>
                          </span>
                        ) : isRepoIndexed(indexStatuses[repo.id]?.status) ? (
                          <span className="badge badge-open">
                            <CheckCircle2 size={10} />
                            <span>Indexed ({indexStatuses[repo.id]?.indexed_chunks || 0})</span>
                          </span>
                        ) : indexStatuses[repo.id]?.status === "partially_indexed" ? (
                          <span className="badge badge-amber">
                            <FileCode size={10} />
                            <span>Partial Index ({indexStatuses[repo.id]?.indexed_chunks || 0})</span>
                          </span>
                        ) : indexStatuses[repo.id]?.status === "failed" ? (
                          <span className="badge badge-closed">
                            <AlertCircle size={10} />
                            <span>Index Failed</span>
                          </span>
                        ) : (
                          <span className="badge badge-label">
                            <span>Not Indexed</span>
                          </span>
                        )}
                      </div>

                      {indexStatuses[repo.id]?.status === "failed" && indexStatuses[repo.id]?.error_message && (
                        <div
                          style={{
                            marginTop: "0.75rem",
                            padding: "0.45rem 0.65rem",
                            borderRadius: "var(--radius-sm)",
                            backgroundColor: "var(--danger-bg)",
                            border: "1px solid var(--danger-border)",
                            color: "var(--danger-text)",
                            fontSize: "0.75rem",
                            lineHeight: 1.4,
                          }}
                        >
                          {indexStatuses[repo.id]?.error_message}
                        </div>
                      )}
                    </div>

                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        marginTop: "1.25rem",
                        paddingTop: "0.9rem",
                        borderTop: "1px solid var(--border-subtle)",
                        gap: "0.5rem",
                        flexWrap: "wrap",
                      }}
                    >
                      <span style={{ fontSize: "0.74rem", color: "var(--text-muted)", display: "flex", alignItems: "center", gap: "0.3rem" }}>
                        <Clock size={12} />
                        <span>
                          {repo.last_synced_at
                            ? `Synced ${new Date(repo.last_synced_at).toLocaleDateString()}`
                            : "Initial ingest"}
                        </span>
                      </span>

                      <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          disabled={
                            indexingIds.has(repo.id) ||
                            indexStatuses[repo.id]?.status === "indexing" ||
                            indexStatuses[repo.id]?.status === "pending" ||
                            isSyncing
                          }
                          onClick={(e) => handleIndexCode(repo, e)}
                        >
                          <FileCode size={12} />
                          <span>
                            {indexingIds.has(repo.id) || indexStatuses[repo.id]?.status === "indexing"
                              ? "Indexing..."
                              : indexStatuses[repo.id]?.status === "pending"
                              ? "Queued..."
                              : indexStatuses[repo.id]?.status === "failed"
                              ? "Retry Indexing"
                              : isRepoIndexed(indexStatuses[repo.id]?.status)
                              ? "Re-index"
                              : "Index Code"}
                          </span>
                        </button>

                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          disabled={isSyncing}
                          onClick={(e) => handleSync(repo, e)}
                        >
                          <RefreshCw size={12} className={isSyncing ? "spin" : ""} />
                          <span>Sync</span>
                        </button>

                        <button
                          type="button"
                          className="btn btn-danger btn-sm"
                          title="Remove repository"
                          onClick={(e) => handleDelete(repo, e)}
                          style={{ padding: "0.35rem 0.55rem" }}
                        >
                          <Trash2 size={13} />
                        </button>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
