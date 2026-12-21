import React, { Suspense, lazy, useEffect, useMemo, useRef, useState } from "react";
import {
  apiDiagnoseIssue,
  apiGetBatchTriageStatus,
  apiGetIssueAnalysis,
  apiGetRepositoryIssues,
  apiGetRepositoryLabels,
  apiGetRepositoryPullRequests,
  apiTriageAllRepoIssues,
} from "../api";
import { Issue, IssueAnalysis, PaginatedIssues, Repository } from "../types";
import {
  formatProviderSummary,
  getArtifactProviderBadges,
  getFallbackBadgeInfo,
} from "../utils/providerProvenance";
const PullRequestExplorer = lazy(() =>
  import("./PullRequestExplorer").then((m) => ({ default: m.PullRequestExplorer }))
);
import {
  AlertCircle,
  ArrowLeft,
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  CircleDot,
  Code2,
  Columns,
  Copy,
  Cpu,
  ExternalLink,
  FileCode,
  Filter,
  GitFork,
  GitPullRequest,
  LayoutGrid,
  Lightbulb,
  Loader2,
  Maximize2,
  MessageSquare,
  RefreshCw,
  Search,
  Sparkles,
  Star,
  Tag,
  Terminal,
  Wrench,
  X,
} from "lucide-react";

const INLINE_DIAGNOSIS_STAGES = [
  { id: 1, label: "Understanding Issue Context & Failure Signals", desc: "Extracting problem summary, error types, and stack trace frames" },
  { id: 2, label: "Retrieving Grounded Code Evidence", desc: "Hybrid semantic & FTS5 search across indexed repository files" },
  { id: 3, label: "Investigating Root Cause & Verifying Citations", desc: "Pinpointing failure mechanism and validating repository citations" },
  { id: 4, label: "Synthesizing Solution Plan, Patch & Tests", desc: "Formulating minimal fix, unified diff patch, and verification tests" },
];

interface IssueExplorerProps {
  repository: Repository;
  repositories?: Repository[];
  onSelectRepository?: (repo: Repository) => void;
  onBack: () => void;
  onSelectIssue: (issue: Issue) => void;
  onSyncRepo?: () => void;
  initialTab?: "issues" | "pulls";
  onTabChange?: (tab: "issues" | "pulls") => void;
}

export const IssueExplorer: React.FC<IssueExplorerProps> = ({
  repository,
  repositories = [],
  onSelectRepository,
  onBack,
  onSelectIssue,
  onSyncRepo,
  initialTab = "issues",
  onTabChange,
}) => {
  const [viewMode, setViewMode] = useState<"workspace" | "table">("workspace");
  const [activeTab, setActiveTab] = useState<"issues" | "pulls">(initialTab);

  useEffect(() => {
    if (initialTab && initialTab !== activeTab) {
      setActiveTab(initialTab);
    }
  }, [initialTab]);
  const [prCount, setPrCount] = useState<number | null>(null);
  const [issuesData, setIssuesData] = useState<PaginatedIssues>({
    items: [],
    total: 0,
    page: 1,
    per_page: 10,
    total_pages: 1,
  });
  const [labels, setLabels] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [triagingAll, setTriagingAll] = useState(false);
  const [triageMessage, setTriageMessage] = useState<string | null>(null);

  // Selected issue inside the 3-panel workspace
  const [selectedIssueItem, setSelectedIssueItem] = useState<Issue | null>(null);
  const [inlineAnalysis, setInlineAnalysis] = useState<IssueAnalysis | null>(null);
  const [loadingInlineAnalysis, setLoadingInlineAnalysis] = useState(false);
  const [inlineAnalysisError, setInlineAnalysisError] = useState<string | null>(null);
  const inlineAnalysisRequest = useRef(0);
  const [diagnosingInline, setDiagnosingInline] = useState(false);
  const [inlineDiagnosisStep, setInlineDiagnosisStep] = useState<number>(0);
  const [copiedPatch, setCopiedPatch] = useState(false);
  const [copiedTest, setCopiedTest] = useState(false);

  // Filters state
  const [page, setPage] = useState(1);
  const [perPage, setPerPage] = useState(10);
  const [statusFilter, setStatusFilter] = useState<string>("all");
  const [selectedLabel, setSelectedLabel] = useState<string>("all");
  const [titleSearch, setTitleSearch] = useState<string>("");

  const handleBatchTriage = async () => {
    const targetRepoId = repository.id;
    setTriagingAll(true);
    setTriageMessage(null);
    setError(null);
    try {
      let res = await apiTriageAllRepoIssues(targetRepoId, { background: true });
      setTriageMessage(res.message);

      const deadline = Date.now() + 10 * 60 * 1000;
      while (res.status === "running" && Date.now() < deadline) {
        await new Promise((resolve) => setTimeout(resolve, 2000));
        res = await apiGetBatchTriageStatus(targetRepoId);
        if (res.status === "running") {
          const total = res.total_candidates ?? 0;
          const processed = res.processed ?? 0;
          setTriageMessage(
            total > 0
              ? `Triaging issues in background (${processed}/${total} processed)...`
              : res.message
          );
        }
      }

      if (res.status === "failed") {
        setError(res.error || res.message || "Batch triage failed.");
      } else {
        setTriageMessage(res.message);
        setTimeout(() => setTriageMessage(null), 6000);
        if (selectedIssueItem && selectedIssueItem.repository_id === targetRepoId) {
          loadIssueAnalysis(selectedIssueItem.id);
        }
      }
    } catch (err: any) {
      setError(err.message || "Failed to batch triage repository issues.");
    } finally {
      setTriagingAll(false);
    }
  };

  // Load repository labels on mount
  useEffect(() => {
    async function loadLabels() {
      try {
        const repoLabels = await apiGetRepositoryLabels(repository.id);
        setLabels(repoLabels);
      } catch (err) {
        console.warn("Could not load repo labels:", err);
      }
    }
    loadLabels();
  }, [repository.id, repository.last_synced_at]);

  // Load repository PR count on mount
  useEffect(() => {
    async function loadPrCount() {
      try {
        const prs = await apiGetRepositoryPullRequests(repository.id, { page: 1, per_page: 1 });
        setPrCount(prs.total);
      } catch (err) {
        console.warn("Could not load repo PR count:", err);
      }
    }
    loadPrCount();
  }, [repository.id, repository.last_synced_at]);

  // Reset selected issue, analysis, and filters whenever switching repositories
  useEffect(() => {
    inlineAnalysisRequest.current += 1;
    setSelectedIssueItem(null);
    setInlineAnalysis(null);
    setInlineAnalysisError(null);
    setLoadingInlineAnalysis(false);
    setDiagnosingInline(false);
    setInlineDiagnosisStep(0);
    setPage(1);
    setStatusFilter("all");
    setSelectedLabel("all");
    setTitleSearch("");
  }, [repository.id]);

  // Load issues whenever filter/pagination changes
  useEffect(() => {
    let isCancelled = false;

    async function loadIssues() {
      setLoading(true);
      setError(null);
      try {
        const data = await apiGetRepositoryIssues(repository.id, {
          page,
          per_page: perPage,
          status: statusFilter,
          label: selectedLabel,
          title: titleSearch,
        });
        if (!isCancelled) {
          setIssuesData(data);
          setSelectedIssueItem((prev) => {
            if (data.items.length === 0) return null;
            if (prev && prev.repository_id === repository.id) {
              return data.items.find((item) => item.id === prev.id) || prev;
            }
            return data.items[0];
          });
        }
      } catch (err: any) {
        if (!isCancelled) {
          setError(err.message || "Failed to load issues.");
        }
      } finally {
        if (!isCancelled) {
          setLoading(false);
        }
      }
    }

    loadIssues();
    return () => {
      isCancelled = true;
    };
  }, [repository.id, repository.last_synced_at, page, perPage, statusFilter, selectedLabel, titleSearch]);

  // Load analysis whenever selected issue changes
  const loadIssueAnalysis = async (issueId: number) => {
    const requestId = ++inlineAnalysisRequest.current;
    setLoadingInlineAnalysis(true);
    setDiagnosingInline(false);
    setInlineDiagnosisStep(0);
    setInlineAnalysis(null);
    setInlineAnalysisError(null);
    try {
      const data = await apiGetIssueAnalysis(issueId);
      if (inlineAnalysisRequest.current === requestId) setInlineAnalysis(data);
    } catch (err: any) {
      if (inlineAnalysisRequest.current === requestId) {
        setInlineAnalysis(null);
        setInlineAnalysisError(err.message || "Could not load triage for this issue.");
      }
    } finally {
      if (inlineAnalysisRequest.current === requestId) setLoadingInlineAnalysis(false);
    }
  };

  useEffect(() => {
    if (selectedIssueItem) {
      loadIssueAnalysis(selectedIssueItem.id);
    } else {
      inlineAnalysisRequest.current += 1;
      setInlineAnalysis(null);
      setInlineAnalysisError(null);
      setLoadingInlineAnalysis(false);
      setDiagnosingInline(false);
      setInlineDiagnosisStep(0);
    }
  }, [selectedIssueItem]);

  const handleRunInlineDiagnosis = async () => {
    if (!selectedIssueItem || diagnosingInline) return;
    const requestId = ++inlineAnalysisRequest.current;
    const issueId = selectedIssueItem.id;
    setDiagnosingInline(true);
    setInlineAnalysisError(null);
    setInlineDiagnosisStep(0);

    const stepTimer = setInterval(() => {
      setInlineDiagnosisStep((prev) => (prev < 3 ? prev + 1 : prev));
    }, 14000);

    try {
      const result = await apiDiagnoseIssue(issueId);
      if (inlineAnalysisRequest.current === requestId) setInlineAnalysis(result);
    } catch (err: any) {
      if (inlineAnalysisRequest.current === requestId) {
        setInlineAnalysisError(err.message || "Failed to run triage.");
      }
    } finally {
      clearInterval(stepTimer);
      if (inlineAnalysisRequest.current === requestId) {
        setDiagnosingInline(false);
        setInlineDiagnosisStep(0);
      }
    }
  };

  const handleCopy = (text: string, type: "patch" | "test") => {
    navigator.clipboard.writeText(text);
    if (type === "patch") {
      setCopiedPatch(true);
      setTimeout(() => setCopiedPatch(false), 2000);
    } else {
      setCopiedTest(true);
      setTimeout(() => setCopiedTest(false), 2000);
    }
  };

  const handleResetFilters = () => {
    setStatusFilter("all");
    setSelectedLabel("all");
    setTitleSearch("");
    setPage(1);
  };

  const hasActiveFilters =
    statusFilter !== "all" || selectedLabel !== "all" || titleSearch.trim() !== "";

  // Real-data analytics summary computed from current issues
  const { openPercent, openCount, closedCount } = useMemo(() => {
    const total = issuesData.total || 0;
    const open = issuesData.total_open ?? repository.stored_open_issues_count ?? 0;
    const closed = issuesData.total_closed ?? repository.stored_closed_issues_count ?? 0;
    const combined = open + closed;
    const pct = combined > 0 ? Math.round((open / combined) * 100) : (total > 0 ? 50 : 0);
    return { openPercent: pct, openCount: open, closedCount: closed };
  }, [issuesData, repository]);

  const getPriorityStyle = (priority?: string) => {
    switch (priority) {
      case "P0_CRITICAL":
        return { backgroundColor: "var(--danger-bg)", color: "var(--danger-text)", borderColor: "var(--danger-border)" };
      case "P1_HIGH":
        return { backgroundColor: "var(--warning-bg)", color: "var(--warning-text)", borderColor: "var(--warning-border)" };
      case "P2_MEDIUM":
        return { backgroundColor: "var(--accent-soft)", color: "#9A5F0D", borderColor: "rgba(225, 155, 56, 0.35)" };
      default:
        return { backgroundColor: "#F4ECE9", color: "var(--text-secondary)", borderColor: "var(--border-subtle)" };
    }
  };

  const renderFieldProvenanceBadge = (source?: string, label?: string) => {
    if (source === "ai_validated") {
      return (
        <span
          className="badge badge-open"
          style={{
            fontSize: "0.68rem",
            padding: "2px 8px",
          }}
          title={label ? `${label}: Inferred through AI semantic reasoning` : "Inferred through AI semantic reasoning"}
        >
          <Sparkles size={10} />
          AI Inferred
        </span>
      );
    }
    if (source === "deterministic_fallback") {
      return (
        <span
          className="badge badge-label"
          style={{
            fontSize: "0.68rem",
            padding: "2px 8px",
          }}
          title={label ? `${label}: Derived from automated static code analysis` : "Derived from automated static code analysis"}
        >
          Static Analysis
        </span>
      );
    }
    if (source === "unavailable") {
      return (
        <span
          className="badge badge-label"
          style={{
            fontSize: "0.68rem",
            padding: "2px 8px",
            opacity: 0.75,
          }}
          title={label ? `${label}: Unavailable` : "Unavailable"}
        >
          Unavailable
        </span>
      );
    }
    return null;
  };

  const renderTriageSourceBadge = (source?: string) => {
    if (!source) return null;
    if (source === "ai_langgraph") {
      return (
        <span
          className="badge badge-open"
          style={{ fontSize: "0.7rem" }}
          title="Triage generated via multi-stage AI reasoning"
        >
          <Sparkles size={10} />
          AI Analysis
        </span>
      );
    }
    if (source === "partial_fallback") {
      return (
        <span
          className="badge badge-warning"
          style={{ fontSize: "0.7rem" }}
          title="Hybrid result combining AI reasoning and static code analysis"
        >
          Hybrid Analysis
        </span>
      );
    }
    if (source === "deterministic_fallback") {
      return (
        <span
          className="badge badge-label"
          style={{ fontSize: "0.7rem" }}
          title="Result generated via automated static code heuristics"
        >
          Static Analysis
        </span>
      );
    }
    return (
      <span className="badge badge-label" style={{ fontSize: "0.7rem" }}>
        {source}
      </span>
    );
  };

  const renderDiffLine = (line: string, idx: number) => {
    let color = "#cbd5e1";
    let bg = "transparent";

    if (line.startsWith("+") && !line.startsWith("+++")) {
      color = "#6ee7b7";
      bg = "rgba(16, 185, 129, 0.14)";
    } else if (line.startsWith("-") && !line.startsWith("---")) {
      color = "#fca5a5";
      bg = "rgba(239, 68, 68, 0.14)";
    } else if (line.startsWith("@@")) {
      color = "#93c5fd";
      bg = "rgba(59, 130, 246, 0.12)";
    } else if (line.startsWith("---") || line.startsWith("+++")) {
      color = "#c084fc";
      bg = "rgba(168, 85, 247, 0.12)";
    }

    return (
      <div
        key={idx}
        style={{
          padding: "2px 8px",
          backgroundColor: bg,
          color: color,
          fontFamily: "var(--font-mono)",
          fontSize: "0.8rem",
          whiteSpace: "pre-wrap",
          wordBreak: "break-all",
          lineHeight: 1.5,
        }}
      >
        {line}
      </div>
    );
  };

  return (
    <div>
      {/* Top Header & Navigation Bar */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          marginBottom: "1.25rem",
          flexWrap: "wrap",
          gap: "0.75rem",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "0.6rem", flexWrap: "wrap" }}>
          <button
            className="btn btn-secondary btn-sm"
            onClick={onBack}
            style={{ gap: "0.4rem" }}
          >
            <ArrowLeft size={14} />
            <span>All Repositories</span>
          </button>

          {repositories.length > 1 && onSelectRepository && (
            <select
              className="form-select"
              style={{ width: "auto", minWidth: "200px", borderRadius: "var(--radius-full)", padding: "0.36rem 0.9rem", background: "#FFFFFF" }}
              value={repository.id}
              onChange={(e) => {
                const found = repositories.find((r) => r.id === Number(e.target.value));
                if (found) onSelectRepository(found);
              }}
              aria-label="Switch repository"
            >
              {repositories.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.full_name}
                </option>
              ))}
            </select>
          )}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "0.6rem" }}>
          {/* View Mode Toggle: 3-Panel Workspace vs Full Table */}
          <div
            style={{
              display: "flex",
              alignItems: "center",
              backgroundColor: "#FFFFFF",
              borderRadius: "var(--radius-full)",
              padding: "3px",
              border: "1px solid var(--border-subtle)",
            }}
          >
            <button
              onClick={() => setViewMode("workspace")}
              style={{
                padding: "4px 10px",
                border: "none",
                background: viewMode === "workspace" ? "var(--dark-pill)" : "transparent",
                color: viewMode === "workspace" ? "#ffffff" : "var(--text-secondary)",
                borderRadius: "var(--radius-full)",
                cursor: "pointer",
                fontSize: "0.75rem",
                fontWeight: 600,
                display: "inline-flex",
                alignItems: "center",
                gap: "0.3rem",
              }}
              title="3-Panel Developer Workspace"
            >
              <Columns size={13} />
              <span>Workspace</span>
            </button>

            <button
              onClick={() => setViewMode("table")}
              style={{
                padding: "4px 10px",
                border: "none",
                background: viewMode === "table" ? "var(--dark-pill)" : "transparent",
                color: viewMode === "table" ? "#ffffff" : "var(--text-secondary)",
                borderRadius: "var(--radius-full)",
                cursor: "pointer",
                fontSize: "0.75rem",
                fontWeight: 600,
                display: "inline-flex",
                alignItems: "center",
                gap: "0.3rem",
              }}
              title="Full Data Table View"
            >
              <LayoutGrid size={13} />
              <span>Table</span>
            </button>
          </div>

          {onSyncRepo && (
            <button
              className="btn btn-secondary btn-sm"
              onClick={onSyncRepo}
              title="Sync latest GitHub metadata, issues & PRs"
            >
              <RefreshCw size={13} />
              <span>Sync</span>
            </button>
          )}

          <a
            href={repository.html_url}
            target="_blank"
            rel="noreferrer"
            className="btn btn-secondary btn-sm"
            style={{ textDecoration: "none" }}
          >
            <span>GitHub</span>
            <ExternalLink size={13} />
          </a>
        </div>
      </div>

      {/* Repository Command Header Card */}
      <div
        className="card"
        style={{
          padding: "1.25rem 1.5rem",
          marginBottom: "1.25rem",
          border: "1px solid var(--border-color)",
          boxShadow: "var(--shadow-md)",
          position: "relative",
          overflow: "hidden",
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "flex-start",
            justifyContent: "space-between",
            flexWrap: "wrap",
            gap: "1rem",
          }}
        >
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
              <h1 style={{ fontSize: "1.4rem", fontWeight: 800, letterSpacing: "-0.025em" }}>
                {repository.full_name}
              </h1>

              {repository.language && (
                <span className="badge badge-amber">
                  {repository.language}
                </span>
              )}

              <span style={{ display: "inline-flex", alignItems: "center", gap: "0.3rem", fontSize: "0.8rem", color: "var(--text-secondary)" }}>
                <Star size={13} color="#E19B38" fill="#E19B38" />
                {repository.stargazers_count.toLocaleString()}
              </span>

              <span style={{ display: "inline-flex", alignItems: "center", gap: "0.3rem", fontSize: "0.8rem", color: "var(--text-secondary)" }}>
                <GitFork size={13} color="var(--text-muted)" />
                {repository.forks_count.toLocaleString()}
              </span>
            </div>

            {repository.description && (
              <p
                style={{
                  color: "var(--text-secondary)",
                  fontSize: "0.85rem",
                  marginTop: "0.35rem",
                  maxWidth: "780px",
                  lineHeight: 1.5,
                }}
              >
                {repository.description}
              </p>
            )}
          </div>

          {/* AI Batch Action */}
          <div style={{ display: "flex", alignItems: "center", gap: "0.75rem" }}>
            <button
              className="btn btn-primary btn-sm"
              onClick={handleBatchTriage}
              disabled={triagingAll || issuesData.total === 0}
            >
              {triagingAll ? (
                <>
                  <Loader2 size={13} style={{ animation: "spin 1s linear infinite" }} />
                  <span>Diagnosing...</span>
                </>
              ) : (
                <>
                  <Sparkles size={14} />
                  <span>Batch AI Triage</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Real Data Telemetry Strip */}
        <div
          style={{
            marginTop: "1rem",
            paddingTop: "0.85rem",
            borderTop: "1px solid var(--border-subtle)",
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))",
            gap: "1.25rem",
            alignItems: "center",
          }}
        >
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.725rem", color: "var(--text-secondary)", marginBottom: "0.35rem" }}>
              <span>State Distribution</span>
              <span style={{ fontFamily: "var(--font-mono)" }}>
                {issuesData.total > 0 ? `${openPercent}% Open` : "No issues"}
              </span>
            </div>
            <div
              style={{
                width: "100%",
                height: "6px",
                borderRadius: "3px",
                backgroundColor: "rgba(239, 68, 68, 0.3)",
                overflow: "hidden",
                display: "flex",
              }}
            >
              <div
                style={{
                  width: `${openPercent}%`,
                  height: "100%",
                  backgroundColor: "#10b981",
                  transition: "width 0.3s ease",
                }}
              />
            </div>
          </div>

          <div style={{ display: "flex", gap: "1.25rem", fontSize: "0.775rem", color: "var(--text-secondary)" }}>
            <div>
              <span style={{ color: "var(--text-muted)", fontSize: "0.7rem", display: "block" }}>ISSUES IMPORTED</span>
              <strong style={{ fontSize: "0.95rem", color: "var(--text-primary)", fontFamily: "var(--font-mono)" }}>
                {issuesData.total}
              </strong>
              <span style={{ fontSize: "0.675rem", color: "var(--text-muted)", display: "block", marginTop: "1px" }}>
                {openCount} open · {closedCount} closed
              </span>
            </div>

            <div>
              <span style={{ color: "var(--text-muted)", fontSize: "0.7rem", display: "block" }}>PRS IMPORTED</span>
              <strong style={{ fontSize: "0.95rem", color: "var(--text-primary)", fontFamily: "var(--font-mono)" }}>
                {prCount !== null ? prCount : (repository.stored_prs_count ?? "—")}
              </strong>
              {repository.stored_open_prs_count !== undefined && repository.stored_prs_count !== undefined && repository.stored_prs_count > 0 && (
                <span style={{ fontSize: "0.675rem", color: "var(--text-muted)", display: "block", marginTop: "1px" }}>
                  {repository.stored_open_prs_count} open · {repository.stored_merged_prs_count ?? 0} merged
                </span>
              )}
            </div>

            <div>
              <span style={{ color: "var(--text-muted)", fontSize: "0.7rem", display: "block" }}>LABELS IDENTIFIED</span>
              <strong style={{ fontSize: "0.95rem", color: "var(--text-primary)", fontFamily: "var(--font-mono)" }}>
                {labels.length}
              </strong>
            </div>
          </div>
        </div>
      </div>

      {/* Triage feedback message */}
      {triageMessage && (
        <div className="alert alert-success">
          <Sparkles size={16} style={{ flexShrink: 0, marginTop: "2px" }} />
          <div>{triageMessage}</div>
        </div>
      )}

      {/* Error alert */}
      {error && (
        <div className="alert alert-danger">
          <AlertCircle size={16} style={{ flexShrink: 0, marginTop: "2px" }} />
          <div>{error}</div>
        </div>
      )}

      {/* View Tabs: Issues vs Pull Requests */}
      <div className="tabs-nav">
        <button
          className={`tab-btn ${activeTab === "issues" ? "active" : ""}`}
          onClick={() => {
            setActiveTab("issues");
            onTabChange?.("issues");
          }}
        >
          <CircleDot size={16} />
          <span>Issues &amp; AI Triage</span>
          <span
            className="badge badge-label"
            style={{
              marginLeft: "0.25rem",
              fontSize: "0.7rem",
              backgroundColor: activeTab === "issues" ? "rgba(255, 255, 255, 0.2)" : "#FAF6F4",
              color: activeTab === "issues" ? "#FFFFFF" : "var(--text-secondary)",
            }}
          >
            {issuesData.total}
          </span>
        </button>

        <button
          className={`tab-btn ${activeTab === "pulls" ? "active" : ""}`}
          onClick={() => {
            setActiveTab("pulls");
            onTabChange?.("pulls");
          }}
        >
          <GitPullRequest size={16} />
          <span>Pull Requests &amp; Diffs</span>
          {prCount !== null && (
            <span
              className="badge badge-label"
              style={{
                marginLeft: "0.25rem",
                fontSize: "0.7rem",
                backgroundColor: activeTab === "pulls" ? "rgba(255, 255, 255, 0.2)" : "#FAF6F4",
                color: activeTab === "pulls" ? "#FFFFFF" : "var(--text-secondary)",
              }}
            >
              {prCount}
            </span>
          )}
        </button>
      </div>

      {/* If Pull Requests tab is active, render PullRequestExplorer */}
      {activeTab === "pulls" && (
        <Suspense
          fallback={
            <div className="card" style={{ display: "flex", alignItems: "center", justifyContent: "center", padding: "3rem", gap: "0.75rem" }}>
              <div className="spinner" />
              <span style={{ color: "var(--text-secondary)", fontSize: "0.9rem" }}>Loading pull requests...</span>
            </div>
          }
        >
          <PullRequestExplorer
            repository={repository}
            onSyncRepo={onSyncRepo}
            onSelectIssue={onSelectIssue}
          />
        </Suspense>
      )}

      {/* If Issues tab is active: */}
      {activeTab === "issues" && (
        <>
          {/* ====================================================================
              MODE 1: 3-PANEL STRUCTURED DEVELOPER WORKSPACE (Centerpiece)
              ==================================================================== */}
          {viewMode === "workspace" ? (
            <div className="workspace-3panel-container">
              {/* LEFT PANEL: REPOSITORY EXPLORER */}
              <div className="workspace-panel-left">
                <div className="workspace-panel-header">
                  <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
                    <span style={{ fontSize: "0.8rem", fontWeight: 700, color: "var(--text-primary)" }}>
                      Issues Explorer
                    </span>
                    <span className="badge badge-label" style={{ fontSize: "0.65rem" }}>
                      {issuesData.total}
                    </span>
                  </div>

                  {hasActiveFilters && (
                    <button
                      onClick={handleResetFilters}
                      style={{
                        background: "none",
                        border: "none",
                        color: "#818cf8",
                        fontSize: "0.725rem",
                        cursor: "pointer",
                      }}
                    >
                      Clear
                    </button>
                  )}
                </div>

                {/* Left Panel Search & Status Filters */}
                <div style={{ padding: "0.6rem 0.75rem", borderBottom: "1px solid var(--border-subtle)", display: "flex", gap: "0.4rem" }}>
                  <div style={{ position: "relative", flex: 1 }}>
                    <input
                      type="text"
                      className="form-input"
                      style={{
                        paddingLeft: "1.9rem",
                        paddingRight: titleSearch ? "1.5rem" : "0.5rem",
                        fontSize: "0.775rem",
                        height: "32px",
                      }}
                      placeholder="Filter issues..."
                      value={titleSearch}
                      onChange={(e) => {
                        setTitleSearch(e.target.value);
                        setPage(1);
                      }}
                    />
                    <Search
                      size={12}
                      style={{
                        position: "absolute",
                        left: "0.65rem",
                        top: "50%",
                        transform: "translateY(-50%)",
                        color: "var(--text-muted)",
                      }}
                    />
                    {titleSearch && (
                      <button
                        onClick={() => setTitleSearch("")}
                        style={{
                          position: "absolute",
                          right: "0.4rem",
                          top: "50%",
                          transform: "translateY(-50%)",
                          background: "none",
                          border: "none",
                          color: "var(--text-muted)",
                          cursor: "pointer",
                        }}
                      >
                        <X size={12} />
                      </button>
                    )}
                  </div>

                  <select
                    className="form-select"
                    style={{ width: "auto", fontSize: "0.75rem", height: "32px", paddingRight: "1.8rem" }}
                    value={statusFilter}
                    onChange={(e) => {
                      setStatusFilter(e.target.value);
                      setPage(1);
                    }}
                  >
                    <option value="all">All</option>
                    <option value="open">Open</option>
                    <option value="closed">Closed</option>
                  </select>
                </div>

                {/* Left Panel Issue Items List */}
                <div style={{ flex: 1, overflowY: "auto", scrollbarWidth: "thin" }}>
                  {loading && (
                    <div style={{ padding: "2rem 1rem", textAlign: "center" }}>
                      <div className="spinner spinner-sm" style={{ margin: "0 auto 0.5rem auto" }} />
                      <span style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>Loading issues...</span>
                    </div>
                  )}

                  {!loading && issuesData.items.length === 0 && (
                    <div style={{ padding: "2rem 1rem", textAlign: "center", color: "var(--text-muted)", fontSize: "0.8rem" }}>
                      No issues found.
                    </div>
                  )}

                  {!loading &&
                    issuesData.items.map((issue) => {
                      const isSelected = selectedIssueItem?.id === issue.id;
                      const isOpen = issue.state.toLowerCase() === "open";

                      return (
                        <div
                          key={issue.id}
                          className={`workspace-issue-item ${isSelected ? "active" : ""}`}
                          onClick={() => setSelectedIssueItem(issue)}
                        >
                          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "0.4rem", marginBottom: "0.25rem" }}>
                            <span
                              style={{
                                fontFamily: "var(--font-mono)",
                                fontSize: "0.75rem",
                                color: isSelected ? "var(--accent-primary-hover)" : "var(--text-muted)",
                                fontWeight: 700,
                              }}
                            >
                              #{issue.issue_number}
                            </span>
                            <span
                              className={`badge ${isOpen ? "badge-open" : "badge-closed"}`}
                              style={{ fontSize: "0.65rem", padding: "1px 6px" }}
                            >
                              {issue.state.toUpperCase()}
                            </span>
                          </div>

                          <div
                            style={{
                              fontSize: "0.84rem",
                              fontWeight: isSelected ? 700 : 500,
                              color: "var(--text-primary)",
                              lineHeight: 1.38,
                              marginBottom: "0.35rem",
                              display: "-webkit-box",
                              WebkitLineClamp: 2,
                              WebkitBoxOrient: "vertical",
                              overflow: "hidden",
                            }}
                          >
                            {issue.title}
                          </div>

                          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", fontSize: "0.725rem", color: "var(--text-muted)" }}>
                            <span style={{ maxWidth: "120px", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                              {issue.author || "Unknown"}
                            </span>
                            <span style={{ display: "inline-flex", alignItems: "center", gap: "0.2rem" }}>
                              <MessageSquare size={11} />
                              {issue.comments_count}
                            </span>
                          </div>
                        </div>
                      );
                    })}
                </div>

                {/* Left Panel Pagination Controls */}
                <div
                  style={{
                    padding: "0.65rem 0.85rem",
                    borderTop: "1px solid var(--border-subtle)",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    fontSize: "0.75rem",
                    color: "var(--text-muted)",
                    backgroundColor: "#FAF6F4",
                  }}
                >
                  <span>
                    Pg {issuesData.page}/{issuesData.total_pages}
                  </span>
                  <div style={{ display: "flex", gap: "0.35rem" }}>
                    <button
                      className="btn btn-secondary btn-sm"
                      style={{ padding: "2px 6px", fontSize: "0.7rem" }}
                      disabled={page <= 1}
                      onClick={() => setPage((p) => Math.max(1, p - 1))}
                    >
                      <ChevronLeft size={13} />
                    </button>
                    <button
                      className="btn btn-secondary btn-sm"
                      style={{ padding: "2px 6px", fontSize: "0.7rem" }}
                      disabled={page >= issuesData.total_pages}
                      onClick={() => setPage((p) => Math.min(issuesData.total_pages, p + 1))}
                    >
                      <ChevronRight size={13} />
                    </button>
                  </div>
                </div>
              </div>

              {/* CENTER PANEL: MAIN TECHNICAL ANALYSIS & CONTEXT */}
              <div className="workspace-panel-center">
                <div className="workspace-panel-header">
                  <span style={{ fontSize: "0.8rem", fontWeight: 700, color: "var(--text-primary)" }}>
                    Technical Details & Context
                  </span>

                  {selectedIssueItem && (
                    <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                      <button
                        className="btn btn-ghost btn-sm"
                        style={{ padding: "2px 6px", fontSize: "0.75rem", color: "var(--text-secondary)" }}
                        onClick={() => onSelectIssue(selectedIssueItem)}
                        title="Open Fullscreen Focus Modal"
                      >
                        <Maximize2 size={13} />
                        <span>Fullscreen</span>
                      </button>

                      <a
                        href={selectedIssueItem.html_url}
                        target="_blank"
                        rel="noreferrer"
                        className="btn btn-ghost btn-sm"
                        style={{ padding: "2px 6px", fontSize: "0.75rem", color: "var(--text-secondary)" }}
                        title="View on GitHub"
                      >
                        <ExternalLink size={13} />
                      </a>
                    </div>
                  )}
                </div>

                <div className="workspace-panel-content">
                  {!selectedIssueItem ? (
                    <div style={{ textAlign: "center", padding: "4rem 1.5rem", color: "var(--text-muted)" }}>
                      <CircleDot size={36} style={{ margin: "0 auto 0.75rem auto", opacity: 0.5 }} />
                      <h4 style={{ fontSize: "1rem", color: "var(--text-secondary)", marginBottom: "0.35rem" }}>
                        Select an issue from the explorer
                      </h4>
                      <p style={{ fontSize: "0.825rem", maxWidth: "340px", margin: "0 auto" }}>
                        Click any issue in the left panel to inspect its technical body, root-cause diagnosis, and AI solution.
                      </p>
                    </div>
                  ) : (
                    <div>
                      {/* Issue Header Info */}
                      <div style={{ marginBottom: "1rem" }}>
                        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginBottom: "0.4rem", flexWrap: "wrap" }}>
                          <span
                            className={`badge ${
                              selectedIssueItem.state.toLowerCase() === "open"
                                ? "badge-open"
                                : "badge-closed"
                            }`}
                          >
                            {selectedIssueItem.state.toUpperCase()}
                          </span>
                          <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.825rem", color: "var(--text-muted)" }}>
                            #{selectedIssueItem.issue_number}
                          </span>
                          <span style={{ fontSize: "0.775rem", color: "var(--text-muted)" }}>
                            opened by <strong>{selectedIssueItem.author || "Unknown"}</strong> on {new Date(selectedIssueItem.created_at).toLocaleDateString()}
                          </span>
                        </div>

                        <h2 style={{ fontSize: "1.15rem", fontWeight: 700, color: "var(--text-primary)", lineHeight: 1.4 }}>
                          {selectedIssueItem.title}
                        </h2>

                        {/* Labels */}
                        {selectedIssueItem.labels && selectedIssueItem.labels.length > 0 && (
                          <div style={{ display: "flex", gap: "0.35rem", flexWrap: "wrap", marginTop: "0.5rem" }}>
                            {selectedIssueItem.labels.map((lbl, idx) => {
                              const name = typeof lbl === "string" ? lbl : lbl.name;
                              const color = typeof lbl === "string" ? "4b5563" : lbl.color || "4b5563";
                              return (
                                <span
                                  key={idx}
                                  className="badge badge-label"
                                  style={{
                                    backgroundColor: `#${color}18`,
                                    color: `#${color}`,
                                    borderColor: `#${color}40`,
                                  }}
                                >
                                  {name}
                                </span>
                              );
                            })}
                          </div>
                        )}
                      </div>

                      {/* Evidence-grounded Issue Analysis & Evidence (if diagnosed) */}
                      {inlineAnalysis?.root_cause_hypothesis && (
                        <div
                          className="card"
                          style={{
                            padding: "1rem",
                            backgroundColor: "#FFF7EA",
                            border: "1px solid rgba(225, 155, 56, 0.35)",
                            marginBottom: "1rem",
                          }}
                        >
                          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "0.4rem", flexWrap: "wrap", gap: "0.4rem" }}>
                            <div style={{ display: "flex", alignItems: "center", gap: "0.4rem", flexWrap: "wrap" }}>
                              {inlineAnalysis.field_provenance?.root_cause === "ai_validated" ? (
                                <Lightbulb size={15} color="var(--accent-primary-hover)" />
                              ) : (
                                <Wrench size={14} color="var(--text-secondary)" />
                              )}
                              <strong style={{ fontSize: "0.84rem", color: "var(--text-primary)" }}>
                                Issue Analysis &amp; Evidence
                              </strong>
                              {renderFieldProvenanceBadge(inlineAnalysis.field_provenance?.root_cause, "Root Cause")}
                            </div>
                            <span className="badge badge-amber" style={{ fontSize: "0.68rem", textTransform: "capitalize" }}>
                              {inlineAnalysis.category === "bug"
                                ? "Suspected Cause"
                                : inlineAnalysis.category === "documentation"
                                ? "Doc Clarification"
                                : inlineAnalysis.category === "feature_request"
                                ? "Requirements"
                                : inlineAnalysis.category === "question"
                                ? "Evidence-Backed Answer"
                                : "Optimization"}
                            </span>
                          </div>
                          <p style={{ fontSize: "0.825rem", color: "var(--text-primary)", lineHeight: 1.5 }}>
                            {inlineAnalysis.root_cause_hypothesis}
                          </p>
                        </div>
                      )}

                      {inlineAnalysis?.priority_rationale && (
                        <div style={{ fontSize: "0.75rem", color: "var(--text-secondary)", margin: "-0.4rem 0 0.8rem", display: "flex", alignItems: "center", gap: "0.35rem", flexWrap: "wrap" }}>
                          <span>Priority basis: {inlineAnalysis.priority_rationale}</span>
                          {renderFieldProvenanceBadge(inlineAnalysis.field_provenance?.priority_rationale, "Rationale")}
                        </div>
                      )}

                      {inlineAnalysis?.repository_evidence?.length ? (
                        <div className="card" style={{ padding: "0.75rem 0.9rem", marginBottom: "0.85rem", background: "#FAF6F4" }}>
                          <strong style={{ fontSize: "0.78rem", color: "var(--text-primary)" }}>Indexed source matches</strong>
                          {inlineAnalysis.repository_evidence.slice(0, 2).map((evidence) => (
                            <div key={`${evidence.file_path}-${evidence.start_line}`} style={{ marginTop: "0.45rem" }}>
                              <code style={{ fontSize: "0.72rem", color: "var(--accent-primary-hover)", fontWeight: 600 }}>{evidence.file_path}:L{evidence.start_line}-L{evidence.end_line}</code>
                              <pre className="code-container" style={{ whiteSpace: "pre-wrap", marginTop: "0.25rem", padding: "0.55rem 0.7rem", maxHeight: "120px", overflow: "auto" }}>{evidence.snippet}</pre>
                            </div>
                          ))}
                        </div>
                      ) : null}

                      {inlineAnalysis?.assumptions?.length ? (
                        <div style={{ fontSize: "0.76rem", color: "var(--warning-text)", marginBottom: "0.8rem" }}>
                          Unverified: {inlineAnalysis.assumptions.join(" ")}
                        </div>
                      ) : null}

                      {inlineAnalysis?.repository_index_status && (
                        <div style={{ fontSize: "0.7rem", color: "var(--text-muted)", marginBottom: "0.75rem" }}>
                          Repository source index: {inlineAnalysis.repository_index_status}
                        </div>
                      )}

                      {/* Extracted Stack Trace (if present) */}
                      {inlineAnalysis?.extracted_stack_trace && (
                        <div style={{ marginBottom: "1rem" }}>
                          <div style={{ display: "flex", alignItems: "center", gap: "0.4rem", marginBottom: "0.35rem" }}>
                            <Terminal size={13} color="#f59e0b" />
                            <span style={{ fontSize: "0.725rem", fontWeight: 700, color: "var(--text-muted)", textTransform: "uppercase" }}>
                              Detected Stack Trace
                            </span>
                          </div>
                          <div className="code-container" style={{ padding: "0.6rem 0.85rem", maxHeight: "180px" }}>
                            <pre style={{ margin: 0, color: "#fca5a5", fontSize: "0.775rem" }}>
                              {inlineAnalysis.extracted_stack_trace}
                            </pre>
                          </div>
                        </div>
                      )}

                      {/* Issue Description Body */}
                      <div>
                        <div style={{ fontSize: "0.725rem", fontWeight: 700, color: "var(--text-muted)", textTransform: "uppercase", marginBottom: "0.4rem" }}>
                          Issue Description
                        </div>
                        <div style={{ backgroundColor: "#FAF6F4", borderRadius: "var(--radius-sm)", padding: "0.85rem 1rem", fontSize: "0.825rem", color: "var(--text-primary)", whiteSpace: "pre-wrap", wordBreak: "break-word", lineHeight: 1.6, maxHeight: "300px", overflowY: "auto", border: "1px solid var(--border-subtle)" }}>
                          {selectedIssueItem.body || "No description provided."}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </div>

              {/* RIGHT PANEL: AI INSIGHTS & PROPOSED CODE FIX */}
              <div className="workspace-panel-right">
                <div className="workspace-panel-header">
                  <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
                    <Cpu size={15} color="#818cf8" />
                    <span style={{ fontSize: "0.8rem", fontWeight: 700, color: "var(--text-primary)" }}>
                      Issue Insights & Solution
                    </span>
                  </div>

                  {selectedIssueItem && (
                    <div style={{ display: "flex", alignItems: "center", gap: "0.35rem" }}>
                      <button
                        className="btn btn-secondary btn-sm"
                        style={{ padding: "2px 7px", fontSize: "0.725rem" }}
                        onClick={handleRunInlineDiagnosis}
                        disabled={diagnosingInline || loadingInlineAnalysis}
                        title="Run repository-grounded issue triage"
                      >
                        {diagnosingInline ? (
                          <Loader2 size={12} style={{ animation: "spin 1s linear infinite" }} />
                        ) : (
                          <Sparkles size={12} color="#a78bfa" />
                        )}
                        <span>{inlineAnalysis ? "Re-diagnose" : "Diagnose"}</span>
                      </button>

                      <button
                        className="btn btn-accent btn-sm"
                        style={{ padding: "4px 10px", fontSize: "0.725rem" }}
                        onClick={handleRunInlineDiagnosis}
                        disabled={diagnosingInline || loadingInlineAnalysis}
                        title="Initiate evidence-grounded patch generation"
                      >
                        <Wrench size={12} color="#ffffff" />
                        <span>Patch Solution</span>
                      </button>
                    </div>
                  )}
                </div>

                <div className="workspace-panel-content">
                  {diagnosingInline ? (
                    <div style={{ padding: "1.75rem 1rem", textAlign: "center" }}>
                      <div
                        style={{
                          display: "inline-flex",
                          padding: "0.6rem",
                          borderRadius: "50%",
                          backgroundColor: "var(--accent-soft)",
                          marginBottom: "0.75rem",
                          color: "var(--accent-primary-hover)",
                        }}
                      >
                        <Loader2 size={22} className="spin" />
                      </div>
                      <h4 style={{ fontSize: "0.9rem", fontWeight: 700, color: "var(--text-primary)", marginBottom: "0.25rem" }}>
                        Diagnosing Issue &amp; Synthesizing Solution
                      </h4>
                      <p style={{ fontSize: "0.76rem", color: "var(--text-secondary)", marginBottom: "1.25rem" }}>
                        Running multi-stage analysis grounded in indexed repository evidence.
                      </p>

                      <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem", textAlign: "left" }}>
                        {INLINE_DIAGNOSIS_STAGES.map((stg, idx) => {
                          const isDone = inlineDiagnosisStep > idx;
                          const isCurrent = inlineDiagnosisStep === idx;
                          return (
                            <div
                              key={stg.id}
                              style={{
                                display: "flex",
                                alignItems: "center",
                                gap: "0.65rem",
                                padding: "0.5rem 0.7rem",
                                borderRadius: "var(--radius-sm)",
                                backgroundColor: isCurrent ? "#FFF7EA" : isDone ? "var(--success-bg)" : "#FAF6F4",
                                border: `1px solid ${isCurrent ? "rgba(225, 155, 56, 0.45)" : isDone ? "var(--success-border)" : "var(--border-subtle)"}`,
                                transition: "all 0.3s ease",
                              }}
                            >
                              <div style={{ display: "flex", alignItems: "center", justifyContent: "center", width: "18px", height: "18px", flexShrink: 0 }}>
                                {isDone ? (
                                  <CheckCircle2 size={15} color="var(--success)" />
                                ) : isCurrent ? (
                                  <Loader2 size={13} className="spin" color="var(--accent-primary-hover)" />
                                ) : (
                                  <div style={{ width: "7px", height: "7px", borderRadius: "50%", backgroundColor: "var(--text-muted)", opacity: 0.4 }} />
                                )}
                              </div>
                              <div style={{ flex: 1, minWidth: 0 }}>
                                <div style={{ fontSize: "0.76rem", fontWeight: isCurrent ? 700 : 500, color: isCurrent ? "#9A5F0D" : isDone ? "var(--text-primary)" : "var(--text-muted)" }}>
                                  {stg.label}
                                </div>
                                <div style={{ fontSize: "0.68rem", color: "var(--text-muted)", marginTop: "1px" }}>
                                  {stg.desc}
                                </div>
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  ) : loadingInlineAnalysis ? (
                    <div style={{ textAlign: "center", padding: "3rem 1rem" }}>
                      <div className="spinner spinner-sm" style={{ margin: "0 auto 0.5rem auto" }} />
                      <span style={{ fontSize: "0.775rem", color: "var(--text-muted)" }}>
                        Loading issue triage...
                      </span>
                    </div>
                  ) : !selectedIssueItem ? (
                    <div style={{ textAlign: "center", padding: "3rem 1rem", color: "var(--text-muted)" }}>
                      <Wrench size={32} style={{ margin: "0 auto 0.75rem auto", opacity: 0.5 }} />
                      <span style={{ fontSize: "0.8rem", display: "block" }}>
                        Select an issue to view automated code patches and recommendations.
                      </span>
                    </div>
                  ) : !inlineAnalysis ? (
                    <div className="empty-state" style={{ padding: "2rem 1rem", margin: 0 }}>
                      <Sparkles size={32} className="empty-state-icon" color="#818cf8" />
                      <h4 style={{ fontSize: "0.9rem", color: "var(--text-primary)", marginBottom: "0.25rem" }}>
                        {inlineAnalysisError ? "Triage Could Not Be Loaded" : "No Triage Report Available"}
                      </h4>
                      {inlineAnalysisError && <p role="alert" style={{ fontSize: "0.775rem", color: "#fca5a5" }}>{inlineAnalysisError}</p>}
                      <p style={{ fontSize: "0.775rem", color: "var(--text-secondary)", marginBottom: "1rem" }}>
                        Run repository-grounded triage and diagnosis. Repository files and code changes are shown only when supported by indexed source evidence.
                      </p>
                      <button
                        className="btn btn-primary btn-sm"
                        onClick={handleRunInlineDiagnosis}
                        disabled={diagnosingInline || loadingInlineAnalysis}
                      >
                        {diagnosingInline ? (
                          <>
                            <Loader2 size={13} style={{ animation: "spin 1s linear infinite" }} />
                            <span>Diagnosing...</span>
                          </>
                        ) : (
                          <>
                            <Sparkles size={13} />
                            <span>{inlineAnalysisError ? "Retry Triage" : "Run Triage"}</span>
                          </>
                        )}
                      </button>
                    </div>
                  ) : (
                    <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
                      {/* Priority & Classification Badges */}
                      <div style={{ display: "flex", alignItems: "center", gap: "0.4rem", flexWrap: "wrap" }}>
                        <span className="badge badge-amber" style={{ fontSize: "0.725rem", textTransform: "capitalize" }}>
                          {(inlineAnalysis.field_provenance?.category === "ai_validated" || (!inlineAnalysis.field_provenance?.category && inlineAnalysis.triage_source === "ai_langgraph")) && (
                            <Sparkles size={11} style={{ marginRight: "0.2rem", verticalAlign: "middle" }} />
                          )}
                          {inlineAnalysis.category.replace("_", " ")}
                        </span>
                        {renderFieldProvenanceBadge(inlineAnalysis.field_provenance?.category, "Category")}

                        <span
                          className="badge"
                          style={{ ...getPriorityStyle(inlineAnalysis.priority), fontSize: "0.725rem" }}
                        >
                          {inlineAnalysis.priority}
                        </span>
                        {renderFieldProvenanceBadge(inlineAnalysis.field_provenance?.priority, "Priority")}

                        {renderTriageSourceBadge(inlineAnalysis.triage_source)}

                        {inlineAnalysis.stack_trace_detected && (
                          <span className="badge badge-open" style={{ fontSize: "0.675rem" }}>
                            Stack Trace
                          </span>
                        )}
                      </div>

                      {/* Provenance Metadata */}
                      {(inlineAnalysis.llm_provider || inlineAnalysis.fallback_used) && (
                        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", fontSize: "0.72rem", color: "var(--text-muted)", flexWrap: "wrap", marginTop: "-0.3rem" }}>
                          {inlineAnalysis.llm_provider && (
                            <span>Engine: <strong style={{ color: "var(--text-primary)" }}>{formatProviderSummary(inlineAnalysis)}</strong></span>
                          )}
                          {(() => {
                            const fallbackBadge = getFallbackBadgeInfo(inlineAnalysis);
                            if (!fallbackBadge) return null;
                            return (
                              <span
                                className="badge badge-warning"
                                style={{ fontSize: "0.65rem" }}
                                title={fallbackBadge.title}
                              >
                                {fallbackBadge.label}
                              </span>
                            );
                          })()}
                          {getArtifactProviderBadges(inlineAnalysis).map((item) => (
                            <span
                              key={item.key}
                              className="badge badge-label"
                              style={{ fontSize: "0.65rem" }}
                              title={`${item.label} generated by ${item.provider}`}
                            >
                              {item.label}: {item.provider}
                            </span>
                          ))}
                        </div>
                      )}

                      {/* Actionable Recommendations */}
                      {inlineAnalysis.recommendations && inlineAnalysis.recommendations.length > 0 && (
                        <div>
                          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "0.35rem", flexWrap: "wrap", gap: "0.35rem" }}>
                            <span style={{ fontSize: "0.7rem", fontWeight: 700, color: "var(--text-muted)", textTransform: "uppercase" }}>
                              Recommendations ({inlineAnalysis.recommendations.length})
                            </span>
                            {renderFieldProvenanceBadge(inlineAnalysis.field_provenance?.recommended_solution, "Recommendations")}
                          </div>
                          <div style={{ display: "flex", flexDirection: "column", gap: "0.4rem" }}>
                            {inlineAnalysis.recommendations.map((rec, i) => (
                              <div
                                key={i}
                                className="card"
                                style={{
                                  padding: "0.6rem 0.75rem",
                                  fontSize: "0.775rem",
                                  display: "flex",
                                  gap: "0.5rem",
                                  alignItems: "flex-start",
                                }}
                              >
                                <div
                                  style={{
                                    width: "6px",
                                    height: "6px",
                                    borderRadius: "50%",
                                    backgroundColor:
                                      rec.severity === "critical"
                                        ? "#ef4444"
                                        : rec.severity === "warning"
                                        ? "#f59e0b"
                                        : "#38bdf8",
                                    marginTop: "5px",
                                    flexShrink: 0,
                                  }}
                                />
                                <div>
                                  <strong style={{ color: "var(--text-primary)" }}>{rec.action_title}</strong>
                                  <p style={{ color: "var(--text-secondary)", marginTop: "1px" }}>{rec.rationale}</p>
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Target File (if identified) */}
                      {inlineAnalysis.fix_target_file && (
                        <div style={{ display: "flex", alignItems: "center", gap: "0.35rem", padding: "0.55rem 0.75rem", backgroundColor: "#FAF6F4", border: "1px solid var(--border-subtle)", borderRadius: "var(--radius-sm)", fontSize: "0.76rem", flexWrap: "wrap" }}>
                          <FileCode size={13} color="var(--accent-primary-hover)" />
                          <span style={{ color: "var(--text-muted)" }}>
                            {inlineAnalysis.fix_target_file.includes(",") ? "Target Files:" : "Target File:"}
                          </span>
                          {inlineAnalysis.fix_target_file.split(",").map((f) => (
                            <code key={f.trim()} style={{ color: "var(--text-primary)", fontWeight: 600 }}>
                              {f.trim()}
                            </code>
                          ))}
                        </div>
                      )}

                      {/* Solution Summary & Design Rationale */}
                      {(inlineAnalysis.solution_summary || inlineAnalysis.patch_explanation) && (
                        <div
                          className="card"
                          style={{
                            padding: "0.75rem 0.9rem",
                            backgroundColor: "var(--success-bg)",
                            border: "1px solid var(--success-border)",
                            fontSize: "0.76rem",
                          }}
                        >
                          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "0.25rem", flexWrap: "wrap", gap: "0.35rem" }}>
                            <span style={{ fontSize: "0.7rem", fontWeight: 700, color: "var(--success-text)", textTransform: "uppercase" }}>
                              Solution Rationale &amp; Design
                            </span>
                            {renderFieldProvenanceBadge(inlineAnalysis.field_provenance?.recommended_solution, "Solution")}
                          </div>
                          <p style={{ color: "var(--text-primary)", lineHeight: 1.45, whiteSpace: "pre-wrap", margin: 0 }}>
                            {inlineAnalysis.solution_summary || inlineAnalysis.patch_explanation}
                          </p>
                        </div>
                      )}

                      {/* Implementation Steps (if available) */}
                      {inlineAnalysis.implementation_steps && inlineAnalysis.implementation_steps.length > 0 && (
                        <div>
                          <span style={{ fontSize: "0.7rem", fontWeight: 700, color: "var(--text-muted)", textTransform: "uppercase", display: "block", marginBottom: "0.35rem" }}>
                            Implementation Steps
                          </span>
                          <div style={{ display: "flex", flexDirection: "column", gap: "0.35rem" }}>
                            {inlineAnalysis.implementation_steps.map((step, idx) => (
                              <div key={idx} style={{ display: "flex", alignItems: "flex-start", gap: "0.45rem", fontSize: "0.76rem", color: "var(--text-primary)" }}>
                                <span style={{ width: "18px", height: "18px", borderRadius: "50%", backgroundColor: "var(--accent-soft)", color: "#9A5F0D", display: "inline-flex", alignItems: "center", justifyContent: "center", fontSize: "0.65rem", fontWeight: 700, flexShrink: 0, marginTop: "1px" }}>
                                  {idx + 1}
                                </span>
                                <span>{step}</span>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Proposed Code Solution Patch */}
                      {inlineAnalysis.proposed_code_patch ? (
                        <div>
                          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "0.35rem", flexWrap: "wrap", gap: "0.35rem" }}>
                            <div style={{ display: "flex", alignItems: "center", gap: "0.35rem" }}>
                              <Code2 size={13} color="#818cf8" />
                              <span style={{ fontSize: "0.7rem", fontWeight: 700, color: "var(--text-muted)", textTransform: "uppercase" }}>
                                Proposed Code Patch
                              </span>
                            </div>
                            {renderFieldProvenanceBadge(inlineAnalysis.field_provenance?.recommended_solution, "Patch")}

                            <button
                              className="btn btn-secondary btn-sm"
                              onClick={() => handleCopy(inlineAnalysis.proposed_code_patch!, "patch")}
                              style={{ padding: "2px 6px", fontSize: "0.7rem" }}
                            >
                              {copiedPatch ? <Check size={11} color="#34d399" /> : <Copy size={11} />}
                              <span>{copiedPatch ? "Copied" : "Copy"}</span>
                            </button>
                          </div>

                          <div className="code-container" style={{ maxHeight: "200px" }}>
                            {inlineAnalysis.proposed_code_patch.split("\n").map((line, idx) =>
                              renderDiffLine(line, idx)
                            )}
                          </div>
                        </div>
                      ) : (
                        <div
                          className="card"
                          style={{
                            padding: "0.75rem",
                            backgroundColor: "rgba(255, 255, 255, 0.02)",
                            border: "1px dashed rgba(99, 102, 241, 0.3)",
                            borderRadius: "var(--radius-sm)",
                            textAlign: "center",
                          }}
                        >
                          <div style={{ display: "flex", alignItems: "center", justifyContent: "center", gap: "0.35rem", marginBottom: "0.25rem" }}>
                            <Wrench size={13} color="#a5b4fc" />
                            <strong style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>
                              No Verified Patch Generated
                            </strong>
                          </div>
                          <p style={{ fontSize: "0.725rem", color: "var(--text-muted)", margin: "0 0 0.5rem 0", lineHeight: 1.4 }}>
                            {inlineAnalysis.patch_explanation || "Click below to investigate repository source code and synthesize a verified code patch."}
                          </p>
                          <button
                            className="btn btn-accent btn-sm"
                            onClick={handleRunInlineDiagnosis}
                            disabled={diagnosingInline || loadingInlineAnalysis}
                            style={{ fontSize: "0.74rem", padding: "4px 12px" }}
                          >
                            <Sparkles size={12} />
                            <span>Patch Solution</span>
                          </button>
                        </div>
                      )}

                      {/* Automated Regression Test */}
                      {inlineAnalysis.verification_test_code && (
                        <div>
                          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "0.35rem" }}>
                            <div style={{ display: "flex", alignItems: "center", gap: "0.35rem" }}>
                              <CheckCircle2 size={13} color="#34d399" />
                              <span style={{ fontSize: "0.7rem", fontWeight: 700, color: "var(--text-muted)", textTransform: "uppercase" }}>
                                Verification Test
                              </span>
                            </div>

                            <button
                              className="btn btn-secondary btn-sm"
                              onClick={() => handleCopy(inlineAnalysis.verification_test_code!, "test")}
                              style={{ padding: "2px 6px", fontSize: "0.7rem" }}
                            >
                              {copiedTest ? <Check size={11} color="#34d399" /> : <Copy size={11} />}
                              <span>{copiedTest ? "Copied" : "Copy"}</span>
                            </button>
                          </div>

                          <div className="code-container" style={{ padding: "0.5rem 0.75rem", maxHeight: "160px" }}>
                            <pre style={{ margin: 0, color: "#93c5fd", fontSize: "0.75rem" }}>
                              {inlineAnalysis.verification_test_code}
                            </pre>
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            </div>
          ) : (
            /* ====================================================================
               MODE 2: FULL DATA TABLE VIEW
               ==================================================================== */
            <>
              {/* Filter and Search Bar */}
              <div
                className="card"
                style={{
                  marginBottom: "1.25rem",
                  padding: "0.875rem 1.25rem",
                  display: "flex",
                  flexWrap: "wrap",
                  alignItems: "center",
                  gap: "1rem",
                  justifyContent: "space-between",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: "0.75rem", flexWrap: "wrap", flex: 1 }}>
                  {/* Title Search */}
                  <div style={{ position: "relative", minWidth: "220px", flex: 1, maxWidth: "340px" }}>
                    <input
                      type="text"
                      className="form-input"
                      style={{ paddingLeft: "2.25rem", paddingRight: titleSearch ? "2rem" : "0.75rem" }}
                      placeholder="Filter issues by title keywords..."
                      value={titleSearch}
                      onChange={(e) => {
                        setTitleSearch(e.target.value);
                        setPage(1);
                      }}
                    />
                    <Search
                      size={14}
                      style={{
                        position: "absolute",
                        left: "0.85rem",
                        top: "50%",
                        transform: "translateY(-50%)",
                        color: "var(--text-muted)",
                      }}
                    />
                    {titleSearch && (
                      <button
                        onClick={() => setTitleSearch("")}
                        style={{
                          position: "absolute",
                          right: "0.5rem",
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

                  {/* Status Filter */}
                  <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
                    <Filter size={14} color="var(--text-muted)" />
                    <select
                      className="form-select"
                      style={{ width: "auto", minWidth: "130px" }}
                      value={statusFilter}
                      onChange={(e) => {
                        setStatusFilter(e.target.value);
                        setPage(1);
                      }}
                    >
                      <option value="all">All States</option>
                      <option value="open">Open Only</option>
                      <option value="closed">Closed Only</option>
                    </select>
                  </div>

                  {/* Label Filter */}
                  <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
                    <Tag size={14} color="var(--text-muted)" />
                    <select
                      className="form-select"
                      style={{ width: "auto", maxWidth: "200px" }}
                      value={selectedLabel}
                      onChange={(e) => {
                        setSelectedLabel(e.target.value);
                        setPage(1);
                      }}
                    >
                      <option value="all">All Labels ({labels.length})</option>
                      {labels.map((l) => (
                        <option key={l} value={l}>
                          {l}
                        </option>
                      ))}
                    </select>
                  </div>

                  {hasActiveFilters && (
                    <button
                      className="btn btn-secondary btn-sm"
                      onClick={handleResetFilters}
                      style={{ fontSize: "0.75rem", padding: "0.3rem 0.6rem" }}
                    >
                      Clear Filters
                    </button>
                  )}
                </div>

                {/* Page size selector */}
                <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                  <span style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>Per page:</span>
                  <select
                    className="form-select"
                    style={{ width: "auto" }}
                    value={perPage}
                    onChange={(e) => {
                      setPerPage(Number(e.target.value));
                      setPage(1);
                    }}
                  >
                    <option value={10}>10</option>
                    <option value={20}>20</option>
                    <option value={50}>50</option>
                  </select>
                </div>
              </div>

              {/* Loading Skeletons */}
              {loading && (
                <div className="card" style={{ padding: "1.5rem" }}>
                  {[1, 2, 3, 4, 5].map((n) => (
                    <div
                      key={n}
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: "1rem",
                        padding: "0.85rem 0",
                        borderBottom: n < 5 ? "1px solid var(--border-subtle)" : "none",
                      }}
                    >
                      <div className="skeleton" style={{ width: "40px", height: "16px" }} />
                      <div style={{ flex: 1 }}>
                        <div className="skeleton" style={{ width: "65%", height: "16px", marginBottom: "6px" }} />
                        <div className="skeleton" style={{ width: "35%", height: "12px" }} />
                      </div>
                      <div className="skeleton" style={{ width: "70px", height: "22px" }} />
                      <div className="skeleton" style={{ width: "90px", height: "14px" }} />
                    </div>
                  ))}
                </div>
              )}

              {/* Empty State */}
              {!loading && issuesData.items.length === 0 && (
                <div className="empty-state">
                  <Filter size={40} className="empty-state-icon" />
                  <h3 className="empty-state-title">No Issues Found</h3>
                  <p className="empty-state-desc">
                    {hasActiveFilters
                      ? "No issues match your current query or label filters. Try resetting the filters."
                      : "This repository has no stored issues yet. Trigger a sync to pull issues from GitHub."}
                  </p>
                  {hasActiveFilters && (
                    <button className="btn btn-primary btn-sm" onClick={handleResetFilters}>
                      Reset All Filters
                    </button>
                  )}
                </div>
              )}

              {/* Issues Data Table */}
              {!loading && issuesData.items.length > 0 && (
                <div className="data-table-wrapper">
                  <div style={{ overflowX: "auto" }}>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th style={{ width: "80px" }}>#</th>
                          <th>Title & Labels</th>
                          <th style={{ width: "110px" }}>Status</th>
                          <th style={{ width: "140px" }}>Author</th>
                          <th style={{ width: "100px", textAlign: "center" }}>Comments</th>
                          <th style={{ width: "120px", textAlign: "right" }}>Created</th>
                        </tr>
                      </thead>
                      <tbody>
                        {issuesData.items.map((issue) => (
                          <tr
                            key={issue.id}
                            className="data-table-row"
                            onClick={() => onSelectIssue(issue)}
                          >
                            <td
                              style={{
                                color: "var(--text-muted)",
                                fontFamily: "var(--font-mono)",
                                fontSize: "0.8125rem",
                              }}
                            >
                              #{issue.issue_number}
                            </td>

                            <td>
                              <div
                                style={{
                                  fontWeight: 600,
                                  color: "var(--text-primary)",
                                  marginBottom: "0.35rem",
                                  lineHeight: 1.4,
                                }}
                              >
                                {issue.title}
                              </div>

                              {/* Labels Chips */}
                              {issue.labels && issue.labels.length > 0 && (
                                <div style={{ display: "flex", gap: "0.35rem", flexWrap: "wrap" }}>
                                  {issue.labels.map((lbl, idx) => {
                                    const name = typeof lbl === "string" ? lbl : lbl.name;
                                    const color = typeof lbl === "string" ? "4b5563" : lbl.color || "4b5563";
                                    return (
                                      <span
                                        key={idx}
                                        className="badge badge-label"
                                        style={{
                                          backgroundColor: `#${color}18`,
                                          color: `#${color}`,
                                          borderColor: `#${color}40`,
                                        }}
                                      >
                                        {name}
                                      </span>
                                    );
                                  })}
                                </div>
                              )}
                            </td>

                            <td>
                              <span
                                className={`badge ${
                                  issue.state.toLowerCase() === "open" ? "badge-open" : "badge-closed"
                                }`}
                              >
                                {issue.state.toUpperCase()}
                              </span>
                            </td>

                            <td style={{ color: "var(--text-secondary)", fontSize: "0.8125rem" }}>
                              {issue.author || "Unknown"}
                            </td>

                            <td style={{ textAlign: "center", color: "var(--text-muted)", fontSize: "0.8125rem" }}>
                              <span style={{ display: "inline-flex", alignItems: "center", gap: "0.25rem" }}>
                                <MessageSquare size={13} />
                                {issue.comments_count}
                              </span>
                            </td>

                            <td
                              style={{
                                textAlign: "right",
                                color: "var(--text-muted)",
                                fontSize: "0.775rem",
                              }}
                            >
                              {new Date(issue.created_at).toLocaleDateString()}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  {/* Pagination Controls Footer */}
                  <div
                    style={{
                      padding: "0.9rem 1.25rem",
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      borderTop: "1px solid var(--border-subtle)",
                      backgroundColor: "#FAF6F4",
                      flexWrap: "wrap",
                      gap: "1rem",
                    }}
                  >
                    <span style={{ fontSize: "0.8125rem", color: "var(--text-secondary)" }}>
                      Showing {issuesData.items.length > 0 ? (page - 1) * perPage + 1 : 0} to{" "}
                      {Math.min(page * perPage, issuesData.total)} of {issuesData.total} issues
                    </span>

                    <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                      <span style={{ fontSize: "0.8125rem", color: "var(--text-secondary)", marginRight: "0.5rem" }}>
                        Page {issuesData.page} of {issuesData.total_pages}
                      </span>

                      <button
                        className="btn btn-secondary btn-sm"
                        disabled={page <= 1}
                        onClick={() => setPage((prev) => Math.max(1, prev - 1))}
                      >
                        <ChevronLeft size={15} />
                        <span>Prev</span>
                      </button>

                      <button
                        className="btn btn-secondary btn-sm"
                        disabled={page >= issuesData.total_pages}
                        onClick={() => setPage((prev) => Math.min(issuesData.total_pages, prev + 1))}
                      >
                        <span>Next</span>
                        <ChevronRight size={15} />
                      </button>
                    </div>
                  </div>
                </div>
              )}
            </>
          )}
        </>
      )}
    </div>
  );
};
