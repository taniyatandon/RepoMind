import React, { useEffect, useState } from "react";
import {
  apiAnalyzePullRequest,
  apiGetIssueByNumber,
  apiGetPullRequestAnalysis,
  apiGetPullRequestAnalysisStatus,
  apiGetPullRequestChanges,
  apiSyncPullRequestDiffs,
} from "../api";
import {
  CodeDiff,
  Issue,
  PullRequest,
  PullRequestAnalysis,
  PullRequestChanges,
  ResolvedIssueSummary,
} from "../types";
import {
  AlertCircle,
  AlertTriangle,
  Calendar,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Columns,
  Copy,
  ExternalLink,
  FileCode,
  GitCommit,
  GitMerge,
  GitPullRequest,
  Info,
  Lightbulb,
  List,
  Loader2,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Tag,
  User,
  Wrench,
  X,
} from "lucide-react";

interface PullRequestDetailModalProps {
  pr: PullRequest | null;
  onClose: () => void;
  onSelectIssue?: (issue: Issue) => void;
}

interface SplitDiffRow {
  type: "hunk-header" | "row";
  hunkHeader?: string;
  left?: {
    lineNo: number | null;
    content: string;
    type: "normal" | "deletion" | "empty";
  };
  right?: {
    lineNo: number | null;
    content: string;
    type: "normal" | "addition" | "empty";
  };
}

function parseUnifiedDiffToSplit(diffContent: string): SplitDiffRow[] {
  const rows: SplitDiffRow[] = [];
  const lines = diffContent.split("\n");

  let oldLine = 1;
  let newLine = 1;

  let pendingDeletions: { lineNo: number; content: string }[] = [];
  let pendingAdditions: { lineNo: number; content: string }[] = [];

  const flushPending = () => {
    const maxLen = Math.max(pendingDeletions.length, pendingAdditions.length);
    for (let i = 0; i < maxLen; i++) {
      const del = pendingDeletions[i];
      const add = pendingAdditions[i];

      rows.push({
        type: "row",
        left: del
          ? { lineNo: del.lineNo, content: del.content, type: "deletion" }
          : { lineNo: null, content: "", type: "empty" },
        right: add
          ? { lineNo: add.lineNo, content: add.content, type: "addition" }
          : { lineNo: null, content: "", type: "empty" },
      });
    }
    pendingDeletions = [];
    pendingAdditions = [];
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];

    if (line.startsWith("@@")) {
      flushPending();
      const match = line.match(/@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@(.*)/);
      if (match) {
        oldLine = parseInt(match[1], 10);
        newLine = parseInt(match[2], 10);
      }
      rows.push({
        type: "hunk-header",
        hunkHeader: line,
      });
    } else if (line.startsWith("-") && !line.startsWith("---")) {
      pendingDeletions.push({
        lineNo: oldLine++,
        content: line.slice(1),
      });
    } else if (line.startsWith("+") && !line.startsWith("+++")) {
      pendingAdditions.push({
        lineNo: newLine++,
        content: line.slice(1),
      });
    } else if (line.startsWith(" ")) {
      flushPending();
      rows.push({
        type: "row",
        left: {
          lineNo: oldLine++,
          content: line.slice(1),
          type: "normal",
        },
        right: {
          lineNo: newLine++,
          content: line.slice(1),
          type: "normal",
        },
      });
    } else if (line.startsWith("---") || line.startsWith("+++")) {
      continue;
    } else if (line.length > 0) {
      flushPending();
      rows.push({
        type: "row",
        left: {
          lineNo: oldLine++,
          content: line,
          type: "normal",
        },
        right: {
          lineNo: newLine++,
          content: line,
          type: "normal",
        },
      });
    }
  }

  flushPending();
  return rows;
}

export const PullRequestDetailModal: React.FC<PullRequestDetailModalProps> = ({
  pr,
  onClose,
  onSelectIssue,
}) => {
  const [activeTab, setActiveTab] = useState<"diffs" | "ai-review" | "overview" | "commits">("diffs");
  const [diffMode, setDiffMode] = useState<"split" | "unified">("split");
  const [changes, setChanges] = useState<PullRequestChanges | null>(null);
  const [loadingChanges, setLoadingChanges] = useState(false);
  const [syncingChanges, setSyncingChanges] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedLink, setCopiedLink] = useState(false);
  const [expandedFiles, setExpandedFiles] = useState<Record<number, boolean>>({});
  const [openingIssueNum, setOpeningIssueNum] = useState<number | null>(null);

  const [prAnalysis, setPrAnalysis] = useState<PullRequestAnalysis | null>(null);
  const [loadingAnalysis, setLoadingAnalysis] = useState(false);
  const [analyzingPr, setAnalyzingPr] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [highlightedFile, setHighlightedFile] = useState<string | null>(null);
  const activePrIdRef = React.useRef<number | null>(null);

  useEffect(() => {
    activePrIdRef.current = pr?.id ?? null;
    if (!pr) {
      setChanges(null);
      setActiveTab("diffs");
      setError(null);
      setExpandedFiles({});
      setPrAnalysis(null);
      setLoadingAnalysis(false);
      setAnalyzingPr(false);
      setAnalysisError(null);
      setHighlightedFile(null);
      return;
    }

    let isCancelled = false;
    setLoadingChanges(true);
    setError(null);
    setPrAnalysis(null);
    setAnalysisError(null);
    setHighlightedFile(null);

    apiGetPullRequestChanges(pr.id, true)
      .then((data) => {
        if (!isCancelled) {
          setChanges(data);
          const initialExpanded: Record<number, boolean> = {};
          data.files.slice(0, 5).forEach((f) => {
            initialExpanded[f.id] = true;
          });
          setExpandedFiles(initialExpanded);
        }
      })
      .catch((err) => {
        if (!isCancelled) {
          setError(err.message || "Failed to load commits and diffs.");
        }
      })
      .finally(() => {
        if (!isCancelled) setLoadingChanges(false);
      });

    // Strictly read-only fetch for saved AI Diff Review (404 returns null cleanly)
    setLoadingAnalysis(true);
    apiGetPullRequestAnalysis(pr.id)
      .then((saved) => {
        if (!isCancelled) {
          setPrAnalysis(saved);
        }
      })
      .catch((err) => {
        if (!isCancelled) {
          setAnalysisError(err.message || "Failed to load saved AI review.");
        }
      })
      .finally(() => {
        if (!isCancelled) setLoadingAnalysis(false);
      });

    return () => {
      isCancelled = true;
    };
  }, [pr]);

  useEffect(() => {
    if (!pr) return;
    const handleEsc = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", handleEsc);
    return () => window.removeEventListener("keydown", handleEsc);
  }, [pr, onClose]);

  if (!pr) return null;

  const isMerged = pr.is_merged || pr.state.toLowerCase() === "merged";
  const isOpen = pr.state.toLowerCase() === "open";
  const syncStatus = changes?.diff_sync_status ?? null;
  const isDiffSyncIncomplete = syncStatus === "partial" || syncStatus === "failed";
  const isDiffSyncStale = syncStatus === "stale";

  const handleRunAiAnalysis = async (force: boolean = false) => {
    if (!pr || analyzingPr) return;
    const targetPrId = pr.id;
    const shouldRefreshChanges = Boolean(syncStatus && syncStatus !== "complete");
    setAnalyzingPr(true);
    setAnalysisError(null);
    setActiveTab("ai-review");
    try {
      const useBackground = (changes?.total_files_changed ?? 0) > 15;
      const result = await apiAnalyzePullRequest(targetPrId, {
        force,
        background: useBackground,
        autoSync: true,
      });

      if (activePrIdRef.current !== targetPrId) return;

      if ("findings" in result) {
        setPrAnalysis(result);
        if (shouldRefreshChanges) {
          apiGetPullRequestChanges(targetPrId, false)
            .then((fresh) => {
              if (activePrIdRef.current === targetPrId) setChanges(fresh);
            })
            .catch(() => {});
        }
        return;
      }

      // Poll background job until completion or failure
      const started = Date.now();
      while (Date.now() - started < 180000) {
        await new Promise((r) => setTimeout(r, 1500));
        if (activePrIdRef.current !== targetPrId) return;
        const st = await apiGetPullRequestAnalysisStatus(targetPrId);
        if (activePrIdRef.current !== targetPrId) return;
        if (st.status === "completed") {
          const refreshed = await apiGetPullRequestAnalysis(targetPrId);
          if (activePrIdRef.current === targetPrId) {
            setPrAnalysis(refreshed);
            if (shouldRefreshChanges) {
              apiGetPullRequestChanges(targetPrId, false)
                .then((fresh) => {
                  if (activePrIdRef.current === targetPrId) setChanges(fresh);
                })
                .catch(() => {});
            }
          }
          return;
        }
        if (st.status === "failed") {
          throw new Error(st.error_message || st.message || "PR diff analysis failed.");
        }
      }
      throw new Error("Timed out waiting for background PR diff analysis.");
    } catch (err: any) {
      if (activePrIdRef.current === targetPrId) {
        setAnalysisError(err?.message || "Failed to run PR AI diff analysis.");
      }
    } finally {
      if (activePrIdRef.current === targetPrId) {
        setAnalyzingPr(false);
      }
    }
  };

  const handleJumpToDiffFile = (filePath: string) => {
    const targetFile = changes?.files.find(
      (f) => f.filename === filePath || f.filename.endsWith("/" + filePath)
    );
    setActiveTab("diffs");
    if (targetFile) {
      setExpandedFiles((prev) => ({ ...prev, [targetFile.id]: true }));
      setHighlightedFile(targetFile.filename);
      setTimeout(() => {
        const el = document.getElementById(`pr-diff-file-${targetFile.id}`);
        el?.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 60);
    }
  };

  const getSeverityBadgeStyle = (sev: string) => {
    switch (sev.toLowerCase()) {
      case "critical":
        return { bg: "rgba(239, 68, 68, 0.16)", color: "#dc2626", border: "rgba(239, 68, 68, 0.35)" };
      case "high":
        return { bg: "rgba(249, 115, 22, 0.16)", color: "#c2410c", border: "rgba(249, 115, 22, 0.35)" };
      case "medium":
        return { bg: "rgba(217, 119, 6, 0.15)", color: "#9a5f0d", border: "rgba(217, 119, 6, 0.35)" };
      case "low":
        return { bg: "rgba(59, 130, 246, 0.14)", color: "#2563eb", border: "rgba(59, 130, 246, 0.3)" };
      default:
        return { bg: "rgba(107, 114, 128, 0.14)", color: "#4b5563", border: "rgba(107, 114, 128, 0.3)" };
    }
  };

  const handleCopyLink = () => {
    if (pr.html_url) {
      navigator.clipboard.writeText(pr.html_url);
      setCopiedLink(true);
      setTimeout(() => setCopiedLink(false), 2000);
    }
  };

  const handleForceSyncDiffs = async () => {
    setSyncingChanges(true);
    setError(null);
    try {
      const data = await apiSyncPullRequestDiffs(pr.id);
      setChanges(data);
      const initialExpanded: Record<number, boolean> = {};
      data.files.slice(0, 5).forEach((f) => {
        initialExpanded[f.id] = true;
      });
      setExpandedFiles(initialExpanded);
    } catch (err: any) {
      setError(err.message || "Failed to sync diffs from GitHub.");
    } finally {
      setSyncingChanges(false);
    }
  };

  const handleInspectIssue = async (resIssue: ResolvedIssueSummary) => {
    if (!onSelectIssue) return;
    setOpeningIssueNum(resIssue.issue_number);
    try {
      const fullIssue = await apiGetIssueByNumber(pr.repository_id, resIssue.issue_number);
      onClose();
      onSelectIssue(fullIssue);
    } catch (err: any) {
      // If issue not stored locally, navigate to external GitHub issue
      if (resIssue.html_url) {
        window.open(resIssue.html_url, "_blank");
      }
    } finally {
      setOpeningIssueNum(null);
    }
  };

  const toggleFileExpansion = (fileId: number) => {
    setExpandedFiles((prev) => ({
      ...prev,
      [fileId]: !prev[fileId],
    }));
  };

  const renderUnifiedLine = (line: string, idx: number) => {
    let bg = "transparent";
    let color = "#E8DFDB";

    if (line.startsWith("+") && !line.startsWith("+++")) {
      color = "#34d399";
      bg = "rgba(16, 185, 129, 0.15)";
    } else if (line.startsWith("-") && !line.startsWith("---")) {
      color = "#f87171";
      bg = "rgba(239, 68, 68, 0.15)";
    } else if (line.startsWith("@@")) {
      color = "#60a5fa";
      bg = "rgba(59, 130, 246, 0.12)";
    } else if (line.startsWith("---") || line.startsWith("+++")) {
      color = "#a78bfa";
      bg = "rgba(139, 92, 246, 0.1)";
    }

    return (
      <div
        key={idx}
        style={{
          padding: "2px 8px",
          backgroundColor: bg,
          color: color,
          fontFamily: "var(--font-mono)",
          fontSize: "0.82rem",
          whiteSpace: "pre-wrap",
          wordBreak: "break-all",
          lineHeight: 1.5,
        }}
      >
        {line}
      </div>
    );
  };

  const renderSplitDiffTable = (diffContent: string) => {
    const rows = parseUnifiedDiffToSplit(diffContent);

    return (
      <div style={{ overflowX: "auto" }}>
        {/* Split Table Column Headers */}
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            borderBottom: "1px solid var(--border-color)",
            backgroundColor: "rgba(17, 24, 39, 0.75)",
            fontSize: "0.78rem",
            fontWeight: 600,
            textTransform: "uppercase",
            letterSpacing: "0.05em",
          }}
        >
          <div
            style={{
              padding: "6px 12px",
              color: "#f87171",
              borderRight: "1px solid var(--border-color)",
              display: "flex",
              alignItems: "center",
              gap: "0.4rem",
            }}
          >
            <span
              style={{
                width: "8px",
                height: "8px",
                borderRadius: "50%",
                backgroundColor: "#ef4444",
                display: "inline-block",
              }}
            />
            <span>Before Pushing (Original / Base)</span>
          </div>

          <div
            style={{
              padding: "6px 12px",
              color: "#34d399",
              display: "flex",
              alignItems: "center",
              gap: "0.4rem",
            }}
          >
            <span
              style={{
                width: "8px",
                height: "8px",
                borderRadius: "50%",
                backgroundColor: "#10b981",
                display: "inline-block",
              }}
            />
            <span>After Pushing (Modified / PR Changes)</span>
          </div>
        </div>

        {/* Rows */}
        <div style={{ fontFamily: "var(--font-mono)", fontSize: "0.81rem", lineHeight: 1.5 }}>
          {rows.map((row, rIdx) => {
            if (row.type === "hunk-header") {
              return (
                <div
                  key={rIdx}
                  style={{
                    padding: "3px 12px",
                    backgroundColor: "rgba(59, 130, 246, 0.12)",
                    color: "#93c5fd",
                    borderTop: "1px solid rgba(59, 130, 246, 0.2)",
                    borderBottom: "1px solid rgba(59, 130, 246, 0.2)",
                    fontSize: "0.78rem",
                  }}
                >
                  {row.hunkHeader}
                </div>
              );
            }

            const left = row.left;
            const right = row.right;

            const isLeftDel = left?.type === "deletion";
            const isRightAdd = right?.type === "addition";

            return (
              <div
                key={rIdx}
                style={{
                  display: "grid",
                  gridTemplateColumns: "1fr 1fr",
                  borderBottom: "1px solid rgba(255, 255, 255, 0.03)",
                }}
              >
                {/* Left side (Before) */}
                <div
                  style={{
                    display: "flex",
                    backgroundColor: isLeftDel
                      ? "rgba(239, 68, 68, 0.18)"
                      : left?.type === "empty"
                      ? "rgba(0, 0, 0, 0.15)"
                      : "transparent",
                    color: isLeftDel ? "#fca5a5" : "#E8DFDB",
                    borderRight: "1px solid var(--border-color)",
                    overflow: "hidden",
                  }}
                >
                  <div
                    style={{
                      width: "44px",
                      flexShrink: 0,
                      padding: "2px 8px",
                      textAlign: "right",
                      userSelect: "none",
                      color: "var(--text-muted)",
                      backgroundColor: "rgba(0, 0, 0, 0.2)",
                      fontSize: "0.75rem",
                    }}
                  >
                    {left?.lineNo ?? ""}
                  </div>
                  <div
                    style={{
                      width: "20px",
                      flexShrink: 0,
                      textAlign: "center",
                      userSelect: "none",
                      color: isLeftDel ? "#ef4444" : "transparent",
                      fontWeight: 700,
                    }}
                  >
                    {isLeftDel ? "-" : ""}
                  </div>
                  <div
                    style={{
                      padding: "2px 8px",
                      whiteSpace: "pre-wrap",
                      wordBreak: "break-all",
                      flex: 1,
                    }}
                  >
                    {left?.content}
                  </div>
                </div>

                {/* Right side (After) */}
                <div
                  style={{
                    display: "flex",
                    backgroundColor: isRightAdd
                      ? "rgba(16, 185, 129, 0.18)"
                      : right?.type === "empty"
                      ? "rgba(0, 0, 0, 0.15)"
                      : "transparent",
                    color: isRightAdd ? "#6ee7b7" : "#E8DFDB",
                    overflow: "hidden",
                  }}
                >
                  <div
                    style={{
                      width: "44px",
                      flexShrink: 0,
                      padding: "2px 8px",
                      textAlign: "right",
                      userSelect: "none",
                      color: "var(--text-muted)",
                      backgroundColor: "rgba(0, 0, 0, 0.2)",
                      fontSize: "0.75rem",
                    }}
                  >
                    {right?.lineNo ?? ""}
                  </div>
                  <div
                    style={{
                      width: "20px",
                      flexShrink: 0,
                      textAlign: "center",
                      userSelect: "none",
                      color: isRightAdd ? "#10b981" : "transparent",
                      fontWeight: 700,
                    }}
                  >
                    {isRightAdd ? "+" : ""}
                  </div>
                  <div
                    style={{
                      padding: "2px 8px",
                      whiteSpace: "pre-wrap",
                      wordBreak: "break-all",
                      flex: 1,
                    }}
                  >
                    {right?.content}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    );
  };

  const getStatusBadge = (status: string) => {
    switch (status.toLowerCase()) {
      case "added":
        return (
          <span
            className="badge"
            style={{
              backgroundColor: "rgba(16, 185, 129, 0.15)",
              color: "#34d399",
              border: "1px solid rgba(16, 185, 129, 0.3)",
            }}
          >
            ADDED
          </span>
        );
      case "removed":
        return (
          <span
            className="badge"
            style={{
              backgroundColor: "rgba(239, 68, 68, 0.15)",
              color: "#f87171",
              border: "1px solid rgba(239, 68, 68, 0.3)",
            }}
          >
            REMOVED
          </span>
        );
      case "renamed":
        return (
          <span
            className="badge"
            style={{
              backgroundColor: "rgba(245, 158, 11, 0.15)",
              color: "#fbbf24",
              border: "1px solid rgba(245, 158, 11, 0.3)",
            }}
          >
            RENAMED
          </span>
        );
      default:
        return (
          <span
            className="badge"
            style={{
              backgroundColor: "rgba(59, 130, 246, 0.15)",
              color: "#60a5fa",
              border: "1px solid rgba(59, 130, 246, 0.3)",
            }}
          >
            MODIFIED
          </span>
        );
    }
  };

  const resolvedIssues = changes?.resolved_issues || [];

  return (
    <div className="modal-overlay" onClick={onClose} role="dialog" aria-modal="true" aria-label="Pull Request Details and Diffs">
      <div
        className="modal-content"
        onClick={(e) => e.stopPropagation()}
        style={{
          maxWidth: "1060px",
          width: "96%",
          maxHeight: "92vh",
          display: "flex",
          flexDirection: "column",
        }}
      >
        {/* Header */}
        <div
          className="modal-header"
          style={{
            alignItems: "flex-start",
            gap: "1rem",
            flexShrink: 0,
            paddingBottom: "1rem",
            borderBottom: "1px solid var(--border-color)",
          }}
        >
          <div style={{ flex: 1 }}>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: "0.5rem",
                marginBottom: "0.5rem",
                flexWrap: "wrap",
              }}
            >
              {isMerged ? (
                <span className="badge badge-merged">
                  <GitMerge size={13} />
                  <span>MERGED</span>
                </span>
              ) : isOpen ? (
                <span className="badge badge-open">
                  <GitPullRequest size={13} />
                  <span>OPEN</span>
                </span>
              ) : (
                <span className="badge badge-closed">
                  <GitPullRequest size={13} />
                  <span>CLOSED</span>
                </span>
              )}

              <span
                style={{
                  fontFamily: "var(--font-mono)",
                  color: "var(--text-muted)",
                  fontSize: "0.9rem",
                }}
              >
                #{pr.pr_number}
              </span>

              {changes && (
                <span
                  style={{
                    fontSize: "0.8rem",
                    color: "var(--text-secondary)",
                    marginLeft: "0.5rem",
                    display: "inline-flex",
                    alignItems: "center",
                    gap: "0.5rem",
                    flexWrap: "wrap",
                  }}
                >
                  <span>
                    <strong style={{ color: "#34d399" }}>+{changes.total_additions}</strong>{" "}
                    <strong style={{ color: "#f87171" }}>-{changes.total_deletions}</strong> in{" "}
                    {changes.total_files_changed} file{changes.total_files_changed === 1 ? "" : "s"}
                  </span>
                  {syncStatus === "complete" && (
                    <span
                      className="badge"
                      style={{
                        backgroundColor: "var(--success-bg)",
                        color: "var(--success-text)",
                        border: "1px solid var(--success-border)",
                        fontSize: "0.7rem",
                      }}
                      title={
                        changes.diffs_synced_at
                          ? `Last synced: ${new Date(changes.diffs_synced_at).toLocaleString()}`
                          : "Diffs synchronized"
                      }
                    >
                      Synced
                    </span>
                  )}
                  {isDiffSyncStale && (
                    <span
                      className="badge"
                      style={{
                        backgroundColor: "var(--warning-bg)",
                        color: "var(--warning-text)",
                        border: "1px solid var(--warning-border)",
                        fontSize: "0.7rem",
                      }}
                    >
                      Stale diffs
                    </span>
                  )}
                  {syncStatus === "partial" && (
                    <span
                      className="badge"
                      style={{
                        backgroundColor: "var(--warning-bg)",
                        color: "var(--warning-text)",
                        border: "1px solid var(--warning-border)",
                        fontSize: "0.7rem",
                      }}
                    >
                      Partial sync
                    </span>
                  )}
                  {syncStatus === "failed" && (
                    <span
                      className="badge"
                      style={{
                        backgroundColor: "var(--danger-bg)",
                        color: "var(--danger-text)",
                        border: "1px solid var(--danger-border)",
                        fontSize: "0.7rem",
                      }}
                    >
                      Sync failed
                    </span>
                  )}
                </span>
              )}
            </div>

            <h2
              className="modal-title"
              style={{ fontSize: "1.25rem", lineHeight: 1.4, margin: 0 }}
            >
              {pr.title}
            </h2>
          </div>

          <button className="close-btn" onClick={onClose} title="Close modal">
            <X size={20} />
          </button>
        </div>

        {/* Navigation Sub-Tabs & Diff Controls */}
        <div
          className="tabs-nav"
          style={{
            margin: "0",
            padding: "0.5rem 0",
            borderBottom: "1px solid var(--border-color)",
            flexShrink: 0,
            display: "flex",
            flexWrap: "wrap",
            justifyContent: "space-between",
            alignItems: "center",
            gap: "0.75rem",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
            <button
              className={`tab-btn ${activeTab === "diffs" ? "active" : ""}`}
              onClick={() => setActiveTab("diffs")}
            >
              <Columns size={15} />
              <span>Side-by-Side Diffs</span>
              <span
                className="badge badge-label"
                style={{
                  marginLeft: "0.35rem",
                  fontSize: "0.7rem",
                  backgroundColor:
                    activeTab === "diffs"
                      ? "rgba(168, 85, 247, 0.2)"
                      : "var(--bg-card)",
                }}
              >
                {changes ? changes.total_files_changed : "..."}
              </span>
            </button>

            <button
              className={`tab-btn ${activeTab === "ai-review" ? "active" : ""}`}
              onClick={() => setActiveTab("ai-review")}
            >
              <Sparkles size={15} />
              <span>AI Diff Review</span>
              {prAnalysis && (
                <span
                  className="badge badge-label"
                  style={{
                    marginLeft: "0.35rem",
                    fontSize: "0.7rem",
                    backgroundColor: "var(--accent-soft)",
                    color: "#9a5f0d",
                  }}
                >
                  {prAnalysis.findings.length}
                </span>
              )}
            </button>

            <button
              className={`tab-btn ${activeTab === "overview" ? "active" : ""}`}
              onClick={() => setActiveTab("overview")}
            >
              <GitPullRequest size={15} />
              <span>Overview & Resolved Issues</span>
              {resolvedIssues.length > 0 && (
                <span
                  className="badge"
                  style={{
                    backgroundColor: "rgba(16, 185, 129, 0.2)",
                    color: "#34d399",
                    fontSize: "0.7rem",
                    marginLeft: "0.35rem",
                  }}
                >
                  {resolvedIssues.length} fixed
                </span>
              )}
            </button>

            <button
              className={`tab-btn ${activeTab === "commits" ? "active" : ""}`}
              onClick={() => setActiveTab("commits")}
            >
              <GitCommit size={15} />
              <span>Commits</span>
              <span
                className="badge badge-label"
                style={{
                  marginLeft: "0.35rem",
                  fontSize: "0.7rem",
                  backgroundColor:
                    activeTab === "commits"
                      ? "rgba(59, 130, 246, 0.2)"
                      : "var(--bg-card)",
                }}
              >
                {changes ? changes.total_commits : "..."}
              </span>
            </button>
          </div>

          {/* Right side controls: Side-by-side / Unified mode toggle + Sync */}
          <div style={{ display: "flex", alignItems: "center", gap: "0.6rem" }}>
            {activeTab === "diffs" && (
              <div
                style={{
                  display: "inline-flex",
                  backgroundColor: "var(--bg-primary)",
                  borderRadius: "var(--radius-sm)",
                  border: "1px solid var(--border-color)",
                  padding: "2px",
                }}
              >
                <button
                  onClick={() => setDiffMode("split")}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: "0.35rem",
                    padding: "3px 8px",
                    fontSize: "0.75rem",
                    fontWeight: 500,
                    border: "none",
                    borderRadius: "4px",
                    cursor: "pointer",
                    backgroundColor:
                      diffMode === "split" ? "var(--bg-card)" : "transparent",
                    color:
                      diffMode === "split"
                        ? "var(--text-primary)"
                        : "var(--text-muted)",
                  }}
                  title="Show Side-by-Side (Split) comparison"
                >
                  <Columns size={13} />
                  <span>Split (Side-by-Side)</span>
                </button>

                <button
                  onClick={() => setDiffMode("unified")}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: "0.35rem",
                    padding: "3px 8px",
                    fontSize: "0.75rem",
                    fontWeight: 500,
                    border: "none",
                    borderRadius: "4px",
                    cursor: "pointer",
                    backgroundColor:
                      diffMode === "unified" ? "var(--bg-card)" : "transparent",
                    color:
                      diffMode === "unified"
                        ? "var(--text-primary)"
                        : "var(--text-muted)",
                  }}
                  title="Show Unified (Inline) diff"
                >
                  <List size={13} />
                  <span>Unified</span>
                </button>
              </div>
            )}

            <button
              className="btn btn-secondary btn-sm"
              onClick={handleForceSyncDiffs}
              disabled={syncingChanges || loadingChanges}
              title="Force re-sync commits and code diffs from GitHub"
              style={{ fontSize: "0.75rem", padding: "3px 8px" }}
            >
              {syncingChanges ? (
                <>
                  <Loader2 size={12} style={{ animation: "spin 1s linear infinite" }} />
                  <span>Syncing...</span>
                </>
              ) : (
                <>
                  <RefreshCw size={12} />
                  <span>Sync Diffs</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Error alert */}
        {error && (
          <div className="alert alert-danger" role="alert" style={{ margin: "1rem 0 0 0" }}>
            <AlertCircle size={16} />
            <span>{error}</span>
          </div>
        )}

        {/* REM-07 PR diff sync completeness & staleness feedback */}
        {!loadingChanges && (isDiffSyncStale || isDiffSyncIncomplete) && (
          <div
            className={`alert ${syncStatus === "failed" ? "alert-danger" : "alert-warning"}`}
            role={syncStatus === "failed" ? "alert" : "status"}
            style={{
              margin: "0.85rem 0 0 0",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "0.75rem",
              flexWrap: "wrap",
            }}
          >
            <div style={{ display: "flex", alignItems: "flex-start", gap: "0.55rem", flex: 1 }}>
              <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: "2px" }} />
              <div style={{ fontSize: "0.82rem", lineHeight: 1.45 }}>
                <strong>
                  {syncStatus === "failed"
                    ? "PR diff synchronization failed."
                    : syncStatus === "partial"
                    ? "PR commits or changed files were only partially synchronized."
                    : "Pull request was updated on GitHub since diffs were last synced."}
                </strong>{" "}
                <span>
                  {changes?.diff_sync_error
                    ? changes.diff_sync_error
                    : syncStatus === "stale"
                    ? "Re-sync diffs to ensure you are viewing and analyzing the latest commits and patches."
                    : "Retry diff sync before running AI Diff Review."}
                </span>
              </div>
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={handleForceSyncDiffs}
              disabled={syncingChanges}
            >
              {syncingChanges ? (
                <>
                  <Loader2 size={12} className="spin" />
                  <span>Retrying...</span>
                </>
              ) : (
                <>
                  <RefreshCw size={12} />
                  <span>{isDiffSyncStale ? "Sync Latest Diffs" : "Retry Diff Sync"}</span>
                </>
              )}
            </button>
          </div>
        )}

        {/* Modal Scrollable Body */}
        <div style={{ flex: 1, overflowY: "auto", padding: "1.25rem 0" }}>
          {/* TAB 1: SIDE-BY-SIDE / CHANGED FILES & DIFFS */}
          {activeTab === "diffs" && (
            <div>
              {/* Resolved Issues Notice Banner in Diffs Tab */}
              {resolvedIssues.length > 0 && (
                <div
                  style={{
                    marginBottom: "1.25rem",
                    padding: "0.9rem 1.15rem",
                    backgroundColor: "var(--success-bg)",
                    border: "1px solid var(--success-border)",
                    borderRadius: "var(--radius-md)",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    flexWrap: "wrap",
                    gap: "0.75rem",
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: "0.6rem", flexWrap: "wrap" }}>
                    <CheckCircle2 size={18} color="var(--success)" />
                    <span style={{ fontSize: "0.85rem", fontWeight: 700, color: "var(--success-text)" }}>
                      This PR addresses &amp; resolves:
                    </span>
                    <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap" }}>
                      {resolvedIssues.map((ri) => (
                        <button
                          key={ri.issue_number}
                          onClick={() => handleInspectIssue(ri)}
                          disabled={openingIssueNum === ri.issue_number}
                          className="badge badge-open"
                          style={{
                            cursor: onSelectIssue ? "pointer" : "default",
                            fontSize: "0.78rem",
                            padding: "4px 10px",
                          }}
                          title={`Click to view Issue #${ri.issue_number}`}
                        >
                          {openingIssueNum === ri.issue_number ? (
                            <Loader2 size={11} style={{ animation: "spin 1s linear infinite" }} />
                          ) : (
                            <Wrench size={11} />
                          )}
                          <span>#{ri.issue_number}: {ri.title}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              {loadingChanges ? (
                <div style={{ textAlign: "center", padding: "3rem 1rem" }}>
                  <div className="spinner" style={{ margin: "0 auto 1rem auto" }} />
                  <p style={{ color: "var(--text-secondary)", fontSize: "0.875rem" }}>
                    Fetching side-by-side differences...
                  </p>
                </div>
              ) : changes && changes.files.length > 0 ? (
                <div>
                  {/* Summary bar */}
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      backgroundColor: "var(--bg-primary)",
                      padding: "0.75rem 1rem",
                      borderRadius: "var(--radius-sm)",
                      border: "1px solid var(--border-color)",
                      marginBottom: "1rem",
                      fontSize: "0.85rem",
                    }}
                  >
                    <span style={{ color: "var(--text-secondary)" }}>
                      Showing{" "}
                      <strong style={{ color: "var(--text-primary)" }}>
                        {changes.total_files_changed}
                      </strong>{" "}
                      changed file{changes.total_files_changed === 1 ? "" : "s"}
                    </span>

                    <div style={{ display: "flex", gap: "0.75rem" }}>
                      <span style={{ color: "#34d399", fontWeight: 600 }}>
                        +{changes.total_additions} lines
                      </span>
                      <span style={{ color: "#f87171", fontWeight: 600 }}>
                        -{changes.total_deletions} lines
                      </span>
                    </div>
                  </div>

                  {/* List of files with diffs */}
                  <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
                    {changes.files.map((file: CodeDiff) => {
                      const isExpanded = !!expandedFiles[file.id];
                      return (
                        <div
                          key={file.id}
                          id={`pr-diff-file-${file.id}`}
                          className="card"
                          style={{
                            padding: 0,
                            overflow: "hidden",
                            border:
                              highlightedFile === file.filename
                                ? "2px solid var(--accent-primary)"
                                : "1px solid var(--border-color)",
                          }}
                        >
                          {/* File Header */}
                          <div
                            onClick={() => toggleFileExpansion(file.id)}
                            style={{
                              padding: "0.8rem 1rem",
                              backgroundColor: "#FAF6F4",
                              display: "flex",
                              alignItems: "center",
                              justifyContent: "space-between",
                              cursor: "pointer",
                              userSelect: "none",
                              borderBottom: isExpanded ? "1px solid var(--border-subtle)" : "none",
                            }}
                          >
                            <div style={{ display: "flex", alignItems: "center", gap: "0.6rem" }}>
                              {isExpanded ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
                              {getStatusBadge(file.status)}
                              <span
                                style={{
                                  fontFamily: "var(--font-mono)",
                                  fontWeight: 600,
                                  fontSize: "0.85rem",
                                  color: "var(--text-primary)",
                                }}
                              >
                                {file.filename}
                              </span>
                              {file.previous_filename && (
                                <span
                                  style={{
                                    fontSize: "0.75rem",
                                    color: "var(--text-muted)",
                                    fontStyle: "italic",
                                  }}
                                >
                                  (from {file.previous_filename})
                                </span>
                              )}
                            </div>

                            <div style={{ display: "flex", alignItems: "center", gap: "0.75rem" }}>
                              <span style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>
                                <strong style={{ color: "#34d399" }}>+{file.additions}</strong>{" "}
                                <strong style={{ color: "#f87171" }}>-{file.deletions}</strong>
                              </span>

                              {file.raw_url && (
                                <a
                                  href={file.raw_url}
                                  target="_blank"
                                  rel="noreferrer"
                                  onClick={(e) => e.stopPropagation()}
                                  className="btn btn-secondary btn-sm"
                                  style={{ padding: "2px 6px" }}
                                  title="View raw file on GitHub"
                                >
                                  <ExternalLink size={12} />
                                </a>
                              )}
                            </div>
                          </div>

                          {/* File Diff Content: Split vs Unified */}
                          {isExpanded && (
                            <div
                              style={{
                                backgroundColor: "#231916",
                                color: "#F5ECE9",
                                maxHeight: "500px",
                                overflowY: "auto",
                              }}
                            >
                              {file.diff_content ? (
                                diffMode === "split" ? (
                                  renderSplitDiffTable(file.diff_content)
                                ) : (
                                  <div style={{ padding: "0.5rem 0" }}>
                                    {file.diff_content
                                      .split("\n")
                                      .map((line, lIdx) => renderUnifiedLine(line, lIdx))}
                                  </div>
                                )
                              ) : (
                                <div
                                  style={{
                                    padding: "1.5rem",
                                    color: "var(--text-muted)",
                                    fontStyle: "italic",
                                    fontSize: "0.825rem",
                                    textAlign: "center",
                                  }}
                                >
                                  Binary file or diff not available in patch.
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
              ) : (
                <div className="empty-state" style={{ padding: "3rem 1rem" }}>
                  <Columns size={40} className="empty-state-icon" />
                  <h4 className="empty-state-title">No Code Diffs Ingested Yet</h4>
                  <p className="empty-state-desc">
                    Click "Sync Diffs" in the top bar to fetch the changed files and unified diff patches from GitHub.
                  </p>
                  <button className="btn btn-primary btn-sm" onClick={handleForceSyncDiffs}>
                    <RefreshCw size={13} />
                    <span>Sync Code Diffs Now</span>
                  </button>
                </div>
              )}
            </div>
          )}

          {/* TAB 2: AI DIFF REVIEW */}
          {activeTab === "ai-review" && (
            <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
              {/* Controls & Status Bar */}
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  flexWrap: "wrap",
                  gap: "0.75rem",
                  padding: "0.85rem 1rem",
                  backgroundColor: "#FAF6F4",
                  border: "1px solid var(--border-color)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
                  <Sparkles size={16} color="var(--accent-primary)" />
                  <span style={{ fontWeight: 600, fontSize: "0.9rem", color: "var(--text-primary)" }}>
                    AI Diff Review
                  </span>
                  {prAnalysis && (
                    <>
                      <span
                        className="badge"
                        style={{
                          fontSize: "0.72rem",
                          backgroundColor: prAnalysis.cached ? "rgba(59, 130, 246, 0.12)" : "var(--accent-soft)",
                          color: prAnalysis.cached ? "#2563eb" : "#9a5f0d",
                          border: "1px solid var(--border-subtle)",
                        }}
                      >
                        {prAnalysis.cached ? "Cached Review" : "Freshly Generated"}
                      </span>
                      {prAnalysis.llm_provider && (
                        <span
                          className="badge badge-label"
                          style={{ fontSize: "0.72rem" }}
                        >
                          {prAnalysis.llm_provider}
                          {prAnalysis.llm_model ? ` · ${prAnalysis.llm_model}` : ""}
                        </span>
                      )}
                      {prAnalysis.analyzed_at && (
                        <span style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                          {new Date(prAnalysis.analyzed_at).toLocaleString()}
                        </span>
                      )}
                    </>
                  )}
                </div>

                <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                  <button
                    className="btn btn-primary btn-sm"
                    onClick={() => handleRunAiAnalysis(Boolean(prAnalysis))}
                    disabled={analyzingPr || loadingChanges || !(changes && changes.files.length > 0)}
                    title={
                      !(changes && changes.files.length > 0)
                        ? "Sync PR diffs first before running AI review"
                        : prAnalysis
                        ? "Re-run fresh Gemini PR diff review"
                        : "Analyze PR code diffs with Gemini"
                    }
                  >
                    {analyzingPr ? (
                      <>
                        <Loader2 size={13} style={{ animation: "spin 1s linear infinite" }} />
                        <span>Analyzing Diffs...</span>
                      </>
                    ) : (
                      <>
                        {prAnalysis ? <RefreshCw size={13} /> : <Sparkles size={13} />}
                        <span>{prAnalysis ? "Re-run Analysis" : "Run AI Analysis"}</span>
                      </>
                    )}
                  </button>
                </div>
              </div>

              {(analysisError || prAnalysis?.status === "failed") && (
                <div className="alert alert-danger" role="alert">
                  <AlertCircle size={16} style={{ flexShrink: 0, marginTop: "2px" }} />
                  <span>
                    {analysisError || prAnalysis?.error_message || "PR diff analysis failed."}
                  </span>
                </div>
              )}

              {(loadingAnalysis || analyzingPr) && !prAnalysis ? (
                <div style={{ textAlign: "center", padding: "3rem 1rem" }}>
                  <div className="spinner" style={{ margin: "0 auto 1rem auto" }} />
                  <p style={{ color: "var(--text-secondary)", fontSize: "0.875rem", margin: 0 }}>
                    {analyzingPr
                      ? "Analyzing PR diffs with Gemini and validating hunk line numbers..."
                      : "Checking for saved AI diff review..."}
                  </p>
                </div>
              ) : !prAnalysis ? (
                <div className="empty-state" style={{ padding: "3rem 1.25rem" }}>
                  <Sparkles size={38} className="empty-state-icon" />
                  <h4 className="empty-state-title">No AI Diff Review Yet</h4>
                  <p className="empty-state-desc">
                    {changes && changes.files.length > 0
                      ? "Run Gemini-powered PR diff analysis to inspect changed hunks, risk level, confirmed defects, and line-grounded suggestions."
                      : "No changed files are synced yet for this pull request. Sync diffs first before running AI analysis."}
                  </p>
                  {changes && changes.files.length > 0 ? (
                    <button
                      className="btn btn-primary btn-sm"
                      onClick={() => handleRunAiAnalysis(false)}
                      disabled={analyzingPr}
                    >
                      <Sparkles size={14} />
                      <span>Run AI Analysis</span>
                    </button>
                  ) : (
                    <button
                      className="btn btn-secondary btn-sm"
                      onClick={handleForceSyncDiffs}
                      disabled={syncingChanges}
                    >
                      <RefreshCw size={14} />
                      <span>Sync Code Diffs First</span>
                    </button>
                  )}
                </div>
              ) : (
                <>
                  {/* Overall Risk & Summary Card */}
                  {(() => {
                    const riskStyle = getSeverityBadgeStyle(prAnalysis.risk_level || "low");
                    return (
                      <div
                        className="card"
                        style={{
                          padding: "1.1rem 1.25rem",
                          backgroundColor: "#FFFFFF",
                          border: "1px solid var(--border-color)",
                        }}
                      >
                        <div
                          style={{
                            display: "flex",
                            alignItems: "center",
                            justifyContent: "space-between",
                            flexWrap: "wrap",
                            gap: "0.5rem",
                            marginBottom: "0.65rem",
                          }}
                        >
                          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                            <ShieldAlert size={16} color={riskStyle.color} />
                            <span style={{ fontWeight: 700, fontSize: "0.95rem", color: "var(--text-primary)" }}>
                              Risk Assessment &amp; Diff Summary
                            </span>
                          </div>
                          <span
                            className="badge"
                            style={{
                              backgroundColor: riskStyle.bg,
                              color: riskStyle.color,
                              border: `1px solid ${riskStyle.border}`,
                              fontWeight: 700,
                              textTransform: "uppercase",
                              fontSize: "0.75rem",
                            }}
                          >
                            Risk: {prAnalysis.risk_level}
                          </span>
                        </div>

                        {prAnalysis.summary && (
                          <p style={{ margin: "0 0 0.6rem 0", fontSize: "0.875rem", color: "var(--text-primary)", lineHeight: 1.55 }}>
                            {prAnalysis.summary}
                          </p>
                        )}
                        {prAnalysis.risk_rationale && (
                          <p style={{ margin: "0 0 0.75rem 0", fontSize: "0.82rem", color: "var(--text-secondary)", lineHeight: 1.5 }}>
                            <strong>Rationale:</strong> {prAnalysis.risk_rationale}
                          </p>
                        )}

                        {prAnalysis.changed_components.length > 0 && (
                          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.35rem" }}>
                            {prAnalysis.changed_components.map((comp) => (
                              <span
                                key={comp}
                                className="badge badge-label"
                                style={{ fontFamily: "var(--font-mono)", fontSize: "0.72rem" }}
                              >
                                {comp}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    );
                  })()}

                  {/* Coverage & Partial Inspection Disclosure */}
                  <div
                    className="card"
                    style={{
                      padding: "0.9rem 1.15rem",
                      backgroundColor: prAnalysis.coverage?.is_partial_coverage ? "rgba(217, 119, 6, 0.08)" : "#FAF6F4",
                      border: prAnalysis.coverage?.is_partial_coverage
                        ? "1px solid rgba(217, 119, 6, 0.35)"
                        : "1px solid var(--border-subtle)",
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        flexWrap: "wrap",
                        gap: "0.5rem",
                        marginBottom: "0.35rem",
                      }}
                    >
                      <div style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
                        {prAnalysis.coverage?.is_partial_coverage ? (
                          <AlertTriangle size={15} color="#b45309" />
                        ) : (
                          <Info size={15} color="var(--text-secondary)" />
                        )}
                        <strong style={{ fontSize: "0.825rem", color: "var(--text-primary)" }}>
                          Analysis Coverage:{" "}
                          {(prAnalysis.coverage?.analyzed_files || []).length} / {prAnalysis.coverage?.total_files ?? 0} file(s) fully reviewed
                          {prAnalysis.coverage?.is_partial_coverage ? " (Partial Coverage)" : ""}
                        </strong>
                      </div>
                      <span style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                        {prAnalysis.coverage?.batches_executed ?? 1} batch(es) · {prAnalysis.coverage?.total_commits ?? 0} commit(s)
                      </span>
                    </div>
                    {prAnalysis.coverage?.coverage_note && (
                      <p style={{ margin: 0, fontSize: "0.78rem", color: "var(--text-secondary)", lineHeight: 1.45 }}>
                        {prAnalysis.coverage.coverage_note}
                      </p>
                    )}
                  </div>

                  {/* Confirmed Findings Section */}
                  <div>
                    <h4
                      style={{
                        fontSize: "0.92rem",
                        fontWeight: 700,
                        color: "var(--text-primary)",
                        margin: "0 0 0.65rem 0",
                        display: "flex",
                        alignItems: "center",
                        gap: "0.45rem",
                      }}
                    >
                      <AlertCircle size={15} color="#dc2626" />
                      <span>Confirmed Diff Findings ({prAnalysis.findings.length})</span>
                    </h4>

                    {prAnalysis.findings.length === 0 ? (
                      <div
                        className="card"
                        style={{ padding: "1rem 1.15rem", fontSize: "0.84rem", color: "var(--text-secondary)" }}
                      >
                        No confirmed defects or regressions were identified in the reviewed diff hunks.
                      </div>
                    ) : (
                      <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem" }}>
                        {prAnalysis.findings.map((finding, fIdx) => {
                          const sevStyle = getSeverityBadgeStyle(finding.severity);
                          const lineLabel = finding.line_start
                            ? finding.line_end && finding.line_end !== finding.line_start
                              ? `:L${finding.line_start}-L${finding.line_end}`
                              : `:L${finding.line_start}`
                            : "";
                          return (
                            <div
                              key={`${finding.file_path}-${fIdx}`}
                              className="card"
                              style={{ padding: "1rem 1.15rem", borderLeft: `3px solid ${sevStyle.color}` }}
                            >
                              <div
                                style={{
                                  display: "flex",
                                  alignItems: "center",
                                  justifyContent: "space-between",
                                  flexWrap: "wrap",
                                  gap: "0.45rem",
                                  marginBottom: "0.45rem",
                                }}
                              >
                                <div style={{ display: "flex", alignItems: "center", gap: "0.45rem", flexWrap: "wrap" }}>
                                  <span
                                    className="badge"
                                    style={{
                                      backgroundColor: sevStyle.bg,
                                      color: sevStyle.color,
                                      border: `1px solid ${sevStyle.border}`,
                                      textTransform: "uppercase",
                                      fontSize: "0.7rem",
                                      fontWeight: 700,
                                    }}
                                  >
                                    {finding.severity}
                                  </span>
                                  <span className="badge badge-label" style={{ fontSize: "0.7rem" }}>
                                    {finding.category.replace("_", " ")}
                                  </span>
                                  <strong style={{ fontSize: "0.9rem", color: "var(--text-primary)" }}>
                                    {finding.title}
                                  </strong>
                                </div>

                                <span
                                  style={{
                                    fontSize: "0.7rem",
                                    color: finding.verified_anchor ? "#15803d" : "var(--text-muted)",
                                    fontWeight: 600,
                                  }}
                                >
                                  {finding.verified_anchor ? "Verified Hunk Line" : "File-Level Finding"}
                                </span>
                              </div>

                              <div style={{ marginBottom: "0.5rem" }}>
                                <button
                                  type="button"
                                  onClick={() => handleJumpToDiffFile(finding.file_path)}
                                  className="btn btn-secondary btn-sm"
                                  style={{
                                    fontFamily: "var(--font-mono)",
                                    fontSize: "0.75rem",
                                    padding: "2px 8px",
                                  }}
                                  title="Jump to this file in Side-by-Side Diffs"
                                >
                                  <FileCode size={12} />
                                  <span>
                                    {finding.file_path}
                                    {lineLabel}
                                    {finding.side ? ` (${finding.side})` : ""}
                                  </span>
                                </button>
                              </div>

                              {finding.code_quote && (
                                <pre
                                  style={{
                                    backgroundColor: "#231916",
                                    color: "#F5ECE9",
                                    padding: "0.55rem 0.75rem",
                                    borderRadius: "var(--radius-sm)",
                                    fontSize: "0.78rem",
                                    fontFamily: "var(--font-mono)",
                                    margin: "0 0 0.55rem 0",
                                    overflowX: "auto",
                                  }}
                                >
                                  {finding.code_quote}
                                </pre>
                              )}

                              <p style={{ margin: "0 0 0.4rem 0", fontSize: "0.84rem", color: "var(--text-primary)", lineHeight: 1.5 }}>
                                {finding.explanation}
                              </p>
                              {finding.recommendation && (
                                <p style={{ margin: 0, fontSize: "0.81rem", color: "var(--text-secondary)", lineHeight: 1.45 }}>
                                  <strong>Recommended Fix:</strong> {finding.recommendation}
                                </p>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>

                  {/* Improvement Suggestions Section (Strictly Separate) */}
                  <div>
                    <h4
                      style={{
                        fontSize: "0.92rem",
                        fontWeight: 700,
                        color: "var(--text-primary)",
                        margin: "0 0 0.65rem 0",
                        display: "flex",
                        alignItems: "center",
                        gap: "0.45rem",
                      }}
                    >
                      <Lightbulb size={15} color="#b45309" />
                      <span>Improvement Suggestions ({prAnalysis.suggestions.length})</span>
                    </h4>

                    {prAnalysis.suggestions.length === 0 ? (
                      <div
                        className="card"
                        style={{ padding: "0.9rem 1.15rem", fontSize: "0.84rem", color: "var(--text-secondary)" }}
                      >
                        No additional improvement suggestions noted.
                      </div>
                    ) : (
                      <div style={{ display: "flex", flexDirection: "column", gap: "0.65rem" }}>
                        {prAnalysis.suggestions.map((sug, sIdx) => {
                          const lineLabel = sug.line_start
                            ? sug.line_end && sug.line_end !== sug.line_start
                              ? `:L${sug.line_start}-L${sug.line_end}`
                              : `:L${sug.line_start}`
                            : "";
                          return (
                            <div key={`sug-${sIdx}`} className="card" style={{ padding: "0.9rem 1.15rem", backgroundColor: "#FAF6F4" }}>
                              <div style={{ display: "flex", alignItems: "center", gap: "0.45rem", flexWrap: "wrap", marginBottom: "0.35rem" }}>
                                <span className="badge badge-label" style={{ fontSize: "0.7rem" }}>
                                  {sug.category.replace("_", " ")}
                                </span>
                                <strong style={{ fontSize: "0.875rem", color: "var(--text-primary)" }}>
                                  {sug.title}
                                </strong>
                                {sug.file_path && (
                                  <button
                                    type="button"
                                    onClick={() => handleJumpToDiffFile(sug.file_path!)}
                                    className="btn btn-secondary btn-sm"
                                    style={{ fontFamily: "var(--font-mono)", fontSize: "0.72rem", padding: "1px 6px" }}
                                  >
                                    {sug.file_path}
                                    {lineLabel}
                                  </button>
                                )}
                              </div>
                              <p style={{ margin: "0 0 0.3rem 0", fontSize: "0.83rem", color: "var(--text-primary)", lineHeight: 1.5 }}>
                                {sug.explanation}
                              </p>
                              {sug.recommendation && (
                                <p style={{ margin: 0, fontSize: "0.8rem", color: "var(--text-secondary)" }}>
                                  <strong>Suggestion:</strong> {sug.recommendation}
                                </p>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>

                  {/* Unknowns / Verification Limits */}
                  {prAnalysis.unknowns.length > 0 && (
                    <div className="card" style={{ padding: "0.9rem 1.15rem", backgroundColor: "#FFFFFF" }}>
                      <strong style={{ display: "block", fontSize: "0.825rem", color: "var(--text-primary)", marginBottom: "0.4rem" }}>
                        Unverified Scope &amp; Limitations
                      </strong>
                      <ul style={{ margin: 0, paddingLeft: "1.2rem", fontSize: "0.8rem", color: "var(--text-secondary)", lineHeight: 1.5 }}>
                        {prAnalysis.unknowns.map((u, uIdx) => (
                          <li key={uIdx}>{u}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </>
              )}
            </div>
          )}

          {/* TAB 3: OVERVIEW & RESOLVED ISSUES */}
          {activeTab === "overview" && (
            <div>
              {/* Resolved Issues Section */}
              <div
                style={{
                  marginBottom: "1.5rem",
                  padding: "1.25rem",
                  backgroundColor: "var(--success-bg)",
                  border: "1px solid var(--success-border)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: "0.5rem",
                    marginBottom: "0.75rem",
                  }}
                >
                  <CheckCircle2 size={18} color="var(--success)" />
                  <h4
                    style={{
                      fontSize: "0.95rem",
                      fontWeight: 700,
                      color: "var(--success-text)",
                      margin: 0,
                    }}
                  >
                    Issues Resolved &amp; Addressed by this PR
                  </h4>
                </div>

                {resolvedIssues.length > 0 ? (
                  <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
                    {resolvedIssues.map((ri) => (
                      <div
                        key={ri.issue_number}
                        style={{
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "space-between",
                          padding: "0.6rem 0.85rem",
                          backgroundColor: "var(--bg-secondary)",
                          borderRadius: "var(--radius-sm)",
                          border: "1px solid var(--border-color)",
                        }}
                      >
                        <div style={{ display: "flex", alignItems: "center", gap: "0.6rem" }}>
                          <span
                            className="badge badge-label"
                            style={{
                              backgroundColor: "rgba(16, 185, 129, 0.2)",
                              color: "#34d399",
                              fontFamily: "var(--font-mono)",
                            }}
                          >
                            #{ri.issue_number}
                          </span>
                          <span style={{ fontWeight: 600, fontSize: "0.875rem" }}>
                            {ri.title}
                          </span>
                          <span
                            className={`badge ${
                              ri.state.toLowerCase() === "closed" ? "badge-closed" : "badge-open"
                            }`}
                            style={{ fontSize: "0.7rem" }}
                          >
                            {ri.state.toUpperCase()}
                          </span>
                        </div>

                        <div style={{ display: "flex", gap: "0.5rem" }}>
                          {onSelectIssue && ri.id > 0 && (
                            <button
                              className="btn btn-secondary btn-sm"
                              onClick={() => handleInspectIssue(ri)}
                              disabled={openingIssueNum === ri.issue_number}
                              style={{
                                fontSize: "0.75rem",
                                color: "#93c5fd",
                                borderColor: "rgba(59, 130, 246, 0.4)",
                              }}
                            >
                              {openingIssueNum === ri.issue_number ? (
                                <Loader2 size={12} style={{ animation: "spin 1s linear infinite" }} />
                              ) : (
                                <Wrench size={12} />
                              )}
                              <span>Inspect Issue & Solution</span>
                            </button>
                          )}

                          {ri.html_url && (
                            <a
                              href={ri.html_url}
                              target="_blank"
                              rel="noreferrer"
                              className="btn btn-secondary btn-sm"
                              style={{ padding: "3px 6px" }}
                              title="Open on GitHub"
                            >
                              <ExternalLink size={12} />
                            </a>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p
                    style={{
                      fontSize: "0.85rem",
                      color: "var(--text-secondary)",
                      margin: 0,
                    }}
                  >
                    No specific issue links detected in this PR's description or commit messages. You can reference issues using keywords like <code>Fixes #123</code> or <code>Resolves #123</code>.
                  </p>
                )}
              </div>

              {/* Metadata row */}
              <div
                style={{
                  display: "flex",
                  flexWrap: "wrap",
                  gap: "1.25rem",
                  paddingBottom: "1rem",
                  fontSize: "0.85rem",
                  color: "var(--text-secondary)",
                  borderBottom: "1px solid var(--border-color)",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
                  <User size={15} color="var(--text-muted)" />
                  <span>Author:</span>
                  <strong style={{ color: "var(--text-primary)" }}>
                    {pr.author || "Unknown"}
                  </strong>
                </div>

                <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
                  <Calendar size={15} color="var(--text-muted)" />
                  <span>Created:</span>
                  <span style={{ color: "var(--text-primary)" }}>
                    {new Date(pr.created_at).toLocaleDateString()}
                  </span>
                </div>

                {pr.merged_at && (
                  <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
                    <GitMerge size={15} color="#c084fc" />
                    <span>Merged:</span>
                    <span style={{ color: "#c084fc", fontWeight: 500 }}>
                      {new Date(pr.merged_at).toLocaleDateString()}
                    </span>
                  </div>
                )}

                {pr.closed_at && !pr.merged_at && (
                  <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
                    <span>Closed:</span>
                    <span style={{ color: "var(--text-muted)" }}>
                      {new Date(pr.closed_at).toLocaleDateString()}
                    </span>
                  </div>
                )}
              </div>

              {/* Action buttons */}
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: "0.75rem",
                  padding: "0.85rem 0",
                  flexWrap: "wrap",
                  borderBottom: "1px solid var(--border-color)",
                }}
              >
                {pr.html_url && (
                  <a
                    href={pr.html_url}
                    target="_blank"
                    rel="noreferrer"
                    className="btn btn-secondary btn-sm"
                  >
                    <ExternalLink size={14} />
                    <span>Open on GitHub</span>
                  </a>
                )}

                {pr.diff_url && (
                  <a
                    href={pr.diff_url}
                    target="_blank"
                    rel="noreferrer"
                    className="btn btn-secondary btn-sm"
                  >
                    <FileCode size={14} />
                    <span>View Raw Diff (.diff)</span>
                  </a>
                )}

                <button className="btn btn-secondary btn-sm" onClick={handleCopyLink}>
                  {copiedLink ? <Check size={14} color="#34d399" /> : <Copy size={14} />}
                  <span>{copiedLink ? "Copied!" : "Copy PR URL"}</span>
                </button>
              </div>

              {/* Labels */}
              {pr.labels && pr.labels.length > 0 && (
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: "0.5rem",
                    padding: "0.75rem 0",
                    flexWrap: "wrap",
                    borderBottom: "1px solid var(--border-color)",
                  }}
                >
                  <Tag size={14} color="var(--text-muted)" />
                  {pr.labels.map((lbl, idx) => {
                    const name = typeof lbl === "string" ? lbl : lbl.name;
                    const color =
                      typeof lbl === "string" ? "4b5563" : lbl.color || "4b5563";
                    return (
                      <span
                        key={idx}
                        className="badge badge-label"
                        style={{
                          backgroundColor: `#${color}25`,
                          color: `#${color}`,
                          borderColor: `#${color}60`,
                        }}
                      >
                        {name}
                      </span>
                    );
                  })}
                </div>
              )}

              {/* Description Body */}
              <div style={{ marginTop: "1rem" }}>
                <h4
                  style={{
                    fontSize: "0.85rem",
                    textTransform: "uppercase",
                    letterSpacing: "0.05em",
                    color: "var(--text-muted)",
                    marginBottom: "0.75rem",
                    fontWeight: 600,
                  }}
                >
                  Pull Request Description
                </h4>

                {pr.body && pr.body.trim() ? (
                  <div
                    style={{
                      backgroundColor: "var(--bg-primary)",
                      border: "1px solid var(--border-color)",
                      borderRadius: "var(--radius-sm)",
                      padding: "1.25rem",
                      color: "var(--text-primary)",
                      fontSize: "0.9rem",
                      lineHeight: 1.6,
                      whiteSpace: "pre-wrap",
                    }}
                  >
                    {pr.body}
                  </div>
                ) : (
                  <p
                    style={{
                      fontStyle: "italic",
                      color: "var(--text-muted)",
                      fontSize: "0.875rem",
                    }}
                  >
                    No description provided for this pull request.
                  </p>
                )}
              </div>
            </div>
          )}

          {/* TAB 3: COMMITS */}
          {activeTab === "commits" && (
            <div>
              {loadingChanges ? (
                <div style={{ textAlign: "center", padding: "2rem" }}>
                  <div className="spinner" style={{ margin: "0 auto 1rem auto" }} />
                  <p style={{ color: "var(--text-secondary)", fontSize: "0.85rem" }}>
                    Loading pull request commits...
                  </p>
                </div>
              ) : changes && changes.commits.length > 0 ? (
                <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem" }}>
                  {changes.commits.map((c) => (
                    <div
                      key={c.id}
                      className="card"
                      style={{
                        padding: "0.85rem 1.15rem",
                        display: "flex",
                        alignItems: "flex-start",
                        justifyContent: "space-between",
                        gap: "1rem",
                      }}
                    >
                      <div style={{ flex: 1 }}>
                        <div
                          style={{
                            display: "flex",
                            alignItems: "center",
                            gap: "0.5rem",
                            marginBottom: "0.35rem",
                          }}
                        >
                          <GitCommit size={15} color="var(--accent-primary)" />
                          <span
                            style={{
                              fontWeight: 600,
                              fontSize: "0.9rem",
                              color: "var(--text-primary)",
                            }}
                          >
                            {c.message.split("\n")[0]}
                          </span>
                        </div>

                        {c.message.includes("\n") && (
                          <p
                            style={{
                              fontSize: "0.8rem",
                              color: "var(--text-secondary)",
                              marginBottom: "0.35rem",
                              whiteSpace: "pre-wrap",
                            }}
                          >
                            {c.message.split("\n").slice(1).join("\n").trim()}
                          </p>
                        )}

                        <div
                          style={{
                            fontSize: "0.78rem",
                            color: "var(--text-muted)",
                            display: "flex",
                            gap: "0.85rem",
                            flexWrap: "wrap",
                          }}
                        >
                          <span>By: <strong style={{ color: "var(--text-secondary)" }}>{c.author_name || "Unknown"}</strong></span>
                          {c.committed_at && (
                            <span>{new Date(c.committed_at).toLocaleString()}</span>
                          )}
                        </div>
                      </div>

                      <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                        <span
                          style={{
                            fontFamily: "var(--font-mono)",
                            fontSize: "0.78rem",
                            backgroundColor: "#FAF6F4",
                            padding: "2px 8px",
                            borderRadius: "6px",
                            border: "1px solid var(--border-subtle)",
                            color: "var(--text-primary)",
                          }}
                        >
                          {c.sha.slice(0, 7)}
                        </span>
                        {c.html_url && (
                          <a
                            href={c.html_url}
                            target="_blank"
                            rel="noreferrer"
                            className="btn btn-secondary btn-sm"
                            style={{ padding: "2px 6px" }}
                            title="Open commit on GitHub"
                          >
                            <ExternalLink size={12} />
                          </a>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="empty-state" style={{ padding: "2.5rem 1rem" }}>
                  <GitCommit size={36} className="empty-state-icon" />
                  <h4 className="empty-state-title">No Commits Ingested Yet</h4>
                  <p className="empty-state-desc">
                    Click "Sync Diffs" in the top bar to pull commit history directly from GitHub.
                  </p>
                  <button className="btn btn-primary btn-sm" onClick={handleForceSyncDiffs}>
                    <RefreshCw size={13} />
                    <span>Sync Commits Now</span>
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
