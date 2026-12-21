import React, { useEffect, useState } from "react";
import {
  AlertCircle,
  Calendar,
  Check,
  CheckCircle2,
  Code2,
  Copy,
  Cpu,
  ExternalLink,
  FileCode,
  GitCompare,
  Lightbulb,
  Loader2,
  MessageSquare,
  RefreshCw,
  Sparkles,
  Tag,
  Terminal,
  User,
  Wrench,
  X,
} from "lucide-react";
import {
  apiDiagnoseIssue,
  apiGetIssueAnalysis,
  apiGetIssueDetails,
  apiGetIssueDraftReply,
  apiGetIssueDuplicates,
} from "../api";
import {
  DraftReplyResponse,
  DuplicateIssuesResponse,
  Issue,
  IssueAnalysis,
} from "../types";
import {
  formatProviderSummary,
  getArtifactProviderBadges,
  getFallbackBadgeInfo,
} from "../utils/providerProvenance";

const DIAGNOSIS_STAGES = [
  { id: 1, label: "Understanding Issue Context & Failure Signals", desc: "Extracting problem summary, error types, and stack trace frames" },
  { id: 2, label: "Retrieving Grounded Code Evidence", desc: "Hybrid semantic search across indexed repository files" },
  { id: 3, label: "Investigating Root Cause & Verifying Citations", desc: "Pinpointing failure mechanism and validating repository citations" },
  { id: 4, label: "Synthesizing Solution Plan, Patch & Tests", desc: "Formulating minimal fix, unified diff patch, and verification tests" },
];

interface IssueDetailModalProps {
  issue: Issue | null;
  onClose: () => void;
  onSelectIssue?: (issue: Issue) => void;
}

export const IssueDetailModal: React.FC<IssueDetailModalProps> = ({
  issue,
  onClose,
  onSelectIssue,
}) => {
  const [activeTab, setActiveTab] = useState<"details" | "diagnosis" | "solution" | "assist">("details");
  const [analysis, setAnalysis] = useState<IssueAnalysis | null>(null);
  const [loadingAnalysis, setLoadingAnalysis] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [copiedPatch, setCopiedPatch] = useState(false);
  const [copiedTest, setCopiedTest] = useState(false);
  const [copiedReply, setCopiedReply] = useState(false);
  const [diagnosisStep, setDiagnosisStep] = useState<number>(0);

  // Duplicates & Draft Reply state
  const [duplicates, setDuplicates] = useState<DuplicateIssuesResponse | null>(null);
  const [loadingDuplicates, setLoadingDuplicates] = useState(false);
  const [draftReply, setDraftReply] = useState<DraftReplyResponse | null>(null);
  const [loadingReply, setLoadingReply] = useState(false);
  const [assistError, setAssistError] = useState<string | null>(null);

  useEffect(() => {
    if (!issue) {
      setAnalysis(null);
      setActiveTab("details");
      setAnalysisError(null);
      setDuplicates(null);
      setDraftReply(null);
      setAssistError(null);
      return;
    }

    let isCancelled = false;
    setLoadingAnalysis(true);
    setAnalysisError(null);
    setDuplicates(null);
    setDraftReply(null);
    setAssistError(null);

    apiGetIssueAnalysis(issue.id)
      .then((data) => {
        if (!isCancelled) setAnalysis(data);
      })
      .catch((err) => {
        if (!isCancelled) setAnalysisError(err.message);
      })
      .finally(() => {
        if (!isCancelled) setLoadingAnalysis(false);
      });

    return () => {
      isCancelled = true;
    };
  }, [issue]);

  if (!issue) return null;

  const handleRunDiagnosis = async () => {
    if (loadingAnalysis || !issue) return;
    setLoadingAnalysis(true);
    setAnalysisError(null);
    setDiagnosisStep(0);

    const stepTimer = setInterval(() => {
      setDiagnosisStep((prev) => (prev < 3 ? prev + 1 : prev));
    }, 14000);

    try {
      const result = await apiDiagnoseIssue(issue.id);
      setAnalysis(result);
    } catch (err: any) {
      setAnalysisError(err.message || "Failed to run diagnosis.");
    } finally {
      clearInterval(stepTimer);
      setLoadingAnalysis(false);
      setDiagnosisStep(0);
    }
  };

  const handleFindDuplicates = async () => {
    if (!issue || loadingDuplicates) return;
    setLoadingDuplicates(true);
    setAssistError(null);
    try {
      const res = await apiGetIssueDuplicates(issue.id);
      setDuplicates(res);
    } catch (err: any) {
      setAssistError(err.message || "Failed to scan duplicate issues.");
    } finally {
      setLoadingDuplicates(false);
    }
  };

  const handleGenerateReply = async () => {
    if (!issue || loadingReply) return;
    setLoadingReply(true);
    setAssistError(null);
    try {
      const res = await apiGetIssueDraftReply(issue.id);
      setDraftReply(res);
    } catch (err: any) {
      setAssistError(err.message || "Failed to generate maintainer draft reply.");
    } finally {
      setLoadingReply(false);
    }
  };

  const handleOpenCandidateIssue = async (candidateId: number) => {
    if (!onSelectIssue) return;
    try {
      const fullIssue = await apiGetIssueDetails(candidateId);
      onSelectIssue(fullIssue);
    } catch {
      // Fallback ignored if external link used
    }
  };

  const renderDiagnosisProgressCard = (title: string, subtitle: string) => (
    <div
      className="card"
      style={{
        padding: "2rem 1.5rem",
        backgroundColor: "#FAF6F4",
        border: "1px solid var(--border-subtle)",
        textAlign: "center",
        margin: "1rem 0",
      }}
    >
      <div style={{ display: "inline-flex", alignItems: "center", justifyContent: "center", width: "48px", height: "48px", borderRadius: "50%", backgroundColor: "var(--accent-soft)", marginBottom: "1rem" }}>
        <Loader2 size={24} className="spin" color="var(--accent-primary-hover)" />
      </div>
      <h4 style={{ fontSize: "1rem", fontWeight: 700, color: "var(--text-primary)", marginBottom: "0.35rem" }}>
        {title}
      </h4>
      <p style={{ fontSize: "0.84rem", color: "var(--text-secondary)", maxWidth: "520px", margin: "0 auto 1.5rem auto" }}>
        {subtitle}
      </p>

      <div style={{ maxWidth: "540px", margin: "0 auto", textAlign: "left", display: "flex", flexDirection: "column", gap: "0.6rem" }}>
        {DIAGNOSIS_STAGES.map((stg, idx) => {
          const isDone = diagnosisStep > idx;
          const isCurrent = diagnosisStep === idx;
          return (
            <div
              key={stg.id}
              style={{
                display: "flex",
                alignItems: "center",
                gap: "0.75rem",
                padding: "0.65rem 0.9rem",
                borderRadius: "var(--radius-sm)",
                backgroundColor: isCurrent ? "#FFF7EA" : isDone ? "var(--success-bg)" : "#FFFFFF",
                border: `1px solid ${isCurrent ? "rgba(225, 155, 56, 0.45)" : isDone ? "var(--success-border)" : "var(--border-subtle)"}`,
                transition: "all 0.3s ease",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", justifyContent: "center", width: "20px", height: "20px", flexShrink: 0 }}>
                {isDone ? (
                  <CheckCircle2 size={16} color="var(--success)" />
                ) : isCurrent ? (
                  <Loader2 size={14} className="spin" color="var(--accent-primary-hover)" />
                ) : (
                  <div style={{ width: "8px", height: "8px", borderRadius: "50%", backgroundColor: "var(--text-muted)", opacity: 0.4 }} />
                )}
              </div>
              <div style={{ flex: 1, minWidth: 0 }}>
                <div style={{ fontSize: "0.82rem", fontWeight: isCurrent ? 700 : 500, color: isCurrent ? "#9A5F0D" : isDone ? "var(--text-primary)" : "var(--text-muted)" }}>
                  {stg.label}
                </div>
                <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", marginTop: "1px" }}>
                  {stg.desc}
                </div>
              </div>
            </div>
          );
        })}
      </div>

      <div style={{ marginTop: "1.25rem", fontSize: "0.76rem", color: "var(--text-muted)", display: "flex", alignItems: "center", justifyContent: "center", gap: "0.4rem" }}>
        <Sparkles size={13} color="var(--accent-primary-hover)" />
        <span>Analyzing issue and grounding findings in indexed repository evidence</span>
      </div>
    </div>
  );

  const handleCopy = (text: string, type: "patch" | "test" | "reply") => {
    navigator.clipboard.writeText(text);
    if (type === "patch") {
      setCopiedPatch(true);
      setTimeout(() => setCopiedPatch(false), 2000);
    } else if (type === "test") {
      setCopiedTest(true);
      setTimeout(() => setCopiedTest(false), 2000);
    } else {
      setCopiedReply(true);
      setTimeout(() => setCopiedReply(false), 2000);
    }
  };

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
          style={{ fontSize: "0.68rem", padding: "2px 8px" }}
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
          style={{ fontSize: "0.68rem", padding: "2px 8px" }}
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
          style={{ fontSize: "0.68rem", padding: "2px 8px", opacity: 0.75 }}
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
        <span className="badge badge-open" style={{ fontSize: "0.7rem" }} title="Triage generated via multi-stage AI analysis">
          <Sparkles size={10} />
          AI Analysis
        </span>
      );
    }
    if (source === "partial_fallback") {
      return (
        <span className="badge badge-warning" style={{ fontSize: "0.7rem" }} title="Hybrid result combining AI reasoning and static code analysis">
          Hybrid Analysis
        </span>
      );
    }
    if (source === "deterministic_fallback") {
      return (
        <span className="badge badge-label" style={{ fontSize: "0.7rem" }} title="Result generated via automated static code heuristics">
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
    let color = "#E8DFDB";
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
      color = "#f6c177";
      bg = "rgba(225, 155, 56, 0.14)";
    }

    return (
      <div
        key={idx}
        style={{
          padding: "2px 10px",
          backgroundColor: bg,
          color: color,
          fontFamily: "var(--font-mono)",
          fontSize: "0.8125rem",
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
    <div className="modal-overlay" onClick={onClose} role="dialog" aria-modal="true" aria-label="Issue Details and AI Analysis">
      <div
        className="modal-content"
        onClick={(e) => e.stopPropagation()}
        style={{
          maxWidth: "920px",
          width: "96%",
          maxHeight: "90vh",
          display: "flex",
          flexDirection: "column",
          padding: "1.85rem",
        }}
      >
        {/* Modal Header */}
        <div className="modal-header" style={{ alignItems: "flex-start", gap: "1rem", flexShrink: 0 }}>
          <div style={{ flex: 1, minWidth: 0 }}>
            <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginBottom: "0.45rem", flexWrap: "wrap" }}>
              <span
                className={`badge ${
                  issue.state.toLowerCase() === "open" ? "badge-open" : "badge-closed"
                }`}
              >
                {issue.state.toUpperCase()}
              </span>

              <span style={{ fontFamily: "var(--font-mono)", color: "var(--text-muted)", fontSize: "0.85rem", fontWeight: 700 }}>
                #{issue.issue_number}
              </span>

              {analysis && (
                <>
                  <span className="badge badge-amber" style={{ textTransform: "capitalize" }}>
                    {(analysis.field_provenance?.category === "ai_validated" || (!analysis.field_provenance?.category && analysis.triage_source === "ai_langgraph")) && (
                      <Sparkles size={11} />
                    )}
                    {analysis.category.replace("_", " ")}
                  </span>
                  <span className="badge" style={getPriorityStyle(analysis.priority)}>
                    {analysis.priority}
                  </span>
                  {renderTriageSourceBadge(analysis.triage_source)}
                  {analysis.llm_provider && (
                    <span className="badge badge-label" style={{ fontSize: "0.7rem" }}>
                      {formatProviderSummary(analysis)}
                    </span>
                  )}
                  {(() => {
                    const fallbackBadge = getFallbackBadgeInfo(analysis);
                    if (!fallbackBadge) return null;
                    return (
                      <span className="badge badge-warning" style={{ fontSize: "0.7rem" }} title={fallbackBadge.title}>
                        {fallbackBadge.label}
                      </span>
                    );
                  })()}
                </>
              )}
            </div>

            <h2 className="modal-title" style={{ fontSize: "1.28rem", lineHeight: 1.38, wordBreak: "break-word" }}>
              {issue.title}
            </h2>
          </div>

          <button className="close-btn" onClick={onClose} aria-label="Close dialog">
            <X size={18} />
          </button>
        </div>

        {/* Tab Navigation */}
        <div className="tabs-nav" style={{ flexShrink: 0 }}>
          <button
            className={`tab-btn ${activeTab === "details" ? "active" : ""}`}
            onClick={() => setActiveTab("details")}
          >
            <span>Issue Details</span>
          </button>

          <button
            className={`tab-btn ${activeTab === "diagnosis" ? "active" : ""}`}
            onClick={() => setActiveTab("diagnosis")}
          >
            <Cpu size={14} />
            <span>AI Diagnostic Inspector</span>
            {analysis && (
              <span
                className="badge badge-label"
                style={{
                  fontSize: "0.66rem",
                  backgroundColor: activeTab === "diagnosis" ? "rgba(255,255,255,0.22)" : "var(--accent-soft)",
                  color: activeTab === "diagnosis" ? "#FFFFFF" : "#9A5F0D",
                }}
              >
                Ready
              </span>
            )}
          </button>

          <button
            className={`tab-btn ${activeTab === "solution" ? "active" : ""}`}
            onClick={() => setActiveTab("solution")}
          >
            <Wrench size={14} />
            <span>Proposed Solution</span>
            {(analysis?.proposed_code_patch || (analysis?.implementation_steps && analysis.implementation_steps.length > 0) || analysis?.fix_target_file || analysis?.solution_summary || analysis?.patch_explanation) && (
              <span
                className="badge badge-label"
                style={{
                  fontSize: "0.66rem",
                  backgroundColor: activeTab === "solution" ? "rgba(255,255,255,0.22)" : "var(--success-bg)",
                  color: activeTab === "solution" ? "#FFFFFF" : "var(--success-text)",
                }}
              >
                Ready
              </span>
            )}
          </button>

          <button
            className={`tab-btn ${activeTab === "assist" ? "active" : ""}`}
            onClick={() => setActiveTab("assist")}
          >
            <GitCompare size={14} />
            <span>Duplicates &amp; Draft Reply</span>
          </button>
        </div>

        {/* Modal Scrollable Body */}
        <div style={{ flex: 1, overflowY: "auto", paddingRight: "0.25rem" }}>
          {activeTab === "details" ? (
            <>
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: "1.25rem",
                  flexWrap: "wrap",
                  padding: "0.8rem 1rem",
                  backgroundColor: "#FAF6F4",
                  borderRadius: "var(--radius-md)",
                  border: "1px solid var(--border-subtle)",
                  marginBottom: "1.25rem",
                  fontSize: "0.82rem",
                  color: "var(--text-secondary)",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
                  <User size={14} color="var(--accent-primary-hover)" />
                  <span>
                    Author: <strong style={{ color: "var(--text-primary)" }}>{issue.author || "Unknown"}</strong>
                  </span>
                </div>

                <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
                  <Calendar size={14} color="var(--text-muted)" />
                  <span>{new Date(issue.created_at).toLocaleString()}</span>
                </div>

                <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
                  <MessageSquare size={14} color="var(--text-muted)" />
                  <span>{issue.comments_count} Comments</span>
                </div>

                <a
                  href={issue.html_url}
                  target="_blank"
                  rel="noreferrer"
                  style={{
                    marginLeft: "auto",
                    display: "flex",
                    alignItems: "center",
                    gap: "0.35rem",
                    color: "var(--accent-primary-hover)",
                    textDecoration: "none",
                    fontWeight: 600,
                  }}
                >
                  <span>View on GitHub</span>
                  <ExternalLink size={13} />
                </a>
              </div>

              {issue.labels && issue.labels.length > 0 && (
                <div style={{ marginBottom: "1.25rem" }}>
                  <div style={{ display: "flex", alignItems: "center", gap: "0.35rem", marginBottom: "0.5rem", fontSize: "0.75rem", fontWeight: 700, color: "var(--text-muted)", letterSpacing: "0.04em", textTransform: "uppercase" }}>
                    <Tag size={12} />
                    <span>Labels</span>
                  </div>
                  <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap" }}>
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
                </div>
              )}

              <div>
                <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", marginBottom: "0.5rem", fontWeight: 700, letterSpacing: "0.04em", textTransform: "uppercase" }}>
                  Description
                </div>

                <div
                  style={{
                    backgroundColor: "#FAF6F4",
                    border: "1px solid var(--border-subtle)",
                    borderRadius: "var(--radius-md)",
                    padding: "1.1rem",
                    fontSize: "0.88rem",
                    color: "var(--text-primary)",
                    whiteSpace: "pre-wrap",
                    wordBreak: "break-word",
                    lineHeight: 1.65,
                    maxHeight: "360px",
                    overflowY: "auto",
                  }}
                >
                  {issue.body || "No description provided."}
                </div>
              </div>
            </>
          ) : activeTab === "diagnosis" ? (
            <div>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "1.25rem", flexWrap: "wrap", gap: "0.75rem" }}>
                <div>
                  <h3 style={{ fontSize: "1.05rem", fontWeight: 700 }}>Issue Triage &amp; Evidence Analysis</h3>
                  <p style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>
                    Type-aware issue analysis, evidence-based priority triage, and 4-way source separation
                  </p>
                </div>

                <button className="btn btn-primary btn-sm" onClick={handleRunDiagnosis} disabled={loadingAnalysis}>
                  {loadingAnalysis ? (
                    <>
                      <Loader2 size={13} className="spin" />
                      <span>Diagnosing...</span>
                    </>
                  ) : (
                    <>
                      <RefreshCw size={13} />
                      <span>{analysis ? "Re-run Triage" : "Run Triage"}</span>
                    </>
                  )}
                </button>
              </div>

              {analysisError && (
                <div className="alert alert-danger">
                  <AlertCircle size={16} style={{ flexShrink: 0, marginTop: "2px" }} />
                  <div>{analysisError}</div>
                </div>
              )}

              {loadingAnalysis && !analysis && (
                renderDiagnosisProgressCard(
                  "Diagnosing Issue & Investigating Root Cause...",
                  "Extracting failure mechanisms, performing hybrid retrieval, and validating repository citations."
                )
              )}

              {!loadingAnalysis && !analysis && (
                <div className="empty-state" style={{ padding: "3rem 1.5rem" }}>
                  <Cpu size={36} className="empty-state-icon" />
                  <h4 className="empty-state-title">No Triage Report Available</h4>
                  <p className="empty-state-desc">
                    Run triage to classify the issue and inspect available evidence. Repository files are shown only when matching indexed source is found.
                  </p>
                  <button className="btn btn-primary btn-sm" onClick={handleRunDiagnosis} disabled={loadingAnalysis}>
                    <Sparkles size={14} />
                    <span>Run Triage</span>
                  </button>
                </div>
              )}

              {analysis && (
                <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
                  {analysis.field_provenance && Object.keys(analysis.field_provenance).length > 0 && (
                    <div
                      className="card"
                      style={{
                        padding: "0.75rem 1rem",
                        backgroundColor: "#FAF6F4",
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        flexWrap: "wrap",
                        gap: "0.5rem",
                      }}
                    >
                      <span style={{ fontSize: "0.73rem", color: "var(--text-muted)", fontWeight: 700 }}>
                        Field Provenance:
                      </span>
                      <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap", alignItems: "center" }}>
                        {analysis.field_provenance.category && (
                          <span style={{ fontSize: "0.73rem", color: "var(--text-secondary)" }}>
                            Category: {renderFieldProvenanceBadge(analysis.field_provenance.category)}
                          </span>
                        )}
                        {analysis.field_provenance.priority && (
                          <span style={{ fontSize: "0.73rem", color: "var(--text-secondary)" }}>
                            Priority: {renderFieldProvenanceBadge(analysis.field_provenance.priority)}
                          </span>
                        )}
                        {analysis.field_provenance.priority_rationale && (
                          <span style={{ fontSize: "0.73rem", color: "var(--text-secondary)" }}>
                            Rationale: {renderFieldProvenanceBadge(analysis.field_provenance.priority_rationale)}
                          </span>
                        )}
                        {analysis.field_provenance.root_cause && (
                          <span style={{ fontSize: "0.73rem", color: "var(--text-secondary)" }}>
                            Root Cause: {renderFieldProvenanceBadge(analysis.field_provenance.root_cause)}
                          </span>
                        )}
                        {analysis.field_provenance.recommended_solution && (
                          <span style={{ fontSize: "0.73rem", color: "var(--text-secondary)" }}>
                            Solution: {renderFieldProvenanceBadge(analysis.field_provenance.recommended_solution)}
                          </span>
                        )}
                      </div>
                    </div>
                  )}

                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "0.85rem" }}>
                    <div className="card" style={{ padding: "1rem", background: "#FAF6F4" }}>
                      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                        <span style={{ fontSize: "0.72rem", color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", fontWeight: 700 }}>
                          Classification
                        </span>
                        {renderFieldProvenanceBadge(analysis.field_provenance?.category, "Category")}
                      </div>
                      <div style={{ fontSize: "1rem", fontWeight: 700, marginTop: "0.3rem", textTransform: "capitalize" }}>
                        {analysis.category.replace("_", " ")}
                      </div>
                      <span style={{ fontSize: "0.76rem", color: "var(--text-secondary)" }}>
                        {analysis.triage_source === "ai_langgraph"
                          ? "AI semantic reasoning"
                          : analysis.triage_source === "partial_fallback"
                          ? "Hybrid AI and static analysis"
                          : analysis.triage_source === "deterministic_fallback"
                          ? "Static classification"
                          : "Issue classification from repository analysis"}
                      </span>
                    </div>

                    <div className="card" style={{ padding: "1rem", background: "#FAF6F4" }}>
                      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                        <span style={{ fontSize: "0.72rem", color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", fontWeight: 700 }}>
                          Priority Triage
                        </span>
                        {renderFieldProvenanceBadge(analysis.field_provenance?.priority, "Priority")}
                      </div>
                      <div style={{ display: "flex", alignItems: "center", gap: "0.4rem", marginTop: "0.3rem", flexWrap: "wrap" }}>
                        <span className="badge" style={getPriorityStyle(analysis.priority)}>
                          {analysis.priority}
                        </span>
                        {renderTriageSourceBadge(analysis.triage_source)}
                      </div>
                      {analysis.llm_provider && (
                        <span style={{ fontSize: "0.75rem", color: "var(--text-muted)", display: "block", marginTop: "0.3rem" }}>
                          Engine: {formatProviderSummary(analysis)}
                        </span>
                      )}
                      {(() => {
                        const fallbackBadge = getFallbackBadgeInfo(analysis);
                        const artifactBadges = getArtifactProviderBadges(analysis);
                        return (
                          <>
                            {fallbackBadge && (
                              <div style={{ marginTop: "0.3rem" }}>
                                <span className="badge badge-warning" style={{ fontSize: "0.68rem" }} title={fallbackBadge.title}>
                                  {fallbackBadge.label}
                                </span>
                              </div>
                            )}
                            {artifactBadges.length > 0 && (
                              <div style={{ display: "flex", gap: "0.35rem", flexWrap: "wrap", marginTop: "0.35rem" }}>
                                {artifactBadges.map((item) => (
                                  <span key={item.key} className="badge badge-label" style={{ fontSize: "0.68rem", backgroundColor: "#FFFFFF" }}>
                                    {item.label}: {item.provider}
                                  </span>
                                ))}
                              </div>
                            )}
                          </>
                        );
                      })()}
                      {analysis.priority_rationale && (
                        <div style={{ marginTop: "0.45rem" }}>
                          <div style={{ display: "flex", alignItems: "center", gap: "0.35rem", marginBottom: "0.2rem" }}>
                            <span style={{ fontSize: "0.7rem", color: "var(--text-muted)", fontWeight: 600 }}>
                              Rationale:
                            </span>
                            {renderFieldProvenanceBadge(analysis.field_provenance?.priority_rationale, "Rationale")}
                          </div>
                          <span style={{ display: "block", fontSize: "0.76rem", color: "var(--text-secondary)" }}>
                            {analysis.priority_rationale}
                          </span>
                        </div>
                      )}
                    </div>

                    <div className="card" style={{ padding: "1rem", background: "#FAF6F4" }}>
                      <span style={{ fontSize: "0.72rem", color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", fontWeight: 700 }}>
                        Signals Detected
                      </span>
                      <div style={{ display: "flex", gap: "0.4rem", marginTop: "0.45rem", flexWrap: "wrap" }}>
                        <span className={`badge ${analysis.stack_trace_detected ? "badge-open" : "badge-label"}`} style={{ fontSize: "0.72rem" }}>
                          Stack Trace: {analysis.stack_trace_detected ? "Yes" : "No"}
                        </span>
                        <span className={`badge ${analysis.reproduction_steps_detected ? "badge-open" : "badge-label"}`} style={{ fontSize: "0.72rem" }}>
                          Repro Steps: {analysis.reproduction_steps_detected ? "Yes" : "No"}
                        </span>
                      </div>
                    </div>
                  </div>

                  {analysis.root_cause_hypothesis && (
                    <div
                      className="card"
                      style={{
                        padding: "1.15rem 1.3rem",
                        backgroundColor: "#FFF7EA",
                        border: "1px solid rgba(225, 155, 56, 0.35)",
                      }}
                    >
                      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "0.55rem", flexWrap: "wrap", gap: "0.5rem" }}>
                        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
                          <Lightbulb size={16} color="var(--accent-primary-hover)" />
                          <span style={{ fontSize: "0.9rem", fontWeight: 700, color: "var(--text-primary)" }}>
                            Issue Analysis &amp; Evidence
                          </span>
                          {renderFieldProvenanceBadge(analysis.field_provenance?.root_cause, "Root Cause")}
                        </div>
                        <span className="badge badge-amber" style={{ textTransform: "capitalize" }}>
                          {analysis.category === "bug"
                            ? "Suspected Root Cause"
                            : analysis.category === "documentation"
                            ? "Documentation Clarification"
                            : analysis.category === "feature_request"
                            ? "Requirements & Architecture"
                            : analysis.category === "question"
                            ? "Evidence-Backed Answer"
                            : "Optimization Analysis"}
                        </span>
                      </div>
                      <p style={{ fontSize: "0.86rem", color: "var(--text-primary)", lineHeight: 1.6, whiteSpace: "pre-wrap" }}>
                        {analysis.root_cause_hypothesis}
                      </p>
                    </div>
                  )}

                  {/* 4-Way Evidence Breakdown */}
                  <div>
                    <div style={{ marginBottom: "0.65rem" }}>
                      <span style={{ fontSize: "0.75rem", color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", fontWeight: 700 }}>
                        Four-Way Evidence Breakdown
                      </span>
                      <p style={{ fontSize: "0.76rem", color: "var(--text-secondary)", margin: "0.15rem 0 0" }}>
                        Separating reporter claims, repository-verified facts with citations, AI hypotheses, and unknowns
                      </p>
                    </div>

                    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: "0.85rem" }}>
                      <div className="card" style={{ padding: "0.95rem 1.05rem", borderLeft: "3px solid #3B82F6", background: "#FAF6F4" }}>
                        <strong style={{ color: "#1D4ED8", fontSize: "0.82rem", display: "block", marginBottom: "0.45rem" }}>
                          1. Reporter-Provided Claims
                        </strong>
                        {(analysis.reporter_claims && analysis.reporter_claims.length > 0) ? (
                          <ul style={{ margin: 0, paddingLeft: "1.1rem", color: "var(--text-secondary)", fontSize: "0.79rem" }}>
                            {analysis.reporter_claims.slice(0, 6).map((claim, idx) => (
                              <li key={idx} style={{ marginBottom: "0.25rem" }}>
                                <strong>{claim.label}:</strong> {claim.url ? <a href={claim.url} target="_blank" rel="noreferrer">{claim.value}</a> : claim.value}
                              </li>
                            ))}
                          </ul>
                        ) : analysis.issue_facts?.length > 0 ? (
                          <ul style={{ margin: 0, paddingLeft: "1.1rem", color: "var(--text-secondary)", fontSize: "0.79rem" }}>
                            {analysis.issue_facts.slice(0, 6).map((fact, index) => (
                              <li key={`${fact.kind}-${index}`} style={{ marginBottom: "0.25rem" }}>
                                <strong>{fact.label}:</strong> {fact.url ? <a href={fact.url} target="_blank" rel="noreferrer">{fact.value}</a> : fact.value}
                              </li>
                            ))}
                          </ul>
                        ) : (
                          <span style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>No specific claims parsed.</span>
                        )}
                      </div>

                      <div className="card" style={{ padding: "0.95rem 1.05rem", borderLeft: "3px solid var(--success)", background: "#FAF6F4" }}>
                        <strong style={{ color: "var(--success-text)", fontSize: "0.82rem", display: "block", marginBottom: "0.45rem" }}>
                          2. Repository-Verified Facts (Citations)
                        </strong>
                        {analysis.repository_evidence?.length > 0 ? (
                          <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
                            {analysis.repository_evidence.slice(0, 3).map((ev, index) => (
                              <div key={`${ev.file_path}-${ev.start_line}-${index}`} style={{ fontSize: "0.76rem" }}>
                                <code style={{ color: "var(--success-text)", fontSize: "0.75rem", fontWeight: 700 }}>
                                  {ev.file_path}:L{ev.start_line}-L{ev.end_line}
                                </code>
                                <pre className="code-container" style={{ margin: "0.25rem 0 0", padding: "0.4rem 0.6rem", fontSize: "0.725rem", maxHeight: "110px", overflow: "auto" }}>
                                  {ev.snippet}
                                </pre>
                              </div>
                            ))}
                          </div>
                        ) : (
                          <span style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                            No matching source evidence indexed in repository yet.
                          </span>
                        )}
                      </div>

                      <div className="card" style={{ padding: "0.95rem 1.05rem", borderLeft: "3px solid var(--accent-primary)", background: "#FAF6F4" }}>
                        <strong style={{ color: "#9A5F0D", fontSize: "0.82rem", display: "block", marginBottom: "0.45rem" }}>
                          3. AI Hypotheses (Unverified)
                        </strong>
                        {analysis.ai_hypotheses && analysis.ai_hypotheses.length > 0 ? (
                          <ul style={{ margin: 0, paddingLeft: "1.1rem", color: "var(--text-secondary)", fontSize: "0.79rem" }}>
                            {analysis.ai_hypotheses.map((hyp, i) => (
                              <li key={i} style={{ marginBottom: "0.25rem" }}>{hyp}</li>
                            ))}
                          </ul>
                        ) : (
                          <p style={{ margin: 0, fontSize: "0.79rem", color: "var(--text-secondary)", lineHeight: 1.45 }}>
                            {analysis.root_cause_hypothesis?.slice(0, 220) || "Hypothesis requires repository verification."}
                          </p>
                        )}
                      </div>

                      <div className="card" style={{ padding: "0.95rem 1.05rem", borderLeft: "3px solid var(--warning)", background: "#FAF6F4" }}>
                        <strong style={{ color: "var(--warning-text)", fontSize: "0.82rem", display: "block", marginBottom: "0.45rem" }}>
                          4. Unknowns &amp; Missing Context
                        </strong>
                        {(analysis.unknowns && analysis.unknowns.length > 0) ? (
                          <ul style={{ margin: 0, paddingLeft: "1.1rem", color: "var(--text-secondary)", fontSize: "0.79rem" }}>
                            {analysis.unknowns.map((unk, i) => (
                              <li key={i} style={{ marginBottom: "0.25rem" }}>{unk}</li>
                            ))}
                          </ul>
                        ) : analysis.assumptions?.length > 0 ? (
                          <ul style={{ margin: 0, paddingLeft: "1.1rem", color: "var(--text-secondary)", fontSize: "0.79rem" }}>
                            {analysis.assumptions.map((assumption, index) => (
                              <li key={index} style={{ marginBottom: "0.25rem" }}>{assumption}</li>
                            ))}
                          </ul>
                        ) : (
                          <span style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>None identified.</span>
                        )}
                      </div>
                    </div>
                  </div>

                  <div style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
                    Repository source index: <strong>{analysis.repository_index_status || "unknown"}</strong>
                    {analysis.repository_indexed_at && ` (updated ${new Date(analysis.repository_indexed_at).toLocaleString()})`}
                  </div>

                  {analysis.affected_components && analysis.affected_components.length > 0 && (
                    <div>
                      <span style={{ fontSize: "0.75rem", color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", display: "block", marginBottom: "0.4rem", fontWeight: 700 }}>
                        Affected Components &amp; Modules
                      </span>
                      <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap" }}>
                        {analysis.affected_components.map((c, i) => (
                          <span key={i} className="badge badge-label" style={{ fontFamily: "var(--font-mono)", fontSize: "0.75rem" }}>
                            {c}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {analysis.extracted_stack_trace && (
                    <div>
                      <div style={{ display: "flex", alignItems: "center", gap: "0.4rem", marginBottom: "0.4rem" }}>
                        <Terminal size={14} color="var(--warning)" />
                        <span style={{ fontSize: "0.75rem", color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", fontWeight: 700 }}>
                          Extracted Stack Trace
                        </span>
                      </div>
                      <div className="code-container" style={{ padding: "0.85rem 1rem", maxHeight: "200px" }}>
                        <pre style={{ margin: 0, color: "#fca5a5" }}>{analysis.extracted_stack_trace}</pre>
                      </div>
                    </div>
                  )}

                  {analysis.recommendations && analysis.recommendations.length > 0 && (
                    <div>
                      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "0.5rem", flexWrap: "wrap", gap: "0.5rem" }}>
                        <span style={{ fontSize: "0.75rem", color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", fontWeight: 700 }}>
                          Actionable Recommendations
                        </span>
                        {renderFieldProvenanceBadge(analysis.field_provenance?.recommended_solution, "Recommendations")}
                      </div>
                      <div style={{ display: "flex", flexDirection: "column", gap: "0.55rem" }}>
                        {analysis.recommendations.map((rec, i) => (
                          <div key={i} className="card" style={{ padding: "0.85rem 1rem", display: "flex", alignItems: "flex-start", gap: "0.75rem", background: "#FAF6F4" }}>
                            <div
                              style={{
                                width: "7px",
                                height: "7px",
                                borderRadius: "50%",
                                backgroundColor:
                                  rec.severity === "critical"
                                    ? "var(--danger)"
                                    : rec.severity === "warning"
                                    ? "var(--warning)"
                                    : "var(--success)",
                                marginTop: "6px",
                                flexShrink: 0,
                              }}
                            />
                            <div>
                              <strong style={{ fontSize: "0.85rem", color: "var(--text-primary)" }}>{rec.action_title}</strong>
                              <p style={{ fontSize: "0.8rem", color: "var(--text-secondary)", marginTop: "0.2rem" }}>{rec.rationale}</p>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          ) : activeTab === "solution" ? (
            <div>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "1rem", flexWrap: "wrap", gap: "0.75rem" }}>
                <div>
                  <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
                    <h3 style={{ fontSize: "1.05rem", fontWeight: 700, margin: 0 }}>Proposed Solution</h3>
                    {renderFieldProvenanceBadge(analysis?.field_provenance?.recommended_solution, "Solution")}
                  </div>
                  <p style={{ fontSize: "0.8rem", color: "var(--text-secondary)", marginTop: "0.25rem" }}>
                    Issue-specific fix, concrete implementation steps, diff patch, and validation tests
                  </p>
                </div>

                <button className="btn btn-accent btn-sm" onClick={handleRunDiagnosis} disabled={loadingAnalysis}>
                  {loadingAnalysis ? (
                    <>
                      <Loader2 size={14} className="spin" />
                      <span>Generating Patch...</span>
                    </>
                  ) : (
                    <>
                      <Wrench size={14} />
                      <span>{analysis?.proposed_code_patch ? "Re-generate Patch Solution" : "Generate Patch Solution"}</span>
                    </>
                  )}
                </button>
              </div>

              <div className="alert alert-info" style={{ marginBottom: "1.25rem" }}>
                <AlertCircle size={15} style={{ flexShrink: 0, marginTop: "2px" }} />
                <div>
                  <strong>Read-Only Advisory:</strong> RepoMind is an analysis tool and does not automatically modify GitHub repositories or issues. Verify all suggested code changes and execute validation tests before applying.
                </div>
              </div>

              {loadingAnalysis ? (
                renderDiagnosisProgressCard(
                  "Generating AI Proposed Solution & Patch...",
                  "Formulating architectural fix, synthesizing unified diff patch, and writing verification tests."
                )
              ) : analysisError ? (
                <div className="empty-state" style={{ padding: "3rem 1.5rem" }}>
                  <AlertCircle size={36} style={{ color: "var(--danger)", marginBottom: "0.75rem" }} />
                  <h4 className="empty-state-title" style={{ color: "var(--danger-text)" }}>Failed to Generate Proposed Solution</h4>
                  <p className="empty-state-desc">{analysisError}</p>
                  <button className="btn btn-primary btn-sm" onClick={handleRunDiagnosis} disabled={loadingAnalysis}>
                    <Sparkles size={14} />
                    <span>Retry Diagnosis</span>
                  </button>
                </div>
              ) : !analysis?.proposed_code_patch && (!analysis?.implementation_steps || analysis.implementation_steps.length === 0) && !analysis?.fix_target_file && !analysis?.patch_explanation && !analysis?.solution_summary ? (
                <div className="empty-state" style={{ padding: "3rem 1.5rem" }}>
                  <Wrench size={36} className="empty-state-icon" />
                  <h4 className="empty-state-title">{analysis ? "No Verified Patch Available" : "No Code Patch Generated"}</h4>
                  <p className="empty-state-desc">
                    {analysis?.patch_explanation || "Run diagnosis to inspect the issue and generate a grounded proposal."}
                  </p>
                  <button className="btn btn-accent btn-sm" onClick={handleRunDiagnosis} disabled={loadingAnalysis}>
                    <Wrench size={14} />
                    <span>Generate Patch Solution</span>
                  </button>
                </div>
              ) : (
                <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
                  {analysis?.fix_target_file && (
                    <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", padding: "0.7rem 0.95rem", backgroundColor: "#FAF6F4", border: "1px solid var(--border-subtle)", borderRadius: "var(--radius-sm)", fontSize: "0.825rem", flexWrap: "wrap" }}>
                      <FileCode size={15} color="var(--accent-primary-hover)" />
                      <span style={{ color: "var(--text-muted)" }}>
                        {analysis.fix_target_file.includes(",") ? "Target Files:" : "Target File:"}
                      </span>
                      {analysis.fix_target_file.split(",").map((f) => (
                        <code key={f.trim()} style={{ color: "var(--text-primary)", fontWeight: 700 }}>
                          {f.trim()}
                        </code>
                      ))}
                    </div>
                  )}

                  {analysis?.implementation_steps && analysis.implementation_steps.length > 0 && (
                    <div className="card" style={{ padding: "1rem", backgroundColor: "#FAF6F4" }}>
                      <span style={{ fontSize: "0.75rem", fontWeight: 700, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", display: "block", marginBottom: "0.6rem" }}>
                        Concrete Implementation Steps
                      </span>
                      <div style={{ display: "flex", flexDirection: "column", gap: "0.45rem" }}>
                        {analysis.implementation_steps.map((step, idx) => (
                          <div key={idx} style={{ display: "flex", alignItems: "flex-start", gap: "0.6rem", fontSize: "0.825rem", color: "var(--text-primary)", lineHeight: 1.5 }}>
                            <span style={{ display: "inline-flex", alignItems: "center", justifyContent: "center", width: "20px", height: "20px", borderRadius: "50%", backgroundColor: "var(--accent-soft)", color: "#9A5F0D", fontSize: "0.7rem", fontWeight: 700, flexShrink: 0, marginTop: "1px" }}>
                              {idx + 1}
                            </span>
                            <span>{step}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {analysis?.patch_explanation && (
                    <div className="card" style={{ padding: "1rem", backgroundColor: "var(--success-bg)", border: "1px solid var(--success-border)" }}>
                      <span style={{ fontSize: "0.8rem", fontWeight: 700, color: "var(--success-text)", display: "block", marginBottom: "0.3rem" }}>
                        Solution Rationale &amp; Design
                      </span>
                      <p style={{ fontSize: "0.84rem", color: "var(--text-primary)", lineHeight: 1.55, whiteSpace: "pre-wrap" }}>
                        {analysis.patch_explanation}
                      </p>
                    </div>
                  )}

                  {analysis?.proposed_code_patch && (
                    <div>
                      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "0.45rem" }}>
                        <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
                          <Code2 size={14} color="var(--accent-primary-hover)" />
                          <span style={{ fontSize: "0.75rem", color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", fontWeight: 700 }}>
                            Unified Code Diff Patch
                          </span>
                        </div>

                        <button className="btn btn-secondary btn-sm" onClick={() => handleCopy(analysis.proposed_code_patch!, "patch")}>
                          {copiedPatch ? <Check size={12} color="var(--success)" /> : <Copy size={12} />}
                          <span>{copiedPatch ? "Copied Patch!" : "Copy Patch"}</span>
                        </button>
                      </div>

                      <div className="code-container" style={{ maxHeight: "300px", padding: "0.5rem 0" }}>
                        {analysis.proposed_code_patch.split("\n").map((line, idx) => renderDiffLine(line, idx))}
                      </div>
                    </div>
                  )}

                  {analysis?.verification_test_code && (
                    <div>
                      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "0.45rem" }}>
                        <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
                          <CheckCircle2 size={14} color="var(--success)" />
                          <span style={{ fontSize: "0.75rem", color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", fontWeight: 700 }}>
                            Automated Verification &amp; Regression Test
                          </span>
                        </div>

                        <button className="btn btn-secondary btn-sm" onClick={() => handleCopy(analysis.verification_test_code!, "test")}>
                          {copiedTest ? <Check size={12} color="var(--success)" /> : <Copy size={12} />}
                          <span>{copiedTest ? "Copied Test!" : "Copy Test"}</span>
                        </button>
                      </div>

                      <div className="code-container" style={{ padding: "0.85rem 1rem", maxHeight: "250px" }}>
                        <pre style={{ margin: 0, color: "#93c5fd" }}>{analysis.verification_test_code}</pre>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          ) : (
            /* TAB 4: DUPLICATES & DRAFT REPLY */
            <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
              {assistError && (
                <div className="alert alert-danger">
                  <AlertCircle size={16} />
                  <span>{assistError}</span>
                </div>
              )}

              {/* Duplicate Candidates Card */}
              <div className="card" style={{ background: "#FAF6F4" }}>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "0.75rem", marginBottom: "0.85rem", flexWrap: "wrap" }}>
                  <div>
                    <h4 style={{ fontSize: "0.95rem", fontWeight: 700 }}>Similar &amp; Duplicate Issues</h4>
                    <p style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
                      Compare this issue against existing issues in the same repository.
                    </p>
                  </div>
                  <button className="btn btn-secondary btn-sm" onClick={handleFindDuplicates} disabled={loadingDuplicates}>
                    {loadingDuplicates ? <Loader2 size={13} className="spin" /> : <GitCompare size={13} />}
                    <span>{loadingDuplicates ? "Scanning..." : "Check Duplicates"}</span>
                  </button>
                </div>

                {duplicates && duplicates.candidates.length === 0 && (
                  <p style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
                    No similar duplicate issue candidates detected in this repository.
                  </p>
                )}

                {duplicates && duplicates.candidates.length > 0 && (
                  <div style={{ display: "flex", flexDirection: "column", gap: "0.6rem" }}>
                    {duplicates.candidates.map((cand) => (
                      <div
                        key={cand.issue_id}
                        style={{
                          padding: "0.75rem 0.9rem",
                          borderRadius: "var(--radius-sm)",
                          background: "#FFFFFF",
                          border: "1px solid var(--border-subtle)",
                        }}
                      >
                        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "0.5rem", flexWrap: "wrap" }}>
                          <button
                            type="button"
                            onClick={() => handleOpenCandidateIssue(cand.issue_id)}
                            style={{
                              background: "none",
                              border: "none",
                              color: "var(--text-primary)",
                              fontWeight: 700,
                              fontSize: "0.85rem",
                              cursor: onSelectIssue ? "pointer" : "default",
                              textAlign: "left",
                            }}
                          >
                            #{cand.issue_number}: {cand.title}
                          </button>

                          <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
                            <span className={`badge ${cand.is_duplicate ? "badge-warning" : "badge-label"}`}>
                              {Math.round(cand.similarity_score * 100)}% similar
                            </span>
                            <a href={cand.html_url} target="_blank" rel="noreferrer" className="btn btn-ghost btn-xs" style={{ padding: "2px 6px" }}>
                              <ExternalLink size={12} />
                            </a>
                          </div>
                        </div>
                        <p style={{ fontSize: "0.78rem", color: "var(--text-secondary)", marginTop: "0.3rem" }}>
                          {cand.explanation}
                        </p>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Draft Maintainer Reply Card */}
              <div className="card" style={{ background: "#FAF6F4" }}>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "0.75rem", marginBottom: "0.85rem", flexWrap: "wrap" }}>
                  <div>
                    <h4 style={{ fontSize: "0.95rem", fontWeight: 700 }}>Maintainer Draft Reply</h4>
                    <p style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
                      Generate an evidence-grounded draft response citing relevant repository files.
                    </p>
                  </div>
                  <button className="btn btn-primary btn-sm" onClick={handleGenerateReply} disabled={loadingReply}>
                    {loadingReply ? <Loader2 size={13} className="spin" /> : <MessageSquare size={13} />}
                    <span>{loadingReply ? "Drafting..." : "Draft Reply"}</span>
                  </button>
                </div>

                {draftReply && (
                  <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem" }}>
                    <div
                      style={{
                        padding: "1rem",
                        borderRadius: "var(--radius-sm)",
                        background: "#FFFFFF",
                        border: "1px solid var(--border-subtle)",
                        whiteSpace: "pre-wrap",
                        fontSize: "0.84rem",
                        lineHeight: 1.6,
                      }}
                    >
                      {draftReply.draft_reply}
                    </div>

                    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: "0.5rem" }}>
                      <div style={{ display: "flex", gap: "0.35rem", flexWrap: "wrap" }}>
                        {draftReply.referenced_files.map((f) => (
                          <span key={f} className="badge badge-label" style={{ fontFamily: "var(--font-mono)" }}>
                            {f}
                          </span>
                        ))}
                      </div>
                      <button className="btn btn-secondary btn-sm" onClick={() => handleCopy(draftReply.draft_reply, "reply")}>
                        {copiedReply ? <Check size={12} color="var(--success)" /> : <Copy size={12} />}
                        <span>{copiedReply ? "Copied Draft" : "Copy Draft"}</span>
                      </button>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
