import React, { useEffect, useRef, useState } from "react";
import { apiAddRepository, apiGetJobStatus, apiGetRepoIndexStatus, apiIndexRepoCode } from "../api";
import { CodeIndexStatus, IngestionJob } from "../types";
import {
  AlertCircle,
  ArrowRight,
  Check,
  CheckCircle2,
  Clock,
  Database,
  FileCode2,
  FolderGit2,
  GitBranch,
  Loader2,
  RefreshCw,
  Sparkles,
  X,
} from "lucide-react";

interface AddRepositoryModalProps {
  isOpen: boolean;
  initialInput?: string;
  onClose: () => void;
  onSuccess: (repoName?: string, indexingStatus?: string | null) => void;
}

export const AddRepositoryModal: React.FC<AddRepositoryModalProps> = ({
  isOpen,
  initialInput = "",
  onClose,
  onSuccess,
}) => {
  const [repoInput, setRepoInput] = useState(initialInput);
  const [error, setError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [activeJob, setActiveJob] = useState<IngestionJob | null>(null);
  const [indexStatus, setIndexStatus] = useState<CodeIndexStatus | null>(null);
  const [retryingIndex, setRetryingIndex] = useState(false);
  const pollTimerRef = useRef<number | null>(null);
  const indexPollTimerRef = useRef<number | null>(null);
  const closeTimerRef = useRef<number | null>(null);
  const successNotifiedRef = useRef(false);

  useEffect(() => {
    if (isOpen && initialInput) {
      setRepoInput(initialInput);
    }
  }, [isOpen, initialInput]);

  useEffect(() => {
    return () => {
      if (pollTimerRef.current) {
        clearInterval(pollTimerRef.current);
      }
      if (indexPollTimerRef.current) {
        clearInterval(indexPollTimerRef.current);
      }
      if (closeTimerRef.current) {
        clearTimeout(closeTimerRef.current);
      }
    };
  }, []);

  if (!isOpen) return null;

  const notifySuccessOnce = (repoName?: string, idxState?: string | null) => {
    if (!successNotifiedRef.current) {
      successNotifiedRef.current = true;
      onSuccess(repoName, idxState);
    }
  };

  const startIndexPolling = (repoId: number, repoName?: string) => {
    if (indexPollTimerRef.current) clearInterval(indexPollTimerRef.current);
    let pollErrors = 0;

    const pollOnce = async () => {
      try {
        const idx = await apiGetRepoIndexStatus(repoId);
        pollErrors = 0;
        setIndexStatus(idx);

        if (idx.status === "indexed" || idx.status === "partially_indexed") {
          if (indexPollTimerRef.current) clearInterval(indexPollTimerRef.current);
          setIsSubmitting(false);
          closeTimerRef.current = window.setTimeout(() => {
            closeModal(true);
          }, 1400);
        } else if (idx.status === "failed" || idx.status === "not_indexed") {
          if (indexPollTimerRef.current) clearInterval(indexPollTimerRef.current);
          setIsSubmitting(false);
        }
      } catch (err: any) {
        pollErrors += 1;
        if (pollErrors >= 5 && indexPollTimerRef.current) {
          clearInterval(indexPollTimerRef.current);
          setIsSubmitting(false);
        }
      }
    };

    pollOnce();
    indexPollTimerRef.current = window.setInterval(pollOnce, 1200);
    // Inform parent workspace immediately that repository import finished and indexing started
    notifySuccessOnce(repoName, "pending");
  };

  const startPolling = (jobId: number) => {
    if (pollTimerRef.current) clearInterval(pollTimerRef.current);
    if (indexPollTimerRef.current) clearInterval(indexPollTimerRef.current);
    if (closeTimerRef.current) clearTimeout(closeTimerRef.current);
    let consecutiveErrors = 0;

    pollTimerRef.current = window.setInterval(async () => {
      try {
        const job = await apiGetJobStatus(jobId);
        consecutiveErrors = 0;
        setActiveJob(job);

        if (job.status === "completed") {
          if (pollTimerRef.current) clearInterval(pollTimerRef.current);
          if (job.repository_id) {
            setIndexStatus({
              repository_id: job.repository_id,
              status: "pending",
              total_files: 0,
              indexed_chunks: 0,
              last_indexed_at: null,
              error_message: null,
            });
            startIndexPolling(job.repository_id, job.repository_name);
          } else {
            setIsSubmitting(false);
            notifySuccessOnce(job.repository_name, null);
            closeTimerRef.current = window.setTimeout(() => {
              closeModal(true);
            }, 1400);
          }
        } else if (job.status === "failed") {
          if (pollTimerRef.current) clearInterval(pollTimerRef.current);
          setIsSubmitting(false);
          setError(job.error_message || "Ingestion failed unexpectedly.");
        }
      } catch (err: any) {
        consecutiveErrors += 1;
        console.error("Polling error:", err);
        if (consecutiveErrors >= 5) {
          if (pollTimerRef.current) clearInterval(pollTimerRef.current);
          setIsSubmitting(false);
          setError(err?.message || "Lost connection while checking ingestion progress.");
        }
      }
    }, 1200);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!repoInput.trim()) return;

    setError(null);
    setIsSubmitting(true);
    setActiveJob(null);
    setIndexStatus(null);
    successNotifiedRef.current = false;

    try {
      const res = await apiAddRepository(repoInput.trim());
      setActiveJob({
        id: res.job_id,
        repository_id: null,
        repository_name: res.repository_name,
        status: "pending",
        total_issues_ingested: 0,
        started_at: new Date().toISOString(),
        completed_at: null,
        error_message: null,
      });
      startPolling(res.job_id);
    } catch (err: any) {
      setError(err.message || "Failed to initiate repository ingestion.");
      setIsSubmitting(false);
    }
  };

  const handleRetryIndexing = async () => {
    const repoId = activeJob?.repository_id;
    if (!repoId || retryingIndex) return;
    setRetryingIndex(true);
    setError(null);
    try {
      const queued = await apiIndexRepoCode(repoId, { background: true });
      setIndexStatus(queued);
      setIsSubmitting(true);
      startIndexPolling(repoId, activeJob?.repository_name);
    } catch (err: any) {
      setError(err?.message || "Failed to retry source code indexing.");
    } finally {
      setRetryingIndex(false);
    }
  };

  const closeModal = (completedAlreadyNotified = false) => {
    const completedBeforeManualClose = !completedAlreadyNotified && activeJob?.status === "completed";
    if (pollTimerRef.current) clearInterval(pollTimerRef.current);
    if (indexPollTimerRef.current) clearInterval(indexPollTimerRef.current);
    if (closeTimerRef.current) clearTimeout(closeTimerRef.current);
    if (completedBeforeManualClose) {
      notifySuccessOnce(activeJob?.repository_name, indexStatus?.status ?? null);
    }
    setRepoInput("");
    setError(null);
    setIsSubmitting(false);
    setActiveJob(null);
    setIndexStatus(null);
    setRetryingIndex(false);
    successNotifiedRef.current = false;
    onClose();
  };

  const handleClose = () => closeModal(false);

  const selectExample = (example: string) => {
    setRepoInput(example);
    setError(null);
  };

  const syncCompleted = activeJob?.status === "completed";
  const effectiveIdxState = indexStatus?.status || (syncCompleted ? "pending" : null);
  const codeIndexed = effectiveIdxState === "indexed" || effectiveIdxState === "partially_indexed";
  const codeIndexingActive = effectiveIdxState === "pending" || effectiveIdxState === "indexing";
  const codeIndexFailed = effectiveIdxState === "failed";
  const fullyReady = Boolean(syncCompleted && codeIndexed);

  const getStepState = (stepNumber: number) => {
    if (!activeJob) return "idle";
    if (activeJob.status === "failed") return "failed";
    if (stepNumber === 1) {
      return activeJob.status === "pending" ? "active" : "done";
    }
    if (stepNumber === 2) {
      if (activeJob.status === "pending") return "pending";
      if (activeJob.status === "running") return "active";
      return "done";
    }
    if (stepNumber === 3) {
      if (!syncCompleted) return "pending";
      if (codeIndexFailed) return "failed";
      if (codeIndexed) return "done";
      return "active";
    }
    if (stepNumber === 4) {
      return fullyReady ? "done" : "pending";
    }
    return "idle";
  };

  return (
    <div className="modal-overlay" onClick={handleClose} role="dialog" aria-modal="true" aria-label="Ingest GitHub Repository">
      <div
        className="modal-content"
        onClick={(e) => e.stopPropagation()}
        style={{ maxWidth: "540px", padding: "1.75rem" }}
      >
        {/* Header */}
        <div className="modal-header">
          <div style={{ display: "flex", alignItems: "center", gap: "0.6rem" }}>
            <div
              style={{
                width: "36px",
                height: "36px",
                borderRadius: "12px",
                backgroundColor: "var(--accent-soft)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                color: "var(--accent-primary-hover)",
              }}
            >
              <FolderGit2 size={18} />
            </div>
            <div>
              <h2 className="modal-title" style={{ fontSize: "1.2rem" }}>Ingest GitHub Repository</h2>
              <span style={{ fontSize: "0.775rem", color: "var(--text-muted)" }}>
                Asynchronous background ingestion with duplicate-safe upsert
              </span>
            </div>
          </div>
          <button
            className="close-btn"
            onClick={handleClose}
            aria-label="Close modal"
            title={isSubmitting ? "Close modal (ingestion continues in background)" : "Close modal"}
          >
            <X size={18} />
          </button>
        </div>

        {error && (
          <div className="alert alert-danger">
            <AlertCircle size={16} style={{ flexShrink: 0, marginTop: "2px" }} />
            <div style={{ fontSize: "0.825rem" }}>{error}</div>
          </div>
        )}

        {/* Live Multi-Stage Ingestion Pipeline Visualizer */}
        {activeJob && (
          <div
            style={{
              padding: "1.1rem",
              borderRadius: "var(--radius-md)",
              backgroundColor: "#FAF6F4",
              border: "1px solid var(--border-subtle)",
              marginBottom: "1.5rem",
              position: "relative",
              overflow: "hidden",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "0.875rem" }}>
              <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
                <span
                  style={{
                    fontFamily: "var(--font-mono)",
                    fontSize: "0.75rem",
                    color: "var(--text-muted)",
                  }}
                >
                  Job #{activeJob.id}
                </span>
                <span style={{ color: "var(--border-color)" }}>•</span>
                <strong style={{ fontSize: "0.85rem", color: "var(--text-primary)" }}>
                  {activeJob.repository_name}
                </strong>
              </div>

              <span
                className={`badge ${
                  fullyReady
                    ? "badge-open"
                    : activeJob.status === "failed" || codeIndexFailed
                    ? "badge-closed"
                    : "badge-amber"
                }`}
                style={{ textTransform: "uppercase", fontSize: "0.7rem" }}
              >
                {(activeJob.status === "running" || codeIndexingActive) && (
                  <Loader2 size={10} style={{ animation: "spin 1s linear infinite" }} />
                )}
                {fullyReady
                  ? "Ready"
                  : codeIndexFailed
                  ? "Index Failed"
                  : syncCompleted
                  ? `Code ${effectiveIdxState}`
                  : activeJob.status}
              </span>
            </div>

            {/* Stepped Progress Indicator */}
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(2, 1fr)",
                gap: "0.5rem",
                marginTop: "0.5rem",
                fontSize: "0.725rem",
              }}
            >
              <div
                style={{
                  padding: "0.55rem",
                  borderRadius: "var(--radius-xs)",
                  backgroundColor:
                    getStepState(1) === "done" ? "var(--success-bg)" : "#FFFFFF",
                  border: `1px solid ${
                    getStepState(1) === "done"
                      ? "var(--success-border)"
                      : "var(--border-subtle)"
                  }`,
                  color: getStepState(1) === "done" ? "var(--success-text)" : "var(--text-secondary)",
                  display: "flex",
                  alignItems: "center",
                  gap: "0.35rem",
                  fontWeight: 600,
                }}
              >
                {getStepState(1) === "done" ? <Check size={12} /> : <Clock size={12} />}
                <span>1. Job Queued</span>
              </div>

              <div
                style={{
                  padding: "0.55rem",
                  borderRadius: "var(--radius-xs)",
                  backgroundColor:
                    getStepState(2) === "active"
                      ? "var(--accent-soft)"
                      : getStepState(2) === "done"
                      ? "var(--success-bg)"
                      : "#FFFFFF",
                  border: `1px solid ${
                    getStepState(2) === "active"
                      ? "rgba(225, 155, 56, 0.45)"
                      : getStepState(2) === "done"
                      ? "var(--success-border)"
                      : "var(--border-subtle)"
                  }`,
                  color:
                    getStepState(2) === "active"
                      ? "#9A5F0D"
                      : getStepState(2) === "done"
                      ? "var(--success-text)"
                      : "var(--text-secondary)",
                  display: "flex",
                  alignItems: "center",
                  gap: "0.35rem",
                  fontWeight: 600,
                }}
              >
                {getStepState(2) === "active" ? (
                  <Loader2 size={12} className="spin" />
                ) : getStepState(2) === "done" ? (
                  <Check size={12} />
                ) : (
                  <Database size={12} />
                )}
                <span>2. {syncCompleted ? "Sync Completed" : "Syncing Issues & PRs"}</span>
              </div>

              <div
                style={{
                  padding: "0.55rem",
                  borderRadius: "var(--radius-xs)",
                  backgroundColor:
                    getStepState(3) === "active"
                      ? "var(--accent-soft)"
                      : getStepState(3) === "done"
                      ? "var(--success-bg)"
                      : getStepState(3) === "failed"
                      ? "var(--danger-bg)"
                      : "#FFFFFF",
                  border: `1px solid ${
                    getStepState(3) === "active"
                      ? "rgba(225, 155, 56, 0.45)"
                      : getStepState(3) === "done"
                      ? "var(--success-border)"
                      : getStepState(3) === "failed"
                      ? "var(--danger-border)"
                      : "var(--border-subtle)"
                  }`,
                  color:
                    getStepState(3) === "active"
                      ? "#9A5F0D"
                      : getStepState(3) === "done"
                      ? "var(--success-text)"
                      : getStepState(3) === "failed"
                      ? "var(--danger-text)"
                      : "var(--text-secondary)",
                  display: "flex",
                  alignItems: "center",
                  gap: "0.35rem",
                  fontWeight: 600,
                }}
              >
                {getStepState(3) === "active" ? (
                  <Loader2 size={12} className="spin" />
                ) : getStepState(3) === "done" ? (
                  <Check size={12} />
                ) : getStepState(3) === "failed" ? (
                  <AlertCircle size={12} />
                ) : (
                  <FileCode2 size={12} />
                )}
                <span>
                  3.{" "}
                  {codeIndexed
                    ? "Code Indexed"
                    : codeIndexFailed
                    ? "Indexing Failed"
                    : codeIndexingActive
                    ? "Indexing Source Code..."
                    : "Source Code Index"}
                </span>
              </div>

              <div
                style={{
                  padding: "0.55rem",
                  borderRadius: "var(--radius-xs)",
                  backgroundColor: fullyReady ? "var(--success-bg)" : "#FFFFFF",
                  border: `1px solid ${
                    fullyReady ? "var(--success-border)" : "var(--border-subtle)"
                  }`,
                  color: fullyReady ? "var(--success-text)" : "var(--text-secondary)",
                  display: "flex",
                  alignItems: "center",
                  gap: "0.35rem",
                  fontWeight: 600,
                }}
              >
                {fullyReady ? <CheckCircle2 size={12} /> : <Sparkles size={12} />}
                <span>4. {fullyReady ? "Ready for Search & AI" : "Awaiting Index"}</span>
              </div>
            </div>

            {/* Live Message */}
            <div
              style={{
                marginTop: "0.75rem",
                fontSize: "0.8rem",
                color: "var(--text-secondary)",
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: "0.5rem",
                flexWrap: "wrap",
              }}
            >
              {activeJob.status === "pending" && (
                <span>Background worker picking up repository import task...</span>
              )}
              {activeJob.status === "running" && (
                <span>
                  {activeJob.total_issues_ingested > 0
                    ? `Ingesting issues & PRs... (${activeJob.total_issues_ingested} issues stored). Source code indexing queued automatically.`
                    : "Fetching repository metadata & issues from GitHub REST API..."}
                </span>
              )}
              {syncCompleted && codeIndexingActive && (
                <span style={{ color: "#9A5F0D", fontWeight: 600 }}>
                  Repository sync completed ({activeJob.total_issues_ingested} issues). Automatic source code indexing{" "}
                  {effectiveIdxState === "indexing" ? "in progress..." : "started in background..."}
                </span>
              )}
              {syncCompleted && codeIndexed && (
                <span style={{ color: "var(--success-text)", fontWeight: 600 }}>
                  Import &amp; code indexing complete! Indexed {indexStatus?.total_files ?? 0} files ({indexStatus?.indexed_chunks ?? 0} chunks).
                </span>
              )}
              {syncCompleted && codeIndexFailed && (
                <>
                  <span style={{ color: "var(--danger-text)", fontWeight: 600 }}>
                    Repository imported, but code indexing failed: {indexStatus?.error_message || "Unknown indexing error."}
                  </span>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={handleRetryIndexing}
                    disabled={retryingIndex}
                  >
                    <RefreshCw size={12} className={retryingIndex ? "spin" : ""} />
                    <span>{retryingIndex ? "Retrying..." : "Retry Indexing"}</span>
                  </button>
                </>
              )}
              {activeJob.status === "failed" && (
                <span style={{ color: "var(--danger-text)" }}>
                  Failed: {activeJob.error_message}
                </span>
              )}
            </div>
          </div>
        )}

        {/* Input Form */}
        <form onSubmit={handleSubmit}>
          <div className="form-group">
            <label className="form-label">Repository Identifier or URL</label>
            <div style={{ position: "relative" }}>
              <input
                type="text"
                required
                className="form-input"
                style={{ paddingLeft: "2.35rem" }}
                placeholder="e.g. pallets/flask or https://github.com/pallets/flask"
                value={repoInput}
                disabled={isSubmitting}
                onChange={(e) => setRepoInput(e.target.value)}
              />
              <GitBranch
                size={15}
                style={{
                  position: "absolute",
                  left: "0.85rem",
                  top: "50%",
                  transform: "translateY(-50%)",
                  color: "var(--text-muted)",
                }}
              />
            </div>
            <p style={{ fontSize: "0.75rem", color: "var(--text-muted)", marginTop: "0.35rem" }}>
              Accepts <code>owner/repo</code> format or complete GitHub repository URLs.
            </p>
          </div>

          {/* Quick Examples */}
          <div style={{ marginBottom: "1.5rem" }}>
            <span style={{ fontSize: "0.75rem", color: "var(--text-muted)", display: "block", marginBottom: "0.4rem" }}>
              Or try a popular open-source project:
            </span>
            <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap" }}>
              {["pallets/flask", "psf/requests", "tiangolo/fastapi"].map((ex) => (
                <button
                  key={ex}
                  type="button"
                  onClick={() => selectExample(ex)}
                  disabled={isSubmitting}
                  style={{
                    fontSize: "0.75rem",
                    padding: "3px 8px",
                    background: "rgba(255, 255, 255, 0.04)",
                    border: "1px solid var(--border-color)",
                    borderRadius: "4px",
                    color: "var(--text-secondary)",
                    cursor: "pointer",
                    display: "inline-flex",
                    alignItems: "center",
                    gap: "0.3rem",
                    transition: "all var(--transition-fast)",
                  }}
                  onMouseEnter={(e) => {
                    e.currentTarget.style.color = "var(--accent-primary)";
                    e.currentTarget.style.borderColor = "var(--accent-primary)";
                  }}
                  onMouseLeave={(e) => {
                    e.currentTarget.style.color = "var(--text-secondary)";
                    e.currentTarget.style.borderColor = "var(--border-color)";
                  }}
                >
                  <FolderGit2 size={11} />
                  <span>{ex}</span>
                </button>
              ))}
            </div>
          </div>

          {/* Footer Actions */}
          <div style={{ display: "flex", justifyContent: "flex-end", gap: "0.75rem", paddingTop: "0.5rem" }}>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={handleClose}
            >
              {isSubmitting ? "Run in Background" : "Cancel"}
            </button>
            <button
              type="submit"
              className="btn btn-primary"
              disabled={isSubmitting || !repoInput.trim()}
            >
              {isSubmitting ? (
                <>
                  <Loader2 size={15} style={{ animation: "spin 1s linear infinite" }} />
                  <span>Ingesting Repository...</span>
                </>
              ) : (
                <>
                  <span>Start Ingestion</span>
                  <ArrowRight size={15} />
                </>
              )}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
