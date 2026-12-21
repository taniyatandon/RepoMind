import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertCircle,
  GitCompare,
  Layers,
  Loader2,
  Network,
  Plus,
  RefreshCw,
  Trash2,
} from "lucide-react";
import {
  apiAnalyzeArchitecture,
  apiDeleteDiagram,
  apiGenerateCustomDiagram,
  apiGetSnapshotGraph,
  apiListArchitectureDiagrams,
  apiListArchitectureSnapshots,
  apiUpdateDiagram,
} from "../../api";
import {
  ArchitectureDiagram,
  ArchitectureNode,
  ArchitectureSnapshot,
  DiagramType,
  Repository,
} from "../../types";
import { ArchitectureChangesView } from "./ArchitectureChangesView";
import { ComponentInspectorPanel } from "./ComponentInspectorPanel";
import { CustomDiagramModal } from "./CustomDiagramModal";
import { MermaidViewer } from "./MermaidViewer";

interface ArchitectureWorkspaceProps {
  repositories: Repository[];
  selectedRepo: Repository | null;
  onSelectRepo: (repo: Repository) => void;
}

export const ArchitectureWorkspace: React.FC<ArchitectureWorkspaceProps> = ({
  repositories,
  selectedRepo,
  onSelectRepo,
}) => {
  const [snapshots, setSnapshots] = useState<ArchitectureSnapshot[]>([]);
  const [activeSnapshotId, setActiveSnapshotId] = useState<number | null>(null);
  const [graphNodes, setGraphNodes] = useState<ArchitectureNode[]>([]);
  const [diagrams, setDiagrams] = useState<ArchitectureDiagram[]>([]);
  const [activeDiagramId, setActiveDiagramId] = useState<number | null>(null);

  const [mode, setMode] = useState<"diagrams" | "changes">("diagrams");
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [inspectorSnapshotId, setInspectorSnapshotId] = useState<number | null>(null);
  const [highlightedNodeIds, setHighlightedNodeIds] = useState<Set<string>>(new Set());

  const [analyzing, setAnalyzing] = useState(false);
  const [loading, setLoading] = useState(false);
  const [customModalOpen, setCustomModalOpen] = useState(false);
  const [generatingCustom, setGeneratingCustom] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const loadedCompletedIdRef = useRef<number | null>(null);

  const runningSnapshot = useMemo(
    () => snapshots.find((s) => s.status === "analyzing" || s.status === "pending") || null,
    [snapshots]
  );
  const latestAttempt = useMemo(() => snapshots[0] || null, [snapshots]);
  const hasRunningSnapshot = Boolean(runningSnapshot);
  const isSnapshotActive = analyzing || hasRunningSnapshot;

  const loadSnapshotData = useCallback(async (repoId: number, snapId: number) => {
    const [diags, graph] = await Promise.all([
      apiListArchitectureDiagrams(repoId, snapId),
      apiGetSnapshotGraph(repoId, snapId),
    ]);
    loadedCompletedIdRef.current = snapId;
    setDiagrams(diags);
    setGraphNodes(graph.nodes);
    setActiveDiagramId((prev) =>
      prev && diags.some((d) => d.id === prev) ? prev : diags[0]?.id ?? null
    );
  }, []);

  const loadRepoArchitecture = useCallback(
    async (repoId: number) => {
      setLoading(true);
      setError(null);
      setSelectedNodeId(null);
      setHighlightedNodeIds(new Set());
      loadedCompletedIdRef.current = null;
      try {
        const snaps = await apiListArchitectureSnapshots(repoId);
        setSnapshots(snaps);
        const latestCompleted = snaps.find((s) => s.status === "completed");
        if (latestCompleted) {
          setActiveSnapshotId(latestCompleted.id);
          await loadSnapshotData(repoId, latestCompleted.id);
        } else {
          setActiveSnapshotId(null);
          setDiagrams([]);
          setGraphNodes([]);
          setActiveDiagramId(null);
        }
      } catch (err: any) {
        setError(err?.message || "Unable to load architecture snapshots.");
      } finally {
        setLoading(false);
      }
    },
    [loadSnapshotData]
  );

  useEffect(() => {
    if (selectedRepo?.id) {
      loadRepoArchitecture(selectedRepo.id);
    }
  }, [selectedRepo?.id, loadRepoArchitecture]);

  // Poll snapshot status live while analysis or background refresh is running
  useEffect(() => {
    if (!selectedRepo?.id || (!hasRunningSnapshot && !analyzing)) {
      return;
    }
    const repoId = selectedRepo.id;
    let cancelled = false;

    const pollOnce = async () => {
      try {
        const snaps = await apiListArchitectureSnapshots(repoId);
        if (cancelled) return;
        setSnapshots(snaps);
        const stillRunning = snaps.some(
          (s) => s.status === "analyzing" || s.status === "pending"
        );
        const latestCompleted = snaps.find((s) => s.status === "completed");
        if (
          !stillRunning &&
          latestCompleted &&
          latestCompleted.id !== loadedCompletedIdRef.current
        ) {
          setActiveSnapshotId(latestCompleted.id);
          await loadSnapshotData(repoId, latestCompleted.id);
        }
      } catch {
        // Transient polling error should not disrupt active analysis banner
      }
    };

    const timer = window.setInterval(pollOnce, 1500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [selectedRepo?.id, hasRunningSnapshot, analyzing, loadSnapshotData]);

  const handleAnalyze = async (forceRefresh: boolean = false) => {
    if (!selectedRepo || isSnapshotActive) return;
    setAnalyzing(true);
    setError(null);
    try {
      const snap = await apiAnalyzeArchitecture(selectedRepo.id, {
        force_refresh: forceRefresh,
        generate_diagrams: true,
      });
      const snaps = await apiListArchitectureSnapshots(selectedRepo.id);
      setSnapshots(snaps);
      const completedToLoad =
        snap.status === "completed"
          ? snap
          : snaps.find((s) => s.status === "completed") || null;
      if (completedToLoad) {
        setActiveSnapshotId(completedToLoad.id);
        await loadSnapshotData(selectedRepo.id, completedToLoad.id);
        setMode("diagrams");
      }
    } catch (err: any) {
      const msg = err?.message || "Architecture analysis failed.";
      if (selectedRepo) {
        const snaps = await apiListArchitectureSnapshots(selectedRepo.id).catch(() => null);
        if (snaps) {
          setSnapshots(snaps);
          if (snaps.some((s) => s.status === "analyzing" || s.status === "pending")) {
            setError(null);
            return;
          }
        }
      }
      setError(msg);
    } finally {
      setAnalyzing(false);
    }
  };

  const handleSwitchSnapshot = async (snapId: number) => {
    if (!selectedRepo || snapId === activeSnapshotId) return;
    const prevSnapshotId = activeSnapshotId;
    const prevSelectedNodeId = selectedNodeId;
    const prevInspectorSnapshotId = inspectorSnapshotId;
    const prevHighlightedNodeIds = highlightedNodeIds;

    setError(null);
    setLoading(true);
    try {
      await loadSnapshotData(selectedRepo.id, snapId);
      setActiveSnapshotId(snapId);
      setSelectedNodeId(null);
      setInspectorSnapshotId(null);
      setHighlightedNodeIds(new Set());
    } catch (err: any) {
      // Restore previous snapshot selection and UI state if loading fails
      setActiveSnapshotId(prevSnapshotId);
      setSelectedNodeId(prevSelectedNodeId);
      setInspectorSnapshotId(prevInspectorSnapshotId);
      setHighlightedNodeIds(prevHighlightedNodeIds);
      setError(err?.message || "Failed to load selected architecture snapshot.");
    } finally {
      setLoading(false);
    }
  };

  const handleGenerateCustom = async (payload: {
    diagram_type: DiagramType;
    prompt: string;
    scope_type: "entire_repository" | "module" | "files" | "api_layer" | "database_layer";
    selected_modules: string[];
    selected_files: string[];
    provider_mode: "auto" | "gemini" | "ollama";
  }) => {
    if (!selectedRepo) return;
    setGeneratingCustom(true);
    setError(null);
    try {
      const created = await apiGenerateCustomDiagram(
        selectedRepo.id,
        payload,
        activeSnapshotId ?? undefined
      );
      setDiagrams((prev) => [...prev, created]);
      setActiveDiagramId(created.id);
      setMode("diagrams");
    } catch (err: any) {
      setError(err?.message || "Failed to generate custom diagram.");
      throw err;
    } finally {
      setGeneratingCustom(false);
    }
  };

  const handleSaveDiagramCode = async (diagramId: number, newCode: string) => {
    if (!selectedRepo) return;
    setError(null);
    try {
      const updated = await apiUpdateDiagram(selectedRepo.id, diagramId, { mermaid_code: newCode });
      setDiagrams((prev) => prev.map((d) => (d.id === diagramId ? updated : d)));
    } catch (err: any) {
      setError(err?.message || "Failed to save diagram changes.");
      throw err;
    }
  };

  const handleDeleteDiagram = async (diagramId: number, e: React.MouseEvent) => {
    e.stopPropagation();
    if (!selectedRepo) return;
    setError(null);
    try {
      await apiDeleteDiagram(selectedRepo.id, diagramId);
      setDiagrams((prev) => {
        const next = prev.filter((d) => d.id !== diagramId);
        if (activeDiagramId === diagramId) setActiveDiagramId(next[0]?.id ?? null);
        return next;
      });
    } catch (err: any) {
      setError(err?.message || "Failed to delete custom diagram.");
    }
  };

  const activeSnapshot = useMemo(
    () => snapshots.find((s) => s.id === activeSnapshotId) || null,
    [snapshots, activeSnapshotId]
  );

  const activeDiagram = useMemo(
    () => diagrams.find((d) => d.id === activeDiagramId) || null,
    [diagrams, activeDiagramId]
  );

  const systemDiagrams = useMemo(() => diagrams.filter((d) => !d.is_custom), [diagrams]);
  const customDiagrams = useMemo(() => diagrams.filter((d) => d.is_custom), [diagrams]);

  if (!selectedRepo) {
    return (
      <div className="arch-empty-workspace">
        <Network size={40} style={{ color: "var(--accent-color)" }} />
        <h2>Repository Architecture Intelligence</h2>
        <p>Select or ingest a repository to extract its codebase structure, diagrams, change history, and AI explanations.</p>
        {repositories.length > 0 && (
          <div className="arch-repo-picker">
            {repositories.slice(0, 6).map((repo) => (
              <button key={repo.id} className="arch-btn-secondary" onClick={() => onSelectRepo(repo)}>
                {repo.full_name}
              </button>
            ))}
          </div>
        )}
      </div>
    );
  }

  return (
    <div className="arch-workspace">
      {/* Top Workspace Header */}
      <div className="arch-topbar">
        <div className="arch-topbar-left">
          <div className="arch-topbar-title">
            <Network size={18} style={{ color: "var(--accent-color)" }} />
            <h2>Architecture Intelligence</h2>
            <select
              className="arch-select-sm"
              value={selectedRepo.id}
              onChange={(e) => {
                const found = repositories.find((r) => r.id === Number(e.target.value));
                if (found) onSelectRepo(found);
              }}
            >
              {repositories.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.full_name}
                </option>
              ))}
            </select>
          </div>

          {activeSnapshot && (
            <div className="arch-snapshot-pills">
              <span className="arch-badge arch-badge-accent">Snapshot v{activeSnapshot.version}</span>
              {activeSnapshot.commit_sha && (
                <span className="arch-badge arch-badge-neutral">{activeSnapshot.commit_sha.slice(0, 7)}</span>
              )}
              <span className="arch-stat-text">
                {activeSnapshot.files_analyzed} files • {graphNodes.length} nodes
                {activeSnapshot.files_unparsed > 0 ? ` • ${activeSnapshot.files_unparsed} unparsed` : ""}
              </span>
            </div>
          )}
        </div>

        <div className="arch-topbar-actions">
          <div className="arch-btn-group">
            <button
              className={`arch-mini-btn ${mode === "diagrams" ? "arch-mini-btn-primary" : ""}`}
              onClick={() => setMode("diagrams")}
            >
              <Layers size={14} /> Diagrams ({diagrams.length})
            </button>
            <button
              className={`arch-mini-btn ${mode === "changes" ? "arch-mini-btn-primary" : ""}`}
              onClick={() => setMode("changes")}
            >
              <GitCompare size={14} /> Changes & Diff
            </button>
          </div>

          {activeSnapshot && (
            <button className="arch-btn-secondary arch-btn-sm" onClick={() => setCustomModalOpen(true)}>
              <Plus size={14} /> Custom Diagram
            </button>
          )}

          <button
            className="arch-btn-primary arch-btn-sm"
            disabled={isSnapshotActive}
            title={isSnapshotActive ? "Architecture analysis is currently running." : undefined}
            onClick={() => handleAnalyze(Boolean(activeSnapshot))}
          >
            <RefreshCw size={14} className={isSnapshotActive ? "spin" : ""} />
            {isSnapshotActive
              ? "Analyzing Repo..."
              : activeSnapshot
              ? "Re-Analyze"
              : "Generate Complete Architecture"}
          </button>
        </div>
      </div>

      {isSnapshotActive && (
        <div className="arch-progress-banner">
          <div className="arch-progress-header">
            <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
              <Loader2 size={15} className="spin" />
              <strong>
                {runningSnapshot
                  ? `Snapshot v${runningSnapshot.version}: ${runningSnapshot.progress_message || "Analyzing repository architecture..."}`
                  : "Analyzing repository architecture..."}
              </strong>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
              {runningSnapshot?.progress_stage && (
                <span className="arch-badge arch-badge-neutral">
                  {runningSnapshot.progress_stage.replace(/_/g, " ")}
                </span>
              )}
              {typeof runningSnapshot?.files_total === "number" && runningSnapshot.files_total > 0 && (
                <span className="arch-stat-text">
                  {runningSnapshot.files_analyzed}/{runningSnapshot.files_total} files
                  {typeof runningSnapshot.cache_hits === "number" && runningSnapshot.cache_hits > 0
                    ? ` (${runningSnapshot.cache_hits} cached)`
                    : ""}
                </span>
              )}
            </div>
          </div>
          {typeof runningSnapshot?.files_total === "number" && runningSnapshot.files_total > 0 && (
            <div className="arch-progress-bar">
              <div
                className="arch-progress-fill"
                style={{
                  width: `${Math.min(
                    100,
                    Math.max(4, Math.round((runningSnapshot.files_analyzed / runningSnapshot.files_total) * 100))
                  )}%`,
                }}
              />
            </div>
          )}
        </div>
      )}

      {(error || (!isSnapshotActive && latestAttempt?.status === "failed")) && (
        <div className="arch-error-banner">
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
            <AlertCircle size={15} />
            <span>
              {error
                ? error
                : activeSnapshot
                ? `Latest analysis attempt (v${latestAttempt?.version}) failed: ${
                    latestAttempt?.error_message || "Unexpected error."
                  } Showing previous completed snapshot v${activeSnapshot.version}.`
                : `Architecture analysis failed: ${latestAttempt?.error_message || "Unexpected error."}`}
            </span>
          </div>
          <button
            type="button"
            className="arch-btn-secondary arch-btn-sm"
            disabled={isSnapshotActive}
            onClick={() => handleAnalyze(true)}
          >
            <RefreshCw size={13} />
            Retry Analysis
          </button>
        </div>
      )}

      {/* Main Three-Pane Body */}
      {!activeSnapshot && !loading ? (
        <div className="arch-empty-workspace">
          <Activity size={38} style={{ color: "var(--accent-color)" }} />
          <h3>
            {isSnapshotActive
              ? `Analyzing Architecture for ${selectedRepo.full_name}`
              : latestAttempt?.status === "failed"
              ? `Architecture Analysis Failed for ${selectedRepo.full_name}`
              : `No Architecture Snapshot for ${selectedRepo.full_name}`}
          </h3>
          <p>
            {isSnapshotActive
              ? runningSnapshot?.progress_message ||
                "Extracting repository modules, APIs, classes, and Mermaid diagrams. This view updates automatically once complete."
              : latestAttempt?.status === "failed"
              ? latestAttempt.error_message ||
                "The previous architecture snapshot attempt did not complete. Retry to rebuild the repository graph."
              : "Generate an AST & graph-backed architecture map of modules, APIs, classes, and database models with clickable Mermaid diagrams and AI inspection."}
          </p>
          <button className="arch-btn-primary" onClick={() => handleAnalyze(Boolean(latestAttempt))} disabled={isSnapshotActive}>
            {isSnapshotActive
              ? "Analyzing..."
              : latestAttempt?.status === "failed"
              ? "Retry Architecture Analysis"
              : "Generate Complete Architecture"}
          </button>
        </div>
      ) : (
        <div className="arch-body-grid">
          {/* Left Diagram & Snapshot Collection Navigator */}
          <aside className="arch-left-nav">
            <div className="arch-nav-section">
              <div className="arch-nav-heading">Generated Diagrams</div>
              {systemDiagrams.map((d) => (
                <button
                  key={d.id}
                  className={`arch-nav-item ${mode === "diagrams" && activeDiagramId === d.id ? "active" : ""}`}
                  onClick={() => {
                    setActiveDiagramId(d.id);
                    setMode("diagrams");
                  }}
                >
                  <span className="arch-nav-item-title">{d.title}</span>
                  <span className="arch-nav-item-type">{d.diagram_type.replace("_", " ")}</span>
                </button>
              ))}
            </div>

            {customDiagrams.length > 0 && (
              <div className="arch-nav-section">
                <div className="arch-nav-heading">Custom Diagrams</div>
                {customDiagrams.map((d) => (
                  <div
                    key={d.id}
                    className={`arch-nav-item ${mode === "diagrams" && activeDiagramId === d.id ? "active" : ""}`}
                    onClick={() => {
                      setActiveDiagramId(d.id);
                      setMode("diagrams");
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.35rem" }}>
                      <span className="arch-nav-item-title">{d.title}</span>
                      <button
                        className="arch-icon-btn"
                        title="Delete custom diagram"
                        onClick={(e) => handleDeleteDiagram(d.id, e)}
                      >
                        <Trash2 size={12} />
                      </button>
                    </div>
                    <span className="arch-nav-item-type">{d.diagram_type.replace("_", " ")}</span>
                  </div>
                ))}
              </div>
            )}

            <div className="arch-nav-section">
              <div className="arch-nav-heading">Snapshot History</div>
              {snapshots.map((s) => (
                <button
                  key={s.id}
                  className={`arch-nav-item ${s.id === activeSnapshotId ? "active" : ""}`}
                  disabled={s.status !== "completed"}
                  title={s.status === "failed" ? s.error_message || "Analysis failed" : undefined}
                  onClick={() => handleSwitchSnapshot(s.id)}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", width: "100%" }}>
                    <span>v{s.version}</span>
                    <span
                      className={`arch-badge arch-badge-${
                        s.status === "completed"
                          ? "valid"
                          : s.status === "analyzing" || s.status === "pending"
                          ? "accent"
                          : "invalid"
                      }`}
                    >
                      {s.status}
                    </span>
                  </div>
                  <span className="arch-nav-item-type">
                    {s.files_analyzed} files • {new Date(s.created_at).toLocaleDateString()}
                  </span>
                </button>
              ))}
            </div>
          </aside>

          {/* Center Diagram / Diff Viewport */}
          <main className="arch-center-pane">
            {mode === "changes" ? (
              <ArchitectureChangesView
                repoId={selectedRepo.id}
                snapshots={snapshots}
                onSelectNode={(sid, snapshotOverride) => {
                  setSelectedNodeId(sid);
                  setInspectorSnapshotId(snapshotOverride ?? null);
                }}
              />
            ) : activeDiagram ? (
              <MermaidViewer
                diagram={activeDiagram}
                selectedNodeId={selectedNodeId}
                highlightedNodeIds={highlightedNodeIds}
                onSelectNode={(sid) => {
                  setSelectedNodeId(sid);
                  setInspectorSnapshotId(null);
                }}
                onSaveCode={handleSaveDiagramCode}
              />
            ) : (
              <div className="arch-empty-inline">Select a diagram or click Re-Analyze.</div>
            )}
          </main>

          {/* Right Component Inspector & Ask AI */}
          {activeSnapshot && (
            <aside className="arch-right-pane">
              <ComponentInspectorPanel
                repoId={selectedRepo.id}
                snapshotId={inspectorSnapshotId ?? activeSnapshot.id}
                diagramId={activeDiagram?.id ?? null}
                selectedNodeId={selectedNodeId}
                onSelectNode={(sid) => setSelectedNodeId(sid)}
                onSelectDiagram={async (did) => {
                  if (inspectorSnapshotId && inspectorSnapshotId !== activeSnapshot.id) {
                    setActiveSnapshotId(inspectorSnapshotId);
                    await loadSnapshotData(selectedRepo.id, inspectorSnapshotId);
                  }
                  setInspectorSnapshotId(null);
                  setActiveDiagramId(did);
                  setMode("diagrams");
                }}
                onHighlightNodes={setHighlightedNodeIds}
                onClose={() => {
                  setSelectedNodeId(null);
                  setInspectorSnapshotId(null);
                  setHighlightedNodeIds(new Set());
                }}
              />
            </aside>
          )}
        </div>
      )}

      <CustomDiagramModal
        isOpen={customModalOpen}
        nodes={graphNodes}
        submitting={generatingCustom}
        onClose={() => setCustomModalOpen(false)}
        onGenerate={handleGenerateCustom}
      />
    </div>
  );
};
