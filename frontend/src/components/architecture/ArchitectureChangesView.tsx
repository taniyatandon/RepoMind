import React, { useEffect, useMemo, useState } from "react";
import { ArrowRightLeft, Bot, GitCommit, Sparkles } from "lucide-react";
import {
  apiCompareSnapshots,
  apiExplainArchitectureChanges,
  apiListArchitectureChanges,
  apiListArchitectureDiagrams,
} from "../../api";
import {
  ArchitectureChange,
  ArchitectureChangeExplanation,
  ArchitectureDiagram,
  ArchitectureSnapshot,
} from "../../types";
import { MermaidViewer } from "./MermaidViewer";

interface ArchitectureChangesViewProps {
  repoId: number;
  snapshots: ArchitectureSnapshot[];
  onSelectNode: (stableId: string, snapshotIdOverride?: number | null) => void;
}

export const ArchitectureChangesView: React.FC<ArchitectureChangesViewProps> = ({
  repoId,
  snapshots,
  onSelectNode,
}) => {
  const completed = useMemo(
    () => snapshots.filter((s) => s.status === "completed"),
    [snapshots]
  );

  const [fromSnapshotId, setFromSnapshotId] = useState<number | null>(
    completed.length > 1 ? completed[1].id : null
  );
  const [toSnapshotId, setToSnapshotId] = useState<number | null>(
    completed.length > 0 ? completed[0].id : null
  );

  const [changes, setChanges] = useState<ArchitectureChange[]>([]);
  const [explanation, setExplanation] = useState<ArchitectureChangeExplanation | null>(null);
  const [filterMode, setFilterMode] = useState<string>("all");
  const [visualMode, setVisualMode] = useState<"list" | "diff_overlay" | "side_by_side">("list");
  const [fromDiagram, setFromDiagram] = useState<ArchitectureDiagram | null>(null);
  const [toDiagram, setToDiagram] = useState<ArchitectureDiagram | null>(null);
  const [loading, setLoading] = useState(false);
  const [explaining, setExplaining] = useState(false);

  useEffect(() => {
    if (completed.length > 0 && !toSnapshotId) {
      setToSnapshotId(completed[0].id);
      if (completed.length > 1) setFromSnapshotId(completed[1].id);
    }
  }, [completed, toSnapshotId]);

  useEffect(() => {
    if (!toSnapshotId) return;
    let cancelled = false;
    setLoading(true);
    const load = async () => {
      try {
        const list =
          fromSnapshotId && fromSnapshotId !== toSnapshotId
            ? await apiCompareSnapshots(repoId, fromSnapshotId, toSnapshotId)
            : await apiListArchitectureChanges(repoId, fromSnapshotId ?? undefined, toSnapshotId);
        if (!cancelled) setChanges(list);

        const [toDiags, fromDiags] = await Promise.all([
          apiListArchitectureDiagrams(repoId, toSnapshotId),
          fromSnapshotId ? apiListArchitectureDiagrams(repoId, fromSnapshotId) : Promise.resolve([]),
        ]);
        if (!cancelled) {
          setToDiagram(toDiags[0] || null);
          setFromDiagram(fromDiags[0] || null);
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    load();
    return () => {
      cancelled = true;
    };
  }, [repoId, fromSnapshotId, toSnapshotId]);

  const diffStatusByNodeId = useMemo(() => {
    const map: Record<string, "added" | "removed" | "modified" | "renamed"> = {};
    changes.forEach((ch) => {
      if (["added", "removed", "modified", "renamed"].includes(ch.change_type)) {
        map[ch.entity_stable_id] = ch.change_type as any;
      }
    });
    return map;
  }, [changes]);

  const filteredChanges = useMemo(() => {
    if (filterMode === "all") return changes;
    if (["added", "removed", "modified", "renamed"].includes(filterMode)) {
      return changes.filter((c) => c.change_type === filterMode);
    }
    return changes.filter((c) => c.category === filterMode);
  }, [changes, filterMode]);

  const counts = useMemo(() => {
    const c = { added: 0, removed: 0, modified: 0, renamed: 0, cycle: 0 };
    changes.forEach((ch) => {
      if (ch.change_type in c) (c as any)[ch.change_type] += 1;
      if (ch.category === "cycle") c.cycle += 1;
    });
    return c;
  }, [changes]);

  const handleExplain = async () => {
    setExplaining(true);
    try {
      const res = await apiExplainArchitectureChanges(
        repoId,
        fromSnapshotId ?? undefined,
        toSnapshotId ?? undefined
      );
      setExplanation(res);
    } finally {
      setExplaining(false);
    }
  };

  if (completed.length === 0) {
    return (
      <div className="arch-empty-state">
        <GitCommit size={32} />
        <h3>No Architecture Snapshots Recorded Yet</h3>
        <p>Run Analyze Architecture to record the baseline snapshot for commit/version change detection.</p>
      </div>
    );
  }

  return (
    <div className="arch-changes-shell">
      {/* Snapshot Comparison Bar */}
      <div className="arch-changes-toolbar">
        <div className="arch-compare-selectors">
          <label>From:</label>
          <select
            className="arch-select-sm"
            value={fromSnapshotId ?? ""}
            onChange={(e) => setFromSnapshotId(e.target.value ? Number(e.target.value) : null)}
          >
            <option value="">Baseline / None</option>
            {completed.map((s) => (
              <option key={s.id} value={s.id}>
                v{s.version} ({s.commit_sha ? s.commit_sha.slice(0, 7) : "cached"}) — {s.files_analyzed} files
              </option>
            ))}
          </select>

          <ArrowRightLeft size={14} style={{ opacity: 0.7 }} />

          <label>To:</label>
          <select
            className="arch-select-sm"
            value={toSnapshotId ?? ""}
            onChange={(e) => setToSnapshotId(Number(e.target.value))}
          >
            {completed.map((s) => (
              <option key={s.id} value={s.id}>
                v{s.version} ({s.commit_sha ? s.commit_sha.slice(0, 7) : "cached"}) — {s.files_analyzed} files
              </option>
            ))}
          </select>
        </div>

        <div className="arch-compare-actions">
          <div className="arch-btn-group">
            <button
              className={`arch-mini-btn ${visualMode === "list" ? "arch-mini-btn-primary" : ""}`}
              onClick={() => setVisualMode("list")}
            >
              Change List
            </button>
            <button
              className={`arch-mini-btn ${visualMode === "diff_overlay" ? "arch-mini-btn-primary" : ""}`}
              onClick={() => setVisualMode("diff_overlay")}
              disabled={!toDiagram}
            >
              Visual Diff Overlay
            </button>
            <button
              className={`arch-mini-btn ${visualMode === "side_by_side" ? "arch-mini-btn-primary" : ""}`}
              onClick={() => setVisualMode("side_by_side")}
              disabled={!fromDiagram || !toDiagram}
            >
              Side-by-Side
            </button>
          </div>

          <button className="arch-btn-primary arch-btn-sm" onClick={handleExplain} disabled={explaining}>
            <Sparkles size={14} /> {explaining ? "Analyzing Delta..." : "Explain Architecture Changes"}
          </button>
        </div>
      </div>

      {/* Metrics Summary Strip */}
      <div className="arch-diff-metrics">
        <span className="arch-metric-pill added">+{counts.added} Added</span>
        <span className="arch-metric-pill removed">-{counts.removed} Removed</span>
        <span className="arch-metric-pill modified">~{counts.modified} Modified</span>
        <span className="arch-metric-pill renamed">{counts.renamed} Renamed</span>
        <span className="arch-metric-pill cycle">{counts.cycle} Cycle Shifts</span>
      </div>

      {/* AI Change Explanation Panel */}
      {explanation && (
        <div className="arch-explanation-card">
          <div className="arch-info-label">
            <Bot size={14} /> Architecture Delta Explanation
          </div>
          <p>{explanation.summary}</p>
          {explanation.confirmed_changes.length > 0 && (
            <div className="arch-exp-block">
              <strong>Confirmed Graph Changes</strong>
              <ul>
                {explanation.confirmed_changes.map((c, idx) => (
                  <li key={idx}>{c}</li>
                ))}
              </ul>
            </div>
          )}
          {explanation.inferred_risks.length > 0 && (
            <div className="arch-exp-block">
              <strong>Potential Risks (Inferred)</strong>
              <ul>
                {explanation.inferred_risks.map((r, idx) => (
                  <li key={idx}>{r}</li>
                ))}
              </ul>
            </div>
          )}
          {explanation.unknowns.length > 0 && (
            <div className="arch-exp-block arch-muted-sm">
              <strong>Scope / Unknowns:</strong> {explanation.unknowns.join(" ")}
            </div>
          )}
        </div>
      )}

      {/* Visual Modes */}
      {visualMode === "diff_overlay" && toDiagram && (
        <div className="arch-diff-viewer-wrap">
          <div className="arch-diff-legend">
            <span className="arch-legend-item added">Added</span>
            <span className="arch-legend-item removed">Removed</span>
            <span className="arch-legend-item modified">Modified</span>
            <span className="arch-legend-item renamed">Renamed</span>
          </div>
          <MermaidViewer
            diagram={toDiagram}
            selectedNodeId={null}
            diffStatusByNodeId={diffStatusByNodeId}
            onSelectNode={(sid) =>
              onSelectNode(
                sid,
                diffStatusByNodeId[sid] === "removed" ? fromSnapshotId : toSnapshotId
              )
            }
          />
        </div>
      )}

      {visualMode === "side_by_side" && fromDiagram && toDiagram && (
        <div className="arch-side-by-side">
          <div className="arch-side-pane">
            <div className="arch-side-pane-label">Previous Snapshot (v{completed.find((s) => s.id === fromSnapshotId)?.version})</div>
            <MermaidViewer
              diagram={fromDiagram}
              selectedNodeId={null}
              diffStatusByNodeId={diffStatusByNodeId}
              onSelectNode={(sid) => onSelectNode(sid, fromSnapshotId)}
            />
          </div>
          <div className="arch-side-pane">
            <div className="arch-side-pane-label">Current Snapshot (v{completed.find((s) => s.id === toSnapshotId)?.version})</div>
            <MermaidViewer
              diagram={toDiagram}
              selectedNodeId={null}
              diffStatusByNodeId={diffStatusByNodeId}
              onSelectNode={(sid) => onSelectNode(sid, toSnapshotId)}
            />
          </div>
        </div>
      )}

      {visualMode === "list" && (
        <>
          <div className="arch-filter-row">
            {[
              { id: "all", label: `All (${changes.length})` },
              { id: "added", label: "Added" },
              { id: "removed", label: "Removed" },
              { id: "modified", label: "Modified" },
              { id: "renamed", label: "Renamed" },
              { id: "api_endpoint", label: "APIs" },
              { id: "db_model", label: "Database" },
              { id: "dependency", label: "Dependencies" },
              { id: "cycle", label: "Cycles" },
            ].map((f) => (
              <button
                key={f.id}
                className={`arch-filter-pill ${filterMode === f.id ? "active" : ""}`}
                onClick={() => setFilterMode(f.id)}
              >
                {f.label}
              </button>
            ))}
          </div>

          <div className="arch-changes-list">
            {loading && <div className="arch-loading-note">Comparing architecture graphs...</div>}
            {!loading && filteredChanges.length === 0 && (
              <div className="arch-empty-inline">No structural changes match this filter.</div>
            )}
            {filteredChanges.map((ch) => (
              <div
                key={ch.id}
                className={`arch-change-item arch-change-${ch.change_type}`}
                onClick={() => {
                  const targetSnapshotId =
                    ch.change_type === "removed"
                      ? ch.from_snapshot_id ?? fromSnapshotId
                      : ch.to_snapshot_id ?? toSnapshotId;
                  onSelectNode(ch.entity_stable_id, targetSnapshotId);
                }}
              >
                <div className="arch-change-top">
                  <span className={`arch-metric-pill ${ch.change_type}`}>{ch.change_type}</span>
                  <span className="arch-badge arch-badge-neutral">{ch.category}</span>
                  <strong>{ch.entity_name}</strong>
                  {ch.file_path && <span className="arch-muted-sm">{ch.file_path}</span>}
                </div>
                <div className="arch-change-summary">{ch.summary}</div>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
};
