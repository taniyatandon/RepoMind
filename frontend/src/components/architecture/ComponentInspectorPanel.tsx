import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  Bot,
  Check,
  Code2,
  Copy,
  Database,
  ExternalLink,
  FileCode2,
  GitBranch,
  Layers,
  Send,
  Trash2,
  Webhook,
  X,
} from "lucide-react";
import {
  apiAskComponentQuestion,
  apiClearComponentConversation,
  apiGetComponentConversation,
  apiGetComponentDependencies,
  apiGetComponentDetail,
  apiGetComponentSource,
} from "../../api";
import {
  ComponentDependencies,
  ComponentDetail,
  ComponentSource,
  DiagramConversation,
} from "../../types";

interface ComponentInspectorPanelProps {
  repoId: number;
  snapshotId: number;
  diagramId: number | null;
  selectedNodeId: string | null;
  onSelectNode: (stableId: string) => void;
  onSelectDiagram: (diagramId: number) => void;
  onHighlightNodes: (nodeIds: Set<string>) => void;
  onClose: () => void;
}

export const ComponentInspectorPanel: React.FC<ComponentInspectorPanelProps> = ({
  repoId,
  snapshotId,
  diagramId,
  selectedNodeId,
  onSelectNode,
  onSelectDiagram,
  onHighlightNodes,
  onClose,
}) => {
  const [tab, setTab] = useState<"overview" | "dependencies" | "source" | "ask_ai">("overview");
  const [detail, setDetail] = useState<ComponentDetail | null>(null);
  const [deps, setDeps] = useState<ComponentDependencies | null>(null);
  const [depDepth, setDepDepth] = useState<number>(1);
  const [source, setSource] = useState<ComponentSource | null>(null);
  const [conversation, setConversation] = useState<DiagramConversation | null>(null);

  const [loading, setLoading] = useState(false);
  const [question, setQuestion] = useState("");
  const [providerMode, setProviderMode] = useState<"auto" | "gemini" | "ollama">("auto");
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sourceModalOpen, setSourceModalOpen] = useState(false);
  const [copiedSource, setCopiedSource] = useState(false);

  useEffect(() => {
    if (!selectedNodeId) {
      setDetail(null);
      setDeps(null);
      setSource(null);
      setConversation(null);
      onHighlightNodes(new Set());
      return;
    }

    let cancelled = false;
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const [d, depData, conv] = await Promise.all([
          apiGetComponentDetail(repoId, selectedNodeId!, snapshotId),
          apiGetComponentDependencies(repoId, selectedNodeId!, 1, snapshotId),
          apiGetComponentConversation(repoId, selectedNodeId!, diagramId ?? undefined).catch(() => null),
        ]);
        if (cancelled) return;
        setDetail(d);
        setDeps(depData);
        setDepDepth(1);
        setConversation(conv);
        onHighlightNodes(new Set(depData.node_ids));
      } catch (err: any) {
        if (!cancelled) setError(err?.message || "Failed loading component details.");
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    load();
    return () => {
      cancelled = true;
    };
  }, [repoId, snapshotId, selectedNodeId, diagramId, onHighlightNodes]);

  useEffect(() => {
    if (!selectedNodeId || (tab !== "source" && !sourceModalOpen)) return;
    let cancelled = false;
    apiGetComponentSource(repoId, selectedNodeId, snapshotId)
      .then((res) => {
        if (!cancelled) setSource(res);
      })
      .catch((err) => {
        if (!cancelled) setError(err?.message || "Failed loading source.");
      });
    return () => {
      cancelled = true;
    };
  }, [repoId, snapshotId, selectedNodeId, tab, sourceModalOpen]);

  const handleChangeDepth = async (newDepth: number) => {
    if (!selectedNodeId) return;
    setDepDepth(newDepth);
    try {
      const res = await apiGetComponentDependencies(repoId, selectedNodeId, newDepth, snapshotId);
      setDeps(res);
      onHighlightNodes(new Set(res.node_ids));
    } catch (err: any) {
      setError(err?.message || "Failed computing dependency depth.");
    }
  };

  const handleAsk = async (qText?: string) => {
    const prompt = (qText ?? question).trim();
    if (!prompt || !selectedNodeId) return;
    setAsking(true);
    setError(null);
    try {
      const updated = await apiAskComponentQuestion(
        repoId,
        selectedNodeId,
        {
          question: prompt,
          diagram_id: diagramId ?? undefined,
          provider_mode: providerMode,
        },
        snapshotId
      );
      setConversation(updated);
      if (!qText) setQuestion("");
      setTab("ask_ai");
    } catch (err: any) {
      setError(err?.message || "Failed asking component assistant.");
    } finally {
      setAsking(false);
    }
  };

  const handleClearChat = async () => {
    if (!selectedNodeId) return;
    await apiClearComponentConversation(repoId, selectedNodeId, diagramId ?? undefined);
    setConversation(null);
  };

  const handleCopySource = async () => {
    if (!source?.content) return;
    await navigator.clipboard.writeText(source.content);
    setCopiedSource(true);
    setTimeout(() => setCopiedSource(false), 1800);
  };

  if (!selectedNodeId) {
    return (
      <div className="arch-inspector-empty">
        <Layers size={28} style={{ color: "var(--accent-color)", opacity: 0.7 }} />
        <h4>Interactive Component Inspector</h4>
        <p>
          Click any node inside the Mermaid diagram to inspect its verified source file, line numbers, API endpoints,
          multi-hop dependencies, and ask grounded architecture questions.
        </p>
      </div>
    );
  }

  return (
    <div className="arch-inspector">
      <div className="arch-inspector-header">
        <div style={{ minWidth: 0 }}>
          <div className="arch-inspector-kicker">
            <span className="arch-badge arch-badge-accent">{detail?.node.node_type || "component"}</span>
            {detail?.node.verification_status && (
              <span className="arch-badge arch-badge-valid">{detail.node.verification_status}</span>
            )}
          </div>
          <h3 className="arch-inspector-title" title={detail?.node.name || selectedNodeId}>
            {detail?.node.name || selectedNodeId}
          </h3>
          {detail?.node.file_path && (
            <div className="arch-inspector-path">
              {detail.node.file_path}
              {detail.node.start_line ? `:${detail.node.start_line}-${detail.node.end_line || detail.node.start_line}` : ""}
            </div>
          )}
        </div>
        <button className="arch-icon-btn" onClick={onClose} title="Close Inspector">
          <X size={16} />
        </button>
      </div>

      {/* Inspector Tabs */}
      <div className="arch-inspector-tabs">
        <button className={`arch-tab ${tab === "overview" ? "active" : ""}`} onClick={() => setTab("overview")}>
          Overview
        </button>
        <button className={`arch-tab ${tab === "dependencies" ? "active" : ""}`} onClick={() => setTab("dependencies")}>
          Deps ({deps?.nodes.length ? Math.max(0, deps.nodes.length - 1) : 0})
        </button>
        <button className={`arch-tab ${tab === "source" ? "active" : ""}`} onClick={() => setTab("source")}>
          Source
        </button>
        <button className={`arch-tab ${tab === "ask_ai" ? "active" : ""}`} onClick={() => setTab("ask_ai")}>
          Ask AI
        </button>
      </div>

      {error && <div className="arch-error-banner">{error}</div>}
      {loading && <div className="arch-loading-note">Loading component graph & citations...</div>}

      <div className="arch-inspector-body">
        {tab === "overview" && detail && (
          <div className="arch-tab-section">
            <div className="arch-info-card">
              <div className="arch-info-label">Responsibility & Application Participation</div>
              <p className="arch-info-text">
                {detail.node.responsibility || detail.node.description || "Extracted architectural symbol."}
              </p>
              {detail.participation_summary && (
                <p className="arch-muted-sm" style={{ margin: 0 }}>{detail.participation_summary}</p>
              )}
              {detail.node.signature && <pre className="arch-sig-block">{detail.node.signature}</pre>}
              <div className="arch-meta-grid">
                <span>Module: <strong>{detail.node.module || "root"}</strong></span>
                <span>Language: <strong>{detail.node.language || "unknown"}</strong></span>
                <span>Method: <strong>{detail.node.extraction_method}</strong></span>
                <span>Lines: <strong>{detail.node.start_line || "?"}-{detail.node.end_line || "?"}</strong></span>
              </div>
              {detail.node.file_path && (
                <button className="arch-btn-secondary arch-btn-sm" onClick={() => setSourceModalOpen(true)}>
                  <FileCode2 size={14} /> View Full Source
                </button>
              )}
            </div>

            {detail.source_files && detail.source_files.length > 0 && (
              <div className="arch-info-card">
                <div className="arch-info-label"><FileCode2 size={13} /> Underlying Source Files ({detail.source_files.length})</div>
                <div className="arch-chip-list">
                  {detail.source_files.map((fp) => (
                    <button
                      key={fp}
                      className="arch-node-chip"
                      onClick={() => setTab("source")}
                      title={fp}
                    >
                      {fp}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {detail.database_interactions && detail.database_interactions.length > 0 && (
              <div className="arch-info-card">
                <div className="arch-info-label"><Database size={13} /> Database Interactions ({detail.database_interactions.length})</div>
                <ul className="arch-edge-list">
                  {detail.database_interactions.map((di, idx) => (
                    <li key={`${di.target_stable_id}-${idx}`}>
                      <button className="arch-edge-link" onClick={() => onSelectNode(di.target_stable_id)}>
                        {di.target_name}
                      </button>
                      <div style={{ display: "flex", gap: "0.25rem", alignItems: "center" }}>
                        <span className="arch-edge-type">{di.operation}</span>
                        <span className={`arch-badge arch-badge-${di.verification_status === "verified" ? "valid" : "repaired"}`}>
                          {di.verification_status}
                        </span>
                      </div>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {detail.connected_apis.length > 0 && (
              <div className="arch-info-card">
                <div className="arch-info-label"><Webhook size={13} /> Connected APIs</div>
                <div className="arch-chip-list">
                  {detail.connected_apis.map((api) => (
                    <button key={api.stable_id} className="arch-node-chip" onClick={() => onSelectNode(api.stable_id)}>
                      {api.name}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {detail.related_db_entities.length > 0 && (
              <div className="arch-info-card">
                <div className="arch-info-label"><Database size={13} /> Related Database Models</div>
                <div className="arch-chip-list">
                  {detail.related_db_entities.map((dbm) => (
                    <button key={dbm.stable_id} className="arch-node-chip" onClick={() => onSelectNode(dbm.stable_id)}>
                      {dbm.name}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {detail.appears_in_diagrams.length > 0 && (
              <div className="arch-info-card">
                <div className="arch-info-label"><Layers size={13} /> Appears in Diagrams</div>
                <div className="arch-chip-list">
                  {detail.appears_in_diagrams.map((d) => (
                    <button
                      key={d.id}
                      className={`arch-node-chip ${d.id === diagramId ? "active" : ""}`}
                      onClick={() => onSelectDiagram(d.id)}
                    >
                      <ExternalLink size={12} /> {d.title}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {detail.suggested_questions.length > 0 && (
              <div className="arch-info-card">
                <div className="arch-info-label"><Bot size={13} /> Ask About This Component</div>
                <div className="arch-suggested-list">
                  {detail.suggested_questions.map((sq, idx) => (
                    <button key={idx} className="arch-suggested-btn" onClick={() => handleAsk(sq)}>
                      {sq}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {tab === "dependencies" && detail && deps && (
          <div className="arch-tab-section">
            <div className="arch-depth-bar">
              <span>Traversal Depth:</span>
              {[
                { label: "1-Hop", val: 1 },
                { label: "2-Hop", val: 2 },
                { label: "3-Hop", val: 3 },
                { label: "Full Component", val: -1 },
              ].map((opt) => (
                <button
                  key={opt.val}
                  className={`arch-mini-btn ${depDepth === opt.val ? "arch-mini-btn-primary" : ""}`}
                  onClick={() => handleChangeDepth(opt.val)}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            {deps.has_cycles && (
              <div className="arch-warning-banner">
                <AlertTriangle size={14} /> Circular dependency cycle detected within this subgraph (safely traversed).
              </div>
            )}

            <div className="arch-info-card">
              <div className="arch-info-label">
                <GitBranch size={13} /> Incoming Dependencies ({detail.incoming_edges.length})
              </div>
              {detail.incoming_edges.length === 0 ? (
                <p className="arch-muted-sm">No incoming edges recorded.</p>
              ) : (
                <ul className="arch-edge-list">
                  {detail.incoming_edges.map((e) => (
                    <li key={e.stable_id}>
                      <button className="arch-edge-link" onClick={() => onSelectNode(e.source_node_id)}>
                        {e.source_node_id}
                      </button>
                      <div style={{ display: "flex", gap: "0.25rem", alignItems: "center" }}>
                        <span className="arch-edge-type">{e.label || e.edge_type}</span>
                        <span className={`arch-badge arch-badge-${e.verification_status === "verified" ? "valid" : "repaired"}`}>
                          {e.verification_status}
                        </span>
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="arch-info-card">
              <div className="arch-info-label">
                <GitBranch size={13} /> Outgoing Dependencies ({detail.outgoing_edges.length})
              </div>
              {detail.outgoing_edges.length === 0 ? (
                <p className="arch-muted-sm">No outgoing edges recorded.</p>
              ) : (
                <ul className="arch-edge-list">
                  {detail.outgoing_edges.map((e) => (
                    <li key={e.stable_id}>
                      <div style={{ display: "flex", gap: "0.25rem", alignItems: "center" }}>
                        <span className="arch-edge-type">{e.label || e.edge_type}</span>
                        <span className={`arch-badge arch-badge-${e.verification_status === "verified" ? "valid" : "repaired"}`}>
                          {e.verification_status}
                        </span>
                      </div>
                      <button className="arch-edge-link" onClick={() => onSelectNode(e.target_node_id)}>
                        {e.target_node_id}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        )}

        {tab === "source" && (
          <div className="arch-tab-section">
            {source ? (
              <div className="arch-info-card">
                <div className="arch-source-toolbar">
                  <span className="arch-source-path">{source.file_path}</span>
                  <div style={{ display: "flex", gap: "0.4rem" }}>
                    <button className="arch-mini-btn" onClick={handleCopySource}>
                      {copiedSource ? <Check size={12} /> : <Copy size={12} />} Copy
                    </button>
                    <button className="arch-mini-btn" onClick={() => setSourceModalOpen(true)}>
                      <Code2 size={12} /> Full View
                    </button>
                  </div>
                </div>
                <pre className="arch-source-pre">
                  {source.content
                    .split("\n")
                    .slice(Math.max(0, source.start_line - 3), source.end_line + 15)
                    .map((line, i) => {
                      const lineNo = Math.max(1, source.start_line - 2) + i;
                      const inRange = lineNo >= source.start_line && lineNo <= source.end_line;
                      return (
                        <div key={lineNo} className={`arch-source-line ${inRange ? "highlighted" : ""}`}>
                          <span className="arch-line-no">{lineNo}</span>
                          <span>{line}</span>
                        </div>
                      );
                    })}
                </pre>
              </div>
            ) : (
              <div className="arch-loading-note">Loading source file...</div>
            )}
          </div>
        )}

        {tab === "ask_ai" && (
          <div className="arch-ask-container">
            <div className="arch-ask-topbar">
              <select
                value={providerMode}
                onChange={(e) => setProviderMode(e.target.value as any)}
                className="arch-select-sm"
              >
                <option value="auto">Auto Engine</option>
                <option value="gemini">Cloud Engine</option>
                <option value="ollama">Local Engine</option>
              </select>
              {conversation && conversation.messages.length > 0 && (
                <button className="arch-mini-btn" onClick={handleClearChat} title="Clear component conversation">
                  <Trash2 size={12} /> Clear
                </button>
              )}
            </div>

            <div className="arch-chat-thread">
              {(!conversation || conversation.messages.length === 0) && (
                <div className="arch-chat-empty">
                  <p>Ask any architecture or implementation question grounded in <strong>{detail?.node.name}</strong>.</p>
                  <div className="arch-suggested-list">
                    {(detail?.suggested_questions || []).map((sq, i) => (
                      <button key={i} className="arch-suggested-btn" onClick={() => handleAsk(sq)}>
                        {sq}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {conversation?.messages.map((msg) => (
                <div key={msg.id} className={`arch-chat-bubble arch-chat-${msg.role}`}>
                  <div className="arch-chat-content">{msg.content}</div>
                  {msg.role === "assistant" && msg.citations && msg.citations.length > 0 && (
                    <div className="arch-msg-citations">
                      {msg.citations.slice(0, 4).map((c, idx) => (
                        <span key={idx} className="arch-citation-pill">
                          {c.file_path}:{c.start_line || 1}
                        </span>
                      ))}
                    </div>
                  )}
                  {msg.role === "assistant" && msg.message_metadata?.unknowns && msg.message_metadata.unknowns.length > 0 && (
                    <div className="arch-msg-unknown">
                      Unverified/Notes: {msg.message_metadata.unknowns.join(" ")}
                    </div>
                  )}
                </div>
              ))}
            </div>

            <form
              className="arch-ask-form"
              onSubmit={(e) => {
                e.preventDefault();
                handleAsk();
              }}
            >
              <input
                type="text"
                className="arch-input"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder={`Ask about ${detail?.node.name || "component"}...`}
                disabled={asking}
              />
              <button type="submit" className="arch-btn-primary arch-btn-sm" disabled={asking || !question.trim()}>
                <Send size={14} />
              </button>
            </form>
          </div>
        )}
      </div>

      {/* Full Source Modal */}
      {sourceModalOpen && source && (
        <div className="arch-modal-backdrop" onClick={() => setSourceModalOpen(false)}>
          <div className="arch-modal arch-modal-wide" onClick={(e) => e.stopPropagation()}>
            <div className="arch-modal-header">
              <div>
                <h3>{source.file_path}</h3>
                <span className="arch-muted-sm">
                  Lines {source.start_line}–{source.end_line} of {source.total_lines} ({source.source})
                </span>
              </div>
              <div style={{ display: "flex", gap: "0.5rem" }}>
                <button className="arch-mini-btn" onClick={handleCopySource}>
                  {copiedSource ? <Check size={13} /> : <Copy size={13} />} Copy All
                </button>
                <button className="arch-icon-btn" onClick={() => setSourceModalOpen(false)}>
                  <X size={16} />
                </button>
              </div>
            </div>
            <div className="arch-fullsource-scroll">
              <pre className="arch-source-pre">
                {source.content.split("\n").map((line, idx) => {
                  const ln = idx + 1;
                  const inRange = ln >= source.start_line && ln <= source.end_line;
                  return (
                    <div key={ln} className={`arch-source-line ${inRange ? "highlighted" : ""}`}>
                      <span className="arch-line-no">{ln}</span>
                      <span>{line}</span>
                    </div>
                  );
                })}
              </pre>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
