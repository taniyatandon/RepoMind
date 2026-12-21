import React, { useEffect, useMemo, useRef, useState } from "react";
import type mermaidType from "mermaid";
import {
  Check,
  Code2,
  Copy,
  Download,
  Image as ImageIcon,
  Maximize2,
  Minimize2,
  Pencil,
  RotateCcw,
  Save,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { ArchitectureDiagram } from "../../types";

let mermaidPromise: Promise<typeof mermaidType> | null = null;
let mermaidInitialized = false;

async function getMermaid(): Promise<typeof mermaidType> {
  if (!mermaidPromise) {
    mermaidPromise = import("mermaid").then((mod) => mod.default);
  }
  const mermaid = await mermaidPromise;
  if (!mermaidInitialized) {
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: "strict",
      theme: "neutral",
      flowchart: {
        htmlLabels: false,
        useMaxWidth: false,
        curve: "basis",
      },
      er: {
        useMaxWidth: false,
      },
      sequence: {
        useMaxWidth: false,
      },
      class: {
        useMaxWidth: false,
      },
    });
    mermaidInitialized = true;
  }
  return mermaid;
}

function resolveStableIdForSvgElement(
  el: Element,
  nodeMapping: Record<string, string>
): string | null {
  const rawId = el.getAttribute("id") || "";
  // 1. Exact or token match in element id (e.g. flowchart-n_a1b2c3d4e5-0)
  for (const [mId, sId] of Object.entries(nodeMapping)) {
    if (!mId) continue;
    if (
      rawId === mId ||
      rawId.includes(`-${mId}-`) ||
      rawId.startsWith(`${mId}-`) ||
      rawId.endsWith(`-${mId}`) ||
      rawId.includes(mId)
    ) {
      return sId;
    }
  }
  // 2. Actor / entity label fallback for sequence or state diagrams
  const txt = (el.textContent || "").trim();
  if (txt) {
    for (const [mId, sId] of Object.entries(nodeMapping)) {
      if (mId && !mId.startsWith("n_") && txt.includes(mId)) {
        return sId;
      }
    }
  }
  return null;
}

function sanitizeSvgNodeTree(container: HTMLElement) {
  container.querySelectorAll("script, iframe, object, embed").forEach((bad) => bad.remove());
  container.querySelectorAll("*").forEach((node) => {
    for (const attr of Array.from(node.attributes)) {
      const name = attr.name.toLowerCase();
      const val = attr.value.toLowerCase().trim();
      if (name.startsWith("on") || val.startsWith("javascript:") || val.startsWith("vbscript:")) {
        node.removeAttribute(attr.name);
      }
    }
  });
}

interface MermaidViewerProps {
  diagram: ArchitectureDiagram;
  selectedNodeId: string | null;
  highlightedNodeIds?: Set<string>;
  diffStatusByNodeId?: Record<string, "added" | "removed" | "modified" | "renamed">;
  onSelectNode: (stableId: string) => void;
  onSaveCode?: (diagramId: number, newCode: string) => Promise<void>;
}

export const MermaidViewer: React.FC<MermaidViewerProps> = ({
  diagram,
  selectedNodeId,
  highlightedNodeIds,
  diffStatusByNodeId,
  onSelectNode,
  onSaveCode,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasWrapRef = useRef<HTMLDivElement>(null);

  const [renderError, setRenderError] = useState<string | null>(null);
  const [zoom, setZoom] = useState<number>(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const dragStartRef = useRef<{ x: number; y: number; origX: number; origY: number } | null>(null);
  const movedDuringDragRef = useRef(false);

  const [showCode, setShowCode] = useState(false);
  const [editingCode, setEditingCode] = useState(false);
  const [draftCode, setDraftCode] = useState(diagram.mermaid_code);
  const [savingCode, setSavingCode] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [copiedCode, setCopiedCode] = useState(false);
  const [fullscreen, setFullscreen] = useState(false);

  useEffect(() => {
    setDraftCode(diagram.mermaid_code);
    setEditingCode(false);
    setSaveError(null);
  }, [diagram.id, diagram.mermaid_code]);

  // Render Mermaid SVG whenever code or diagram changes
  useEffect(() => {
    let cancelled = false;
    async function renderDiagram() {
      if (!containerRef.current) return;
      setRenderError(null);

      try {
        const mermaid = await getMermaid();
        if (cancelled || !containerRef.current) return;
        const renderId = `arch_mermaid_${diagram.id}_${Date.now()}`;
        const { svg } = await mermaid.render(renderId, diagram.mermaid_code);
        if (cancelled || !containerRef.current) return;

        containerRef.current.innerHTML = svg;
        sanitizeSvgNodeTree(containerRef.current);

        const svgEl = containerRef.current.querySelector("svg");
        if (svgEl) {
          svgEl.style.maxWidth = "none";
          svgEl.style.height = "auto";
        }

        // Attach interactive click mapping to SVG nodes
        const candidateNodes = containerRef.current.querySelectorAll(
          "g.node, g[id*='flowchart-'], g[id*='classId-'], g[id*='entity-'], g.statediagram-state, g.actor"
        );
        candidateNodes.forEach((el) => {
          const stableId = resolveStableIdForSvgElement(el, diagram.node_mapping || {});
          if (!stableId) return;
          el.setAttribute("data-stable-id", stableId);
          el.classList.add("arch-svg-node");
          (el as HTMLElement).style.cursor = "pointer";
          el.addEventListener("click", (ev) => {
            if (movedDuringDragRef.current) return;
            ev.stopPropagation();
            onSelectNode(stableId);
          });
        });
      } catch (err: any) {
        if (!cancelled) {
          setRenderError(err?.message || "Failed to render Mermaid diagram.");
          if (containerRef.current) containerRef.current.innerHTML = "";
        }
      }
    }

    renderDiagram();
    return () => {
      cancelled = true;
    };
  }, [diagram.id, diagram.mermaid_code, diagram.node_mapping, onSelectNode]);

  // Apply selection, dependency highlight, and diff color classes dynamically without re-rendering SVG
  useEffect(() => {
    if (!containerRef.current) return;
    const hasHighlightFilter = highlightedNodeIds && highlightedNodeIds.size > 0;
    const nodes = containerRef.current.querySelectorAll("[data-stable-id]");
    nodes.forEach((el) => {
      const sid = el.getAttribute("data-stable-id") || "";
      el.classList.remove(
        "arch-node-selected",
        "arch-node-highlighted",
        "arch-node-dimmed",
        "arch-diff-added",
        "arch-diff-removed",
        "arch-diff-modified",
        "arch-diff-renamed"
      );

      if (sid === selectedNodeId) {
        el.classList.add("arch-node-selected");
      }
      if (hasHighlightFilter) {
        if (highlightedNodeIds!.has(sid)) {
          el.classList.add("arch-node-highlighted");
        } else {
          el.classList.add("arch-node-dimmed");
        }
      }
      const diffStatus = diffStatusByNodeId?.[sid];
      if (diffStatus) {
        el.classList.add(`arch-diff-${diffStatus}`);
      }
    });
  }, [selectedNodeId, highlightedNodeIds, diffStatusByNodeId, diagram.mermaid_code]);

  const mappedNodeCount = useMemo(
    () => new Set(Object.values(diagram.node_mapping || {})).size,
    [diagram.node_mapping]
  );

  const handleWheel: React.WheelEventHandler<HTMLDivElement> = (e) => {
    if (e.ctrlKey || e.metaKey || true) {
      e.preventDefault();
      const delta = e.deltaY > 0 ? -0.1 : 0.1;
      setZoom((prev) => Math.min(3, Math.max(0.25, Number((prev + delta).toFixed(2)))));
    }
  };

  const handleMouseDown: React.MouseEventHandler<HTMLDivElement> = (e) => {
    if (e.button !== 0) return;
    movedDuringDragRef.current = false;
    setDragging(true);
    dragStartRef.current = { x: e.clientX, y: e.clientY, origX: pan.x, origY: pan.y };
  };

  const handleMouseMove: React.MouseEventHandler<HTMLDivElement> = (e) => {
    if (!dragging || !dragStartRef.current) return;
    const dx = e.clientX - dragStartRef.current.x;
    const dy = e.clientY - dragStartRef.current.y;
    if (Math.abs(dx) > 4 || Math.abs(dy) > 4) {
      movedDuringDragRef.current = true;
    }
    setPan({ x: dragStartRef.current.origX + dx, y: dragStartRef.current.origY + dy });
  };

  const handleMouseUp = () => {
    setDragging(false);
    dragStartRef.current = null;
  };

  const handleResetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const handleCopyCode = async () => {
    await navigator.clipboard.writeText(diagram.mermaid_code);
    setCopiedCode(true);
    setTimeout(() => setCopiedCode(false), 1800);
  };

  const handleExportSvg = () => {
    const svgEl = containerRef.current?.querySelector("svg");
    if (!svgEl) return;
    const serialized = new XMLSerializer().serializeToString(svgEl);
    const blob = new Blob([serialized], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${diagram.title.replace(/[^a-zA-Z0-9_-]+/g, "_")}.svg`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleExportPng = () => {
    const svgEl = containerRef.current?.querySelector("svg");
    if (!svgEl) return;
    const serialized = new XMLSerializer().serializeToString(svgEl);
    const bbox = svgEl.getBoundingClientRect();
    const width = Math.max(800, Math.ceil(bbox.width * 2));
    const height = Math.max(500, Math.ceil(bbox.height * 2));

    const img = new Image();
    const svgBlob = new Blob([serialized], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(svgBlob);
    img.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, width, height);
        ctx.drawImage(img, 0, 0, width, height);
        canvas.toBlob((pngBlob) => {
          if (!pngBlob) return;
          const pngUrl = URL.createObjectURL(pngBlob);
          const a = document.createElement("a");
          a.href = pngUrl;
          a.download = `${diagram.title.replace(/[^a-zA-Z0-9_-]+/g, "_")}.png`;
          a.click();
          URL.revokeObjectURL(pngUrl);
        }, "image/png");
      }
      URL.revokeObjectURL(url);
    };
    img.src = url;
  };

  const handleSaveEdited = async () => {
    if (!onSaveCode) return;
    setSavingCode(true);
    setSaveError(null);
    try {
      await onSaveCode(diagram.id, draftCode);
      setEditingCode(false);
    } catch (err: any) {
      setSaveError(err?.message || "Failed to save diagram changes.");
    } finally {
      setSavingCode(false);
    }
  };

  return (
    <div className={`arch-viewer-shell ${fullscreen ? "arch-fullscreen" : ""}`}>
      {/* Viewer Toolbar */}
      <div className="arch-viewer-toolbar">
        <div className="arch-viewer-meta">
          <span className="arch-diagram-title">{diagram.title}</span>
          <span className={`arch-badge arch-badge-${diagram.validation_status}`}>
            {diagram.validation_status}
          </span>
          {diagram.repair_attempts > 0 && (
            <span className="arch-badge arch-badge-neutral">
              repaired ({diagram.repair_attempts})
            </span>
          )}
          <span className="arch-node-count">
            {mappedNodeCount} interactive node{mappedNodeCount === 1 ? "" : "s"}
          </span>
        </div>

        <div className="arch-viewer-actions">
          <button className="arch-icon-btn" onClick={() => setZoom((z) => Math.max(0.25, +(z - 0.15).toFixed(2)))} title="Zoom Out">
            <ZoomOut size={15} />
          </button>
          <span className="arch-zoom-label">{Math.round(zoom * 100)}%</span>
          <button className="arch-icon-btn" onClick={() => setZoom((z) => Math.min(3, +(z + 0.15).toFixed(2)))} title="Zoom In">
            <ZoomIn size={15} />
          </button>
          <button className="arch-icon-btn" onClick={handleResetView} title="Reset / Fit View">
            <RotateCcw size={15} />
          </button>

          <div className="arch-toolbar-sep" />

          <button className="arch-icon-btn" onClick={handleCopyCode} title="Copy Mermaid Code">
            {copiedCode ? <Check size={15} style={{ color: "#10b981" }} /> : <Copy size={15} />}
          </button>
          <button
            className={`arch-icon-btn ${showCode ? "active" : ""}`}
            onClick={() => setShowCode((v) => !v)}
            title="View / Edit Mermaid Code"
          >
            <Code2 size={15} />
          </button>
          <button className="arch-icon-btn" onClick={handleExportSvg} title="Export SVG">
            <Download size={15} />
          </button>
          <button className="arch-icon-btn" onClick={handleExportPng} title="Export PNG">
            <ImageIcon size={15} />
          </button>
          <button className="arch-icon-btn" onClick={() => setFullscreen((v) => !v)} title="Toggle Fullscreen">
            {fullscreen ? <Minimize2 size={15} /> : <Maximize2 size={15} />}
          </button>
        </div>
      </div>

      {diagram.description && (
        <div className="arch-diagram-subtitle">{diagram.description}</div>
      )}

      {/* Optional Code Inspector / Editor */}
      {showCode && (
        <div className="arch-code-drawer">
          <div className="arch-code-drawer-header">
            <span>Mermaid Source</span>
            <div style={{ display: "flex", gap: "0.5rem" }}>
              {onSaveCode && !editingCode && (
                <button className="arch-mini-btn" onClick={() => setEditingCode(true)}>
                  <Pencil size={13} /> Edit
                </button>
              )}
              {editingCode && (
                <>
                  <button className="arch-mini-btn arch-mini-btn-primary" disabled={savingCode} onClick={handleSaveEdited}>
                    <Save size={13} /> {savingCode ? "Saving..." : "Save & Validate"}
                  </button>
                  <button
                    className="arch-mini-btn"
                    onClick={() => {
                      setDraftCode(diagram.mermaid_code);
                      setSaveError(null);
                      setEditingCode(false);
                    }}
                  >
                    Cancel
                  </button>
                </>
              )}
            </div>
          </div>
          {saveError && (
            <div className="arch-error-banner" role="alert" style={{ margin: "0.5rem 0.75rem" }}>
              {saveError}
            </div>
          )}
          {editingCode ? (
            <textarea
              className="arch-code-textarea"
              value={draftCode}
              onChange={(e) => setDraftCode(e.target.value)}
              rows={10}
            />
          ) : (
            <pre className="arch-code-pre">{diagram.mermaid_code}</pre>
          )}
        </div>
      )}

      {/* Interactive SVG Canvas */}
      <div
        ref={canvasWrapRef}
        className={`arch-canvas-viewport ${dragging ? "dragging" : ""}`}
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
      >
        {renderError ? (
          <div className="arch-render-error">
            <strong>Diagram Syntax Notice</strong>
            <p>{renderError}</p>
            <button className="arch-mini-btn" onClick={() => setShowCode(true)}>
              Inspect / Repair Mermaid Source
            </button>
          </div>
        ) : (
          <div
            ref={containerRef}
            className="arch-mermaid-stage"
            style={{
              transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
              transformOrigin: "center top",
            }}
          />
        )}
      </div>

      {/* Verified Source Citations Footer */}
      {diagram.citations && diagram.citations.length > 0 && (
        <div className="arch-citations-strip">
          <span className="arch-citations-label">Grounded in {diagram.citations.length} source location(s):</span>
          <div className="arch-citations-list">
            {diagram.citations.slice(0, 8).map((c, i) => (
              <button
                key={`${c.file_path}-${i}`}
                className="arch-citation-pill"
                onClick={() => c.stable_id && onSelectNode(c.stable_id)}
                title={c.snippet || c.file_path}
              >
                {c.file_path}
                {c.start_line ? `:${c.start_line}` : ""}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
