import React, { useMemo, useState } from "react";
import { Sparkles, X } from "lucide-react";
import { ArchitectureNode, DiagramType } from "../../types";

const DIAGRAM_TYPE_OPTIONS: { value: DiagramType; label: string }[] = [
  { value: "system_architecture", label: "System Architecture" },
  { value: "application_flowchart", label: "Application Flowchart" },
  { value: "api_architecture", label: "API Architecture" },
  { value: "sequence", label: "Sequence Diagram" },
  { value: "database_er", label: "Database ER Diagram" },
  { value: "class_diagram", label: "Class Diagram" },
  { value: "module_dependency", label: "Module Dependency Diagram" },
  { value: "data_flow", label: "Data Flow Diagram" },
  { value: "deployment_architecture", label: "Deployment Architecture" },
  { value: "state_diagram", label: "State Diagram" },
];

interface CustomDiagramModalProps {
  isOpen: boolean;
  nodes: ArchitectureNode[];
  submitting: boolean;
  onClose: () => void;
  onGenerate: (payload: {
    diagram_type: DiagramType;
    prompt: string;
    scope_type: "entire_repository" | "module" | "files" | "api_layer" | "database_layer";
    selected_modules: string[];
    selected_files: string[];
    provider_mode: "auto" | "gemini" | "ollama";
  }) => Promise<void>;
}

export const CustomDiagramModal: React.FC<CustomDiagramModalProps> = ({
  isOpen,
  nodes,
  submitting,
  onClose,
  onGenerate,
}) => {
  const [diagramType, setDiagramType] = useState<DiagramType>("system_architecture");
  const [scopeType, setScopeType] = useState<
    "entire_repository" | "module" | "files" | "api_layer" | "database_layer"
  >("entire_repository");
  const [selectedModules, setSelectedModules] = useState<string[]>([]);
  const [selectedFiles, setSelectedFiles] = useState<string[]>([]);
  const [providerMode, setProviderMode] = useState<"auto" | "gemini" | "ollama">("auto");
  const [prompt, setPrompt] = useState(
    "Show the main request lifecycle across API routes, services, and persistence."
  );
  const [error, setError] = useState<string | null>(null);

  const availableModules = useMemo(() => {
    const mods = new Set<string>();
    nodes.forEach((n) => {
      if (n.module) mods.add(n.module);
    });
    return Array.from(mods).sort().slice(0, 60);
  }, [nodes]);

  const availableFiles = useMemo(() => {
    const files = new Set<string>();
    nodes.forEach((n) => {
      if (n.file_path) files.add(n.file_path);
    });
    return Array.from(files).sort().slice(0, 80);
  }, [nodes]);

  if (!isOpen) return null;

  const toggleItem = (item: string, list: string[], setList: (v: string[]) => void) => {
    if (list.includes(item)) {
      setList(list.filter((x) => x !== item));
    } else {
      setList([...list, item]);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!prompt.trim()) {
      setError("Please describe what architecture view you want to generate.");
      return;
    }
    setError(null);
    try {
      await onGenerate({
        diagram_type: diagramType,
        prompt: prompt.trim(),
        scope_type: scopeType,
        selected_modules: selectedModules,
        selected_files: selectedFiles,
        provider_mode: providerMode,
      });
      onClose();
    } catch (err: any) {
      setError(err?.message || "Failed to generate custom diagram.");
    }
  };

  return (
    <div className="arch-modal-backdrop" onClick={onClose}>
      <div className="arch-modal" onClick={(e) => e.stopPropagation()}>
        <div className="arch-modal-header">
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
            <Sparkles size={18} style={{ color: "var(--accent-color)" }} />
            <h3>Create Custom Architecture Diagram</h3>
          </div>
          <button className="arch-icon-btn" onClick={onClose}>
            <X size={16} />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="arch-modal-body">
          <div className="arch-form-row">
            <label>Diagram Type</label>
            <select
              value={diagramType}
              onChange={(e) => setDiagramType(e.target.value as DiagramType)}
              className="arch-select"
            >
              {DIAGRAM_TYPE_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>

          <div className="arch-form-grid">
            <div className="arch-form-row">
              <label>Scope</label>
              <select
                value={scopeType}
                onChange={(e) => setScopeType(e.target.value as any)}
                className="arch-select"
              >
                <option value="entire_repository">Entire Repository</option>
                <option value="module">Selected Module(s)</option>
                <option value="files">Selected File(s)</option>
                <option value="api_layer">API Layer</option>
                <option value="database_layer">Database Layer</option>
              </select>
            </div>

            <div className="arch-form-row">
              <label>Reasoning Mode</label>
              <select
                value={providerMode}
                onChange={(e) => setProviderMode(e.target.value as any)}
                className="arch-select"
              >
                <option value="auto">Auto (Recommended)</option>
                <option value="gemini">Cloud Engine</option>
                <option value="ollama">Local Engine</option>
              </select>
            </div>
          </div>

          {scopeType === "module" && (
            <div className="arch-form-row">
              <label>Select Modules ({selectedModules.length} selected)</label>
              <div className="arch-checkbox-scroll">
                {availableModules.map((mod) => (
                  <label key={mod} className="arch-checkbox-item">
                    <input
                      type="checkbox"
                      checked={selectedModules.includes(mod)}
                      onChange={() => toggleItem(mod, selectedModules, setSelectedModules)}
                    />
                    <span>{mod}</span>
                  </label>
                ))}
              </div>
            </div>
          )}

          {scopeType === "files" && (
            <div className="arch-form-row">
              <label>Select Files ({selectedFiles.length} selected)</label>
              <div className="arch-checkbox-scroll">
                {availableFiles.map((fp) => (
                  <label key={fp} className="arch-checkbox-item">
                    <input
                      type="checkbox"
                      checked={selectedFiles.includes(fp)}
                      onChange={() => toggleItem(fp, selectedFiles, setSelectedFiles)}
                    />
                    <span>{fp}</span>
                  </label>
                ))}
              </div>
            </div>
          )}

          <div className="arch-form-row">
            <label>Focus / Architectural Prompt</label>
            <textarea
              className="arch-textarea"
              rows={4}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="E.g., Trace authentication and repository ownership enforcement from HTTP routes to database models."
            />
          </div>

          {error && <div className="arch-error-banner">{error}</div>}

          <div className="arch-modal-footer">
            <button type="button" className="arch-btn-secondary" onClick={onClose}>
              Cancel
            </button>
            <button type="submit" className="arch-btn-primary" disabled={submitting}>
              {submitting ? "Generating Diagram..." : "Generate Grounded Diagram"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
