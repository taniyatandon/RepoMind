import React from "react";
import {
  ArrowRight,
  Columns,
  MessageSquare,
  Network,
  Sparkles,
  Wrench,
} from "lucide-react";

interface RepoMindCapabilitiesFooterProps {
  onNavigateView: (view: "repositories" | "issues" | "pulls" | "ai", aiSubTab?: "chat" | "architecture" | "search") => void;
  onOpenSearch: () => void;
}

export const RepoMindCapabilitiesFooter: React.FC<RepoMindCapabilitiesFooterProps> = ({
  onNavigateView,
  onOpenSearch,
}) => {
  const features = [
    {
      title: "Root-Cause Issue Triage",
      desc: "Separate reporter claims from verified source citations, generate minimal patches, and draft maintainer replies.",
      icon: Wrench,
      cta: "Open Issues",
      action: () => onNavigateView("issues"),
    },
    {
      title: "Side-by-Side PR Diffs",
      desc: "Inspect commit histories, split or unified code diffs, and automatically linked resolved issues per pull request.",
      icon: Columns,
      cta: "Explore Pulls",
      action: () => onNavigateView("pulls"),
    },
    {
      title: "Interactive Architecture",
      desc: "Generate AST-backed Mermaid diagrams, inspect multi-hop component dependencies, and compare snapshot deltas.",
      icon: Network,
      cta: "Architecture Studio",
      action: () => onNavigateView("ai", "architecture"),
    },
    {
      title: "Grounded Code Assistant",
      desc: "Ask cross-repository questions in persistent conversations or jump anywhere instantly with semantic search.",
      icon: MessageSquare,
      cta: "Launch AI Chat",
      action: () => onNavigateView("ai", "chat"),
    },
  ];

  return (
    <section className="reveal-stagger-4">
      <div
        className="lisso-card lisso-card-soft"
        style={{
          padding: "1.85rem",
          background: "linear-gradient(135deg, rgba(255, 255, 255, 0.92) 0%, rgba(250, 244, 240, 0.92) 100%)",
        }}
      >
        <div style={{ display: "flex", alignItems: "flex-end", justifyContent: "space-between", flexWrap: "wrap", gap: "1rem", marginBottom: "1.45rem" }}>
          <div>
            <span className="badge badge-amber" style={{ marginBottom: "0.5rem" }}>
              <Sparkles size={12} />
              About RepoMind
            </span>
            <h2 className="dashboard-section-title">
              Repository Intelligence Built for Clarity
            </h2>
            <p className="dashboard-section-subtitle">
              Every insight is grounded directly in synchronized repository metadata, pull request diffs, and indexed source files.
            </p>
          </div>

          <button type="button" className="btn btn-primary btn-sm" onClick={onOpenSearch}>
            <span>Search Entire Workspace (⌘K)</span>
            <ArrowRight size={14} />
          </button>
        </div>

        <div className="dashboard-four-col">
          {features.map((feat) => {
            const Icon = feat.icon;
            return (
              <div key={feat.title} className="capability-feature-card">
                <div>
                  <div className="capability-icon-orb" style={{ marginBottom: "0.95rem" }}>
                    <Icon size={19} />
                  </div>
                  <h3 style={{ fontFamily: "var(--font-display)", fontSize: "0.98rem", fontWeight: 700, color: "var(--text-primary)", marginBottom: "0.4rem" }}>
                    {feat.title}
                  </h3>
                  <p style={{ fontSize: "0.82rem", color: "var(--text-secondary)", lineHeight: 1.55 }}>
                    {feat.desc}
                  </p>
                </div>

                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  style={{ alignSelf: "flex-start", paddingLeft: 0, color: "var(--text-primary)" }}
                  onClick={feat.action}
                >
                  <span>{feat.cta}</span>
                  <ArrowRight size={13} />
                </button>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
};
