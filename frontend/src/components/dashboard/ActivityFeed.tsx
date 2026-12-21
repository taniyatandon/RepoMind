import React from "react";
import { ArrowRight, CheckCircle2, Cpu, Database, MessageSquare, Network } from "lucide-react";
import {
  ArchitectureSnapshot,
  CodeIndexStatus,
  ConversationSummary,
  Repository,
  SystemReadiness,
} from "../../types";

interface ActivityFeedProps {
  activeRepo: Repository | null;
  readiness: SystemReadiness | null;
  architectureEnabled: boolean | null;
  latestSnapshot: ArchitectureSnapshot | null;
  indexStatus: CodeIndexStatus | null;
  recentConversations: ConversationSummary[];
  onOpenAIWorkspace: () => void;
}

export const ActivityFeed: React.FC<ActivityFeedProps> = ({
  activeRepo,
  readiness,
  architectureEnabled,
  latestSnapshot,
  indexStatus,
  recentConversations,
  onOpenAIWorkspace,
}) => {
  const openIssues = activeRepo?.stored_open_issues_count ?? 0;
  const closedIssues = activeRepo?.stored_closed_issues_count ?? 0;
  const totalIssues = openIssues + closedIssues;
  const openRatio = totalIssues > 0 ? Math.round((openIssues / totalIssues) * 100) : 0;

  const isServiceHealthy = readiness ? readiness.status === "ok" : null;
  const effectiveIndexState = indexStatus?.status || activeRepo?.indexing_status || "not_indexed";

  return (
    <div className="lisso-card">
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "1rem" }}>
        <span className="lisso-card-kicker">AI Intelligence</span>
        {isServiceHealthy !== null && (
          <span className={`badge ${isServiceHealthy ? "badge-open" : "badge-warning"}`}>
            <CheckCircle2 size={11} />
            <span>{isServiceHealthy ? "Online" : "Degraded"}</span>
          </span>
        )}
      </div>

      {/* Real System & Intelligence Capabilities */}
      <div style={{ display: "flex", flexDirection: "column", gap: "0.55rem", marginBottom: "1.15rem" }}>
        <div className="metric-row-item">
          <span style={{ display: "inline-flex", alignItems: "center", gap: "0.5rem", fontSize: "0.82rem", color: "var(--text-secondary)" }}>
            <Cpu size={14} color="var(--accent-primary-hover)" />
            Intelligence service
          </span>
          <strong style={{ fontSize: "0.8rem", color: "var(--text-primary)" }}>
            {readiness ? (readiness.db === "ok" ? "Ready" : "Unavailable") : "Checking..."}
          </strong>
        </div>

        <div className="metric-row-item">
          <span style={{ display: "inline-flex", alignItems: "center", gap: "0.5rem", fontSize: "0.82rem", color: "var(--text-secondary)" }}>
            <Database size={14} color="var(--success)" />
            Code index status
          </span>
          <strong style={{ fontSize: "0.8rem", color: "var(--text-primary)", textTransform: "capitalize" }}>
            {effectiveIndexState.replace("_", " ")}
          </strong>
        </div>

        <div className="metric-row-item">
          <span style={{ display: "inline-flex", alignItems: "center", gap: "0.5rem", fontSize: "0.82rem", color: "var(--text-secondary)" }}>
            <Network size={14} color="var(--text-primary)" />
            Architecture graph
          </span>
          <strong style={{ fontSize: "0.8rem", color: "var(--text-primary)" }}>
            {latestSnapshot
              ? `v${latestSnapshot.version} (${latestSnapshot.files_analyzed} files)`
              : architectureEnabled
              ? "Ready to analyze"
              : "Available"}
          </strong>
        </div>

        <div className="metric-row-item">
          <span style={{ display: "inline-flex", alignItems: "center", gap: "0.5rem", fontSize: "0.82rem", color: "var(--text-secondary)" }}>
            <MessageSquare size={14} color="var(--text-secondary)" />
            Saved conversations
          </span>
          <strong style={{ fontSize: "0.8rem", color: "var(--text-primary)" }}>
            {recentConversations.length}
          </strong>
        </div>
      </div>

      {/* Real Data Distribution Bar (only shown when real issue data exists) */}
      {totalIssues > 0 && (
        <div
          style={{
            padding: "0.85rem 1rem",
            borderRadius: "var(--radius-md)",
            background: "#FAF6F4",
            marginBottom: "1rem",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.75rem", marginBottom: "0.45rem" }}>
            <span style={{ color: "var(--text-secondary)", fontWeight: 600 }}>Issue Backlog Balance</span>
            <span style={{ color: "var(--text-muted)", fontFamily: "var(--font-mono)" }}>
              {openIssues} open / {closedIssues} closed
            </span>
          </div>
          <div style={{ display: "flex", height: "8px", borderRadius: "9999px", overflow: "hidden", background: "#D3C2BA" }}>
            <div
              style={{
                width: `${openRatio}%`,
                background: "#E19B38",
                transition: "width 0.4s ease",
              }}
              title={`${openIssues} open issues`}
            />
            <div
              style={{
                width: `${100 - openRatio}%`,
                background: "#1F8A5B",
                transition: "width 0.4s ease",
              }}
              title={`${closedIssues} closed issues`}
            />
          </div>
        </div>
      )}

      {/* Recent Conversation Preview if available */}
      {recentConversations.length > 0 && (
        <div style={{ marginBottom: "1rem" }}>
          <span style={{ fontSize: "0.72rem", fontWeight: 700, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.06em", display: "block", marginBottom: "0.45rem" }}>
            Recent AI Session
          </span>
          <div
            onClick={onOpenAIWorkspace}
            style={{
              padding: "0.7rem 0.85rem",
              borderRadius: "var(--radius-sm)",
              background: "#FAF6F4",
              border: "1px solid var(--border-subtle)",
              cursor: "pointer",
            }}
          >
            <div style={{ fontSize: "0.82rem", fontWeight: 600, color: "var(--text-primary)", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
              {recentConversations[0].title}
            </div>
            {recentConversations[0].last_message_preview && (
              <div style={{ fontSize: "0.74rem", color: "var(--text-muted)", marginTop: "2px", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                {recentConversations[0].last_message_preview}
              </div>
            )}
          </div>
        </div>
      )}

      <button className="btn btn-secondary" style={{ width: "100%", justifyContent: "center" }} onClick={onOpenAIWorkspace}>
        <span>Open AI Intelligence</span>
        <ArrowRight size={14} />
      </button>
    </div>
  );
};
