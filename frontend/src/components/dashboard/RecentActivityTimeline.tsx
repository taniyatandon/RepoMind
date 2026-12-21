import React from "react";
import {
  ArrowRight,
  CircleDot,
  GitMerge,
  GitPullRequest,
  MessageSquare,
} from "lucide-react";
import { Issue, PullRequest, Repository } from "../../types";

interface RecentActivityTimelineProps {
  activeRepo: Repository | null;
  recentIssues: Issue[];
  recentPRs: PullRequest[];
  onInspectIssue: (issue: Issue) => void;
  onOpenIssues: (repo: Repository) => void;
  onOpenPulls: (repo: Repository) => void;
}

export const RecentActivityTimeline: React.FC<RecentActivityTimelineProps> = ({
  activeRepo,
  recentIssues,
  recentPRs,
  onInspectIssue,
  onOpenIssues,
  onOpenPulls,
}) => {
  if (!activeRepo || (recentIssues.length === 0 && recentPRs.length === 0)) {
    return null;
  }

  return (
    <section className="reveal-stagger-3">
      <div className="dashboard-section-header">
        <div>
          <h2 className="dashboard-section-title">Recent Issues &amp; Pull Requests</h2>
          <p className="dashboard-section-subtitle">
            Latest synchronized activity from <strong>{activeRepo.full_name}</strong> — click any item to inspect details.
          </p>
        </div>
      </div>

      <div className="dashboard-two-col">
        {/* Recent Issues */}
        <div className="lisso-card" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", gap: "1rem" }}>
          <div>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "1rem" }}>
              <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                <CircleDot size={15} color="var(--success)" />
                <span className="lisso-card-kicker">Latest Issues</span>
              </div>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => onOpenIssues(activeRepo)}
              >
                <span>View all</span>
                <ArrowRight size={13} />
              </button>
            </div>

            {recentIssues.length === 0 ? (
              <p style={{ fontSize: "0.84rem", color: "var(--text-muted)" }}>
                No issues ingested yet for this repository.
              </p>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: "0.6rem" }}>
                {recentIssues.slice(0, 4).map((iss) => {
                  const isOpen = iss.state.toLowerCase() === "open";
                  return (
                    <div
                      key={iss.id}
                      className="timeline-feed-item"
                      onClick={() => onInspectIssue(iss)}
                    >
                      <div style={{ minWidth: 0 }}>
                        <div style={{ display: "flex", alignItems: "center", gap: "0.45rem", marginBottom: "0.25rem", flexWrap: "wrap" }}>
                          <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.75rem", fontWeight: 700, color: "var(--text-muted)" }}>
                            #{iss.issue_number}
                          </span>
                          <span className={`badge ${isOpen ? "badge-open" : "badge-closed"}`} style={{ fontSize: "0.66rem", padding: "1px 7px" }}>
                            {iss.state.toUpperCase()}
                          </span>
                          <span style={{ fontSize: "0.73rem", color: "var(--text-muted)" }}>
                            by {iss.author || "Unknown"}
                          </span>
                        </div>
                        <div style={{ fontSize: "0.86rem", fontWeight: 600, color: "var(--text-primary)", lineHeight: 1.4 }}>
                          {iss.title}
                        </div>
                      </div>

                      <div style={{ display: "flex", alignItems: "center", gap: "0.3rem", fontSize: "0.75rem", color: "var(--text-muted)", flexShrink: 0 }}>
                        <MessageSquare size={12} />
                        <span>{iss.comments_count}</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        {/* Recent Pull Requests */}
        <div className="lisso-card" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", gap: "1rem" }}>
          <div>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "1rem" }}>
              <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                <GitPullRequest size={15} color="var(--accent-primary-hover)" />
                <span className="lisso-card-kicker">Latest Pull Requests</span>
              </div>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => onOpenPulls(activeRepo)}
              >
                <span>View all</span>
                <ArrowRight size={13} />
              </button>
            </div>

            {recentPRs.length === 0 ? (
              <p style={{ fontSize: "0.84rem", color: "var(--text-muted)" }}>
                No pull requests ingested yet for this repository.
              </p>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: "0.6rem" }}>
                {recentPRs.slice(0, 4).map((pr) => {
                  const isMerged = pr.is_merged || pr.state.toLowerCase() === "merged";
                  const isOpen = pr.state.toLowerCase() === "open";
                  return (
                    <div
                      key={pr.id}
                      className="timeline-feed-item"
                      onClick={() => onOpenPulls(activeRepo)}
                    >
                      <div style={{ minWidth: 0 }}>
                        <div style={{ display: "flex", alignItems: "center", gap: "0.45rem", marginBottom: "0.25rem", flexWrap: "wrap" }}>
                          <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.75rem", fontWeight: 700, color: "var(--text-muted)" }}>
                            #{pr.pr_number}
                          </span>
                          <span
                            className={`badge ${isMerged ? "badge-merged" : isOpen ? "badge-open" : "badge-closed"}`}
                            style={{ fontSize: "0.66rem", padding: "1px 7px" }}
                          >
                            {isMerged && <GitMerge size={10} />}
                            {isMerged ? "MERGED" : pr.state.toUpperCase()}
                          </span>
                          <span style={{ fontSize: "0.73rem", color: "var(--text-muted)" }}>
                            by {pr.author || "Unknown"}
                          </span>
                        </div>
                        <div style={{ fontSize: "0.86rem", fontWeight: 600, color: "var(--text-primary)", lineHeight: 1.4 }}>
                          {pr.title}
                        </div>
                      </div>

                      <span style={{ fontSize: "0.73rem", color: "var(--text-muted)", flexShrink: 0 }}>
                        {new Date(pr.created_at).toLocaleDateString()}
                      </span>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
};
