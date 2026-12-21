import React, { useMemo, useState } from "react";
import { BarChart3, CircleDot, GitPullRequest, PieChart } from "lucide-react";
import { Repository } from "../../types";

interface RepositoryAnalyticsSectionProps {
  repositories: Repository[];
  activeRepo: Repository | null;
  onSelectRepo: (repo: Repository) => void;
}

interface DonutSlice {
  label: string;
  value: number;
  color: string;
}

const AnimatedDonutChart: React.FC<{
  title: string;
  centerValue: string;
  centerLabel: string;
  slices: DonutSlice[];
}> = ({ title, centerValue, centerLabel, slices }) => {
  const [hoveredLabel, setHoveredLabel] = useState<string | null>(null);
  const total = slices.reduce((sum, s) => sum + s.value, 0);
  const radius = 46;
  const circumference = 2 * Math.PI * radius;

  let cumulativeOffset = 0;

  return (
    <div
      style={{
        padding: "1.15rem",
        borderRadius: "var(--radius-md)",
        background: "#FAF6F4",
        display: "flex",
        flexDirection: "column",
        gap: "0.95rem",
      }}
    >
      <span style={{ fontSize: "0.78rem", fontWeight: 700, color: "var(--text-primary)" }}>
        {title}
      </span>

      <div style={{ display: "flex", alignItems: "center", gap: "1.15rem", flexWrap: "wrap" }}>
        <div style={{ position: "relative", width: "120px", height: "120px", flexShrink: 0 }}>
          <svg width="120" height="120" viewBox="0 0 120 120" className="donut-svg">
            <circle
              cx="60"
              cy="60"
              r={radius}
              fill="transparent"
              stroke="rgba(211, 194, 186, 0.35)"
              strokeWidth="12"
            />
            {total > 0 &&
              slices.map((slice) => {
                if (slice.value <= 0) return null;
                const portion = slice.value / total;
                const dashLen = portion * circumference;
                const dashOffset = -cumulativeOffset;
                cumulativeOffset += dashLen;

                return (
                  <circle
                    key={slice.label}
                    cx="60"
                    cy="60"
                    r={radius}
                    fill="transparent"
                    stroke={slice.color}
                    strokeWidth={hoveredLabel === slice.label ? 15 : 12}
                    strokeDasharray={`${dashLen} ${circumference}`}
                    strokeDashoffset={dashOffset}
                    strokeLinecap="round"
                    className="donut-segment"
                    style={{
                      opacity: hoveredLabel && hoveredLabel !== slice.label ? 0.42 : 1,
                    }}
                    onMouseEnter={() => setHoveredLabel(slice.label)}
                    onMouseLeave={() => setHoveredLabel(null)}
                  />
                );
              })}
          </svg>
          <div
            style={{
              position: "absolute",
              inset: 0,
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              justifyContent: "center",
              pointerEvents: "none",
            }}
          >
            <strong style={{ fontFamily: "var(--font-display)", fontSize: "1.2rem", color: "var(--text-primary)", lineHeight: 1 }}>
              {hoveredLabel
                ? slices.find((s) => s.label === hoveredLabel)?.value.toLocaleString()
                : centerValue}
            </strong>
            <span style={{ fontSize: "0.66rem", color: "var(--text-muted)", marginTop: "3px" }}>
              {hoveredLabel || centerLabel}
            </span>
          </div>
        </div>

        <div style={{ flex: 1, minWidth: "130px", display: "flex", flexDirection: "column", gap: "0.4rem" }}>
          {slices.map((slice) => {
            const pct = total > 0 ? Math.round((slice.value / total) * 100) : 0;
            return (
              <div
                key={slice.label}
                className="donut-legend-row"
                style={{ background: "#FFFFFF" }}
                onMouseEnter={() => setHoveredLabel(slice.label)}
                onMouseLeave={() => setHoveredLabel(null)}
              >
                <span style={{ display: "inline-flex", alignItems: "center", gap: "0.45rem", color: "var(--text-secondary)" }}>
                  <span style={{ width: "8px", height: "8px", borderRadius: "50%", background: slice.color }} />
                  {slice.label}
                </span>
                <strong style={{ color: "var(--text-primary)", fontFamily: "var(--font-mono)", fontSize: "0.75rem" }}>
                  {slice.value.toLocaleString()} ({pct}%)
                </strong>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};

export const RepositoryAnalyticsSection: React.FC<RepositoryAnalyticsSectionProps> = ({
  repositories,
  activeRepo,
  onSelectRepo,
}) => {
  const [barMetric, setBarMetric] = useState<"issues" | "prs" | "stars" | "chunks">("issues");
  const [scope, setScope] = useState<"all" | "active">("all");

  const stats = useMemo(() => {
    const sourceRepos = scope === "active" && activeRepo ? [activeRepo] : repositories;
    const openIssues = sourceRepos.reduce((s, r) => s + (r.stored_open_issues_count ?? r.open_issues_count ?? 0), 0);
    const closedIssues = sourceRepos.reduce((s, r) => s + (r.stored_closed_issues_count ?? 0), 0);
    const openPRs = sourceRepos.reduce((s, r) => s + (r.stored_open_prs_count ?? 0), 0);
    const mergedPRs = sourceRepos.reduce((s, r) => s + (r.stored_merged_prs_count ?? 0), 0);
    const closedPRs = sourceRepos.reduce((s, r) => s + (r.stored_closed_prs_count ?? 0), 0);
    return { openIssues, closedIssues, openPRs, mergedPRs, closedPRs };
  }, [repositories, activeRepo, scope]);

  const sortedRepos = useMemo(() => {
    const getVal = (r: Repository) => {
      if (barMetric === "issues") return r.stored_issues_count ?? r.open_issues_count ?? 0;
      if (barMetric === "prs") return r.stored_prs_count ?? 0;
      if (barMetric === "stars") return r.stargazers_count ?? 0;
      return r.indexed_chunks ?? 0;
    };
    return [...repositories]
      .map((r) => ({ repo: r, val: getVal(r) }))
      .sort((a, b) => b.val - a.val)
      .slice(0, 5);
  }, [repositories, barMetric]);

  const maxBarValue = Math.max(1, ...sortedRepos.map((item) => item.val));

  if (repositories.length === 0) return null;

  return (
    <section className="reveal-stagger-1">
      <div className="dashboard-section-header">
        <div>
          <h2 className="dashboard-section-title">Repository Telemetry &amp; Analytics</h2>
          <p className="dashboard-section-subtitle">
            Interactive breakdown of ingested issues, pull requests, and repository scale across your workspace.
          </p>
        </div>

        <div
          style={{
            display: "inline-flex",
            background: "#FFFFFF",
            padding: "3px",
            borderRadius: "var(--radius-full)",
            border: "1px solid var(--border-subtle)",
          }}
        >
          <button
            type="button"
            className={`tab-btn ${scope === "all" ? "active" : ""}`}
            style={{ padding: "0.35rem 0.9rem", fontSize: "0.78rem" }}
            onClick={() => setScope("all")}
          >
            All Repositories ({repositories.length})
          </button>
          {activeRepo && (
            <button
              type="button"
              className={`tab-btn ${scope === "active" ? "active" : ""}`}
              style={{ padding: "0.35rem 0.9rem", fontSize: "0.78rem" }}
              onClick={() => setScope("active")}
            >
              {activeRepo.name}
            </button>
          )}
        </div>
      </div>

      <div className="dashboard-two-col">
        {/* Left Card: Animated Donut Graphs */}
        <div className="lisso-card lisso-card-interactive" style={{ display: "flex", flexDirection: "column", gap: "1.1rem" }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
            <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
              <PieChart size={16} color="var(--accent-primary-hover)" />
              <span className="lisso-card-kicker">Lifecycle Distribution</span>
            </div>
            <span className="badge badge-label">Hover segments to inspect</span>
          </div>

          <AnimatedDonutChart
            title="Issue State Breakdown"
            centerValue={(stats.openIssues + stats.closedIssues).toLocaleString()}
            centerLabel="Total Issues"
            slices={[
              { label: "Open", value: stats.openIssues, color: "#E19B38" },
              { label: "Closed", value: stats.closedIssues, color: "#1F8A5B" },
            ]}
          />

          <AnimatedDonutChart
            title="Pull Request Breakdown"
            centerValue={(stats.openPRs + stats.mergedPRs + stats.closedPRs).toLocaleString()}
            centerLabel="Total PRs"
            slices={[
              { label: "Merged", value: stats.mergedPRs, color: "#6B4D7E" },
              { label: "Open", value: stats.openPRs, color: "#E19B38" },
              { label: "Closed", value: stats.closedPRs, color: "#B19991" },
            ]}
          />
        </div>

        {/* Right Card: Repository Comparison Bar Chart */}
        <div className="lisso-card lisso-card-interactive" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", gap: "1.15rem" }}>
          <div>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: "0.65rem", marginBottom: "1.1rem" }}>
              <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                <BarChart3 size={16} color="var(--accent-primary-hover)" />
                <span className="lisso-card-kicker">Repository Footprint</span>
              </div>

              <div style={{ display: "flex", gap: "0.3rem", flexWrap: "wrap" }}>
                {[
                  { id: "issues", label: "Issues", icon: CircleDot },
                  { id: "prs", label: "PRs", icon: GitPullRequest },
                  { id: "stars", label: "Stars" },
                  { id: "chunks", label: "Chunks" },
                ].map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className={`arch-filter-pill ${barMetric === opt.id ? "active" : ""}`}
                    onClick={() => setBarMetric(opt.id as any)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: "0.95rem" }}>
              {sortedRepos.map(({ repo, val }) => {
                const widthPct = Math.max(val > 0 ? 6 : 2, Math.round((val / maxBarValue) * 100));
                const isActive = activeRepo?.id === repo.id;
                return (
                  <div
                    key={repo.id}
                    onClick={() => onSelectRepo(repo)}
                    style={{
                      padding: "0.8rem 0.95rem",
                      borderRadius: "var(--radius-md)",
                      background: isActive ? "#FFF7EA" : "#FAF6F4",
                      border: `1px solid ${isActive ? "rgba(225, 155, 56, 0.45)" : "transparent"}`,
                      cursor: "pointer",
                      transition: "all var(--transition-fast)",
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "0.45rem", gap: "0.5rem" }}>
                      <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", minWidth: 0 }}>
                        <strong style={{ fontSize: "0.86rem", color: "var(--text-primary)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                          {repo.full_name}
                        </strong>
                        {repo.language && (
                          <span className="badge badge-label" style={{ fontSize: "0.66rem", background: "#FFFFFF" }}>
                            {repo.language}
                          </span>
                        )}
                      </div>
                      <strong style={{ fontFamily: "var(--font-mono)", fontSize: "0.84rem", color: "var(--text-primary)" }}>
                        {val.toLocaleString()}
                      </strong>
                    </div>

                    <div className="chart-bar-track">
                      <div className="chart-bar-fill" style={{ width: `${widthPct}%` }} />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div
            style={{
              padding: "0.85rem 1rem",
              borderRadius: "var(--radius-md)",
              background: "#FAF6F4",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "0.75rem",
              fontSize: "0.79rem",
              color: "var(--text-secondary)",
            }}
          >
            <span>Click any repository bar above to switch the active Overview context.</span>
            <strong style={{ color: "var(--text-primary)", whiteSpace: "nowrap" }}>
              {repositories.length} Total
            </strong>
          </div>
        </div>
      </div>
    </section>
  );
};
