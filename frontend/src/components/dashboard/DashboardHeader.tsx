import React from "react";
import { Plus, ShieldCheck } from "lucide-react";
import { Repository, User } from "../../types";

interface DashboardHeaderProps {
  user: User | null;
  repositories: Repository[];
  activeRepo: Repository | null;
  contributors: string[];
  onOpenAddRepo: () => void;
  onOpenAuth: () => void;
}

function getGreeting(): string {
  const hour = new Date().getHours();
  if (hour < 12) return "Good morning";
  if (hour < 17) return "Good afternoon";
  return "Good evening";
}

const AVATAR_TONES = [
  { bg: "#E19B38", fg: "#FFFFFF" },
  { bg: "#2A1C17", fg: "#FFFFFF" },
  { bg: "#B19991", fg: "#FFFFFF" },
  { bg: "#D3C2BA", fg: "#2A1C17" },
];

export const DashboardHeader: React.FC<DashboardHeaderProps> = ({
  user,
  repositories,
  activeRepo,
  contributors,
  onOpenAddRepo,
  onOpenAuth,
}) => {
  const displayName = user
    ? user.username || user.email.split("@")[0]
    : "Developer";

  const uniqueEntities = Array.from(
    new Set([
      ...contributors,
      ...repositories.map((r) => r.owner),
    ].filter(Boolean))
  ).slice(0, 4);

  return (
    <section className="dashboard-greeting">
      <div>
        <div style={{ display: "flex", alignItems: "center", gap: "0.6rem", marginBottom: "0.55rem", flexWrap: "wrap" }}>
          <span className="badge badge-amber">
            {activeRepo ? activeRepo.full_name : `${repositories.length} Connected ${repositories.length === 1 ? "Repository" : "Repositories"}`}
          </span>
          {user && (
            <span className="badge badge-label" style={{ display: "inline-flex", alignItems: "center", gap: "0.3rem" }}>
              <ShieldCheck size={12} />
              Private Workspace
            </span>
          )}
        </div>

        <h1 className="greeting-title">
          {getGreeting()}, {displayName}!
        </h1>
        <p className="greeting-subtitle">
          Here&apos;s what&apos;s happening across your repositories today.
        </p>
      </div>

      <div className="greeting-context-cluster">
        {uniqueEntities.length > 0 && (
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: "0.75rem",
              background: "rgba(255, 255, 255, 0.72)",
              padding: "0.45rem 0.9rem 0.45rem 0.55rem",
              borderRadius: "var(--radius-full)",
              border: "1px solid rgba(42, 28, 23, 0.06)",
            }}
            title={`Active contributors & owners: ${uniqueEntities.join(", ")}`}
          >
            <div className="avatar-stack">
              {uniqueEntities.map((name, idx) => {
                const tone = AVATAR_TONES[idx % AVATAR_TONES.length];
                return (
                  <div
                    key={name}
                    className="avatar-stack-circle"
                    style={{ backgroundColor: tone.bg, color: tone.fg }}
                    title={name}
                  >
                    {name.charAt(0).toUpperCase()}
                  </div>
                );
              })}
            </div>
            <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)", lineHeight: 1.25 }}>
              <strong style={{ color: "var(--text-primary)", display: "block" }}>
                {repositories.length} {repositories.length === 1 ? "Project" : "Projects"}
              </strong>
              <span style={{ fontSize: "0.71rem", color: "var(--text-muted)" }}>
                {uniqueEntities.slice(0, 2).join(", ")}
                {uniqueEntities.length > 2 ? ` +${uniqueEntities.length - 2}` : ""}
              </span>
            </div>
          </div>
        )}

        {user ? (
          <button className="btn btn-primary" onClick={onOpenAddRepo}>
            <Plus size={16} />
            <span>Connect Repository</span>
          </button>
        ) : (
          <button className="btn btn-primary" onClick={onOpenAuth}>
            <span>Sign In to Workspace</span>
          </button>
        )}
      </div>
    </section>
  );
};
