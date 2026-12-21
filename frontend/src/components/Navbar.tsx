import React, { useEffect, useRef, useState } from "react";
import {
  Bell,
  CircleDot,
  FolderGit2,
  GitPullRequest,
  LayoutDashboard,
  Lock,
  LogIn,
  LogOut,
  LucideIcon,
  Menu,
  Search,
  Sparkles,
  User as UserIcon,
  X,
} from "lucide-react";
import { IngestionJob, Repository, User } from "../types";

export type AppView = "overview" | "repositories" | "issues" | "pulls" | "ai";

export interface NotificationEntry {
  id: string;
  type: "success" | "error";
  message: string;
  timestamp: string;
}

interface NavbarProps {
  user: User | null;
  currentView: AppView;
  repositoriesCount: number;
  activeRepo: Repository | null;
  activeSyncJob: IngestionJob | null;
  notifications: NotificationEntry[];
  onNavigate: (view: AppView) => void;
  onOpenAuth: (mode: "login" | "register") => void;
  onLogout: () => void;
  onOpenSearch: () => void;
  onClearNotifications: () => void;
}

export const Navbar: React.FC<NavbarProps> = ({
  user,
  currentView,
  repositoriesCount,
  activeRepo,
  activeSyncJob,
  notifications,
  onNavigate,
  onOpenAuth,
  onLogout,
  onOpenSearch,
  onClearNotifications,
}) => {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [notifOpen, setNotifOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const popoverRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        setNotifOpen(false);
        setProfileOpen(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  const userInitial = (user?.username || user?.email || "U").charAt(0).toUpperCase();

  const navItems: {
    id: AppView;
    label: string;
    icon: LucideIcon;
    badge?: number;
  }[] = [
    { id: "overview", label: "Overview", icon: LayoutDashboard },
    { id: "repositories", label: "Repositories", icon: FolderGit2, badge: repositoriesCount },
    { id: "issues", label: "Issues", icon: CircleDot },
    { id: "pulls", label: "Pull Requests", icon: GitPullRequest },
    { id: "ai", label: "AI Intelligence", icon: Sparkles },
  ];

  const handleSelectNav = (view: AppView) => {
    onNavigate(view);
    setMobileMenuOpen(false);
  };

  return (
    <header className="navbar">
      <div className="navbar-inner">
        {/* Left: Custom RepoMind Brand Mark */}
        <div style={{ display: "flex", alignItems: "center", gap: "0.65rem" }}>
          <button
            type="button"
            className="nav-icon-btn mobile-only"
            onClick={() => setMobileMenuOpen((v) => !v)}
            aria-label={mobileMenuOpen ? "Close navigation menu" : "Open navigation menu"}
          >
            {mobileMenuOpen ? <X size={17} /> : <Menu size={17} />}
          </button>

          <div
            className="brand"
            onClick={() => handleSelectNav("overview")}
            title="RepoMind Overview"
          >
            <div className="brand-icon-wrapper" aria-hidden="true">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
                <path
                  d="M6 7.5C6 6.12 7.12 5 8.5 5H15.5C16.88 5 18 6.12 18 7.5V11.5C18 12.88 16.88 14 15.5 14H11L7.5 18.5V14H8.5C7.12 14 6 12.88 6 11.5V7.5Z"
                  stroke="currentColor"
                  strokeWidth="1.9"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                <circle cx="10.2" cy="9.5" r="1.15" fill="#E19B38" />
                <circle cx="13.8" cy="9.5" r="1.15" fill="currentColor" />
              </svg>
              <span className="brand-icon-dot" />
            </div>
            <span className="brand-text">RepoMind</span>
          </div>
        </div>

        {/* Center: Floating Pill Navigation */}
        <nav className="nav-pills" aria-label="Primary Navigation">
          {navItems.map((item) => {
            const Icon = item.icon;
            const isActive = currentView === item.id;
            return (
              <button
                key={item.id}
                type="button"
                className={`nav-pill-btn ${isActive ? "active" : ""}`}
                onClick={() => handleSelectNav(item.id)}
              >
                <Icon size={15} />
                <span>{item.label}</span>
                {item.badge !== undefined && item.badge > 0 && (
                  <span className="nav-pill-count">{item.badge}</span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Right: Search, Notifications, Workspace Status, Profile */}
        <div className="nav-actions" ref={popoverRef}>
          {user && (
            <span className="workspace-visibility-pill" title={activeRepo ? `Active: ${activeRepo.full_name}` : "Private JWT-authenticated workspace"}>
              <Lock size={11} />
              <span>Private</span>
            </span>
          )}

          <button
            type="button"
            className="nav-icon-btn"
            onClick={onOpenSearch}
            title="Search repositories, code, issues, and PRs (⌘K)"
            aria-label="Global Search"
          >
            <Search size={16} />
          </button>

          <button
            type="button"
            className="nav-icon-btn"
            onClick={() => {
              setNotifOpen((v) => !v);
              setProfileOpen(false);
            }}
            title="Activity & Notifications"
            aria-label="Notifications"
          >
            <Bell size={16} />
            {(notifications.length > 0 || activeSyncJob) && <span className="nav-notif-dot" />}
          </button>

          {user ? (
            <button
              type="button"
              className="user-badge"
              onClick={() => {
                setProfileOpen((v) => !v);
                setNotifOpen(false);
              }}
              title={user.email}
            >
              <div className="user-avatar-circle">{userInitial}</div>
              <span
                className="desktop-only"
                style={{
                  maxWidth: "120px",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                }}
              >
                {user.username || user.email.split("@")[0]}
              </span>
            </button>
          ) : (
            <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => onOpenAuth("login")}
              >
                <LogIn size={14} />
                <span>Log In</span>
              </button>
              <button
                type="button"
                className="btn btn-primary btn-sm desktop-only"
                onClick={() => onOpenAuth("register")}
              >
                <UserIcon size={14} />
                <span>Sign Up</span>
              </button>
            </div>
          )}

          {/* Notifications Popover */}
          {notifOpen && (
            <div className="nav-popover" role="dialog" aria-label="Notifications">
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "0.75rem" }}>
                <strong style={{ fontSize: "0.86rem", color: "var(--text-primary)" }}>
                  Workspace Activity
                </strong>
                {notifications.length > 0 && (
                  <button
                    type="button"
                    className="btn btn-ghost btn-xs"
                    onClick={onClearNotifications}
                    style={{ fontSize: "0.72rem", padding: "2px 8px" }}
                  >
                    Clear
                  </button>
                )}
              </div>

              {activeSyncJob && (
                <div
                  style={{
                    padding: "0.65rem 0.8rem",
                    borderRadius: "var(--radius-sm)",
                    background: "var(--warning-bg)",
                    border: "1px solid var(--warning-border)",
                    fontSize: "0.78rem",
                    marginBottom: "0.6rem",
                  }}
                >
                  <strong>Syncing {activeSyncJob.repository_name}</strong>
                  <div style={{ color: "var(--text-secondary)", marginTop: "2px" }}>
                    Status: {activeSyncJob.status} ({activeSyncJob.total_issues_ingested} issues)
                  </div>
                </div>
              )}

              {notifications.length === 0 && !activeSyncJob ? (
                <p style={{ fontSize: "0.8rem", color: "var(--text-muted)", padding: "0.5rem 0" }}>
                  No recent notifications. Sync events and triage alerts will appear here.
                </p>
              ) : (
                <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem", maxHeight: "240px", overflowY: "auto" }}>
                  {notifications.map((n) => (
                    <div
                      key={n.id}
                      style={{
                        padding: "0.6rem 0.75rem",
                        borderRadius: "var(--radius-sm)",
                        background: n.type === "error" ? "var(--danger-bg)" : "#FAF6F4",
                        border: "1px solid var(--border-subtle)",
                        fontSize: "0.78rem",
                      }}
                    >
                      <div style={{ color: "var(--text-primary)", fontWeight: 500 }}>{n.message}</div>
                      <div style={{ fontSize: "0.69rem", color: "var(--text-muted)", marginTop: "2px" }}>
                        {n.timestamp}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Profile Popover */}
          {profileOpen && user && (
            <div className="nav-popover" style={{ width: "260px" }} role="dialog" aria-label="Account Menu">
              <div style={{ paddingBottom: "0.75rem", borderBottom: "1px solid var(--border-subtle)", marginBottom: "0.75rem" }}>
                <div style={{ fontWeight: 700, fontSize: "0.9rem", color: "var(--text-primary)" }}>
                  {user.username || user.email.split("@")[0]}
                </div>
                <div style={{ fontSize: "0.76rem", color: "var(--text-muted)", wordBreak: "break-all" }}>
                  {user.email}
                </div>
              </div>

              <button
                type="button"
                className="btn btn-secondary btn-sm"
                style={{ width: "100%", justifyContent: "center" }}
                onClick={() => {
                  setProfileOpen(false);
                  onLogout();
                }}
              >
                <LogOut size={14} />
                <span>Sign Out</span>
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Mobile Collapsible Navigation Drawer */}
      <div className={`mobile-nav-drawer ${mobileMenuOpen ? "open" : ""}`}>
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = currentView === item.id;
          return (
            <button
              key={item.id}
              type="button"
              className={`nav-pill-btn ${isActive ? "active" : ""}`}
              style={{ width: "100%", justifyContent: "space-between", borderRadius: "var(--radius-sm)" }}
              onClick={() => handleSelectNav(item.id)}
            >
              <span style={{ display: "inline-flex", alignItems: "center", gap: "0.55rem" }}>
                <Icon size={15} />
                <span>{item.label}</span>
              </span>
              {item.badge !== undefined && item.badge > 0 && (
                <span className="nav-pill-count">{item.badge}</span>
              )}
            </button>
          );
        })}
      </div>
    </header>
  );
};
