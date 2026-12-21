import React, { Suspense, lazy, useCallback, useEffect, useRef, useState } from "react";
import {
  apiDeleteRepository,
  apiGetIssueDetails,
  apiGetJobStatus,
  apiGetMe,
  apiGetRepository,
  apiListRepositories,
  apiLogout,
  apiSyncRepository,
  clearAuthToken,
  getAuthToken,
  getStoredUser,
} from "./api";
import { AuthModal } from "./components/AuthModal";
import { OverviewDashboard } from "./components/dashboard/OverviewDashboard";
import { FeedbackProvider, useFeedback } from "./components/FeedbackContext";
import { AppView, Navbar, NotificationEntry } from "./components/Navbar";

const AIIntelligenceHub = lazy(() =>
  import("./components/AIIntelligenceHub").then((m) => ({ default: m.AIIntelligenceHub }))
);
const AddRepositoryModal = lazy(() =>
  import("./components/AddRepositoryModal").then((m) => ({ default: m.AddRepositoryModal }))
);
const CommandPalette = lazy(() =>
  import("./components/CommandPalette").then((m) => ({ default: m.CommandPalette }))
);
const IssueDetailModal = lazy(() =>
  import("./components/IssueDetailModal").then((m) => ({ default: m.IssueDetailModal }))
);
const IssueExplorer = lazy(() =>
  import("./components/IssueExplorer").then((m) => ({ default: m.IssueExplorer }))
);
const RepositoryList = lazy(() =>
  import("./components/RepositoryList").then((m) => ({ default: m.RepositoryList }))
);
import {
  IngestionJob,
  Issue,
  Repository,
  SearchResultInvestigation,
  SearchResultIssue,
  SearchResultPullRequest,
  SearchResultRepository,
  User,
} from "./types";

interface AppContentProps {
  notificationHistory: NotificationEntry[];
  onClearNotifications: () => void;
}

const ViewLoadingFallback: React.FC = () => (
  <div
    className="lisso-card"
    style={{
      display: "flex",
      alignItems: "center",
      justifyContent: "center",
      padding: "3rem",
      gap: "0.75rem",
    }}
  >
    <div className="spinner" />
    <span style={{ color: "var(--text-secondary)", fontSize: "0.9rem" }}>
      Loading workspace view...
    </span>
  </div>
);

const AppContent: React.FC<AppContentProps> = ({
  notificationHistory,
  onClearNotifications,
}) => {
  const { notify: showNotification } = useFeedback();
  const [user, setUser] = useState<User | null>(getStoredUser());
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [addRepoModalOpen, setAddRepoModalOpen] = useState(false);
  const [prefillRepoInput, setPrefillRepoInput] = useState<string>("");

  const [currentView, setCurrentView] = useState<AppView>("overview");
  const [aiSubTab, setAiSubTab] = useState<"chat" | "architecture" | "search">("chat");
  const [searchPaletteOpen, setSearchPaletteOpen] = useState(false);

  const [repositories, setRepositories] = useState<Repository[]>([]);
  const [reposLoading, setReposLoading] = useState(false);
  const [selectedRepo, setSelectedRepo] = useState<Repository | null>(null);
  const [selectedIssue, setSelectedIssue] = useState<Issue | null>(null);

  const [syncingRepoId, setSyncingRepoId] = useState<number | null>(null);
  const [activeSyncJob, setActiveSyncJob] = useState<IngestionJob | null>(null);
  const prevRepoStatusRef = useRef<Map<number, string | null | undefined>>(new Map());

  // Check auth and load repositories
  useEffect(() => {
    const token = getAuthToken();
    if (token) {
      apiGetMe()
        .then((fetchedUser) => {
          setUser(fetchedUser);
          setAuthModalOpen(false);
          loadRepositories();
        })
        .catch(() => {
          clearAuthToken();
          setUser(null);
        });
    } else {
      setAuthModalOpen(true);
    }

    const handleUnauthorized = () => {
      setUser(null);
      setAuthModalOpen(true);
      showNotification("error", "Session expired. Please log in.");
    };

    const handleFocus = () => {
      if (getAuthToken()) {
        loadRepositories();
      }
    };

    window.addEventListener("focus", handleFocus);
    window.addEventListener("repomind_unauthorized", handleUnauthorized);
    return () => {
      window.removeEventListener("focus", handleFocus);
      window.removeEventListener("repomind_unauthorized", handleUnauthorized);
    };
  }, []);

  // Global Keyboard shortcut handler (⌘K or Ctrl+K for Global Search)
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        if (authModalOpen || addRepoModalOpen) {
          return;
        }
        e.preventDefault();
        if (!user) {
          setAuthMode("login");
          setAuthModalOpen(true);
        } else {
          setSearchPaletteOpen((prev) => !prev);
        }
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [user, authModalOpen, addRepoModalOpen]);

  const loadRepositories = async (preferredRepoName?: string, silent: boolean = false) => {
    if (!silent) {
      setReposLoading(true);
    }
    try {
      const data = await apiListRepositories();
      const prevStatusMap = prevRepoStatusRef.current;
      if (prevStatusMap.size > 0) {
        for (const nextRepo of data) {
          const prevStatus = prevStatusMap.get(nextRepo.id);
          const wasActive = prevStatus === "pending" || prevStatus === "indexing";
          if (wasActive && nextRepo.indexing_status === "indexed") {
            showNotification(
              "success",
              `Source code indexed for ${nextRepo.full_name} (${nextRepo.indexed_chunks ?? 0} chunks).`
            );
          } else if (wasActive && nextRepo.indexing_status === "partially_indexed") {
            showNotification(
              "error",
              nextRepo.indexing_error
                ? `${nextRepo.full_name} partially indexed: ${nextRepo.indexing_error}`
                : `${nextRepo.full_name} partially indexed.`
            );
          } else if (wasActive && nextRepo.indexing_status === "failed") {
            showNotification(
              "error",
              `Code indexing failed for ${nextRepo.full_name}: ${
                nextRepo.indexing_error || "Use Retry Indexing in Repositories."
              }`
            );
          }
        }
      }
      prevRepoStatusRef.current = new Map(data.map((r) => [r.id, r.indexing_status]));
      setRepositories(data);
      setSelectedRepo((curr) => {
        if (preferredRepoName) {
          const matched = data.find(
            (r) => r.full_name.toLowerCase() === preferredRepoName.toLowerCase()
          );
          if (matched) return matched;
        }
        if (!curr) return data.length > 0 ? data[0] : null;
        return data.find((r) => r.id === curr.id) || (data.length > 0 ? data[0] : null);
      });
    } catch (err: any) {
      console.warn("Failed to load repositories:", err);
      if (!silent) {
        showNotification("error", err?.message || "Failed to load repositories.");
      }
    } finally {
      if (!silent) {
        setReposLoading(false);
      }
    }
  };

  // Automatically poll repository status while automatic or manual code indexing is active
  useEffect(() => {
    if (!user) return;
    const hasActiveIndexing = repositories.some(
      (r) => r.indexing_status === "pending" || r.indexing_status === "indexing"
    );
    if (!hasActiveIndexing) return;

    const timer = window.setInterval(() => {
      if (getAuthToken()) {
        loadRepositories(undefined, true);
      }
    }, 2500);

    return () => window.clearInterval(timer);
  }, [user, repositories]);

  const handleAuthSuccess = (authenticatedUser: User) => {
    setUser(authenticatedUser);
    showNotification("success", `Welcome back, ${authenticatedUser.username || authenticatedUser.email}!`);
    loadRepositories();
  };

  const handleLogout = () => {
    void apiLogout();
    clearAuthToken();
    setUser(null);
    setSelectedRepo(null);
    setRepositories([]);
    setCurrentView("overview");
    showNotification("success", "You have been logged out.");
  };

  const handleSyncRepo = async (repo: Repository) => {
    setSyncingRepoId(repo.id);
    try {
      const accepted = await apiSyncRepository(repo.id);
      showNotification(
        "success",
        `Sync job started for ${repo.full_name}. Background ingestion active...`
      );
      let job = await apiGetJobStatus(accepted.job_id);
      setActiveSyncJob(job);
      let consecutiveErrors = 0;
      const deadline = Date.now() + 5 * 60 * 1000;
      while (job.status === "pending" || job.status === "running") {
        if (Date.now() > deadline) {
          throw new Error(`Sync timed out waiting for ${repo.full_name}.`);
        }
        await new Promise((resolve) => setTimeout(resolve, 2000));
        try {
          job = await apiGetJobStatus(accepted.job_id);
          consecutiveErrors = 0;
          setActiveSyncJob(job);
        } catch (pollErr) {
          consecutiveErrors += 1;
          if (consecutiveErrors >= 3) {
            throw pollErr;
          }
        }
      }
      if (job.status !== "completed") {
        throw new Error(job.error_message || `Sync for ${repo.full_name} did not complete.`);
      }

      const [latestRepo] = await Promise.all([
        apiGetRepository(repo.id),
        loadRepositories(),
      ]);
      setSelectedRepo((current) => (current?.id === repo.id ? latestRepo : current));
      showNotification("success", `Sync completed for ${repo.full_name}.`);
    } catch (err: any) {
      showNotification("error", err.message || "Repository sync failed.");
    } finally {
      setSyncingRepoId(null);
      setActiveSyncJob(null);
    }
  };

  const handleDeleteRepo = async (repo: Repository) => {
    try {
      await apiDeleteRepository(repo.id);
      showNotification("success", `Repository ${repo.full_name} removed.`);
      if (selectedRepo?.id === repo.id) {
        setSelectedRepo(null);
      }
      loadRepositories();
    } catch (err: any) {
      showNotification("error", err.message || "Failed to delete repository.");
    }
  };

  const handleOpenAddRepo = (prefill?: string) => {
    if (!user) {
      setAuthMode("login");
      setAuthModalOpen(true);
      return;
    }
    setPrefillRepoInput(prefill || "");
    setAddRepoModalOpen(true);
  };

  const handleNavigate = (view: AppView) => {
    if ((view === "issues" || view === "pulls") && !selectedRepo && repositories.length > 0) {
      setSelectedRepo(repositories[0]);
    }
    setCurrentView(view);
  };

  const handleSelectSearchResultRepo = async (repoResult: SearchResultRepository) => {
    const existing = repositories.find((r) => r.id === repoResult.id);
    if (existing) {
      setSelectedRepo(existing);
    } else {
      try {
        const fullRepo = await apiGetRepository(repoResult.id);
        setSelectedRepo(fullRepo);
      } catch {
        setSelectedRepo({
          id: repoResult.id,
          github_repo_id: 0,
          full_name: repoResult.full_name,
          name: repoResult.name,
          owner: repoResult.owner,
          description: repoResult.description,
          html_url: `https://github.com/${repoResult.full_name}`,
          language: repoResult.language,
          stargazers_count: repoResult.stargazers_count,
          forks_count: 0,
          open_issues_count: repoResult.open_issues_count,
          last_synced_at: null,
          created_at: new Date().toISOString(),
        });
      }
    }
    setCurrentView("issues");
    setSearchPaletteOpen(false);
  };

  const handleSelectSearchResultIssue = async (issueResult: SearchResultIssue) => {
    try {
      const parentRepo =
        repositories.find((r) => r.id === issueResult.repository_id) ||
        (await apiGetRepository(issueResult.repository_id));
      setSelectedRepo(parentRepo);
      setCurrentView("issues");

      const fullIssue = await apiGetIssueDetails(issueResult.id);
      setSelectedIssue(fullIssue);
    } catch (err) {
      console.warn("Failed to load issue destination:", err);
      showNotification("error", "Failed to navigate to issue.");
    }
    setSearchPaletteOpen(false);
  };

  const handleSelectSearchResultPR = async (prResult: SearchResultPullRequest) => {
    try {
      const parentRepo =
        repositories.find((r) => r.id === prResult.repository_id) ||
        (await apiGetRepository(prResult.repository_id));
      setSelectedRepo(parentRepo);
      setCurrentView("pulls");
    } catch (err) {
      console.warn("Failed to load PR destination:", err);
      showNotification("error", "Failed to navigate to pull request.");
    }
    setSearchPaletteOpen(false);
  };

  const handleSelectInvestigation = async (invResult: SearchResultInvestigation) => {
    try {
      const parentRepo =
        repositories.find((r) => r.id === invResult.repository_id) ||
        (await apiGetRepository(invResult.repository_id));
      setSelectedRepo(parentRepo);
      setCurrentView("issues");

      const fullIssue = await apiGetIssueDetails(invResult.issue_id);
      setSelectedIssue(fullIssue);
    } catch (err) {
      console.warn("Failed to load investigation issue:", err);
      showNotification("error", "Failed to navigate to investigated issue.");
    }
    setSearchPaletteOpen(false);
  };

  const activeWorkspaceRepo = selectedRepo || repositories[0] || null;

  return (
    <div className="lisso-outer-canvas">
      <div className="lisso-workspace-shell">
        <Navbar
          user={user}
          currentView={currentView}
          repositoriesCount={repositories.length}
          activeRepo={activeWorkspaceRepo}
          activeSyncJob={activeSyncJob}
          notifications={notificationHistory}
          onNavigate={handleNavigate}
          onOpenAuth={(mode) => {
            setAuthMode(mode);
            setAuthModalOpen(true);
          }}
          onLogout={handleLogout}
          onOpenSearch={() => {
            if (!user) {
              setAuthMode("login");
              setAuthModalOpen(true);
            } else {
              setSearchPaletteOpen(true);
            }
          }}
          onClearNotifications={onClearNotifications}
        />

        <main className="main-content" key={currentView}>
          {currentView === "overview" ? (
            <OverviewDashboard
              user={user}
              repositories={repositories}
              selectedRepo={activeWorkspaceRepo}
              activeSyncJob={activeSyncJob}
              syncingRepoId={syncingRepoId}
              onSelectRepo={(repo) => setSelectedRepo(repo)}
              onOpenAddRepo={() => handleOpenAddRepo()}
              onOpenAuth={() => {
                setAuthMode("login");
                setAuthModalOpen(true);
              }}
              onSyncRepo={handleSyncRepo}
              onNavigateView={(view, nextAiTab) => {
                if (nextAiTab) setAiSubTab(nextAiTab);
                handleNavigate(view);
              }}
              onOpenSearch={() => {
                if (!user) {
                  setAuthMode("login");
                  setAuthModalOpen(true);
                } else {
                  setSearchPaletteOpen(true);
                }
              }}
              onSelectIssue={(issue) => setSelectedIssue(issue)}
              onRefreshRepositories={loadRepositories}
              onNotify={showNotification}
            />
          ) : (
            <Suspense fallback={<ViewLoadingFallback />}>
              {currentView === "ai" ? (
                <AIIntelligenceHub
                  user={user}
                  repositories={repositories}
                  selectedRepo={activeWorkspaceRepo}
                  initialSubTab={aiSubTab}
                  onSelectRepo={(repo) => setSelectedRepo(repo)}
                  onOpenAuth={(mode) => {
                    setAuthMode(mode);
                    setAuthModalOpen(true);
                  }}
                />
              ) : (currentView === "issues" || currentView === "pulls") && activeWorkspaceRepo ? (
                <IssueExplorer
                  repository={activeWorkspaceRepo}
                  repositories={repositories}
                  onSelectRepository={(repo) => setSelectedRepo(repo)}
                  onBack={() => setCurrentView("repositories")}
                  onSelectIssue={(issue) => setSelectedIssue(issue)}
                  onSyncRepo={() => handleSyncRepo(activeWorkspaceRepo)}
                  initialTab={currentView === "pulls" ? "pulls" : "issues"}
                  onTabChange={(tab) => setCurrentView(tab)}
                />
              ) : (
                <RepositoryList
                  repositories={repositories}
                  loading={reposLoading}
                  onSelectRepo={(repo) => {
                    setSelectedRepo(repo);
                    setCurrentView("issues");
                  }}
                  onDeleteRepo={handleDeleteRepo}
                  onSyncRepo={handleSyncRepo}
                  onOpenAddRepo={() => handleOpenAddRepo()}
                  onQuickIngest={(repoStr) => handleOpenAddRepo(repoStr)}
                  onRefreshRepositories={loadRepositories}
                  onNotify={showNotification}
                />
              )}
            </Suspense>
          )}
        </main>
      </div>

      {/* Modals */}
      <AuthModal
        initialMode={authMode}
        isOpen={authModalOpen}
        onClose={() => setAuthModalOpen(false)}
        onSuccess={handleAuthSuccess}
      />

      <Suspense fallback={null}>
        {addRepoModalOpen && (
          <AddRepositoryModal
            isOpen={addRepoModalOpen}
            initialInput={prefillRepoInput}
            onClose={() => {
              setAddRepoModalOpen(false);
              setPrefillRepoInput("");
            }}
            onSuccess={(repoName, indexingStatus) => {
              if (indexingStatus === "indexed") {
                showNotification(
                  "success",
                  repoName
                    ? `Repository ${repoName} imported and source code indexed!`
                    : "Repository imported and source code indexed!"
                );
              } else if (indexingStatus === "failed") {
                showNotification(
                  "error",
                  repoName
                    ? `Repository ${repoName} imported, but code indexing failed. You can retry it anytime.`
                    : "Repository imported, but code indexing failed."
                );
              } else {
                showNotification(
                  "success",
                  repoName
                    ? `Repository ${repoName} imported! Automatic source code indexing has started in the background.`
                    : "Repository imported! Automatic source code indexing has started."
                );
              }
              loadRepositories(repoName, true);
            }}
          />
        )}

        {selectedIssue && (
          <IssueDetailModal
            issue={selectedIssue}
            onClose={() => setSelectedIssue(null)}
            onSelectIssue={(iss) => setSelectedIssue(iss)}
          />
        )}

        {searchPaletteOpen && (
          <CommandPalette
            isOpen={searchPaletteOpen}
            onClose={() => setSearchPaletteOpen(false)}
            onSelectRepository={handleSelectSearchResultRepo}
            onSelectIssue={handleSelectSearchResultIssue}
            onSelectPullRequest={handleSelectSearchResultPR}
            onSelectInvestigation={handleSelectInvestigation}
            repositories={repositories}
            activeRepo={activeWorkspaceRepo}
          />
        )}
      </Suspense>
    </div>
  );
};

export const App: React.FC = () => {
  const [notificationHistory, setNotificationHistory] = useState<NotificationEntry[]>([]);

  const handleRecordNotification = useCallback((type: "success" | "error", message: string) => {
    setNotificationHistory((prev) => [
      {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        type,
        message,
        timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      },
      ...prev.slice(0, 14),
    ]);
  }, []);

  return (
    <FeedbackProvider onNotify={handleRecordNotification}>
      <AppContent
        notificationHistory={notificationHistory}
        onClearNotifications={() => setNotificationHistory([])}
      />
    </FeedbackProvider>
  );
};
