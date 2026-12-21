import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { PullRequestDetailModal } from "../components/PullRequestDetailModal";
import * as api from "../api";
import { PullRequest, PullRequestChanges } from "../types";

vi.mock("../api", async () => {
  const actual = await vi.importActual<typeof import("../api")>("../api");
  return {
    ...actual,
    apiGetPullRequestChanges: vi.fn(),
    apiSyncPullRequestDiffs: vi.fn(),
    apiGetPullRequestAnalysis: vi.fn(),
    apiAnalyzePullRequest: vi.fn(),
    apiGetPullRequestAnalysisStatus: vi.fn(),
  };
});

const samplePr: PullRequest = {
  id: 21,
  repository_id: 3,
  github_pr_id: 9021,
  pr_number: 88,
  title: "Fix PR commit reconciliation after force-push",
  body: "Fixes #12",
  state: "open",
  is_merged: false,
  merged_at: null,
  author: "octodev",
  labels: [],
  html_url: "https://github.com/octo/repo/pull/88",
  diff_url: "https://github.com/octo/repo/pull/88.diff",
  created_at: "2026-01-10T09:00:00Z",
  updated_at: "2026-01-10T11:00:00Z",
  closed_at: null,
};

function makeChanges(overrides: Partial<PullRequestChanges> = {}): PullRequestChanges {
  return {
    pr_id: 21,
    pr_number: 88,
    total_commits: 1,
    total_files_changed: 1,
    total_additions: 2,
    total_deletions: 1,
    diff_sync_status: "complete",
    diffs_synced_at: "2026-01-10T11:05:00Z",
    diff_sync_error: null,
    resolved_issues: [],
    commits: [
      {
        id: 1,
        repository_id: 3,
        pull_request_id: 21,
        sha: "abc1234",
        message: "fix: prune stale commits",
        author_name: "octodev",
        author_email: "octo@example.com",
        committed_at: "2026-01-10T10:30:00Z",
        html_url: "https://github.com/octo/repo/commit/abc1234",
        created_at: "2026-01-10T10:30:00Z",
      },
    ],
    files: [
      {
        id: 2,
        repository_id: 3,
        pull_request_id: 21,
        commit_sha: "abc1234",
        filename: "app/sync.py",
        previous_filename: null,
        status: "modified",
        additions: 2,
        deletions: 1,
        changes_count: 3,
        diff_content: "@@ -1,2 +1,3 @@\n-old = 1\n+new = 2",
        raw_url: null,
        created_at: "2026-01-10T11:05:00Z",
      },
    ],
    ...overrides,
  };
}

describe("PullRequestDetailModal & REM-07 Diff-Sync Feedback", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(api.apiGetPullRequestAnalysis).mockResolvedValue(null);
  });

  it("displays REM-07 partial sync warning with diff_sync_error and recovers on Retry Diff Sync", async () => {
    vi.mocked(api.apiGetPullRequestChanges).mockResolvedValue(
      makeChanges({
        diff_sync_status: "partial",
        diff_sync_error: "GitHub commits rate limit exceeded",
      })
    );
    vi.mocked(api.apiSyncPullRequestDiffs).mockResolvedValue(
      makeChanges({
        diff_sync_status: "complete",
        diff_sync_error: null,
      })
    );

    render(<PullRequestDetailModal pr={samplePr} onClose={vi.fn()} />);

    expect(
      await screen.findByText(/partially synchronized/i)
    ).toBeInTheDocument();
    expect(screen.getByText("GitHub commits rate limit exceeded")).toBeInTheDocument();
    expect(screen.getByText("Partial sync")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /retry diff sync/i }));

    await waitFor(() => expect(api.apiSyncPullRequestDiffs).toHaveBeenCalledWith(21));
    expect(await screen.findByText("Synced")).toBeInTheDocument();
    expect(screen.queryByText(/partially synchronized/i)).not.toBeInTheDocument();
  });

  it("shows stale diff notice and surfaces AI analysis errors cleanly", async () => {
    vi.mocked(api.apiGetPullRequestChanges).mockResolvedValue(
      makeChanges({
        diff_sync_status: "stale",
        diff_sync_error: null,
      })
    );
    vi.mocked(api.apiAnalyzePullRequest)
      .mockRejectedValueOnce(new Error("Diff synchronization is incomplete (409)."))
      .mockResolvedValueOnce({
        id: 90,
        pull_request_id: 21,
        status: "completed",
        model_version: "repomind-pr-diff-v1.0",
        provider_failover: false,
        fallback_used: false,
        cached: false,
        summary: "Updated sync logic cleanly prunes stale commit rows.",
        risk_level: "low",
        risk_rationale: "Single isolated change.",
        changed_components: ["app/sync.py"],
        findings: [
          {
            severity: "low",
            category: "correctness",
            title: "Verified commit pruning",
            explanation: "Stale commit cleanup handles empty lists properly.",
            file_path: "app/sync.py",
            line_start: 2,
            line_end: 2,
            side: "after",
            verified_anchor: true,
          },
        ],
        suggestions: [],
        coverage: {
          total_files: 1,
          total_commits: 1,
          analyzed_files: ["app/sync.py"],
          partial_files: [],
          skipped_files: [],
          binary_or_unavailable_files: [],
          deleted_files: [],
          is_partial_coverage: false,
          batches_executed: 1,
        },
        repository_context: [],
        unknowns: [],
        analyzed_at: "2026-01-10T11:10:00Z",
      });

    render(<PullRequestDetailModal pr={samplePr} onClose={vi.fn()} />);

    expect(await screen.findByText("Stale diffs")).toBeInTheDocument();
    expect(
      screen.getByText(/updated on GitHub since diffs were last synced/i)
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /AI Diff Review/i }));
    const runButtons = await screen.findAllByRole("button", { name: /Run AI Analysis/i });
    fireEvent.click(runButtons[0]);

    expect(
      await screen.findByText("Diff synchronization is incomplete (409).")
    ).toBeInTheDocument();

    // Update mocked changes to complete for second attempt
    vi.mocked(api.apiGetPullRequestChanges).mockResolvedValue(makeChanges());
    const retryButtons = await screen.findAllByRole("button", { name: /Run AI Analysis/i });
    fireEvent.click(retryButtons[0]);

    await waitFor(() => {
      expect(
        screen.getByText("Updated sync logic cleanly prunes stale commit rows.")
      ).toBeInTheDocument();
      expect(screen.getByText("Verified commit pruning")).toBeInTheDocument();
    });
  });
});
