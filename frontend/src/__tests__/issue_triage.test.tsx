import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { IssueExplorer } from "../components/IssueExplorer";
import * as api from "../api";
import { Issue, Repository } from "../types";

vi.mock("../api", async () => {
  const actual = await vi.importActual<typeof import("../api")>("../api");
  return {
    ...actual,
    apiGetRepositoryIssues: vi.fn(),
    apiGetRepositoryLabels: vi.fn(),
    apiGetRepositoryPullRequests: vi.fn(),
    apiGetIssueAnalysis: vi.fn(),
    apiDiagnoseIssue: vi.fn(),
    apiGetBatchTriageStatus: vi.fn(),
    apiTriageAllRepoIssues: vi.fn(),
  };
});

const repo: Repository = {
  id: 3,
  github_repo_id: 303,
  full_name: "pallets/flask",
  name: "flask",
  owner: "pallets",
  description: "Flask framework",
  html_url: "https://github.com/pallets/flask",
  language: "Python",
  stargazers_count: 68000,
  forks_count: 16000,
  open_issues_count: 1,
  stored_issues_count: 1,
  stored_prs_count: 0,
  indexing_status: "indexed",
  last_synced_at: null,
  created_at: "2026-01-01T00:00:00Z",
};

const issue: Issue = {
  id: 50,
  repository_id: 3,
  github_issue_id: 5000,
  issue_number: 512,
  title: "Session cookie fails on localhost subdomains",
  body: "When running locally, session cookies drop.",
  state: "open",
  author: "reporter1",
  labels: ["bug"],
  comments_count: 3,
  html_url: "https://github.com/pallets/flask/issues/512",
  created_at: "2026-01-05T10:00:00Z",
  updated_at: "2026-01-06T10:00:00Z",
  closed_at: null,
};

describe("IssueExplorer Loading, Error, Empty & AI Triage States", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(api.apiGetRepositoryLabels).mockResolvedValue(["bug"]);
    vi.mocked(api.apiGetRepositoryPullRequests).mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      per_page: 1,
      total_pages: 1,
    });
  });

  it("shows empty state cleanly when repository has no issues", async () => {
    vi.mocked(api.apiGetRepositoryIssues).mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      per_page: 10,
      total_pages: 1,
    });

    render(
      <IssueExplorer repository={repo} onBack={vi.fn()} onSelectIssue={vi.fn()} />
    );

    expect(await screen.findByText(/no issues found/i)).toBeInTheDocument();
  });

  it("shows error state cleanly when fetching issues fails", async () => {
    vi.mocked(api.apiGetRepositoryIssues).mockRejectedValue(
      new Error("Backend database unreachable")
    );

    render(
      <IssueExplorer repository={repo} onBack={vi.fn()} onSelectIssue={vi.fn()} />
    );

    expect(await screen.findByText("Backend database unreachable")).toBeInTheDocument();
  });

  it("runs inline issue triage, handles failure with Retry, and displays grounded analysis", async () => {
    vi.mocked(api.apiGetRepositoryIssues).mockResolvedValue({
      items: [issue],
      total: 1,
      page: 1,
      per_page: 10,
      total_pages: 1,
    });
    vi.mocked(api.apiGetIssueAnalysis).mockResolvedValue(null);
    vi.mocked(api.apiDiagnoseIssue)
      .mockRejectedValueOnce(new Error("Gemini quota temporarily exceeded"))
      .mockResolvedValueOnce({
        id: 700,
        issue_id: 50,
        category: "bug",
        priority: "P1_HIGH",
        confidence: 0.91,
        model_version: "gemini-2.5-flash",
        triage_source: "ai_langgraph",
        field_provenance: { category: "ai_validated", priority: "ai_validated" },
        error_type: "CookieDomainMismatch",
        stack_trace_detected: false,
        reproduction_steps_detected: true,
        extracted_stack_trace: null,
        affected_components: ["src/flask/sessions.py"],
        issue_facts: [],
        repository_evidence: [
          {
            file_path: "src/flask/sessions.py",
            start_line: 120,
            end_line: 138,
            matched_terms: ["get_cookie_domain"],
            snippet: "def get_cookie_domain(self, app):",
            commit_sha: null,
          },
        ],
        assumptions: [],
        priority_rationale: "Affects localhost developer authentication flows.",
        repository_index_status: "indexed",
        repository_indexed_at: "2026-01-10T10:00:00Z",
        root_cause_hypothesis: "get_cookie_domain strips port inconsistently.",
        fix_target_file: "src/flask/sessions.py",
        proposed_code_patch: "--- a/src/flask/sessions.py\n+++ b/src/flask/sessions.py",
        verification_test_code: "def test_localhost_cookie_domain(): assert True",
        patch_explanation: "Preserve localhost domain check when SERVER_NAME omits dot.",
        solution_summary: "Preserve localhost domain check when SERVER_NAME omits dot.",
        recommendations: [],
        analyzed_at: "2026-01-10T12:00:00Z",
      });

    render(
      <IssueExplorer repository={repo} onBack={vi.fn()} onSelectIssue={vi.fn()} />
    );

    await waitFor(() => expect(api.apiGetIssueAnalysis).toHaveBeenCalledWith(50));
    await waitFor(() => {
      expect(screen.getByText("No Triage Report Available")).toBeInTheDocument();
      expect(screen.getByRole("button", { name: /run triage/i })).toBeEnabled();
    });

    fireEvent.click(screen.getByRole("button", { name: /run triage/i }));
    expect(await screen.findByText("Gemini quota temporarily exceeded")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /retry triage/i }));
    await waitFor(() => {
      expect(screen.getByText("P1_HIGH")).toBeInTheDocument();
      expect(
        screen.getByText(/get_cookie_domain strips port inconsistently/i)
      ).toBeInTheDocument();
    });
  });
});
