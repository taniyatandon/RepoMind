import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { FeedbackProvider } from "../components/FeedbackContext";
import { RepositoryList } from "../components/RepositoryList";
import { RepositorySelector } from "../components/dashboard/RepositorySelector";
import { Repository } from "../types";

const sampleRepos: Repository[] = [
  {
    id: 1,
    github_repo_id: 101,
    full_name: "pallets/flask",
    name: "flask",
    owner: "pallets",
    description: "The Python micro framework",
    html_url: "https://github.com/pallets/flask",
    language: "Python",
    stargazers_count: 68000,
    forks_count: 16000,
    open_issues_count: 12,
    stored_issues_count: 10,
    stored_prs_count: 4,
    indexing_status: "indexed",
    indexed_chunks: 120,
    last_synced_at: "2026-01-10T10:00:00Z",
    created_at: "2026-01-01T00:00:00Z",
  },
  {
    id: 2,
    github_repo_id: 202,
    full_name: "tiangolo/fastapi",
    name: "fastapi",
    owner: "tiangolo",
    description: "FastAPI framework",
    html_url: "https://github.com/tiangolo/fastapi",
    language: "Python",
    stargazers_count: 75000,
    forks_count: 6400,
    open_issues_count: 18,
    stored_issues_count: 18,
    stored_prs_count: 7,
    indexing_status: "pending",
    indexed_chunks: 0,
    last_synced_at: "2026-01-11T10:00:00Z",
    created_at: "2026-01-02T00:00:00Z",
  },
];

describe("Repository Selection, Switching & Accessible Delete Dialog", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("switches active repository via RepositorySelector", () => {
    const onSelectRepo = vi.fn();
    render(
      <RepositorySelector
        repositories={sampleRepos}
        selectedRepo={sampleRepos[0]}
        onSelectRepo={onSelectRepo}
      />
    );

    const select = screen.getByRole("combobox");
    fireEvent.change(select, { target: { value: "2" } });

    expect(onSelectRepo).toHaveBeenCalledTimes(1);
    expect(onSelectRepo).toHaveBeenCalledWith(sampleRepos[1]);
  });

  it("renders onboarding empty state cleanly and validates empty import input", () => {
    const onQuickIngest = vi.fn();
    render(
      <FeedbackProvider>
        <RepositoryList
          repositories={[]}
          loading={false}
          onSelectRepo={vi.fn()}
          onDeleteRepo={vi.fn()}
          onSyncRepo={vi.fn()}
          onOpenAddRepo={vi.fn()}
          onQuickIngest={onQuickIngest}
        />
      </FeedbackProvider>
    );

    expect(screen.getByText(/connect your first github repository/i)).toBeInTheDocument();
    const form = screen.getByPlaceholderText(/pallets\/flask/i).closest("form")!;
    fireEvent.submit(form);

    expect(
      screen.getByText(/please enter a github repository name/i)
    ).toBeInTheDocument();
    expect(onQuickIngest).not.toHaveBeenCalled();
  });

  it("uses native accessible ConfirmDialog instead of window.confirm before deleting a repository", async () => {
    const confirmSpy = vi.spyOn(window, "confirm").mockImplementation(() => true);
    const onDeleteRepo = vi.fn();

    render(
      <FeedbackProvider>
        <RepositoryList
          repositories={sampleRepos}
          loading={false}
          onSelectRepo={vi.fn()}
          onDeleteRepo={onDeleteRepo}
          onSyncRepo={vi.fn()}
          onOpenAddRepo={vi.fn()}
        />
      </FeedbackProvider>
    );

    const deleteButtons = screen.getAllByTitle("Remove repository");
    fireEvent.click(deleteButtons[0]);

    const dialog = document.querySelector("dialog.confirm-dialog") as HTMLDialogElement;
    expect(dialog).toBeTruthy();
    expect(within(dialog).getByText(/Remove "pallets\/flask"\?/i)).toBeInTheDocument();
    expect(confirmSpy).not.toHaveBeenCalled();

    // Cancel keeps repository untouched
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(onDeleteRepo).not.toHaveBeenCalled());

    // Confirm invokes delete
    fireEvent.click(deleteButtons[0]);
    const dialog2 = document.querySelector("dialog.confirm-dialog") as HTMLDialogElement;
    expect(within(dialog2).getByText(/Remove "pallets\/flask"\?/i)).toBeInTheDocument();
    fireEvent.click(within(dialog2).getByRole("button", { name: "Remove Repository" }));

    await waitFor(() => {
      expect(onDeleteRepo).toHaveBeenCalledTimes(1);
      expect(onDeleteRepo).toHaveBeenCalledWith(sampleRepos[0]);
    });
  });
});
