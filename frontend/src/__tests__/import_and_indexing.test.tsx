import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AddRepositoryModal } from "../components/AddRepositoryModal";
import * as api from "../api";

vi.mock("../api", async () => {
  const actual = await vi.importActual<typeof import("../api")>("../api");
  return {
    ...actual,
    apiAddRepository: vi.fn(),
    apiGetJobStatus: vi.fn(),
    apiGetRepoIndexStatus: vi.fn(),
    apiIndexRepoCode: vi.fn(),
  };
});

describe("GitHub Repository Import & Automatic Code Indexing Status", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.useFakeTimers({ shouldAdvanceTime: true });
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("imports a repository, polls job completion, and tracks automatic source code indexing", async () => {
    const onSuccess = vi.fn();
    const onClose = vi.fn();

    vi.mocked(api.apiAddRepository).mockResolvedValue({
      message: "Queued",
      job_id: 77,
      status: "pending",
      repository_name: "pallets/flask",
    });

    vi.mocked(api.apiGetJobStatus)
      .mockResolvedValueOnce({
        id: 77,
        repository_id: null,
        repository_name: "pallets/flask",
        status: "running",
        total_issues_ingested: 12,
        started_at: "2026-01-10T10:00:00Z",
        completed_at: null,
        error_message: null,
      })
      .mockResolvedValueOnce({
        id: 77,
        repository_id: 9,
        repository_name: "pallets/flask",
        status: "completed",
        total_issues_ingested: 25,
        started_at: "2026-01-10T10:00:00Z",
        completed_at: "2026-01-10T10:00:05Z",
        error_message: null,
      });

    vi.mocked(api.apiGetRepoIndexStatus)
      .mockResolvedValueOnce({
        repository_id: 9,
        status: "indexing",
        total_files: 15,
        indexed_chunks: 10,
        last_indexed_at: null,
        error_message: null,
      })
      .mockResolvedValueOnce({
        repository_id: 9,
        status: "indexed",
        total_files: 15,
        indexed_chunks: 42,
        last_indexed_at: "2026-01-10T10:00:10Z",
        error_message: null,
      });

    render(
      <AddRepositoryModal isOpen={true} onClose={onClose} onSuccess={onSuccess} />
    );

    fireEvent.change(
      screen.getByPlaceholderText(/pallets\/flask or https:\/\/github.com/i),
      { target: { value: "pallets/flask" } }
    );
    fireEvent.click(screen.getByRole("button", { name: /start ingestion/i }));

    await waitFor(() => expect(api.apiAddRepository).toHaveBeenCalledWith("pallets/flask"));

    // Advance ingestion poll timer (running -> completed)
    await vi.advanceTimersByTimeAsync(1300);
    await waitFor(() => expect(api.apiGetJobStatus).toHaveBeenCalledTimes(1));

    await vi.advanceTimersByTimeAsync(1300);
    await waitFor(() => {
      expect(api.apiGetRepoIndexStatus).toHaveBeenCalledWith(9);
      expect(onSuccess).toHaveBeenCalledWith("pallets/flask", "pending");
    });

    // Advance code-indexing poll timer (indexing -> indexed)
    await vi.advanceTimersByTimeAsync(1300);
    await waitFor(() => {
      expect(screen.getByText("Ready")).toBeInTheDocument();
    });
  });

  it("shows code indexing failure state and allows retrying automatic indexing", async () => {
    vi.mocked(api.apiAddRepository).mockResolvedValue({
      message: "Queued",
      job_id: 88,
      status: "pending",
      repository_name: "octo/broken",
    });

    vi.mocked(api.apiGetJobStatus).mockResolvedValue({
      id: 88,
      repository_id: 14,
      repository_name: "octo/broken",
      status: "completed",
      total_issues_ingested: 3,
      started_at: "2026-01-10T10:00:00Z",
      completed_at: "2026-01-10T10:00:02Z",
      error_message: null,
    });

    vi.mocked(api.apiGetRepoIndexStatus)
      .mockResolvedValueOnce({
        repository_id: 14,
        status: "failed",
        total_files: 0,
        indexed_chunks: 0,
        last_indexed_at: null,
        error_message: "GitHub tarball download rate limited.",
      })
      .mockResolvedValueOnce({
        repository_id: 14,
        status: "indexed",
        total_files: 5,
        indexed_chunks: 12,
        last_indexed_at: "2026-01-10T10:01:00Z",
        error_message: null,
      });

    vi.mocked(api.apiIndexRepoCode).mockResolvedValue({
      repository_id: 14,
      status: "indexing",
      total_files: 5,
      indexed_chunks: 0,
      last_indexed_at: null,
      error_message: null,
    });

    render(
      <AddRepositoryModal isOpen={true} onClose={vi.fn()} onSuccess={vi.fn()} />
    );

    fireEvent.change(
      screen.getByPlaceholderText(/pallets\/flask or https:\/\/github.com/i),
      { target: { value: "octo/broken" } }
    );
    fireEvent.click(screen.getByRole("button", { name: /start ingestion/i }));

    await vi.advanceTimersByTimeAsync(1300);
    expect(await screen.findByText("Index Failed")).toBeInTheDocument();

    const retryBtn = await screen.findByRole("button", { name: /retry/i });
    fireEvent.click(retryBtn);

    await waitFor(() =>
      expect(api.apiIndexRepoCode).toHaveBeenCalledWith(14, { background: true })
    );
  });
});
