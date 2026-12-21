import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ChatExplorer } from "../components/ChatExplorer";
import { FeedbackProvider } from "../components/FeedbackContext";
import { MarkdownRenderer, safeUrlTransform } from "../components/MarkdownRenderer";
import * as api from "../api";
import { Repository, User } from "../types";

vi.mock("../api", async () => {
  const actual = await vi.importActual<typeof import("../api")>("../api");
  return {
    ...actual,
    apiListConversations: vi.fn(),
    apiGetConversation: vi.fn(),
    apiCreateConversation: vi.fn(),
    apiSendMessage: vi.fn(),
    apiDeleteConversation: vi.fn(),
    apiRenameConversation: vi.fn(),
  };
});

const mockUser: User = {
  id: 1,
  email: "dev@repomind.io",
  username: "devuser",
  is_active: true,
  created_at: "2026-01-01T00:00:00Z",
};

const mockRepo: Repository = {
  id: 5,
  github_repo_id: 505,
  full_name: "octo/repomind",
  name: "repomind",
  owner: "octo",
  description: "AI Repo assistant",
  html_url: "https://github.com/octo/repomind",
  language: "TypeScript",
  stargazers_count: 10,
  forks_count: 2,
  open_issues_count: 1,
  indexing_status: "indexed",
  last_synced_at: null,
  created_at: "2026-01-01T00:00:00Z",
};

describe("MarkdownRenderer & ChatExplorer", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("renders GFM markdown cleanly and sanitizes unsafe URLs", () => {
    expect(safeUrlTransform("javascript:alert(1)")).toBe("");
    expect(safeUrlTransform("data:text/html,<script>alert(1)</script>")).toBe("");
    expect(safeUrlTransform("https://github.com/octo/repomind")).toBe(
      "https://github.com/octo/repomind"
    );

    const md = [
      "## Architecture Notes",
      "",
      "- Supports **bold** formatting",
      "- Safe [link](https://github.com/octo/repomind) and unsafe [xss](javascript:alert(1))",
      "",
      "```python",
      "def greet():",
      "    return 'hello'",
      "```",
    ].join("\n");

    render(<MarkdownRenderer content={md} />);
    expect(screen.getByRole("heading", { name: "Architecture Notes" })).toBeInTheDocument();
    expect(screen.getByText("bold")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "link" })).toHaveAttribute(
      "href",
      "https://github.com/octo/repomind"
    );
    const unsafeEl = screen.queryByText("xss")?.closest("a");
    expect(unsafeEl?.getAttribute("href") || "").toBe("");
    expect(screen.getByText(/def greet\(\):/)).toBeInTheDocument();
  });

  it("displays API error state when loading conversations fails", async () => {
    vi.mocked(api.apiListConversations).mockRejectedValue(
      new Error("Conversation service offline")
    );

    render(
      <FeedbackProvider>
        <ChatExplorer user={mockUser} repositories={[mockRepo]} selectedRepo={mockRepo} />
      </FeedbackProvider>
    );

    expect(await screen.findByText("Conversation service offline")).toBeInTheDocument();
  });

  it("replaces browser confirm() and alert() with ConfirmDialog and toast notifications on delete/rename", async () => {
    const confirmSpy = vi.spyOn(window, "confirm").mockImplementation(() => true);
    const alertSpy = vi.spyOn(window, "alert").mockImplementation(() => {});

    vi.mocked(api.apiListConversations).mockResolvedValue({
      items: [
        {
          id: 11,
          user_id: 1,
          repository_id: 5,
          repository_name: "octo/repomind",
          title: "Explain auth middleware",
          created_at: "2026-01-10T10:00:00Z",
          updated_at: "2026-01-10T10:00:00Z",
          message_count: 2,
          last_message_preview: "JWT tokens are validated in security.py",
        },
      ],
      total: 1,
      limit: 50,
      offset: 0,
    });
    vi.mocked(api.apiGetConversation).mockResolvedValue({
      id: 11,
      user_id: 1,
      repository_id: 5,
      repository_name: "octo/repomind",
      title: "Explain auth middleware",
      created_at: "2026-01-10T10:00:00Z",
      updated_at: "2026-01-10T10:00:00Z",
      messages: [
        {
          id: 101,
          conversation_id: 11,
          role: "user",
          content: "How does auth work?",
          created_at: "2026-01-10T10:00:00Z",
        },
        {
          id: 102,
          conversation_id: 11,
          role: "assistant",
          content: "Tokens are verified via `verify_token`.",
          created_at: "2026-01-10T10:00:01Z",
        },
      ],
    });
    vi.mocked(api.apiDeleteConversation).mockRejectedValue(
      new Error("Cannot delete conversation right now.")
    );

    render(
      <FeedbackProvider>
        <ChatExplorer user={mockUser} repositories={[mockRepo]} selectedRepo={mockRepo} />
      </FeedbackProvider>
    );

    expect(await screen.findByText(/Tokens are verified via/)).toBeInTheDocument();

    const deleteBtn = screen.getByRole("button", {
      name: /Delete conversation Explain auth middleware/i,
    });
    fireEvent.click(deleteBtn);

    const dialog = document.querySelector("dialog.confirm-dialog") as HTMLDialogElement;
    expect(dialog).toBeTruthy();
    expect(within(dialog).getByText(/Delete conversation\?/i)).toBeInTheDocument();
    expect(confirmSpy).not.toHaveBeenCalled();

    fireEvent.click(within(dialog).getByRole("button", { name: "Delete Conversation" }));

    await waitFor(() => expect(api.apiDeleteConversation).toHaveBeenCalledWith(11));
    expect(alertSpy).not.toHaveBeenCalled();
    const notifications = screen.getByRole("region", { name: "Notifications" });
    expect(
      await within(notifications).findByText("Cannot delete conversation right now.")
    ).toBeInTheDocument();
  });
});
