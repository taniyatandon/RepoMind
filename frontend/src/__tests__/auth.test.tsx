import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi, beforeEach } from "vitest";
import { AuthModal } from "../components/AuthModal";
import { App } from "../App";
import * as api from "../api";

vi.mock("../api", async () => {
  const actual = await vi.importActual<typeof import("../api")>("../api");
  return {
    ...actual,
    apiLogin: vi.fn(),
    apiRegister: vi.fn(),
    apiGetMe: vi.fn(),
    apiListRepositories: vi.fn(),
    apiLogout: vi.fn(),
    apiGetReadiness: vi.fn(),
    apiSearchInvestigations: vi.fn(),
    apiListConversations: vi.fn(),
    apiGetArchitectureStatus: vi.fn(),
  };
});

describe("Authentication & Logout Flows", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
    vi.mocked(api.apiGetReadiness).mockResolvedValue({
      status: "ok",
      db: "ok",
      qdrant: "disabled",
      effective_retrieval_mode: "hybrid_fts",
      circuit_breaker_state: "closed",
    });
    vi.mocked(api.apiSearchInvestigations).mockResolvedValue([]);
    vi.mocked(api.apiListConversations).mockResolvedValue({
      items: [],
      total: 0,
      limit: 5,
      offset: 0,
    });
    vi.mocked(api.apiGetArchitectureStatus).mockResolvedValue({
      enabled: false,
      max_files: 120,
      max_nodes_per_diagram: 50,
    });
  });

  it("logs in via AuthModal and displays API error without alert()", async () => {
    const onSuccess = vi.fn();
    const onClose = vi.fn();
    const alertSpy = vi.spyOn(window, "alert").mockImplementation(() => {});

    vi.mocked(api.apiLogin)
      .mockRejectedValueOnce(new Error("Invalid email or password."))
      .mockResolvedValueOnce({
        access_token: "jwt-token-123",
        token_type: "bearer",
        user: {
          id: 1,
          email: "dev@repomind.io",
          username: "devuser",
          is_active: true,
          created_at: "2026-01-01T00:00:00Z",
        },
      });

    render(
      <AuthModal initialMode="login" isOpen={true} onClose={onClose} onSuccess={onSuccess} />
    );

    const emailInput = screen.getByPlaceholderText("developer@example.com");
    const passwordInput = screen.getByPlaceholderText("At least 6 characters");

    fireEvent.change(emailInput, { target: { value: "dev@repomind.io" } });
    fireEvent.change(passwordInput, { target: { value: "wrongpass" } });
    fireEvent.click(screen.getAllByRole("button", { name: "Sign In" })[1]);

    expect(await screen.findByText("Invalid email or password.")).toBeInTheDocument();
    expect(onSuccess).not.toHaveBeenCalled();

    fireEvent.change(passwordInput, { target: { value: "securepass123" } });
    fireEvent.click(screen.getAllByRole("button", { name: "Sign In" })[1]);

    await waitFor(() => expect(onSuccess).toHaveBeenCalledTimes(1));
    expect(onClose).toHaveBeenCalledTimes(1);
    expect(alertSpy).not.toHaveBeenCalled();
  });

  it("switches to register mode and automatically signs in after registration", async () => {
    const onSuccess = vi.fn();
    const onClose = vi.fn();

    vi.mocked(api.apiRegister).mockResolvedValue({
      id: 2,
      email: "newdev@repomind.io",
      username: "newdev",
      is_active: true,
      created_at: "2026-01-01T00:00:00Z",
    });
    vi.mocked(api.apiLogin).mockResolvedValue({
      access_token: "jwt-reg-123",
      token_type: "bearer",
      user: {
        id: 2,
        email: "newdev@repomind.io",
        username: "newdev",
        is_active: true,
        created_at: "2026-01-01T00:00:00Z",
      },
    });

    render(
      <AuthModal initialMode="login" isOpen={true} onClose={onClose} onSuccess={onSuccess} />
    );

    fireEvent.click(screen.getByRole("button", { name: "Register" }));
    fireEvent.change(screen.getByPlaceholderText("e.g. alexdev"), {
      target: { value: "newdev" },
    });
    fireEvent.change(screen.getByPlaceholderText("developer@example.com"), {
      target: { value: "newdev@repomind.io" },
    });
    fireEvent.change(screen.getByPlaceholderText("At least 6 characters"), {
      target: { value: "securepass123" },
    });

    fireEvent.click(screen.getByRole("button", { name: /create account/i }));

    await waitFor(() => {
      expect(api.apiRegister).toHaveBeenCalledWith(
        "newdev@repomind.io",
        "securepass123",
        "newdev"
      );
      expect(onSuccess).toHaveBeenCalledTimes(1);
    });
  });

  it("revokes session cleanly on Sign Out and shows an accessible toast notification", async () => {
    localStorage.setItem("repomind_token", "valid-token");
    localStorage.setItem(
      "repomind_user",
      JSON.stringify({
        id: 1,
        email: "dev@repomind.io",
        username: "devuser",
        is_active: true,
        created_at: "2026-01-01T00:00:00Z",
      })
    );

    vi.mocked(api.apiGetMe).mockResolvedValue({
      id: 1,
      email: "dev@repomind.io",
      username: "devuser",
      is_active: true,
      created_at: "2026-01-01T00:00:00Z",
    });
    vi.mocked(api.apiListRepositories).mockResolvedValue([]);
    vi.mocked(api.apiLogout).mockResolvedValue(undefined);

    render(<App />);

    await waitFor(() => expect(api.apiGetMe).toHaveBeenCalledTimes(1));

    // Open profile popover & trigger Sign Out
    const accountBtn = await screen.findByText("devuser");
    fireEvent.click(accountBtn.closest("button")!);
    fireEvent.click(await screen.findByRole("button", { name: /sign out/i }));

    await waitFor(() => expect(api.apiLogout).toHaveBeenCalledTimes(1));
    expect(localStorage.getItem("repomind_token")).toBeNull();
    const notifications = screen.getByRole("region", { name: "Notifications" });
    expect(
      await within(notifications).findByText("You have been logged out.")
    ).toBeInTheDocument();
  });
});
